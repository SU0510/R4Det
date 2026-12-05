#!/usr/bin/env python3
"""Replay the DPx train-cache dump augmentation and repair its targets.

Background (root cause, 2026-12-01): ``tools/dump_dpx_features_20261201.py
--split train`` built ``cfg.data.train`` (augmented train_pipeline:
ImageAug3D2 is_train=True + GlobalRotScaleTransFlipAll) with
``test_mode=True``. In this mmdet3d line test_mode does NOT swap the
pipeline, so every train-split frame was dumped with the post-NMS boxes in
the AUGMENTED LiDAR frame while ``gt_box`` came from ``get_ann_info`` (raw,
unaugmented). The cached ``iou_s`` (computed between the two) is therefore
~0 almost everywhere -> the train cache targets are invalid as dumped.

This script repairs the cache WITHOUT any GPU and WITHOUT touching the val
cache, by replaying the dump's per-frame augmentation exactly:

1. The dump's DataLoader was ``build_dataloader(Subset(train_ds, 0..5705),
   samples_per_gpu=1, workers_per_gpu=2, dist=False, shuffle=False, seed=0)``.
   mmdet's ``worker_init_fn`` seeds each worker deterministically:
   ``np.random.seed(num_workers*rank + worker_id + seed)`` -> worker 0 gets
   np seed 0, worker 1 np seed 1. Torch DataLoader assigns dataset index k
   to worker k % num_workers (round-robin over tasks, deterministic).
2. All pipeline randomness is ``np.random`` global-stream draws
   (``points.shuffle`` uses ``torch.randperm`` on the worker's separately
   seeded torch stream and does NOT touch the np stream). Per sample the np
   stream consumes exactly, in pipeline order:
       ImageAug3D2.sample_augmentation:
           uniform(resize_lim), uniform(top_pct_lim), uniform(0, newW-fW),
           choice([0, 1]), uniform(rot_lim)
       GlobalRotScaleTransFlipAll.__call__:
           uniform(rot_range), normal(scale=std, size=3),
           uniform(scale_ratio_range), rand() [flip_dx], rand() [flip_dy]
   No other train-pipeline transform draws from np.random (verified by
   grep over the snapshot's pipeline modules).
3. Replay worker streams -> per-frame (angle, trans, scale, flip_dx,
   flip_dy) -> apply the EXACT GT box ops the training pipeline applied
   (LiDARInstance3DBoxes.rotate(angle).translate(trans).scale(s) + flips,
   imported from the dump snapshot) -> augmented-frame GT.
4. Recompute per-box same-class max IoU against the transformed GT with the
   repo's float64 numba ``pairwise_iou64`` and rewrite the npz
   (iou_s, gt_box) in place of the broken ones; everything else (box,
   score, label, features) is untouched.

Verification gates (must pass before the repaired cache is used):
  - fraction of boxes with iou >= class threshold and mean max-IoU must be
    val-cache-like (val: ~3.1% boxes pos, mean max-iou ~0.77);
  - per-frame aug params are written out for audit.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

SNAPSHOT = '/data/lurui/source/r4det_sgcbq_dpx_20261201'
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'tools'))
sys.path.insert(0, SNAPSHOT)   # snapshot mmdet3d first (training conventions)

CLASS_NAMES = ('Pedestrian', 'Cyclist', 'Car', 'Truck')
# From the dump config's train_pipeline (TJ4D-R4Det_official_parity_N3_18e_
# rssm_bptt0_laca_sgcb_decodedkp_18e.py):
IMG_AUG = dict(resize_lim=(0.4, 0.5), top_pct_lim=(0.0, 0.1),
               rot_lim=(-2.7, 2.7), rand_flip=True)
BDA_AUG = dict(rot_range=(-0.3925, 0.3925), scale_ratio_range=(0.95, 1.05),
               translation_std=(1.0, 1.0, 0.0), flip_dx_ratio=0.0,
               flip_dy_ratio=0.5)
NUM_WORKERS = 2          # dump default --workers 2
FLOAT_KEYS = ('box', 'score', 'label', 'iou_s', 'gt_box', 'gt_label',
              'feat_occ', 'feat_logvar', 'feat_h', 'feat_z')


def replay_draws():
    """Consume exactly the per-sample np.random draws of the dump pipeline.

    Values of the image-aug draws are irrelevant (they never touch 3D GT);
    only the GlobalRotScaleTransFlipAll outputs are used. Calling with the
    real argument ranges keeps consumption identical regardless.
    """
    # --- ImageAug3D2.sample_augmentation (is_train=True) ---
    np.random.uniform(*IMG_AUG['resize_lim'])
    np.random.uniform(*IMG_AUG['top_pct_lim'])
    np.random.uniform(0, 1)                      # crop_w (bounds irrelevant)
    np.random.choice([0, 1])                     # rand_flip
    np.random.uniform(*IMG_AUG['rot_lim'])
    # --- GlobalRotScaleTransFlipAll.__call__ ---
    angle = np.random.uniform(*BDA_AUG['rot_range'])
    std = np.array(BDA_AUG['translation_std'], dtype=np.float32)
    trans = np.random.normal(scale=std, size=3).T
    scale = np.random.uniform(*BDA_AUG['scale_ratio_range'])
    flip_dx = bool(np.random.rand() < BDA_AUG['flip_dx_ratio'])
    flip_dy = bool(np.random.rand() < BDA_AUG['flip_dy_ratio'])
    return dict(angle=float(angle), trans=np.asarray(trans, dtype=np.float64),
                scale=float(scale), flip_dx=flip_dx, flip_dy=flip_dy)


def replay_worker_streams(n_total, start=0, stop=None):
    """Yield (dataset_index, params) following the dump's worker assignment.

    Dataset index k was processed by worker k % NUM_WORKERS; each worker's
    np stream was seeded with its worker_id and consumed the per-sample
    draws sequentially for indices worker_id, worker_id+2, ...
    """
    stop = n_total if stop is None else stop
    params = {}
    for worker in range(NUM_WORKERS):
        np.random.seed(worker)                   # mmdet worker_init_fn
        idx = worker
        while idx < stop:
            if idx >= start:
                params[idx] = replay_draws()
            idx += NUM_WORKERS
    return params


def transform_gt(gt_box_raw, params, LiDARInstance3DBoxes):
    """Apply the training pipeline's exact GT ops to raw GT boxes."""
    gt = LiDARInstance3DBoxes(
        np.asarray(gt_box_raw, dtype=np.float32).copy(),
        origin=(0.5, 0.5, 0.5))
    gt.rotate(np.array(params['angle']))
    gt.translate(params['trans'])
    gt.scale(params['scale'])
    if params['flip_dx']:
        gt.flip(bev_direction='vertical')
    if params['flip_dy']:
        gt.flip(bev_direction='horizontal')
    return np.asarray(gt.tensor.cpu(), dtype=np.float64)[:, :7]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache-dir', default='/data/lurui/work_dirs/'
                    'dpx_feature_cache_20261201/train_split')
    ap.add_argument('--out-dir', default='/data/lurui/work_dirs/'
                    'dpx_feature_cache_20261201/train_split_repaired')
    ap.add_argument('--limit', type=int, default=0,
                    help='replay only the first N dataset indices (smoke)')
    ap.add_argument('--variant', default='v1',
                    choices=('v1', 'v2_negangle'),
                    help='v1: exact training GT ops; v2: negated angle '
                         '(diagnostic fallback)')
    args = ap.parse_args()

    import torch
    # Snapshot ops assert torch.cuda.is_available() at import time only; with
    # CUDA_VISIBLE_DEVICES empty nothing can touch any GPU (geo_oracle
    # pattern). Fake the flag for the import window, restore right after.
    real_is_available = torch.cuda.is_available
    torch.cuda.is_available = lambda: True
    try:
        import training_old_version
        training_old_version.use_old_version()
        from mmcv import Config
        from mmdet3d.datasets import build_dataset
        from mmdet3d.core.bbox.structures.lidar_box3d import \
            LiDARInstance3DBoxes
    finally:
        torch.cuda.is_available = real_is_available
    try:
        from mmdet.utils import compat_cfg
    except ImportError:
        from mmdet3d.utils import compat_cfg

    # dataset index -> sample_idx mapping (build the train dataset like the
    # dump did: RepeatDataset unwrapped, in file order)
    os.chdir(SNAPSHOT)
    cfg_path = ('/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_'
                'laca_sgcb_dkp18e_seed0_20261122/TJ4D-R4Det_official_parity_'
                'N3_18e_rssm_bptt0_laca_sgcb_decodedkp_18e.py')
    cfg = compat_cfg(Config.fromfile(cfg_path))
    ds_cfg = cfg.data.train
    if ds_cfg.get('type') == 'RepeatDataset':
        ds_cfg = ds_cfg.dataset
    ds_cfg.test_mode = True
    dataset = build_dataset(ds_cfg)
    assert tuple(dataset.CLASSES) == CLASS_NAMES
    n_total = len(dataset)
    sids = [str(info['image']['image_idx']) for info in dataset.data_infos]
    print('[replay] dataset frames', n_total, flush=True)

    cache = Path(args.cache_dir)
    cached = {p.stem[len('frame_'):]: p for p in cache.glob('frame_*.npz')}
    print('[replay] cached frames', len(cached), flush=True)

    stop = args.limit if args.limit else min(n_total, 10 ** 9)
    params = replay_worker_streams(n_total, stop=stop)

    from pre_nms_geometry import pairwise_iou64
    thr_per_class = np.array([0.25, 0.25, 0.5, 0.5])

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stats = dict(n_frames=0, n_matched=0, frac_pos=[], max_iou=[],
                 n_gt=[], failed=[])
    aug_log = {}
    for idx in range(stop):
        sid = sids[idx]
        if sid not in cached:
            continue
        with np.load(cached[sid], allow_pickle=False) as data:
            arrays = {k: data[k] for k in FLOAT_KEYS}
            assert str(data['sample_idx']) == sid
        prm = params.get(idx)
        if prm is None:
            continue
        if args.variant == 'v2_negangle':
            prm = dict(prm, angle=-prm['angle'])
        gt_t = transform_gt(arrays['gt_box'], prm, LiDARInstance3DBoxes)
        B = arrays['box']
        L = arrays['label']
        GL = arrays['gt_label']
        iou_new = np.zeros(len(B), dtype=np.float64)
        if len(gt_t) and len(B):
            I, _ = pairwise_iou64(B, gt_t)
            same = (L[:, None] == GL[None, :])
            iou_new = (I * same).max(axis=1) if len(gt_t) else iou_new
        arrays['iou_s'] = iou_new
        arrays['gt_box'] = gt_t
        stats['n_frames'] += 1
        stats['n_matched'] += int((iou_new > 0.1).sum())
        pos = iou_new >= thr_per_class[L]
        stats['frac_pos'].append(float(pos.mean()))
        stats['max_iou'].append(float(iou_new.max()))
        stats['n_gt'].append(int(len(gt_t)))
        aug_log[sid] = dict(idx=idx, **{k: (v.tolist() if isinstance(v, np.ndarray) else v)
                                        for k, v in prm.items()})

    n = max(stats['n_frames'], 1)
    print('[replay] frames %d  frac_pos mean %.4f  max_iou mean %.3f  '
          'max_iou median %.3f  pos-frac median %.5f  boxes iou>0.1 %d' % (
              stats['n_frames'], float(np.mean(stats['frac_pos'])),
              float(np.mean(stats['max_iou'])),
              float(np.median(stats['max_iou'])),
              float(np.median(stats['frac_pos'])), stats['n_matched']),
          flush=True)

    if not args.limit:
        # write repaired cache + provenance
        import shutil
        for sid, src in cached.items():
            dst = out / src.name
            if dst.exists():
                continue
            with np.load(src, allow_pickle=False) as data:
                arrays = {k: data[k] for k in FLOAT_KEYS}
                sid_ck = str(data['sample_idx'])
            prm = params[int(aug_log[sid]['idx'])]
            if args.variant == 'v2_negangle':
                prm = dict(prm, angle=-prm['angle'])
            gt_t = transform_gt(arrays['gt_box'], prm, LiDARInstance3DBoxes)
            B, L, GL = arrays['box'], arrays['label'], arrays['gt_label']
            if len(gt_t) and len(B):
                I, _ = pairwise_iou64(B, gt_t)
                iou_new = (I * (L[:, None] == GL[None, :])).max(axis=1)
            else:
                iou_new = np.zeros(len(B), dtype=np.float64)
            arrays['iou_s'] = iou_new
            arrays['gt_box'] = gt_t
            tmp = str(dst) + '.tmp.npz'
            np.savez(tmp, **arrays, sample_idx=np.array(sid_ck))
            os.replace(tmp, dst)
        (out / 'aug_params.json').write_text(json.dumps(aug_log))
        (out / 'repair_report.json').write_text(json.dumps(dict(
            variant=args.variant, source_cache=str(cache),
            snapshot=SNAPSHOT, n_frames=stats['n_frames'],
            frac_pos_mean=float(np.mean(stats['frac_pos'])),
            max_iou_mean=float(np.mean(stats['max_iou'])),
            worker_seeds=[0, 1], num_workers=NUM_WORKERS,
            draws_per_sample=['uniform(resize)', 'uniform(top)',
                              'uniform(crop_w)', 'choice(flip)',
                              'uniform(rot_img)', 'uniform(rot_bev)',
                              'normal(trans,3)', 'uniform(scale)',
                              'rand(flip_dx)', 'rand(flip_dy)'],
        ), indent=2))
        print('[replay] repaired cache ->', out, flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
