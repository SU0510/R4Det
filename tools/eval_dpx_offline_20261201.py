#!/usr/bin/env python3
"""Offline DPx KITTI eval (prereg funnel: holdout AP -> champion val eval).

Loads trained DPx heads, applies the prereg decision-point structure on the
cached post-NMS survivors (Head-G refine -> Head-Q scores refined box ->
``sqrt(s*q)`` fusion via the verified ``fuse_iou3d_scores``, NO second NMS),
and evaluates KITTI AP with the repo's numba CPU rotated-IoU port (the same
engine the 42.5520 producer baseline was measured with).

Arms per run: ``actual`` (raw cached boxes/scores -- alignment sanity for the
holdout split) and ``dpx`` (refined + fused).

Subset eval: the dataset's ``data_infos`` is restricted to the requested
frame list so ``dataset.evaluate`` computes AP over exactly those frames
(GT comes from ``info['annos']`` per frame). NEVER call this on the val
cache until the champion config is frozen (prereg: one val eval only).
"""
from __future__ import annotations
import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
# Offline eval lineage = the dump snapshot (mmdet3d.kl_hook + me_rssm.sgcb
# custom_imports only resolve there; geo_oracle_postnms_20261201 ran the same
# way). me_rssm/dpx/heads.py (MAX_HIDDEN) is the one file synced from the
# main repo, documented in docs/evidence/dpx_screen_20261201/REPORT.md.
SNAPSHOT_ROOT = '/data/lurui/source/r4det_sgcbq_dpx_20261201'
sys.path.insert(0, SNAPSHOT_ROOT)
sys.path.insert(0, str(REPO_ROOT / 'tools'))

_avail_default = torch.cuda.is_available
if not _avail_default():
    # import-time-only cuda asserts (geo_oracle pattern); CPU-only thereafter
    torch.cuda.is_available = lambda: True
from me_rssm.dpx.fusion import fuse_scores_sqrt  # noqa: E402
from train_dpx_screen_20261201 import ScreenDPx   # noqa: E402
if not _avail_default():
    torch.cuda.is_available = _avail_default

CLASS_NAMES = ('Pedestrian', 'Cyclist', 'Car', 'Truck')


def cpu_rotate_iou_patch():
    """CPU replacement for the kitti eval rotate_iou_gpu_eval (geo_oracle)."""
    import numba
    import mmdet3d.core.evaluation.kitti_utils.rotate_iou as rio
    fast = numba.njit(rio.rotate_iou_cpu_numba)

    def rotate_iou_cpu_eval(boxes, qboxes, criterion=-1, device_id=0):
        return fast(np.asarray(boxes, dtype=np.float32),
                    np.asarray(qboxes, dtype=np.float32), criterion)

    rio.rotate_iou_gpu_eval = rotate_iou_cpu_eval
    return rotate_iou_cpu_eval


def load_heads(ckpt, device='cpu'):
    ck = torch.load(ckpt, map_location='cpu')
    cfg = ck['config']
    module = ScreenDPx(ck['feat_dim'], cfg['hidden'], 64, trunk=cfg['trunk'])
    module.load_state_dict(ck['state_dict'])
    module.to(device).eval()
    # v2 (frozen r2 head_Q_inputs_v2): heads trained with radar_occ dropped
    # must consume occ-free features here too (feat_dim consistency).
    return module, cfg, bool(cfg.get('drop_occ', False))


def frame_tensors(fr, drop_occ=False):
    parts = []
    if not drop_occ:
        parts.append(fr['feat_occ'].reshape(len(fr['box']), -1))
    parts += [
        fr['feat_logvar'].reshape(len(fr['box']), -1),
        fr['feat_h'].reshape(len(fr['box']), -1),
        fr['feat_z'].reshape(len(fr['box']), -1),
        fr['box'][:, :7], fr['score'][:, None]]
    feat = np.concatenate(parts, axis=1)
    return (torch.as_tensor(feat, dtype=torch.float32),
            torch.as_tensor(fr['box'][:, :7], dtype=torch.float32),
            torch.as_tensor(fr['score'], dtype=torch.float32),
            torch.as_tensor(fr['label'], dtype=torch.long))


def renms_per_frame(bb, sc, lab, nms_thr=0.5):
    """Class-wise rotated NMS on the rescored survivors (frozen r2 arm_b).

    Deployment parameters verbatim from the producer config test_cfg.pts:
    use_rotate_nms=True, nms_thr=0.5 (mmcv nms_rotated, clockwise yaw).
    Returns kept indices in score order.
    """
    from mmcv.ops import nms_rotated
    keep = []
    for c in np.unique(lab):
        m = np.where(lab == c)[0]
        order = m[np.argsort(-sc[m])]
        dets = torch.as_tensor(bb[order][:, [0, 1, 3, 4, 6]],
                               dtype=torch.float32)
        s = torch.as_tensor(sc[order], dtype=torch.float32)
        _, keep_c = nms_rotated(dets, s, iou_threshold=nms_thr)
        keep.extend(int(order[i]) for i in keep_c.tolist())
    return np.sort(np.asarray(keep, dtype=np.int64))


def run_dpx(module, frames, batch=16, arm_mode='dpx', gated_classes=None,
            renms=False, nms_thr=0.5, drop_occ=False):
    """arm_mode: 'dpx' = refine + sqrt(s*q); 'qonly' = original boxes +
    sqrt(s*q) rescore (Head-Q single arm); 'gonly' = refined boxes +
    original scores (Head-G single arm); 'qrenms' = dpx + class-wise
    rotated NMS (frozen r2 arm_b, deployment nms_thr).

    gated_classes: optional list of class ids whose columns the sqrt fusion
    may modify (frozen r2 arm_a; other classes keep the original score)."""
    out = {}
    with torch.no_grad():
        for s in range(0, len(frames), batch):
            chunk = frames[s:s + batch]
            feats, boxes = [], []
            for fr in chunk:
                f, b, _, _ = frame_tensors(fr, drop_occ=drop_occ)
                feats.append(f)
                boxes.append(b)
            feat = torch.cat(feats)
            box = torch.cat(boxes)
            q, refined, _residual = module(feat, box)
            off = 0
            for fr in chunk:
                n = len(fr['box'])
                qq = q[off:off + n]
                bb = refined[off:off + n]
                lab = torch.as_tensor(fr['label'], dtype=torch.long)
                s = torch.as_tensor(fr['score'], dtype=torch.float32)
                if arm_mode == 'gonly':
                    sc = s
                else:
                    # rebuild the per-class foreground score matrix (each
                    # box's serving score in its own class column) so the
                    # fusion runs through the verified fuse_iou3d_scores path
                    mat = torch.zeros(n, 4)
                    mat[torch.arange(n), lab] = s
                    sel = list(gated_classes) if gated_classes else [0, 1, 2, 3]
                    fused = fuse_scores_sqrt(mat, qq, 4, sel)
                    sc = fused[torch.arange(n), lab]
                bb_np = bb.numpy().astype(np.float64)
                sc_np = np.asarray(sc, dtype=np.float64)
                lab_np = np.asarray(fr['label'], dtype=np.int64)
                if arm_mode == 'qonly':
                    bb_np = box[off:off + n].numpy().astype(np.float64)
                if arm_mode == 'qrenms':
                    kk = renms_per_frame(bb_np, sc_np, lab_np, nms_thr)
                    bb_np, sc_np, lab_np = bb_np[kk], sc_np[kk], lab_np[kk]
                out[str(fr['sample_idx'])] = (bb_np, sc_np, lab_np)
                off += n
    return out


def actual_arm(frames):
    return {str(fr['sample_idx']): (
        np.asarray(fr['box'][:, :7], dtype=np.float64),
        np.asarray(fr['score'], dtype=np.float64),
        np.asarray(fr['label'], dtype=np.int64)) for fr in frames}


def run_eval(arm_boxes, dataset):
    import contextlib as _cl
    from mmdet3d.core.bbox.structures.lidar_box3d import LiDARInstance3DBoxes
    results = []
    for info in dataset.data_infos:
        sid = str(info['image']['image_idx'])
        P, S, L = arm_boxes[sid]
        results.append(dict(pts_bbox=dict(
            boxes_3d=LiDARInstance3DBoxes(
                torch.tensor(P, dtype=torch.float32).reshape(-1, 7)),
            scores_3d=torch.tensor(S, dtype=torch.float32),
            labels_3d=torch.tensor(L, dtype=torch.long))))
    buf = io.StringIO()
    with _cl.redirect_stdout(buf):
        ap_dict = dataset.evaluate(results, metric='kitti')
    return ap_dict, buf.getvalue()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--heads', required=True)
    ap.add_argument('--cache-dir', required=True)
    ap.add_argument('--frame-list', default='',
                    help='json with frame sids; empty = --split val full')
    ap.add_argument('--split', default='val', choices=('val', 'train'))
    ap.add_argument('--config', default='/data/lurui/work_dirs/'
                    'official_parity_N3_18e_rssm_bptt0_laca_sgcb_dkp18e_'
                    'seed0_20261122/TJ4D-R4Det_official_parity_N3_18e_rssm_'
                    'bptt0_laca_sgcb_decodedkp_18e.py')
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--arms', default='actual,dpx')
    ap.add_argument('--arm-mode', default='dpx',
                    choices=('dpx', 'qonly', 'gonly', 'qrenms'),
                    help='dpx=refine+sqrt(s*q); qonly=rescore only; '
                         'gonly=refine only (single-arm ablations); '
                         'qrenms=dpx + class-wise rotated NMS (r2 arm_b)')
    ap.add_argument('--gated-classes', default='',
                    help='comma list of class ids the sqrt fusion may modify '
                         '(r2 arm_a class gate; empty = all four)')
    ap.add_argument('--nms-thr', type=float, default=0.5,
                    help='reNMS threshold (deployment test_cfg.pts.nms_thr)')
    ap.add_argument('--limit', type=int, default=0)
    args = ap.parse_args()
    import os
    if args.frame_list:
        args.frame_list = os.path.abspath(args.frame_list)  # survive chdir
    args.cache_dir = os.path.abspath(args.cache_dir)

    os_cwd = SNAPSHOT_ROOT   # data/TJ4D symlink + kl_hook live there
    import os
    os.chdir(os_cwd)
    if not _avail_default():
        # import-time-only cuda asserts (geo_oracle pattern); the fake stays
        # on through Config.fromfile's custom_imports and the (pipeline-only,
        # kernel-free) dataset build, then is restored — CPU-only thereafter
        torch.cuda.is_available = lambda: True
    try:
        import training_old_version
        training_old_version.use_old_version()
        from mmcv import Config
        from mmdet3d.datasets import build_dataset
    finally:
        pass
    try:
        from mmdet.utils import compat_cfg
    except ImportError:
        from mmdet3d.utils import compat_cfg

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # cache frames
    if args.frame_list:
        sids = json.load(open(args.frame_list))
        if isinstance(sids, dict):
            sids = sids['holdout'] if args.split == 'train' else sids['val']
    else:
        sids = sorted(str(p).split('/')[-1][len('frame_'):-4] for p in
                      Path(args.cache_dir).glob('frame_*.npz'))
    if args.limit:
        sids = sids[:args.limit]
    frames = []
    for sid in sids:
        with np.load(Path(args.cache_dir) / ('frame_%s.npz' % sid),
                     allow_pickle=False) as d:
            fr = {k: d[k] for k in d.files}
        fr['sample_idx'] = sid
        frames.append(fr)
    print('[eval] frames %d' % len(frames), flush=True)

    module, cfg, drop_occ = load_heads(args.heads)
    arms = {}
    if 'actual' in args.arms:
        arms['actual'] = actual_arm(frames)
    if 'dpx' in args.arms:
        gated = ([int(c) for c in args.gated_classes.split(',') if c != '']
                 if args.gated_classes else None)
        arms['dpx'] = run_dpx(module, frames, arm_mode=args.arm_mode,
                              gated_classes=gated,
                              renms=args.arm_mode == 'qrenms',
                              nms_thr=args.nms_thr, drop_occ=drop_occ)

    # dataset (subset)
    cfg_ = compat_cfg(Config.fromfile(args.config))
    ds_cfg = cfg_.data.val if args.split == 'val' else cfg_.data.train
    if ds_cfg.get('type') == 'RepeatDataset':
        ds_cfg = ds_cfg.dataset
    if args.split == 'train':
        # holdout frames come from the train split; eval them with the
        # val/test pipeline layout (annos are read from data_infos, the
        # pipeline is not exercised by dataset.evaluate)
        import copy as _copy
        ds_cfg = _copy.deepcopy(ds_cfg)
        ds_cfg.pipeline = _copy.deepcopy(cfg_.data.val.pipeline)
    ds_cfg.test_mode = True
    dataset = build_dataset(ds_cfg)
    if not _avail_default():
        torch.cuda.is_available = _avail_default   # restore: CPU-only
    by_sid = {str(i['image']['image_idx']): i for i in dataset.data_infos}
    missing = [s for s in sids if s not in by_sid]
    assert not missing, 'missing %d frames in dataset infos' % len(missing)
    full_infos = dataset.data_infos
    dataset.data_infos = [by_sid[s] for s in sids]

    summary = dict(n_frames=len(sids), split=args.split,
                   heads=str(args.heads), config=str(args.config),
                   head_cfg=cfg, eval={})
    cpu_iou = cpu_rotate_iou_patch()
    for arm, boxes in arms.items():
        ap_dict, stdout = run_eval(boxes, dataset)
        (out / ('eval_stdout_%s.txt' % arm)).write_text(stdout)
        summary['eval'][arm] = ap_dict
        om = ap_dict.get('pts_bbox/KITTI/Overall_3D_moderate')
        print('[eval] %s Overall_3D_moderate=%.4f' % (arm, om), flush=True)
        (out / 'summary.json').write_text(
            json.dumps(summary, indent=1, allow_nan=False))
    print('[eval] COMPLETE', flush=True)


if __name__ == '__main__':
    main()
