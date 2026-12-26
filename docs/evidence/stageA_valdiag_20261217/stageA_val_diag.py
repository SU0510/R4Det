#!/usr/bin/env python
"""Stage A predictive-pretrain validation-split diagnostic (2026-12-17).

Runs the Stage A model (eval mode, no_grad) on TJ4D val windows and collects:
  - loss_rssm_forecast vs matched static-copy baseline (same formula/pairs as
    tools/probe_staticcopy_gate_20261217.py, but on the val split)
  - loss_rssm_post_recon, loss_rssm_kl, all stat_* diagnostics
  - per-sample occ_frac, hist_ok, static terms

Usage (run from the Stage A snapshot root):
  python /data/lurui/work_dirs/stageA_valdiag_20261217/stageA_val_diag.py \
    --config configs/r4det/TJ4D-R4Det_rssmpretrain_stageA_predictive_2e.py \
    --ckpt /data/lurui/work_dirs/predpretrain_stageA_2e_seed0_gpu6_20261217/epoch_1.pth \
    --samples 0 --out /data/lurui/work_dirs/stageA_valdiag_20261217/epoch1_val.json
"""
import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.getcwd())
import numpy as np
import torch


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--ckpt', required=True)
    p.add_argument('--ann-val', default='/data/TJ4D/TJ4D_infos_val.pkl')
    p.add_argument('--samples', type=int, default=0,
                   help='number of scored samples (0 = full val)')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', required=True)
    return p.parse_args()


def _unwrap(v):
    from mmcv.parallel import DataContainer
    if isinstance(v, DataContainer):
        return v.data
    if isinstance(v, (list, tuple)):
        return [_unwrap(x) for x in v]
    if isinstance(v, dict):
        return {k: _unwrap(x) for k, x in v.items()}
    return v


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    from mmcv import Config
    from mmcv.runner import load_checkpoint
    from mmdet3d.models import build_model
    from mmdet3d.datasets import build_dataset
    from mmdet.datasets import replace_ImageToTensor

    cfg = Config.fromfile(args.config)
    cfg.model.update(meta_info={'figures_path': '/tmp/sa_valdiag_figures',
                                'project_name': 'tj4d'})
    os.makedirs('/tmp/sa_valdiag_figures', exist_ok=True)
    model = build_model(cfg.model)
    fusion = model.temporal_fusion
    assert getattr(fusion, 'forecast_cfg', None) is not None
    fg_alpha = getattr(fusion, 'forecast_fg_alpha', 5.0)

    ckpt = torch.load(args.ckpt, map_location='cpu')
    sd = ckpt.get('state_dict', ckpt)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f'[load] missing={len(missing)} unexpected={len(unexpected)} '
          f'missing_sample={list(missing)[:5]} unexpected_sample={list(unexpected)[:5]}',
          flush=True)
    model.cuda().eval()
    _dev = next(model.parameters()).device

    def _stub_depth_loss(*a, **k):
        z = torch.zeros(1, device=_dev)
        return {'depth_loss_prob': z, 'depth_loss_abs': z,
                'depth_loss_sam2': z, 'depth_loss_lidar': z}
    model.depth_net.get_depth_loss = _stub_depth_loss

    # validation split via the same test pipeline used by the static-copy gate
    cfg.data.test.test_mode = True
    cfg.data.test.ann_file = args.ann_val
    cfg.data.test.pipeline = replace_ImageToTensor(cfg.data.test.pipeline)
    ds = build_dataset(cfg.data.test)
    print(f'[val] dataset len={len(ds)} test_mode={cfg.data.test.test_mode}', flush=True)

    N = model.seq_len
    H, W = int(model.bev_h_), int(model.bev_w_)

    def occ_of(frame_points):
        return model._build_bev_occupancy(
            list(frame_points), (len(frame_points), 1, H, W), _dev)

    def static_copy_loss(occ_prev, occ_tgt):
        eps = 1e-6
        p = occ_prev.clamp(eps, 1 - eps)
        logits = torch.log(p) - torch.log1p(-p)
        weight = torch.where(occ_tgt > 0.5,
                             torch.full_like(occ_tgt, fg_alpha),
                             torch.ones_like(occ_tgt))
        return torch.nn.functional.binary_cross_entropy_with_logits(
            logits, occ_tgt, weight=weight, reduction='mean').item()

    def _to_cuda(v):
        if torch.is_tensor(v):
            return v.to(_dev, non_blocking=False)
        if isinstance(v, (list, tuple)):
            return [_to_cuda(x) for x in v]
        if isinstance(v, dict):
            return {k: _to_cuda(x) for k, x in v.items()}
        return v

    order = np.random.RandomState(args.seed).permutation(len(ds))
    target = args.samples if args.samples > 0 else len(ds)
    records = []
    scanned = 0
    for idx in order:
        if len(records) >= target:
            break
        scanned += 1
        item = ds[int(idx)]
        raw = _unwrap(item)
        data = {k: _to_cuda(v) for k, v in raw.items() if k != 'img_metas'}
        data['img_metas'] = raw['img_metas']  # metas stay CPU
        pts_all = data['points']
        if len(pts_all) < N:
            continue
        pre_t = occ_of([pts_all[N - 1]])
        pre_p = occ_of([pts_all[N - 2]])
        occ_frac = float((pre_t > 0.5).float().mean())
        if occ_frac == 0.0 and float((pre_p > 0.5).float().mean()) == 0.0:
            continue
        metas = data['img_metas']
        hist_ok = (
            N >= 3 and len(metas) >= N
            and bool(metas[N - 3].get('is_prev_frame_valid', False))
            and bool(metas[N - 2].get('is_prev_frame_valid', False)))
        static_terms = [static_copy_loss(pre_p, pre_t)]
        if hist_ok:
            pre_pp = occ_of([pts_all[N - 3]])
            static_terms.append(static_copy_loss(pre_pp, pre_p))
        # val test pipeline does not collect gt_masks (no VLSAM mask files for
        # val); the 2D mask branch still runs inside forward_train, so feed
        # dummy all-zero BitmapMasks aligned with each frame's gt_bboxes count.
        # They affect only the unused 2D mask loss, not RSSM losses/features.
        from mmdet.core import BitmapMasks
        frame_masks = []
        for t in range(N):
            h, w = data['img_metas'][t]['img_shape'][:2]
            ngt = len(data['gt_bboxes'][t]) if data.get('gt_bboxes') is not None else 0
            frame_masks.append(
                BitmapMasks(np.zeros((ngt, int(h), int(w)), dtype=np.uint8),
                            int(h), int(w)))
        img_b = data['img'].unsqueeze(0)
        with torch.no_grad():
            losses = model.forward_train(
                points=[pts_all],
                img_metas=[data['img_metas']],
                img=img_b,
                gt_bboxes_3d=[data['gt_bboxes_3d']],
                gt_labels_3d=[data['gt_labels_3d']],
                gt_labels=[data['gt_labels']] if data.get('gt_labels') is not None else None,
                gt_bboxes=[data['gt_bboxes']] if data.get('gt_bboxes') is not None else None,
                gt_masks=[frame_masks],
                img_depth=None,
                gt_occluded=[data['gt_occluded']] if data.get('gt_occluded') is not None else None,
                gt_truncated=[data['gt_truncated']] if data.get('gt_truncated') is not None else None,
                bev_semantic_mask=None,
                my_gt_depth=None)
        f_loss = losses.get('loss_rssm_forecast')
        if f_loss is None:
            continue
        rec = dict(
            idx=int(idx),
            occ_frac=occ_frac,
            hist_ok=bool(hist_ok),
            forecast=float(f_loss),
            static_copy=float(np.mean(static_terms)),
            post_recon=(float(losses['loss_rssm_post_recon'])
                        if losses.get('loss_rssm_post_recon') is not None else None),
            kl=(float(losses['loss_rssm_kl'])
                if losses.get('loss_rssm_kl') is not None else None),
            stats={k: float(v) for k, v in losses.items()
                   if k.startswith('stat_') and torch.is_tensor(v)},
        )
        records.append(rec)
        if len(records) % 50 == 0:
            f_m = np.mean([r['forecast'] for r in records])
            s_m = np.mean([r['static_copy'] for r in records])
            print(f'[valdiag] scored={len(records)} scanned={scanned} '
                  f'forecast={f_m:.4f} static={s_m:.4f}', flush=True)
    if not records:
        raise SystemExit('no scored val samples')
    f_mean = float(np.mean([r['forecast'] for r in records]))
    s_mean = float(np.mean([r['static_copy'] for r in records]))
    post_mean = float(np.mean([r['post_recon'] for r in records if r['post_recon'] is not None]))
    kl_mean = float(np.mean([r['kl'] for r in records if r['kl'] is not None]))
    stat_keys = sorted(set().union(*[r['stats'].keys() for r in records]))
    stat_means = {k: float(np.mean([r['stats'][k] for r in records if k in r['stats']]))
                  for k in stat_keys}
    summary = dict(
        config=args.config, ckpt=args.ckpt, ann_val=args.ann_val,
        val_len=len(ds), scanned=scanned, scored=len(records),
        fg_alpha=fg_alpha,
        forecast_mean=f_mean, static_copy_mean=s_mean,
        relative_improvement=((s_mean - f_mean) / s_mean if s_mean > 0 else 0.0),
        post_recon_mean=post_mean, kl_mean=kl_mean,
        occ_frac_mean=float(np.mean([r['occ_frac'] for r in records])),
        hist_ok_fraction=float(np.mean([r['hist_ok'] for r in records])),
        stat_means=stat_means,
    )
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    with open(args.out, 'w') as fh:
        json.dump(dict(summary=summary, records=records), fh)
    print('[SUMMARY]', json.dumps(summary), flush=True)
    print('[written]', args.out, flush=True)


if __name__ == '__main__':
    main()
