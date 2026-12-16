#!/usr/bin/env python
"""Static-copy validity gate for the RSSM predictive pretrain arm
(docs/rssm_predictive_pretrain_spec.md section 3).

Question: does the trained forecast head beat the trivial baseline "predict
the current frame's radar occupancy by copying the previous frame's"?

Method:
  1. Build the Stage A predictive model, load ckpt (or init if --ckpt empty).
  2. Run N training batches through forward_train under no_grad; collect
     loss_rssm_forecast (the model's forecast, computed by the fusion's own
     fg-weighted BCE against the raw-radar occupancy target).
  3. For the same batches build occ_t (current frame) and occ_{t-1}
     (previous frame) with model._build_bev_occupancy and evaluate the
     static-copy baseline with the IDENTICAL loss formula (fg_alpha, mean
     reduction), feeding logits derived from the hard occ_{t-1} probs.
  4. PASS if mean_forecast <= (1 - threshold) * mean_static (default 10%).

Usage (GPU only; run from the snapshot root):
  python tools/probe_staticcopy_gate_20261217.py \
      --snapshot-root . --config configs/r4det/TJ4D-R4Det_rssmpretrain_stageA_predictive_2e.py \
      --ckpt <path or 'init'> --batches 40 --out <evidence.json>
Exit code: 0 PASS, 1 FAIL, 2 ERROR.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.getcwd())

import numpy as np
import torch


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--ckpt', default='init',
                   help="checkpoint path, or 'init' for the warm-backbone init state")
    p.add_argument('--batches', type=int, default=40)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--fg-alpha', type=float, default=None,
                   help='override; default = fusion.forecast_fg_alpha from config')
    p.add_argument('--threshold', type=float, default=0.10,
                   help='required relative improvement of forecast over static-copy')
    p.add_argument('--out', required=True)
    return p.parse_args()


def main():
    args = parse_args()
    report = {'config': args.config, 'ckpt': args.ckpt,
              'batches_requested': args.batches, 'threshold': args.threshold}

    from mmcv import Config
    from mmcv.runner import load_checkpoint
    from mmdet3d.models import build_model
    from mmdet3d.datasets import build_dataset
    from mmcv.parallel import DataContainer
    from torch.utils.data import DataLoader

    cfg = Config.fromfile(args.config)
    cfg.model.train_cfg = cfg.model.get('train_cfg')
    cfg.model.test_cfg = cfg.model.get('test_cfg')
    model = build_model(
        cfg.model, train_cfg=cfg.model.get('train_cfg'),
        test_cfg=cfg.model.get('test_cfg'))
    fusion = model.temporal_fusion
    assert getattr(fusion, 'forecast_cfg', None) is not None, \
        'config has forecast off -- wrong config for this gate'
    fg_alpha = args.fg_alpha or fusion.forecast_fg_alpha

    if args.ckpt != 'init':
        ckpt = torch.load(args.ckpt, map_location='cpu')
        sd = ckpt.get('state_dict', ckpt)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        report['load'] = {'missing': len(missing), 'unexpected': len(unexpected)}
        report['load']['unexpected_sample'] = list(unexpected)[:6]
    else:
        load_checkpoint(model, cfg.load_from, map_location='cpu', strict=False)
        report['load'] = {'mode': 'init-warm-backbone'}

    model.cuda().train()

    ds = build_dataset(cfg.data.train)
    from mmcv.parallel import collate
    dl = DataLoader(ds, batch_size=cfg.data.samples_per_gpu, shuffle=False,
                    num_workers=args.workers, collate_fn=collate)

    N = model.seq_len
    H, W = int(model.bev_h_), int(model.bev_w_)
    dev = next(model.parameters()).device

    def occ_of(frame_points):
        # frame_points: per-sample list of (N_i, C) tensors (augmented frame)
        return model._build_bev_occupancy(
            list(frame_points), (len(frame_points), 1, H, W), dev)

    def static_copy_loss(occ_prev, occ_tgt):
        # identical formula to fusion.forecast_loss, prob->logit on the
        # hard {0,1} previous-frame occupancy
        eps = 1e-6
        p = occ_prev.clamp(eps, 1 - eps)
        logits = torch.log(p) - torch.log1p(-p)
        weight = torch.where(occ_tgt > 0.5,
                             torch.full_like(occ_tgt, fg_alpha),
                             torch.ones_like(occ_tgt))
        return torch.nn.functional.binary_cross_entropy_with_logits(
            logits, occ_tgt, weight=weight, reduction='mean').item()

    f_vals, s_vals, occ_fracs = [], [], []

    def _unwrap(v):
        if isinstance(v, DataContainer):
            return v.data
        if isinstance(v, (list, tuple)):
            return [_unwrap(x) for x in v]
        if isinstance(v, dict):
            return {k: _unwrap(x) for k, x in v.items()}
        return v

    def _to_cuda(v):
        if torch.is_tensor(v):
            return v.to(dev, non_blocking=False)
        if isinstance(v, (list, tuple)):
            return [_to_cuda(x) for x in v]
        if isinstance(v, dict):
            return {k: _to_cuda(x) for k, x in v.items()}
        return v  # metas / box objects handle their own devices

    it = iter(dl)
    for bi in range(args.batches):
        try:
            data = next(it)
        except StopIteration:
            break
        data = {k: _to_cuda(_unwrap(v)) for k, v in data.items()}
        points = data['points']
        with torch.no_grad():
            losses = model.forward_train(
                points=points, img_metas=data['img_metas'], img=data['img'],
                gt_bboxes_3d=data.get('gt_bboxes_3d'),
                gt_labels_3d=data.get('gt_labels_3d'),
                gt_labels=data.get('gt_labels'), gt_bboxes=data.get('gt_bboxes'),
                gt_masks=data.get('gt_masks'),
                img_depth=data.get('img_depth'),
                gt_occluded=data.get('gt_occluded'),
                gt_truncated=data.get('gt_truncated'),
                bev_semantic_mask=data.get('bev_semantic_mask'),
                my_gt_depth=data.get('my_gt_depth'))
        f_loss = losses.get('loss_rssm_forecast')
        if f_loss is None:
            continue  # sequence-start batch: no forecast this step
        f_val = float(f_loss)
        # static-copy on the SAME samples/frames the forecast just scored
        cur_pts = [p[N - 1] for p in points]
        prv_pts = [p[N - 2] for p in points]
        occ_t = occ_of(cur_pts)
        occ_p = occ_of(prv_pts)
        s_val = static_copy_loss(occ_p, occ_t)
        f_vals.append(f_val)
        s_vals.append(s_val)
        occ_fracs.append(float((occ_t > 0.5).float().mean()))

    report['batches_scored'] = len(f_vals)
    if len(f_vals) < max(5, args.batches // 4):
        report['error'] = f'too few forecast-scored batches: {len(f_vals)}'
        report['verdict'] = 'ERROR'
        _write(report, args.out)
        print(json.dumps(report, indent=2))
        return 2

    f_mean = float(np.mean(f_vals))
    s_mean = float(np.mean(s_vals))
    rel = (s_mean - f_mean) / s_mean if s_mean > 0 else 0.0
    report.update({
        'forecast_mean': f_mean, 'static_copy_mean': s_mean,
        'relative_improvement': rel, 'occ_frac_mean': float(np.mean(occ_fracs)),
        'fg_alpha': fg_alpha,
        'per_batch_forecast': f_vals[:200], 'per_batch_static': s_vals[:200],
    })
    report['verdict'] = 'PASS' if rel >= args.threshold else 'FAIL'
    _write(report, args.out)
    print(f"verdict={report['verdict']} forecast={f_mean:.5f} "
          f"static={s_mean:.5f} rel={rel:+.3f} occ_frac={report['occ_frac_mean']:.5f}")
    print(f"written: {args.out}")
    return 0 if report['verdict'] == 'PASS' else 1


def _write(report, out):
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
    with open(out, 'w') as f:
        json.dump(report, f, indent=2)


if __name__ == '__main__':
    sys.exit(main())
