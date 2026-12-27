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
import random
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
    # Reproducible sample set + pipeline augmentation (dataset __getitem__
    # reseeds numpy/random from the global random module state).
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)

    from mmcv import Config
    from mmcv.runner import load_checkpoint
    from mmdet3d.models import build_model
    from mmdet3d.datasets import build_dataset
    from mmcv.parallel import DataContainer

    cfg = Config.fromfile(args.config)
    # train_cfg/test_cfg live INSIDE the model dict in these configs; passing
    # them again as outer build_model args trips mmdet3d's double-spec assert.
    # meta_info injection mirrors tools/train_vod.py:174 (R4Det.__init__
    # requires figures_path/project_name).
    cfg.model.update(meta_info={'figures_path': '/tmp/probe_figures',
                                'project_name': 'tj4d'})
    os.makedirs('/tmp/probe_figures', exist_ok=True)
    model = build_model(cfg.model)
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

    model.cuda().eval()

    # The gate reads ONLY loss_rssm_forecast; stub the depth loss out because
    # its sam2 branch indexes precise_depth with a per-sample (60,80) mask
    # whose batch semantics only work through the production collate path
    # (bs=1 direct forward hits an IndexError there).
    _dev = next(model.parameters()).device

    def _stub_depth_loss(*a, **k):
        z = torch.zeros(1, device=_dev)
        return {'depth_loss_prob': z, 'depth_loss_abs': z,
                'depth_loss_sam2': z, 'depth_loss_lidar': z}

    model.depth_net.get_depth_loss = _stub_depth_loss
    # NOTE: eval-mode BN (running stats) is REQUIRED here, not a compromise:
    # bs=1 in train mode crashes depth_net's BN1d ((1,33) input,
    # 'Expected more than 1 value per channel', section 210.1). The gate
    # compares the model's own forecast loss against the static-copy baseline
    # measured from the SAME forward, so the comparison stays internally
    # consistent even though absolute values differ slightly from train mode.

    ds = build_dataset(cfg.data.train)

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

    f_vals, s_vals, occ_fracs = [], [], []
    scanned = 0
    # Scene-diverse deterministic order: the old sequential scan only visited
    # the first clip (indices 0..~42 of a 285-frame clip), so the gate measured
    # one scene. A fixed-seed permutation over the dataset spreads samples
    # across all clips.
    order = np.random.RandomState(0).permutation(len(ds))
    order_pos = 0
    max_scan = min(len(ds), max(args.batches * 20, 200))
    while len(f_vals) < args.batches and order_pos < len(order) \
            and scanned < max_scan:
        idx = int(order[order_pos])
        order_pos += 1
        item = ds[idx]
        scanned += 1
        data = {k: _to_cuda(_unwrap(v)) for k, v in item.items()
                if k != 'img_metas'}
        data['img_metas'] = _unwrap(item['img_metas'])  # metas stay CPU (numpy ops in preprocessing_information)
        pts_all = data['points']            # list of N frame tensors (N_i, C)
        if len(pts_all) < N:
            continue
        # skip samples whose occupancy is empty on BOTH scored frames: the
        # forecast-vs-static comparison is trivially equal there and only
        # dilutes the readout
        pre_t = occ_of([pts_all[N - 1]])
        pre_p = occ_of([pts_all[N - 2]])
        if float((pre_t > 0.5).float().mean()) == 0.0 and \
                float((pre_p > 0.5).float().mean()) == 0.0:
            continue
        # Model-side loss_rssm_forecast is the EQUAL-WEIGHT MEAN of the
        # history-frame forecast (frame N-2 predicted from h_{N-3}, only when
        # the folded checkpoints actually ran for both history frames: both
        # their validity flags true) and the current-frame forecast (R4Det
        # forward_train forecast branch). The static-copy baseline must cover
        # the SAME pairs, otherwise the gate compares a 2-term average against
        # a 1-term baseline.
        metas = data['img_metas']
        hist_ok = (
            N >= 3 and len(metas) >= N
            and bool(metas[N - 3].get('is_prev_frame_valid', False))
            and bool(metas[N - 2].get('is_prev_frame_valid', False)))
        static_terms = [static_copy_loss(pre_p, pre_t)]
        if hist_ok:
            pre_pp = occ_of([pts_all[N - 3]])
            static_terms.append(static_copy_loss(pre_pp, pre_p))
        # batch-of-1 for forward_train: img (B,N,C,H,W); everything else
        # wrapped one level to satisfy the per-sample list contract
        img_b = data['img'].unsqueeze(0)    # (N,C,H,W) -> (1,N,C,H,W)
        with torch.no_grad():
            losses = model.forward_train(
                points=[pts_all],
                img_metas=[data['img_metas']],
                img=img_b,
                gt_bboxes_3d=[data['gt_bboxes_3d']],
                gt_labels_3d=[data['gt_labels_3d']],
                gt_labels=[data['gt_labels']],
                gt_bboxes=[data['gt_bboxes']],
                gt_masks=[data['gt_masks']],
                img_depth=[data['img_depth']] if data.get('img_depth') is not None else None,
                gt_occluded=[data['gt_occluded']] if data.get('gt_occluded') is not None else None,
                gt_truncated=[data['gt_truncated']] if data.get('gt_truncated') is not None else None,
                bev_semantic_mask=data.get('bev_semantic_mask'),
                my_gt_depth=data.get('my_gt_depth'))
        f_loss = losses.get('loss_rssm_forecast')
        if f_loss is None:
            continue  # sequence-start sample: no forecast this step
        f_vals.append(float(f_loss))
        s_vals.append(float(np.mean(static_terms)))
        occ_fracs.append(float((pre_t > 0.5).float().mean()))

    report['batches_scored'] = len(f_vals)
    report['samples_scanned'] = scanned
    if len(f_vals) < max(5, args.batches // 4):
        report['error'] = f'too few forecast-scored samples: {len(f_vals)} (scanned {scanned})'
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
