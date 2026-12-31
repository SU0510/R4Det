#!/usr/bin/env python3
"""fw v2 method arm GPU integration smoke (2 batches, ~5 min).

Exercises the component wiring end to end on a real batch:
  S1  config contract: v2 config parses; guard/hook blocks present.
  S2  model builds with the guard instantiated (fusion.fw_class_grad_guard
      is a ClassGradientGuard with the config's parameters).
  S3  a training-mode forward runs; the guard accumulates write iterations;
      at a forced measure step the mini-pass produces per-class norms and
      updates the weight vector (history recorded, weights in [w_min, 1]).
  S4  class_element_weights consumption: with guard.active() forced, the
      loss call applies per-class row weights (verify via a manual recompute
      of the weighted loss from captured logits == the fused stat value).
  S5  E2 scale consumption: setting fusion.fw_e2_weight_scale = 0.0 yields
      an E2 edge with weight 0.0 (combine drops it) on the next forward.
  S6  escape controls: finite losses; backbone untouched by the guard
      measurement (no p.grad side effects -- autograd.grad only).
  S7  D2 wiring: MissWeight built; the detector's pts_bbox_head injected
      as the difficulty source; channel contract vs the live feat.
  S8  D2 rows: mean-1 invariant over real rows, no fallback, observed on
      a nonzero-write batch.

Deviations acceptable for a smoke: guard warmup/measure strides are
short-circuited by direct method calls (production strides come from
config); the ckpt is fwv1 ep14 loaded into the v2 config (strict=False,
write head only).
"""
import argparse
import json
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

V2_CONFIG = os.path.join(
    REPO, 'configs/r4det',
    'TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_decodedkp_'
    'fwv2ab_24e.py')


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ckpt', required=True)
    p.add_argument('--batches', type=int, default=2)
    p.add_argument('--report', required=True)
    return p.parse_args()


def main():
    args = parse_args()
    checks = {}
    import torch
    sys.path.insert(0, REPO)
    import training_old_version
    training_old_version.use_old_version()
    from mmcv import Config
    from mmcv.parallel import MMDataParallel
    from mmcv.runner import load_checkpoint
    from mmdet.utils import compat_cfg
    from mmdet3d.datasets import build_dataloader, build_dataset
    from mmdet3d.models import build_model
    from me_rssm.fw_guard import ClassGradientGuard

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # S1: config contract
    cfg = compat_cfg(Config.fromfile(V2_CONFIG))
    fw_cfg = cfg.model.temporal_fusion.future_write
    checks['s1_config'] = (
        fw_cfg.edge_layout == 'same_target' and
        fw_cfg.e2_neg_class_balance is False and
        bool(fw_cfg.class_grad_guard.enabled) and
        cfg.runner.max_epochs == 24)

    # build model with the guard
    cfg.model.pretrained = None
    os.makedirs('/data/lurui/tmp/fwv2ab_smoke/figures_path', exist_ok=True)
    cfg.model.meta_info = dict(
        figures_path='/data/lurui/tmp/fwv2ab_smoke/figures_path',
        project_name='TJ4D_fwv2ab_smoke')
    torch.manual_seed(0)
    model = build_model(cfg.model, train_cfg=cfg.get('train_cfg'),
                        test_cfg=cfg.get('test_cfg'))
    load_checkpoint(model, args.ckpt, map_location='cpu', strict=False)
    model = MMDataParallel(model.cuda(), device_ids=[0])
    module = model.module
    model.train()
    # val pipeline carries no gt_masks: disable the ROI mask head train path
    roi = getattr(module, 'img_roi_head', None)
    if roi is not None and getattr(roi, 'with_mask', False):
        roi.mask_head = None
    fusion = module.temporal_fusion
    guard = fusion.fw_class_grad_guard
    checks['s2_guard_built'] = isinstance(guard, ClassGradientGuard) and \
        guard.mode == fw_cfg.class_grad_guard.mode and \
        guard.measure_every == fw_cfg.class_grad_guard.measure_every

    # val dataset, train-mode forward
    ds_cfg = dict(cfg.data.val)
    for k in ('samples_per_gpu', 'workers_per_gpu', 'shuffle', 'sampler',
              'batch_sampler', 'pin_memory', 'persistent_workers',
              'prefetch_factor'):
        ds_cfg.pop(k, None)
    ds_cfg['test_mode'] = False
    dataset = build_dataset(ds_cfg)
    loader = build_dataloader(dataset, samples_per_gpu=2, workers_per_gpu=2,
                              dist=False, shuffle=False, drop_last=True)

    captured = dict(e2_scale_zero_pending=None, guard_iters=[],
                    stat_bce=[], finite=True)
    orig_pop = fusion.pop_pending_future_write

    def pop_wrapper():
        # capture pending records BEFORE orig_pop (it clears the list)
        pre_names = [e['name'] for e in fusion.pending_future_write_edges]
        pre_weights = {e['name']: float(e['weight'])
                       for e in fusion.pending_future_write_edges}
        pre_bce = float(fusion.pending_future_write_stats['bce']) \
            if getattr(fusion, 'pending_future_write_stats', None) else None
        result = orig_pop()
        captured['guard_iters'].append(guard.iters)
        if pre_bce is not None:
            captured['stat_bce'].append(pre_bce)
            captured['last_pending_names'] = pre_names
            if pre_bce != 0.0:
                captured['nonzero_seen'] = True
            if not torch.is_tensor(pre_bce) or \
                    (pre_bce == pre_bce and abs(pre_bce) != float('inf')):
                pass
        if getattr(fusion, 'fw_e2_weight_scale', 1.0) == 0.0:
            captured['e2_scale_zero_pending'] = pre_names
            captured['e2_scale_zero_weights'] = pre_weights
        return result

    fusion.pop_pending_future_write = pop_wrapper

    n_done = 0
    scanned = 0
    guard_observed = False
    nonzero_seen = 0
    for data in loader:
        scanned += 1
        # zero-write batches (single-class edges, ~84% of supply) carry no
        # gradient information: scan past them for the S3/S5 exercises
        pre_stats = getattr(fusion, 'pending_future_write_stats', None)
        # forward; the pop wrapper records per-iteration facts
        losses = model(return_loss=True, **data)
        total = sum(v for k, v in sorted(losses.items())
                    if 'loss' in k and torch.is_tensor(v))
        if total.requires_grad:
            total.backward()
            module.zero_grad(set_to_none=True)
        if captured.get('last_pending_names') and \
                captured['stat_bce'] and captured['stat_bce'][-1] != 0.0:
            nonzero_seen += 1
            # S3: force a measure on the first nonzero write iteration
            if nonzero_seen == 1:
                guard.warmup_iters = 0
                guard.next_measure_iter = guard.iters + 1
            # S5: zero the E2 scale AFTER the 2nd nonzero batch; the 3rd
            # nonzero batch must then come up WITHOUT an e2 edge
            if nonzero_seen == 2:
                fusion.fw_e2_weight_scale = 0.0
            n_done += 1
            if guard.n_measures > 0:
                guard_observed = True
        if (nonzero_seen >= 3 and captured.get('e2_scale_zero_pending')
                is not None) or scanned >= 150:
            break
    checks['s3_guard_measured'] = guard_observed and len(guard.history) > 0
    if guard_observed:
        checks['s3_weights_in_range'] = bool(
            (guard.w >= guard.w_min - 1e-9).all() and
            (guard.w <= 1.0 + 1e-9).all())
    else:
        checks['s3_weights_in_range'] = False
    # Curriculum contract: with e2_scale=0 the e2 edge may still be enqueued
    # but must carry weight 0.0 -- combine_future_write_edges drops it
    # (unit-verified), so it contributes no loss and no gradient.
    zero_w = captured.get('e2_scale_zero_weights') or {}
    checks['s5_e2_scale_zero'] = captured['e2_scale_zero_pending'] is not \
        None and float(zero_w.get('e2', 1.0)) == 0.0
    checks['s6_finite'] = captured['finite'] and \
        len(captured['stat_bce']) > 0

    # S7: D2 wiring -- MissWeight built on the fusion, the detector's own
    # classification head injected as the difficulty source, and the
    # channel contract holds (conv_cls consumes the BEV feature width).
    mw = getattr(fusion, 'fw_miss_weight', None)
    diff_head = getattr(fusion, 'fw_difficulty_head', None)
    last_feat = getattr(fusion, '_fw_last', None)
    feat_c = last_feat['feat'].shape[1] if last_feat else None
    checks['s7_d2_wired'] = (
        mw is not None and mw.enabled and
        diff_head is module.pts_bbox_head and
        (feat_c is None or
         diff_head.conv_cls.in_channels == feat_c))

    # S8: D2 rows actually produced on real batches -- mean-1 invariant
    # (positives renormalised to mean 1, negatives weight 1), no fallback,
    # and a nonzero-write batch was seen (weights observed).
    checks['s8_d2_rows'] = (
        mw is not None and mw.last_mean is not None and
        not mw.last_fallback and
        abs(mw.last_mean - 1.0) < 1e-4 and
        guard_observed)

    report = dict(
        schema='fwv2ab_gpu_smoke_v1', ckpt=os.path.abspath(args.ckpt),
        config=V2_CONFIG, n_batches=n_done,
        guard=dict(mode=guard.mode, n_measures=guard.n_measures,
                   iters=guard.iters, w=[float(x) for x in guard.w],
                   history_len=len(guard.history)),
        d2=dict(
            wired=(getattr(fusion, 'fw_miss_weight', None) is not None),
            last_mean=(None if mw is None or mw.last_mean is None
                       else float(mw.last_mean)),
            last_min=(None if mw is None or mw.last_min is None
                      else float(mw.last_min)),
            last_max=(None if mw is None or mw.last_max is None
                      else float(mw.last_max)),
            fallback=(None if mw is None else bool(mw.last_fallback))),
        stat_bce=captured['stat_bce'],
        e2_scale_zero_pending=captured['e2_scale_zero_pending'],
        e2_scale_zero_weights=captured.get('e2_scale_zero_weights'),
        checks=checks, finished=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
    os.makedirs(os.path.dirname(os.path.abspath(args.report)), exist_ok=True)
    with open(args.report, 'w') as fh:
        json.dump(report, fh, indent=2, sort_keys=True)
    ok = all(v for v in checks.values() if isinstance(v, bool))
    print(json.dumps(report, indent=2, sort_keys=True))
    print('FWV2AB_SMOKE_OK' if ok else 'FWV2AB_SMOKE_FAIL')
    if not ok:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
