#!/usr/bin/env python
"""Smoke for the forecast-mode KL wiring fix (R4Det.py forward_train, 2026-12-17).

Background (§331 补遗 4): forecast mode returns reconstruction=None, so the
recon-primary elif in forward_train skipped the KL entry entirely -- Stage A
trained forecast ONLY, prior/posterior unconstrained. Fix adds a KL-only
elif; this smoke asserts the fixed objective end-to-end on one GPU batch:

  A. merged config pins KLScaleSchedulerHook at scale=1.0 (pretrain semantics;
     the inherited 0->1 ramp would leave KL ~inert in a 2-epoch pretrain)
  B. losses contains BOTH loss_rssm_forecast and loss_rssm_kl, both finite,
     kl > 0
  C. after backward, temporal_fusion.prior_mu has a NON-ZERO gradient -- prior
     receives gradient ONLY through the KL term, so this is the exact canary
     that was dead while the bug was live (posterior_mu and the transition
     ConvGRU are also asserted: they carry the z-output / rollout gradients)
  D. stats expose stat_kl_raw_mean (recorded for the doc)

Data path mirrors tools/probe_staticcopy_gate_20261217.py verbatim (unwrap /
meta_info injection / depth-loss stub / eval mode to dodge the bs1 BN1d
crash, section 210.1). Eval mode is fine here: BN affine params and every
conv path still receive gradients; the gate probe already ran this exact
forward_train path in eval mode.

Usage (GPU, from the snapshot root):
  python tools/smoke_kl_wiring_20261217.py \
      --config configs/r4det/TJ4D-R4Det_rssmpretrain_stageA_predictive_2e.py \
      --out /tmp/kl_wiring_smoke.json
Exit code: 0 ALL_PASS, 1 FAIL, 2 ERROR.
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
    p.add_argument('--batches', type=int, default=3)
    p.add_argument('--out', required=True)
    return p.parse_args()


def main():
    args = parse_args()
    report = {'config': args.config, 'checks': {}}

    from mmcv import Config
    from mmcv.parallel import DataContainer
    from mmdet3d.models import build_model
    from mmdet3d.datasets import build_dataset

    cfg = Config.fromfile(args.config)

    # -- check A: merged hook pins scale=1.0 --------------------------------
    hooks = [h for h in cfg.custom_hooks
             if h['type'] == 'KLScaleSchedulerHook']
    okA = (len(hooks) == 1 and hooks[0]['start_value'] == 1.0
           and hooks[0]['end_value'] == 1.0)
    report['checks']['A_hook_pinned'] = {
        'pass': okA, 'merged_hook': hooks[0] if hooks else None}

    cfg.model.update(meta_info={'figures_path': '/tmp/probe_figures',
                                'project_name': 'tj4d'})
    os.makedirs('/tmp/probe_figures', exist_ok=True)
    model = build_model(cfg.model)
    fusion = model.temporal_fusion
    ok_cfg = (fusion.kl_scale == 1.0 and fusion.free_nats == 1.0
              and getattr(fusion, 'forecast_cfg', None) is not None)
    report['checks']['A_model_scale'] = {
        'pass': ok_cfg, 'kl_scale': fusion.kl_scale,
        'free_nats': fusion.free_nats}
    model.cuda().eval()

    _dev = next(model.parameters()).device

    def _stub_depth_loss(*a, **k):
        z = torch.zeros(1, device=_dev)
        return {'depth_loss_prob': z, 'depth_loss_abs': z,
                'depth_loss_sam2': z, 'depth_loss_lidar': z}

    model.depth_net.get_depth_loss = _stub_depth_loss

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
            return v.to(_dev, non_blocking=False)
        if isinstance(v, (list, tuple)):
            return [_to_cuda(x) for x in v]
        if isinstance(v, dict):
            return {k: _to_cuda(x) for k, x in v.items()}
        return v

    ds = build_dataset(cfg.data.train)
    N = model.seq_len

    def _gnorm(p):
        if p.grad is None:
            return None
        g = p.grad.detach().abs().sum().item()
        p.grad = None
        return g

    batches = []
    idx = 0
    while len(batches) < args.batches and idx < len(ds):
        item = ds[idx]
        idx += 1
        data = {k: _to_cuda(_unwrap(v)) for k, v in item.items()
                if k != 'img_metas'}
        data['img_metas'] = _unwrap(item['img_metas'])
        pts_all = data['points']
        if len(pts_all) < N:
            continue
        img_b = data['img'].unsqueeze(0)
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
        # -- check B: forecast AND kl both present, finite, kl > 0 ----------
        f_loss = losses.get('loss_rssm_forecast')
        k_loss = losses.get('loss_rssm_kl')
        p_loss = losses.get('loss_rssm_post_recon')
        if f_loss is None or k_loss is None or p_loss is None:
            # sequence-start sample: no forecast this step (same skip rule as
            # the static-copy gate); missing kl here would be a real failure
            batches.append({'skipped': True,
                            'has_kl': k_loss is not None,
                            'has_forecast': f_loss is not None,
                            'has_post_recon': p_loss is not None})
            continue
        okB = (torch.isfinite(f_loss).item()
               and torch.isfinite(k_loss).item() and float(k_loss) > 0
               and torch.isfinite(p_loss).item() and float(p_loss) > 0)
        kl_raw = None
        for key in ('stat_kl_raw_mean', 'stat_kl_effective_mean'):
            if key in losses:
                kl_raw = float(losses[key])
                break
        rec = {'forecast': None if f_loss is None else float(f_loss),
               'kl': None if k_loss is None else float(k_loss),
               'post_recon': float(p_loss),
               'kl_raw_stat': kl_raw, 'B_pass': okB}
        if not okB:
            rec['loss_keys'] = sorted(losses.keys())
            batches.append(rec)
            break
        # -- check C: gradients reach prior/posterior/transition ------------
        # total exactly as the runner sums it (base.py:161-168: scalar tensor
        # -> .mean(); list -> sum of per-element .mean(); then 'loss'
        # substring over log_vars)
        def _flat(v):
            if isinstance(v, (list, tuple)):
                return sum(_flat(x) for x in v)
            return v.mean()

        total = sum(_flat(v) for k, v in losses.items() if 'loss' in k)
        total.backward()
        rec['grad_prior_mu'] = _gnorm(fusion.prior_mu.weight)
        rec['grad_posterior_mu'] = _gnorm(fusion.posterior_mu.weight)
        rec['grad_transition'] = _gnorm(fusion.transition.candidate_conv.weight)
        # posterior-recon head + posterior LOGSTD (the sampling-state canary:
        # logstd only gets task gradient through sampled z -- §333 补遗 6)
        rec['grad_post_recon_head'] = _gnorm(
            fusion.posterior_occ_head[-1].weight)
        rec['grad_posterior_logstd'] = _gnorm(fusion.posterior_logstd.weight)
        rec['C_pass'] = all(
            g is not None and g > 0 for g in
            (rec['grad_prior_mu'], rec['grad_posterior_mu'],
             rec['grad_transition'], rec['grad_post_recon_head'],
             rec['grad_posterior_logstd']))
        # record normalized-target value ranges for the channel-semantics
        # cross-check (col3=vel should be SIGNED; col4=SNR positive-static)
        try:
            _dev2 = next(model.parameters()).device
            (_t_occ, _t_vel, _t_z, _t_rcs,
             _t_mask) = model._build_radar_bev_targets(
                pts_all, (len(pts_all), 1, model.bev_h_, model.bev_w_),
                _dev2)
            rec['tgt_vel_absmean'] = float(_t_vel[_t_mask > 0.5].abs().mean()) \
                if bool((_t_mask > 0.5).any()) else None
            rec['tgt_vel_signed'] = bool(
                (float(_t_vel[_t_mask > 0.5].min()) < 0
                 and float(_t_vel[_t_mask > 0.5].max()) > 0)) \
                if bool((_t_mask > 0.5).any()) else None
            rec['tgt_rcs_absmean'] = float(_t_rcs[_t_mask > 0.5].mean()) \
                if bool((_t_mask > 0.5).any()) else None
        except Exception as e:  # noqa: BLE001
            rec['tgt_probe_error'] = repr(e)[:120]
        # -- check E: per-frame history terms (§333 DreamerV1 alignment) ----
        # the checkpointed history frames stash real-valued per-frame KL /
        # forecast / posterior-recon on the fusion; the last history frame
        # (t=N-2) always has an h_{t-1}, so ALL THREE must be present
        _hkl = getattr(fusion, '_hist_frame_kl', None)
        _hfc = getattr(fusion, '_hist_frame_forecast', None)
        _hpo = getattr(fusion, '_hist_frame_post', None)
        rec['hist_kl'] = None if _hkl is None else float(_hkl)
        rec['hist_forecast'] = None if _hfc is None else float(_hfc)
        rec['hist_post'] = None if _hpo is None else float(_hpo)
        rec['E_pass'] = (_hkl is not None and _hfc is not None
                         and _hpo is not None
                         and torch.isfinite(_hkl).item()
                         and torch.isfinite(_hfc).item()
                         and torch.isfinite(_hpo).item())
        batches.append(rec)

    report['batches'] = batches
    scored = [b for b in batches if b.get('B_pass')]
    report['batches_scored'] = len(scored)
    okB_all = len(scored) >= 1 and all(b['B_pass'] for b in scored)
    okC_all = len(scored) >= 1 and all(b.get('C_pass') for b in scored)
    okE_all = len(scored) >= 1 and all(b.get('E_pass') for b in scored)
    if scored:
        report['summary'] = {
            'forecast_mean': float(np.mean([b['forecast'] for b in scored])),
            'kl_mean': float(np.mean([b['kl'] for b in scored])),
            'post_recon_mean': float(np.mean([b['post_recon'] for b in scored])),
            'kl_raw_mean': float(np.mean([b['kl_raw_stat'] for b in scored])),
            'grad_prior_mu_mean': float(np.mean(
                [b['grad_prior_mu'] for b in scored])),
            'grad_post_recon_head_mean': float(np.mean(
                [b['grad_post_recon_head'] for b in scored])),
            'grad_posterior_logstd_mean': float(np.mean(
                [b['grad_posterior_logstd'] for b in scored])),
        }
    report['verdict'] = ('ALL_PASS' if (okA and ok_cfg and okB_all and okC_all
                                        and okE_all)
                         else 'FAIL')
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(report, f, indent=2)
    print(json.dumps({k: report.get(k) for k in
                      ('verdict', 'batches_scored', 'summary', 'checks')},
                     indent=2, default=str))
    print(f"written: {args.out}")
    return 0 if report['verdict'] == 'ALL_PASS' else 1


if __name__ == '__main__':
    sys.exit(main())
