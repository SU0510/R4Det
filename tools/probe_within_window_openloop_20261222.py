#!/usr/bin/env python
"""Within-window open-loop prior rollout probe (read-only, CPU/GPU inference).

For each sampled N-frame val sequence [f0, f1, ..., f_{N-1}]:
  - run the normal N-frame forward once in eval/no_grad and record the state
    after every frame (posterior-grounded states);
  - take the state after f0 as the start state;
  - roll forward with ONLY transition + prior_mu (no encoder/posterior and no
    feature/alignment input) for k = 1 .. horizon;
  - score rolled predictions against the observed targets of f_k;
  - compare with teacher-forced observed states, posterior baseline, and static
    persistence of f0 occupancy.

This probe answers: can the prior-side dynamics continue without observation
correction across the training window?  It is not a training loss and does not
write checkpoints or optimizer state to disk.
"""
import argparse
import json
import os
import random
import sys
import time

sys.path.insert(0, os.getcwd())
import numpy as np
import torch
import torch.nn.functional as F


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--ckpt', required=True)
    p.add_argument('--ann-val', default='/data/TJ4D/TJ4D_infos_val.pkl')
    p.add_argument('--samples', type=int, default=64)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--horizon', type=int, default=0,
                   help='0 means N-1 (full within-window rollout)')
    p.add_argument('--max-scan', type=int, default=1000)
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


def _to_cuda(v, dev):
    if torch.is_tensor(v):
        return v.to(dev, non_blocking=False)
    if isinstance(v, (list, tuple)):
        return [_to_cuda(x, dev) for x in v]
    if isinstance(v, dict):
        return {k: _to_cuda(x, dev) for k, x in v.items()}
    return v


def _prf(tp, fp, fn):
    prec = tp / max(tp + fp, 1e-12)
    rec = tp / max(tp + fn, 1e-12)
    f1 = 2 * tp / max(2 * tp + fp + fn, 1e-12)
    iou = tp / max(tp + fp + fn, 1e-12)
    return dict(precision=float(prec), recall=float(rec),
                f1=float(f1), iou=float(iou))


def _pearson(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 2 or x.std() < 1e-12 or y.std() < 1e-12:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def occ_metrics(logits, occ, fg_alpha):
    w = torch.where(occ > 0.5,
                    torch.full_like(occ, fg_alpha),
                    torch.ones_like(occ))
    bce = F.binary_cross_entropy_with_logits(
        logits, occ, weight=w, reduction='mean').item()
    pb = logits[:, 0] > 0.5
    tb = occ[:, 0] > 0.5
    tp = int((pb & tb).sum())
    fp = int((pb & ~tb).sum())
    fn = int((~pb & tb).sum())
    out = _prf(tp, fp, fn)
    out['bce_weighted'] = float(bce)
    out['tp'] = tp
    out['fp'] = fp
    out['fn'] = fn
    return out


def static_occ_metrics(prev_occ, occ, fg_alpha):
    eps = 1e-6
    p = prev_occ.clamp(eps, 1 - eps)
    logits = torch.log(p) - torch.log1p(-p)
    return occ_metrics(logits, occ, fg_alpha)


def masked_l1(pred, tgt, mask):
    return float(((pred - tgt).abs() * mask).sum()
                 / mask.sum().clamp(min=1.0))


def rad_metrics(logits, occ, vel, zt, rcs, mask, fg_alpha, vel_scale):
    out = {}
    out['occ'] = occ_metrics(logits[:, 0:1], occ, fg_alpha)
    m = mask[:, 0] > 0.5
    n_occ = int(m.sum())
    out['n_occ'] = n_occ
    out['z_l1'] = masked_l1(logits[:, 2:3], zt, mask)
    out['rcs_l1'] = masked_l1(logits[:, 3:4], rcs, mask)
    if n_occ > 0:
        tv = vel[:, 0][m].detach().cpu().numpy()
        pv = logits[:, 1][m].detach().cpu().numpy()
        sse = float(((pv - tv) ** 2).sum())
        sst = float(((tv - tv.mean()) ** 2).sum())
        out['vel'] = dict(
            mae_norm=float(np.abs(pv - tv).mean()),
            mae_ms=float(np.abs(pv - tv).mean() * vel_scale),
            pearson=_pearson(pv, tv),
            r2=(1.0 - sse / sst if sst > 1e-12 else None),
            pred_std=float(pv.std()),
            tgt_std=float(tv.std()),
        )
    else:
        out['vel'] = None
    return out


def agg(vals):
    vals = [v for v in vals if v is not None]
    return float(np.mean(vals)) if vals else None


def agg_occ(items):
    if not items:
        return {}
    return {k: agg([x.get(k) for x in items])
            for k in ['bce_weighted', 'iou', 'f1', 'precision', 'recall',
                      'tp', 'fp', 'fn']}


def agg_rad(items, vel_rows=None, vel_scale=1.0):
    if not items:
        return {}
    out = {
        'occ_' + k: agg([x['occ'].get(k) for x in items])
        for k in ['bce_weighted', 'iou', 'f1', 'precision', 'recall',
                  'tp', 'fp', 'fn']
    }
    for key in ['z_l1', 'rcs_l1', 'n_occ']:
        out[key] = agg([x.get(key) for x in items])
    for key in ['mae_norm', 'mae_ms', 'pearson', 'r2', 'pred_std', 'tgt_std']:
        out['vel_' + key] = agg([
            x['vel'].get(key) if x.get('vel') is not None else None
            for x in items
        ])
    if vel_rows and len(vel_rows['tv']) > 0:
        tv = np.concatenate(vel_rows['tv'])
        pv = np.concatenate(vel_rows['pv'])
        sse = float(((pv - tv) ** 2).sum())
        sst = float(((tv - tv.mean()) ** 2).sum())
        out['vel_global'] = dict(
            n=int(tv.size),
            mae_norm=float(np.abs(pv - tv).mean()),
            mae_ms=float(np.abs(pv - tv).mean() * vel_scale),
            pearson=_pearson(pv, tv),
            r2=(1.0 - sse / sst if sst > 1e-12 else None),
            pred_std=float(pv.std()),
            tgt_std=float(tv.std()),
        )
    return out


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    from mmcv import Config
    from mmdet3d.models import build_model
    from mmdet3d.datasets import build_dataset
    from mmdet.datasets import replace_ImageToTensor
    from mmdet.core import BitmapMasks

    cfg = Config.fromfile(args.config)
    cfg.model.update(meta_info={'figures_path': '/tmp/within_window_figures',
                                'project_name': 'tj4d'})
    os.makedirs('/tmp/within_window_figures', exist_ok=True)
    model = build_model(cfg.model)
    fusion = model.temporal_fusion
    assert getattr(fusion, 'forecast_cfg', None) is not None
    assert getattr(fusion, 'posterior_occ_cfg', None) is not None

    ckpt = torch.load(args.ckpt, map_location='cpu')
    sd = ckpt.get('state_dict', ckpt)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print('[load] missing=%d unexpected=%d missing_sample=%s unexpected_sample=%s'
          % (len(missing), len(unexpected), list(missing)[:5],
             list(unexpected)[:5]), flush=True)
    model.cuda().eval()
    dev = next(model.parameters()).device

    def _stub_depth_loss(*a, **k):
        z = torch.zeros(1, device=dev)
        return {'depth_loss_prob': z, 'depth_loss_abs': z,
                'depth_loss_sam2': z, 'depth_loss_lidar': z}
    model.depth_net.get_depth_loss = _stub_depth_loss

    cfg.data.test.test_mode = True
    cfg.data.test.ann_file = args.ann_val
    cfg.data.test.pipeline = replace_ImageToTensor(cfg.data.test.pipeline)
    ds = build_dataset(cfg.data.test)
    print('[val] dataset len=%d test_mode=%s' % (len(ds), cfg.data.test.test_mode),
          flush=True)

    N = int(model.seq_len)
    assert N >= 3, 'within-window probe needs N >= 3'
    horizon = N - 1 if args.horizon <= 0 else min(args.horizon, N - 1)
    Hc, Wc = int(model.bev_h_), int(model.bev_w_)
    fg_alpha = float(fusion.forecast_fg_alpha)
    vel_scale = float(fusion.posterior_vel_scale)
    rcs_scale = float(fusion.posterior_rcs_scale)
    print('[state] N=%d Hc=%d Wc=%d horizon=%d use_action=%s action_dim=%s'
          % (N, Hc, Wc, horizon, getattr(fusion, 'use_action', None),
             getattr(fusion, 'action_dim', None)), flush=True)

    def occ_of(pts):
        return model._build_bev_occupancy(
            list(pts), (len(pts), 1, Hc, Wc), dev)

    def prepare_item(idx):
        raw = _unwrap(ds[int(idx)])
        data = {k: _to_cuda(v, dev) for k, v in raw.items()
                if k != 'img_metas'}
        data['img_metas'] = raw['img_metas']
        return data

    frame_states = []
    frame_post_logits = []

    def _capture_after(mod, inp, out):
        h = getattr(mod, 'h_state', None)
        z = getattr(mod, 'z_state', None)
        if h is not None and z is not None:
            frame_states.append((h.detach().clone(), z.detach().clone()))
        pl = getattr(mod, '_post_recon_logits', None)
        frame_post_logits.append(pl.detach().clone() if pl is not None else None)

    fusion.register_forward_hook(_capture_after)

    def forward_item(data):
        frame_states.clear()
        frame_post_logits.clear()
        pts_all = data['points']
        frame_masks = []
        for t in range(N):
            h, w = data['img_metas'][t]['img_shape'][:2]
            ngt = len(data['gt_bboxes'][t]) if data.get('gt_bboxes') is not None else 0
            frame_masks.append(
                BitmapMasks(np.zeros((ngt, int(h), int(w)), dtype=np.uint8),
                            int(h), int(w)))
        with torch.no_grad():
            model.forward_train(
                points=[pts_all], img_metas=[data['img_metas']],
                img=data['img'].unsqueeze(0),
                gt_bboxes_3d=[data['gt_bboxes_3d']],
                gt_labels_3d=[data['gt_labels_3d']],
                gt_labels=[data['gt_labels']] if data.get('gt_labels') is not None else None,
                gt_bboxes=[data['gt_bboxes']] if data.get('gt_bboxes') is not None else None,
                gt_masks=[frame_masks],
                img_depth=None,
                gt_occluded=[data['gt_occluded']] if data.get('gt_occluded') is not None else None,
                gt_truncated=[data['gt_truncated']] if data.get('gt_truncated') is not None else None,
                bev_semantic_mask=None, my_gt_depth=None)
        if len(frame_states) < N:
            raise RuntimeError(
                'fusion hook captured %d states, expected at least %d'
                % (len(frame_states), N))
        if len(frame_states) > N:
            print('[warn] fusion hook captured %d states; using first %d'
                  % (len(frame_states), N), flush=True)
        states = list(frame_states[:N])
        posts = list(frame_post_logits[:N])
        return states, posts

    def transition_prior(x, h):
        h_next = fusion.transition(x, h)
        return h_next, fusion.prior_mu(h_next)

    def _action_cat(z_in, h):
        if getattr(fusion, 'use_action', False):
            B, _, H, W = h.shape
            vel = torch.zeros(B, fusion.action_dim, device=h.device,
                              dtype=h.dtype)
            vel_map = vel[:, :, None, None].expand(B, fusion.action_dim, H, W)
            return torch.cat([z_in, vel_map], dim=1)
        return z_in

    def roll_strict(h_prev, z_prev):
        return transition_prior(_action_cat(z_prev, h_prev), h_prev)

    order = np.random.RandomState(args.seed).permutation(len(ds))
    records = []
    scanned = 0
    g_vel = {
        str(k): {g: {'tv': [], 'pv': []}
                 for g in ('open_loop_prior', 'teacher_forced_posterior')}
        for k in range(1, horizon + 1)
    }

    def collect_vel(group, k, logits, vel, mask):
        if logits is None:
            return
        m = mask[:, 0] > 0.5
        if int(m.sum()) > 0:
            g_vel[str(k)][group]['tv'].append(
                vel[:, 0][m].detach().cpu().numpy())
            g_vel[str(k)][group]['pv'].append(
                logits[:, 1][m].detach().cpu().numpy())

    for idx in order:
        if len(records) >= args.samples or scanned >= args.max_scan:
            break
        idx = int(idx)
        data = prepare_item(idx)
        pts_all = data['points']
        if len(pts_all) < N:
            continue
        pre_t = occ_of([pts_all[N - 1]])
        pre_p = occ_of([pts_all[N - 2]])
        occ_frac = float((pre_t > 0.5).float().mean())
        if occ_frac == 0.0 and float((pre_p > 0.5).float().mean()) == 0.0:
            continue
        scanned += 1
        states, posts = forward_item(data)
        h0, z0 = states[0]
        occ_start = occ_of([pts_all[0]]).detach()
        h_prev, z_prev = h0, z0
        hz = {}
        for k in range(1, horizon + 1):
            occ_t, vel_t, zt_t, rcs_t, mask_t = \
                model._build_radar_bev_targets(
                    [pts_all[k]], (1, 4, Hc, Wc), dev,
                    vel_scale=vel_scale, rcs_scale=rcs_scale)
            with torch.no_grad():
                pred_fc_open = fusion.occ_pred_head(
                    fusion._forecast_input(h_prev, z_prev))
                h_next, z_next = roll_strict(h_prev, z_prev)
                prior_logits_open = fusion.posterior_occ_head(
                    torch.cat([h_next, z_next], dim=1))
                h_obs_prev, z_obs_prev = states[k - 1]
                h_obs, z_obs = states[k]
                pred_fc_obs = fusion.occ_pred_head(
                    fusion._forecast_input(h_obs_prev, z_obs_prev))
                post_logits_k = posts[k] if k < len(posts) else None
                if post_logits_k is None:
                    post_logits_k = fusion.posterior_occ_head(
                        torch.cat([h_obs, z_obs], dim=1))
            rec = dict(
                frame_in_window=k,
                target_occ_frac=float((occ_t > 0.5).float().mean()),
                open_loop=dict(
                    forecast_head=occ_metrics(pred_fc_open, occ_t, fg_alpha),
                    prior_decoder=rad_metrics(
                        prior_logits_open, occ_t, vel_t, zt_t, rcs_t, mask_t,
                        fg_alpha, vel_scale),
                ),
                teacher_forced=dict(
                    forecast_head=occ_metrics(pred_fc_obs, occ_t, fg_alpha),
                    posterior_baseline=rad_metrics(
                        post_logits_k, occ_t, vel_t, zt_t, rcs_t, mask_t,
                        fg_alpha, vel_scale),
                    posterior_source=('captured_post_recon'
                                      if k < len(posts) and posts[k] is not None
                                      else 'posterior_occ_head_on_observed_state'),
                ),
                static_start=static_occ_metrics(occ_start, occ_t, fg_alpha),
            )
            collect_vel('open_loop_prior', k, prior_logits_open, vel_t, mask_t)
            collect_vel('teacher_forced_posterior', k, post_logits_k,
                        vel_t, mask_t)
            hz[str(k)] = rec
            h_prev, z_prev = h_next, z_next
        records.append(dict(window_idx=idx,
                            start_occ_frac=float((occ_start > 0.5).float().mean()),
                            horizons=hz))
        if len(records) % 8 == 0:
            print('[within-window-openloop] scored=%d scanned=%d'
                  % (len(records), scanned), flush=True)

    if not records:
        raise SystemExit('no scored samples')

    summary = {}
    for k in range(1, horizon + 1):
        ks = str(k)
        hs = [r['horizons'].get(ks) for r in records if r['horizons'].get(ks)]
        if not hs:
            continue
        out = dict(
            n=len(hs),
            mean_target_occ_frac=agg([h['target_occ_frac'] for h in hs]),
        )
        out['open_loop_forecast_head'] = agg_occ(
            [h['open_loop']['forecast_head'] for h in hs])
        out['open_loop_prior_decoder'] = agg_rad(
            [h['open_loop']['prior_decoder'] for h in hs],
            g_vel[ks]['open_loop_prior'], vel_scale=vel_scale)
        out['teacher_forced_forecast_head'] = agg_occ(
            [h['teacher_forced']['forecast_head'] for h in hs])
        out['teacher_forced_posterior_baseline'] = agg_rad(
            [h['teacher_forced']['posterior_baseline'] for h in hs],
            g_vel[ks]['teacher_forced_posterior'], vel_scale=vel_scale)
        out['static_start'] = agg_occ(
            [h['static_start'] for h in hs])
        summary[ks] = out

    result = dict(
        schema='within_window_openloop_v1',
        config=args.config, ckpt=args.ckpt, seed=args.seed,
        requested_samples=args.samples, scored_samples=len(records),
        scanned=scanned, N=N, horizon=horizon,
        start_frame='first_window_frame (observed posterior state)',
        action_mode='zeros_history_only', fg_alpha=fg_alpha,
        vel_scale=vel_scale, rcs_scale=rcs_scale,
        summary=summary, records=records,
        finished=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w') as fh:
        json.dump(result, fh, indent=2, sort_keys=True)
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    print('WITHIN_WINDOW_OPENLOOP_DONE', flush=True)


if __name__ == '__main__':
    main()
