#!/usr/bin/env python
"""Stage A validation diagnostic v3 (dynamic breakdown + clip probes).

Ported to the main repo on 2026-12-18 after the raw/weighted loss-caliber fix
so Stage A v3 evaluation uses one pinned copy rather than a work-dir script:
  - forecast_mean is raw BCE (weighted loss / forecast_loss_weight);
    forecast_mean_weighted keeps the model loss-dict value
  - post_cur_components keeps raw occ/vel/z/rcs channel losses;
    post_recon_mean is their per-frame raw sum and post_recon_mean_weighted
    is the weighted loss-dict value
  - kl_raw_mean comes from stat_kl_raw_mean; kl_mean is the effective loss
  - dynamic-cell enter/exit/persist/bg breakdown + speed-binned recall
  - Doppler velocity head MAE/Pearson/R^2/std on occupied cells
  - frozen-latent linear probes for posterior h/z and history-only h_{t-1},
    with frame-parity and clip-disjoint train/test splits

Same eval-mode deterministic no_grad pass as stageA_val_diag.py; val test
pipeline; dummy all-zero gt_masks only for the unused 2D mask-loss branch.
"""
import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.getcwd())
import numpy as np
import torch
import torch.nn.functional as F


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--ckpt', required=True)
    p.add_argument('--ann-val', default='/data/TJ4D/TJ4D_infos_val.pkl')
    p.add_argument('--samples', type=int, default=0)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', required=True)
    p.add_argument('--probe-max-cells', type=int, default=128)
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


def _pearson(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 2 or x.std() < 1e-12 or y.std() < 1e-12:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def _prf(tp, fp, fn):
    prec = tp / max(tp + fp, 1e-12)
    rec = tp / max(tp + fn, 1e-12)
    f1 = 2 * tp / max(2 * tp + fp + fn, 1e-12)
    iou = tp / max(tp + fp + fn, 1e-12)
    return dict(precision=float(prec), recall=float(rec), f1=float(f1), iou=float(iou))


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
    cfg.model.update(meta_info={'figures_path': '/tmp/sa_valdiag2_figures',
                                'project_name': 'tj4d'})
    os.makedirs('/tmp/sa_valdiag2_figures', exist_ok=True)
    model = build_model(cfg.model)
    fusion = model.temporal_fusion
    assert getattr(fusion, 'forecast_cfg', None) is not None
    assert getattr(fusion, 'posterior_occ_cfg', None) is not None
    fg_alpha = float(fusion.forecast_fg_alpha)
    # The model loss dict reports weighted losses (forecast_loss_weight,
    # posterior channel weights, KL balancing/scale).  Record raw forecast
    # for comparison against the unweighted static-copy baseline; keep the
    # weighted value separately.
    forecast_loss_weight = float(getattr(fusion, 'forecast_loss_weight', 1.0))
    po = fusion.posterior_occ_cfg
    po_w = float(fusion.posterior_occ_loss_weight)
    po_alpha = float(fusion.posterior_occ_fg_alpha)
    po_occ_w = float(getattr(fusion, 'posterior_occ_weight', 1.0))
    po_vel_w = float(fusion.posterior_vel_weight)
    po_z_w = float(fusion.posterior_z_weight)
    po_rcs_w = float(fusion.posterior_rcs_weight)
    vel_scale = float(fusion.posterior_vel_scale)
    rcs_scale = float(fusion.posterior_rcs_scale)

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

    cfg.data.test.test_mode = True
    cfg.data.test.ann_file = args.ann_val
    cfg.data.test.pipeline = replace_ImageToTensor(cfg.data.test.pipeline)
    ds = build_dataset(cfg.data.test)
    print(f'[val] dataset len={len(ds)} test_mode={cfg.data.test.test_mode}', flush=True)

    N = model.seq_len
    Hc, Wc = int(model.bev_h_), int(model.bev_w_)
    # clip ids from contiguous image_idx runs (val has 11 clips, 10 jumps)
    imidx = np.array([int(info['image']['image_idx']) for info in ds.data_infos])
    clip_ids = np.zeros(len(imidx), dtype=np.int64)
    if len(imidx) > 1:
        clip_ids[1:] = np.cumsum(np.diff(imidx) != 1)
    print(f'[clips] n={int(clip_ids.max()) + 1} sizes='
          f'{np.bincount(clip_ids).tolist()}', flush=True)
    prior_calls = []

    def _prior_pre_hook(module, inp):
        _x = inp[0].detach()
        _hd = getattr(fusion, 'h_dim', None)
        if getattr(fusion, 'forecast_use_prev_z', False) and _hd is not None:
            _x = _x[:, :_hd]
        prior_calls.append(_x)
    fusion.occ_pred_head.register_forward_pre_hook(_prior_pre_hook)
    print(f'[state] h_dim={getattr(fusion, "h_dim", None)} '
          f'latent_dim={getattr(fusion, "latent_dim", None)}', flush=True)

    def occ_of(frame_points):
        return model._build_bev_occupancy(
            list(frame_points), (len(frame_points), 1, Hc, Wc), _dev)

    def static_copy_loss(occ_prev, occ_tgt):
        eps = 1e-6
        p = occ_prev.clamp(eps, 1 - eps)
        logits = torch.log(p) - torch.log1p(-p)
        weight = torch.where(occ_tgt > 0.5,
                             torch.full_like(occ_tgt, fg_alpha),
                             torch.ones_like(occ_tgt))
        return F.binary_cross_entropy_with_logits(
            logits, occ_tgt, weight=weight, reduction='mean').item()

    def masked_l1(pred, tgt, mask):
        return ((pred - tgt).abs() * mask).sum() / mask.sum().clamp(min=1.0)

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
    # probe buffers: every scored frame's sampled occupied cells with
    # posterior h/z and history-only h_{t-1} (from occ_pred_head input hook)
    pr_idx, pr_clip, pr_y = [], [], []
    pr_post_hz, pr_post_h, pr_post_z, pr_hist_h = [], [], [], []
    n_probe_skipped = 0
    # global occupied-cell accumulators for Doppler
    g_tv, g_pv = [], []

    for idx in order:
        if len(records) >= target:
            break
        scanned += 1
        item = ds[int(idx)]
        raw = _unwrap(item)
        data = {k: _to_cuda(v) for k, v in raw.items() if k != 'img_metas'}
        data['img_metas'] = raw['img_metas']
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

        frame_masks = []
        for t in range(N):
            h, w = data['img_metas'][t]['img_shape'][:2]
            ngt = len(data['gt_bboxes'][t]) if data.get('gt_bboxes') is not None else 0
            frame_masks.append(
                BitmapMasks(np.zeros((ngt, int(h), int(w)), dtype=np.uint8),
                            int(h), int(w)))
        prior_calls.clear()
        with torch.no_grad():
            losses = model.forward_train(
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
            f_loss = losses.get('loss_rssm_forecast')
            if f_loss is None:
                continue
            pts_last = [pts_all[N - 1]]
            h_hist = prior_calls[-1] if prior_calls else None
            f_loss_weighted = float(f_loss)
            f_loss_raw = (f_loss_weighted / forecast_loss_weight
                          if forecast_loss_weight > 0 else f_loss_weighted)
            rec = dict(
                idx=int(idx), occ_frac=occ_frac, hist_ok=bool(hist_ok),
                prior_calls_n=len(prior_calls),
                forecast=f_loss_raw,
                forecast_weighted=f_loss_weighted,
                forecast_loss_weight=forecast_loss_weight,
                static_copy=float(np.mean(static_terms)),
                post_total=(float(losses['loss_rssm_post_recon'])
                            if losses.get('loss_rssm_post_recon') is not None else None),
                post_total_weighted=(float(losses['loss_rssm_post_recon'])
                                     if losses.get('loss_rssm_post_recon') is not None else None),
                kl=(float(losses['loss_rssm_kl'])
                    if losses.get('loss_rssm_kl') is not None else None),
                stats={k: float(v) for k, v in losses.items()
                       if k.startswith('stat_') and torch.is_tensor(v)},
            )

            # ---- forecast occupancy IoU/F1 (threshold 0.5) ---------------
            pred_occ = getattr(fusion, '_pred_occ', None)
            if pred_occ is not None:
                tgt_occ = model._build_bev_occupancy(pts_last, pred_occ.shape, _dev)
                pb = pred_occ[:, 0] > 0.5
                tb = tgt_occ[:, 0] > 0.5
                sb = pre_p[:, 0] > 0.5
                rec['forecast_occ'] = _prf(
                    int((pb & tb).sum()), int((pb & ~tb).sum()), int((~pb & tb).sum()))
                rec['static_occ'] = _prf(
                    int((sb & tb).sum()), int((sb & ~tb).sum()), int((~sb & tb).sum()))
                # ---- dynamic-cell breakdown (enter/exit/persist/bg) ----
                prev2 = sb[0]
                tgt2 = tb[0]
                pred2 = pb[0]
                enter = (~prev2) & tgt2
                exitc = prev2 & (~tgt2)
                persist = prev2 & tgt2
                bg = (~prev2) & (~tgt2)
                rec['dyn'] = dict(
                    enter_total=int(enter.sum()),
                    enter_tp_model=int((pred2 & enter).sum()),
                    exit_total=int(exitc.sum()),
                    exit_fp_model=int((pred2 & exitc).sum()),
                    persist_total=int(persist.sum()),
                    persist_tp_model=int((pred2 & persist).sum()),
                    bg_total=int(bg.sum()),
                    bg_fp_model=int((pred2 & bg).sum()),
                )
                # weighted-BCE cell decomposition (current frame; forecast
                # loss in the loss dict averages history+current frames).
                wcell = torch.where(tgt_occ > 0.5,
                                    torch.full_like(tgt_occ, fg_alpha),
                                    torch.ones_like(tgt_occ))
                epsc = 1e-6
                pp = pre_p.clamp(epsc, 1 - epsc)
                static_logits = torch.log(pp) - torch.log1p(-pp)
                lm = F.binary_cross_entropy_with_logits(
                    pred_occ, tgt_occ, weight=wcell, reduction='none')[0, 0]
                ls = F.binary_cross_entropy_with_logits(
                    static_logits, tgt_occ, weight=wcell, reduction='none')[0, 0]
                cats = dict(enter=enter, exit=exitc, persist=persist, bg=bg)
                bce_terms = {}
                for cname, cmask in cats.items():
                    bce_terms[cname] = dict(
                        model=float(lm[cmask].sum()) if cmask.any() else 0.0,
                        static=float(ls[cmask].sum()) if cmask.any() else 0.0)
                rec['bce_terms'] = dict(
                    cells=Hc * Wc,
                    model_mean=float(lm.mean()),
                    static_mean=float(ls.mean()),
                    by_cat=bce_terms,
                )
            # ---- posterior 4ch component breakdown ----------------------
            post_logits = getattr(fusion, '_post_recon_logits', None)
            if post_logits is not None:
                occ, vel, zt, rcs, mask = model._build_radar_bev_targets(
                    pts_last, post_logits.shape, _dev,
                    vel_scale=vel_scale, rcs_scale=rcs_scale)
                w_occ = torch.where(occ > 0.5,
                                    torch.full_like(occ, po_alpha),
                                    torch.ones_like(occ))
                l_occ = F.binary_cross_entropy_with_logits(
                    post_logits[:, 0:1], occ, weight=w_occ, reduction='mean')
                l_vel = masked_l1(post_logits[:, 1:2], vel, mask)
                l_z = masked_l1(post_logits[:, 2:3], zt, mask)
                l_rcs = masked_l1(post_logits[:, 3:4], rcs, mask)
                rec['post_cur'] = dict(
                    occ=float(l_occ), vel=float(l_vel), z=float(l_z), rcs=float(l_rcs),
                    raw_sum=float(l_occ + l_vel + l_z + l_rcs),
                    total_weighted=float(po_w * (po_occ_w * l_occ + po_vel_w * l_vel
                                                 + po_z_w * l_z + po_rcs_w * l_rcs)),
                    zero_baseline=dict(
                        vel=float(masked_l1(torch.zeros_like(vel), vel, mask)),
                        z=float(masked_l1(torch.zeros_like(zt), zt, mask)),
                        rcs=float(masked_l1(torch.zeros_like(rcs), rcs, mask))),
                )
                # posterior occupancy reconstruction IoU/F1
                pob = post_logits[:, 0] > 0.5
                tob = occ[:, 0] > 0.5
                rec['post_occ'] = _prf(
                    int((pob & tob).sum()), int((pob & ~tob).sum()),
                    int((~pob & tob).sum()))
                # speed-stratified occupancy forecast recall
                occ2 = occ[:, 0] > 0.5
                vel_mps = vel[:, 0] * vel_scale
                if pred_occ is not None:
                    pred_occ_b = pred_occ[:, 0] > 0.5
                    prev_b = pre_p[:, 0] > 0.5
                    bins_def = [(0.0, 2.0), (2.0, 6.0), (6.0, 12.0), (12.0, 1e9)]
                    sbins = {}
                    for lo_, hi_ in bins_def:
                        mb = occ2 & (vel_mps >= lo_) & (vel_mps < hi_)
                        key = f'[{lo_:g},{hi_:g})'
                        sbins[key] = dict(
                            total=int(mb.sum()),
                            model_tp=int((pred_occ_b & mb).sum()),
                            static_tp=int((prev_b & mb).sum()),
                        )
                    rec['speed_bins'] = sbins
                # Doppler velocity head metrics on occupied cells
                m = mask[:, 0] > 0.5
                m2d = m[0]
                n_occ = int(m.sum())
                rec['n_occ_cells'] = n_occ
                if n_occ > 0:
                    tv = vel[:, 0][m].detach().cpu().numpy()
                    pv = post_logits[:, 1][m].detach().cpu().numpy()
                    g_tv.append(tv)
                    g_pv.append(pv)
                    sse = float(((pv - tv) ** 2).sum())
                    sst = float(((tv - tv.mean()) ** 2).sum())
                    rec['vel_head'] = dict(
                        mae_norm=float(np.abs(pv - tv).mean()),
                        mae_ms=float(np.abs(pv - tv).mean() * vel_scale),
                        pearson=_pearson(pv, tv),
                        r2=(1.0 - sse / sst if sst > 1e-12 else None),
                        pred_std=float(pv.std()),
                        tgt_std=float(tv.std()),
                        tgt_absmean=float(np.abs(tv).mean()),
                    )
                    # collect frozen latent features for linear probes:
                    # posterior h_t, z_t (current-grounded) and history-only
                    # h_{t-1} (occ_pred_head input BEFORE current observation)
                    h_st = getattr(fusion, 'h_state', None)
                    z_st = getattr(fusion, 'z_state', None)
                    if h_st is not None and z_st is not None:
                        if tuple(h_st.shape[2:]) == tuple(mask.shape[2:]):
                            ph = h_st[0].permute(1, 2, 0)[m2d].detach().cpu().numpy()
                            pz = z_st[0].permute(1, 2, 0)[m2d].detach().cpu().numpy()
                            hist_np = None
                            if (h_hist is not None
                                    and tuple(h_hist.shape[2:]) == tuple(mask.shape[2:])):
                                hist_np = (h_hist[0].permute(1, 2, 0)[m2d]
                                           .detach().cpu().numpy())
                            ncell = len(ph)
                            if ncell > args.probe_max_cells:
                                sel = np.random.RandomState(int(idx) + 17).choice(
                                    ncell, args.probe_max_cells, replace=False)
                            else:
                                sel = np.arange(ncell)
                            if hist_np is None or not hist_ok:
                                n_probe_skipped += 1
                            else:
                                pr_idx.append(int(idx))
                                pr_clip.append(int(clip_ids[int(idx)]))
                                pr_y.append(pv[sel].astype(np.float32))
                                pr_post_h.append(ph[sel].astype(np.float32))
                                pr_post_z.append(pz[sel].astype(np.float32))
                                pr_hist_h.append(hist_np[sel].astype(np.float32))
                                n_probe_frames = len(pr_idx)
            records.append(rec)
            if len(records) % 50 == 0:
                fm_ = np.mean([r['forecast'] for r in records])
                sm_ = np.mean([r['static_copy'] for r in records])
                print(f'[valdiag2] scored={len(records)} scanned={scanned} '
                      f'forecast={fm_:.4f} static={sm_:.4f}', flush=True)

    if not records:
        raise SystemExit('no scored val samples')

    # ---- aggregate summary -------------------------------------------------
    def _mean(key):
        vals = [r[key] for r in records if r.get(key) is not None]
        return float(np.mean(vals)) if vals else None

    f_mean = _mean('forecast')
    s_mean = _mean('static_copy')
    post_raw_vals = [r['post_cur']['raw_sum'] for r in records
                     if r.get('post_cur') is not None]
    post_weighted_vals = [r['post_total_weighted'] for r in records
                          if r.get('post_total_weighted') is not None]
    kl_vals = [r['kl'] for r in records if r.get('kl') is not None]
    stat_keys = sorted(set().union(*[r['stats'].keys() for r in records]))
    stat_means = {k: float(np.mean([r['stats'][k] for r in records if k in r['stats']]))
                  for k in stat_keys}
    occ_rec = [r['forecast_occ'] for r in records if 'forecast_occ' in r]
    st_rec = [r['static_occ'] for r in records if 'static_occ' in r]
    post_occ_rec = [r['post_occ'] for r in records if 'post_occ' in r]
    cur = [r['post_cur'] for r in records if 'post_cur' in r]
    vel_rec = [r['vel_head'] for r in records if 'vel_head' in r and r['vel_head'].get('pearson') is not None]
    comp_summary = {}
    if cur:
        comp_summary = dict(
            occ=float(np.mean([c['occ'] for c in cur])),
            vel=float(np.mean([c['vel'] for c in cur])),
            z=float(np.mean([c['z'] for c in cur])),
            rcs=float(np.mean([c['rcs'] for c in cur])),
            total_weighted=float(np.mean([c['total_weighted'] for c in cur])),
            zero_baseline_vel=float(np.mean([c['zero_baseline']['vel'] for c in cur])),
            zero_baseline_z=float(np.mean([c['zero_baseline']['z'] for c in cur])),
            zero_baseline_rcs=float(np.mean([c['zero_baseline']['rcs'] for c in cur])),
        )
    vel_summary = {}
    if g_tv:
        tv = np.concatenate(g_tv); pv = np.concatenate(g_pv)
        sse = float(((pv - tv) ** 2).sum()); sst = float(((tv - tv.mean()) ** 2).sum())
        vel_summary = dict(
            cells=int(len(tv)), mae_norm=float(np.abs(pv - tv).mean()),
            mae_ms=float(np.abs(pv - tv).mean() * vel_scale),
            pearson=_pearson(pv, tv),
            r2=(1.0 - sse / sst if sst > 1e-12 else None),
            pred_std=float(pv.std()), tgt_std=float(tv.std()),
            tgt_absmean=float(np.abs(tv).mean()),
            zero_predictor_mae_norm=float(np.abs(tv).mean()),
            n_frames_with_occ=len(g_tv),
        )
    # per-frame pearson median
    pv_rs = [r['pearson'] for r in vel_rec]

    # ---- dynamic-cell breakdown summary ------------------------------------
    dyn_summary = {}
    dyn_recs = [r['dyn'] for r in records if 'dyn' in r]
    if dyn_recs:
        def _dsum(k):
            return int(sum(x[k] for x in dyn_recs))
        enter = _dsum('enter_total')
        exitc = _dsum('exit_total')
        persist = _dsum('persist_total')
        bgc = _dsum('bg_total')
        dyn_summary = dict(
            frames=len(dyn_recs),
            enter_total=enter,
            enter_fraction_of_target_pos=float(enter / max(enter + persist, 1)),
            enter_recall_model=float(_dsum('enter_tp_model') / max(enter, 1)),
            enter_recall_static=0.0,
            exit_total=exitc,
            exit_fp_rate_model=float(_dsum('exit_fp_model') / max(exitc, 1)),
            exit_fp_rate_static=1.0,
            persist_total=persist,
            persist_recall_model=float(_dsum('persist_tp_model') / max(persist, 1)),
            persist_recall_static=1.0,
            bg_total=bgc,
            bg_fp_rate_model=float(_dsum('bg_fp_model') / max(bgc, 1)),
            bg_fp_rate_static=0.0,
        )
    bce_summary = {}
    bce_recs = [r['bce_terms'] for r in records if 'bce_terms' in r]
    if bce_recs:
        cells_n = float(bce_recs[0]['cells'])
        cats = list(bce_recs[0]['by_cat'].keys())
        bycat = {}
        for c in cats:
            mc = float(np.mean([x['by_cat'][c]['model'] / cells_n for x in bce_recs]))
            sc = float(np.mean([x['by_cat'][c]['static'] / cells_n for x in bce_recs]))
            bycat[c] = dict(model=mc, static=sc, reduction=sc - mc)
        tot_red = sum(v['reduction'] for v in bycat.values())
        for c in cats:
            bycat[c]['share_of_reduction'] = (
                float(bycat[c]['reduction'] / tot_red) if abs(tot_red) > 1e-12 else None)
        bce_summary = dict(
            frames=len(bce_recs),
            model_mean=float(np.mean([x['model_mean'] for x in bce_recs])),
            static_mean=float(np.mean([x['static_mean'] for x in bce_recs])),
            by_cat=bycat,
        )
    speed_summary = {}
    sb_recs = [r['speed_bins'] for r in records if 'speed_bins' in r]
    if sb_recs:
        for key in sb_recs[0].keys():
            tot = int(sum(x[key]['total'] for x in sb_recs))
            mtp = int(sum(x[key]['model_tp'] for x in sb_recs))
            stp = int(sum(x[key]['static_tp'] for x in sb_recs))
            speed_summary[key] = dict(
                total=tot,
                model_recall=float(mtp / max(tot, 1)),
                static_recall=float(stp / max(tot, 1)),
            )

    # ---- linear probes: posterior h/z vs history-only h_{t-1} ------------
    def _ridge_eval(Xtr, ytr, Xte, yte, lam=10.0):
        mu = Xtr.mean(axis=0, keepdims=True)
        sd = Xtr.std(axis=0, keepdims=True) + 1e-6
        A = np.concatenate([((Xtr - mu) / sd),
                            np.ones((len(Xtr), 1), np.float32)], axis=1)
        B = np.concatenate([((Xte - mu) / sd),
                            np.ones((len(Xte), 1), np.float32)], axis=1)
        ymu = float(ytr.mean())
        G = (A.T @ A).astype(np.float64)
        reg = lam * np.eye(G.shape[0], dtype=np.float64)
        reg[-1, -1] = 1e-6
        rhs = (A.T @ (ytr - ymu)).astype(np.float64)
        w = np.linalg.solve(G + reg, rhs)
        pred = (B.astype(np.float64) @ w + ymu).astype(np.float32)
        sse = float(((pred - yte) ** 2).sum())
        sst = float(((yte - yte.mean()) ** 2).sum())
        return dict(
            cells_train=int(len(ytr)), cells_test=int(len(yte)),
            feat_dim=int(Xtr.shape[1]),
            test_mae_norm=float(np.abs(pred - yte).mean()),
            test_mae_ms=float(np.abs(pred - yte).mean() * vel_scale),
            test_pearson=_pearson(pred, yte),
            test_r2=(1.0 - sse / sst if sst > 1e-12 else None),
            test_y_std=float(yte.std()),
            test_zero_mae_ms=float(np.abs(yte).mean() * vel_scale),
            ridge_lambda=lam,
        )

    probe_summary = {}
    if len(pr_idx) > 0:
        idx_arr = np.concatenate([
            np.full(len(pr_post_h[i]), pr_idx[i], dtype=np.int64)
            for i in range(len(pr_idx))])
        clip_arr = np.concatenate([
            np.full(len(pr_post_h[i]), pr_clip[i], dtype=np.int64)
            for i in range(len(pr_idx))])
        y_arr = np.concatenate(pr_y, axis=0)
        post_h_arr = np.concatenate(pr_post_h, axis=0)
        post_z_arr = np.concatenate(pr_post_z, axis=0)
        hist_dims = [a.shape[1] for a in pr_hist_h]
        have_hist = (len(hist_dims) == len(pr_idx) and len(set(hist_dims)) == 1
                     and hist_dims[0] > 0)
        feats = {
            'post_hz': np.concatenate([post_h_arr, post_z_arr], axis=1),
            'post_h': post_h_arr,
            'post_z': post_z_arr,
        }
        if have_hist:
            feats['hist_h'] = np.concatenate(pr_hist_h, axis=0)
        splits_def = {
            'parity': (idx_arr % 2 == 0),
            'clip': (clip_arr % 2 == 0),
        }
        for sname, trmask in splits_def.items():
            temask = ~trmask
            if int(trmask.sum()) == 0 or int(temask.sum()) == 0:
                continue
            res = {}
            for fname, X in feats.items():
                r = _ridge_eval(X[trmask], y_arr[trmask],
                                X[temask], y_arr[temask])
                r['frames_train'] = int(len(np.unique(idx_arr[trmask])))
                r['frames_test'] = int(len(np.unique(idx_arr[temask])))
                r['clips_train'] = sorted(set(clip_arr[trmask].tolist()))
                r['clips_test'] = sorted(set(clip_arr[temask].tolist()))
                res[fname] = r
            probe_summary[sname] = res
        probe_summary['n_probe_frames'] = int(len(np.unique(idx_arr)))
        probe_summary['n_probe_cells'] = int(len(y_arr))
        probe_summary['hist_probe_available'] = bool(have_hist)
        probe_summary['n_probe_skipped'] = int(n_probe_skipped)
        probe_summary['cells_per_frame_cap'] = int(args.probe_max_cells)

    summary = dict(
        config=args.config, ckpt=args.ckpt, ann_val=args.ann_val,
        val_len=len(ds), scanned=scanned, scored=len(records),
        fg_alpha=fg_alpha,
        forecast_loss_weight=forecast_loss_weight,
        forecast_mean=f_mean, static_copy_mean=s_mean,
        forecast_mean_weighted=_mean('forecast_weighted'),
        relative_improvement=((s_mean - f_mean) / s_mean if s_mean and s_mean > 0 else None),
        post_recon_mean=(float(np.mean(post_raw_vals)) if post_raw_vals else None),
        post_recon_mean_weighted=(float(np.mean(post_weighted_vals))
                                  if post_weighted_vals else None),
        kl_mean=float(np.mean(kl_vals)) if kl_vals else None,
        kl_raw_mean=(stat_means.get('stat_kl_raw_mean')
                     if 'stat_means' in locals() else None),
        occ_frac_mean=float(np.mean([r['occ_frac'] for r in records])),
        hist_ok_fraction=float(np.mean([r['hist_ok'] for r in records])),
        stats=stat_means,
        forecast_occ_iou_mean=(float(np.mean([r['iou'] for r in occ_rec])) if occ_rec else None),
        forecast_occ_f1_mean=(float(np.mean([r['f1'] for r in occ_rec])) if occ_rec else None),
        static_occ_iou_mean=(float(np.mean([r['iou'] for r in st_rec])) if st_rec else None),
        static_occ_f1_mean=(float(np.mean([r['f1'] for r in st_rec])) if st_rec else None),
        post_occ_iou_mean=(float(np.mean([r['iou'] for r in post_occ_rec])) if post_occ_rec else None),
        post_occ_f1_mean=(float(np.mean([r['f1'] for r in post_occ_rec])) if post_occ_rec else None),
        post_cur_components=comp_summary,
        vel_occ_global=vel_summary,
        vel_occ_frame_pearson_median=(float(np.median(pv_rs)) if pv_rs else None),
        forecast_dynamic=dyn_summary,
        forecast_bce_terms=bce_summary,
        forecast_speed_bins=speed_summary,
        latent_probes=probe_summary,
    )
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    with open(args.out, 'w') as fh:
        json.dump(dict(summary=summary, records=records), fh)
    print('[SUMMARY]', json.dumps(summary), flush=True)
    print('[written]', args.out, flush=True)


if __name__ == '__main__':
    main()
