#!/usr/bin/env python
"""Stage A second-order mechanism diagnostic (2026-12-17, epoch_1 val).

Extends stageA_val_diag.py with:
  - forecast occupancy IoU/F1 vs static-copy (threshold 0.5, micro over cells)
  - posterior 4ch component breakdown: occ weighted-BCE, vel/z/rcs masked L1,
    each vs a zero-predictor baseline on the same occupied cells
  - Doppler velocity head quality on occupied cells: MAE (norm / m/s),
    Pearson r, R^2, prediction std vs target std
  - posterior occ reconstruction precision/recall/F1/IoU
  - linear probe from frozen (h_t, z_t) BEV latent to current-frame Doppler
    velocity on occupied cells (ridge, frame-parity train/test split)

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
    po = fusion.posterior_occ_cfg
    po_w = float(fusion.posterior_occ_loss_weight)
    po_alpha = float(fusion.posterior_occ_fg_alpha)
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
    # linear-probe buffers: append per-frame arrays; split by idx parity
    probe_X = {'train': [], 'test': []}
    probe_y = {'train': [], 'test': []}
    probe_meta = {'train': 0, 'test': 0}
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
            rec = dict(
                idx=int(idx), occ_frac=occ_frac, hist_ok=bool(hist_ok),
                forecast=float(f_loss),
                static_copy=float(np.mean(static_terms)),
                post_total=(float(losses['loss_rssm_post_recon'])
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
                    total_weighted=float(po_w * (l_occ + po_vel_w * l_vel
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
                    # collect frozen latent features for linear probe
                    h_st = getattr(fusion, 'h_state', None)
                    z_st = getattr(fusion, 'z_state', None)
                    if h_st is not None and z_st is not None:
                        feats = torch.cat([h_st, z_st], dim=1)  # (1,C,H,W)
                        if tuple(feats.shape[2:]) == tuple(mask.shape[2:]):
                            fm = feats[0].permute(1, 2, 0)[m2d].detach().cpu().numpy()
                            if len(fm) > args.probe_max_cells:
                                sel = np.random.RandomState(int(idx) + 17).choice(
                                    len(fm), args.probe_max_cells, replace=False)
                                fm = fm[sel]
                                pv_sel = pv[sel]
                            else:
                                pv_sel = pv
                            split = 'train' if (int(idx) % 2 == 0) else 'test'
                            probe_X[split].append(fm.astype(np.float32))
                            probe_y[split].append(pv_sel.astype(np.float32))
                            probe_meta[split] += 1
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
    post_vals = [r['post_total'] for r in records if r.get('post_total') is not None]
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
    # ---- linear probe from frozen (h,z) to Doppler velocity ---------------
    probe_summary = None
    if probe_X['train'] and probe_X['test']:
        Xtr = np.concatenate(probe_X['train'], axis=0)
        ytr = np.concatenate(probe_y['train'], axis=0)
        Xte = np.concatenate(probe_X['test'], axis=0)
        yte = np.concatenate(probe_y['test'], axis=0)
        mu = Xtr.mean(axis=0, keepdims=True)
        sd = Xtr.std(axis=0, keepdims=True) + 1e-6
        Xtr_n = (Xtr - mu) / sd
        Xte_n = (Xte - mu) / sd
        ymu = float(ytr.mean())
        A = np.concatenate([Xtr_n, np.ones((len(Xtr_n), 1), np.float32)], axis=1)
        B = np.concatenate([Xte_n, np.ones((len(Xte_n), 1), np.float32)], axis=1)
        lam = 10.0
        reg = lam * np.eye(A.shape[1], dtype=np.float32)
        reg[-1, -1] = 1e-6
        w = np.linalg.solve(A.T @ A + reg, A.T @ (ytr - ymu))
        pred = B @ w + ymu
        sse = float(((pred - yte) ** 2).sum())
        sst = float(((yte - yte.mean()) ** 2).sum())
        probe_summary = dict(
            frames_train=probe_meta['train'], frames_test=probe_meta['test'],
            cells_train=int(len(ytr)), cells_test=int(len(yte)),
            feat_dim=int(Xtr.shape[1]),
            test_mae_norm=float(np.abs(pred - yte).mean()),
            test_mae_ms=float(np.abs(pred - yte).mean() * vel_scale),
            test_pearson=_pearson(pred, yte),
            test_r2=(1.0 - sse / sst if sst > 1e-12 else None),
            test_y_std=float(yte.std()),
            ridge_lambda=lam,
        )

    summary = dict(
        config=args.config, ckpt=args.ckpt, ann_val=args.ann_val,
        val_len=len(ds), scanned=scanned, scored=len(records),
        fg_alpha=fg_alpha,
        forecast_mean=f_mean, static_copy_mean=s_mean,
        relative_improvement=((s_mean - f_mean) / s_mean if s_mean and s_mean > 0 else None),
        post_recon_mean=float(np.mean(post_vals)) if post_vals else None,
        kl_mean=float(np.mean(kl_vals)) if kl_vals else None,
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
        latent_linear_probe=probe_summary,
    )
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    with open(args.out, 'w') as fh:
        json.dump(dict(summary=summary, records=records), fh)
    print('[SUMMARY]', json.dumps(summary), flush=True)
    print('[written]', args.out, flush=True)


if __name__ == '__main__':
    main()
