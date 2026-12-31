#!/usr/bin/env python3
"""E/median-ceiling + G/ego-residual census for the n3 future-write arm.

Pure CPU, wb-tree code and config only (no laca imports, no model forward).

Question E (median-ceiling): after the batch-pool median split, is the
median-split residual label close to degenerate -- i.e. is the per-pair
residual ||disp - clip_median_flow|| so small relative to the BEV grid
(voxel 0.32 m; per-frame ego displacement ~0.86 m ~= 2.7 cells, sec 265)
that "residual direction/magnitude" lives below the spatial resolution of
the h features the head reads?  If yes, the head's near-random AUC
(mid-term 0.570) is a TASK-Unlearnability verdict, not a representation
failure.

Question G (ego-residual): per-class distribution of the median-flow-
subtracted residual displacement magnitude, against the same constants --
quantifying exactly how much of the supervision signal is sub-cell.

Method: replicate the training builder's matching EXACTLY (wb tree
me_rssm.future_write.build_batch_future_write_target semantics: greedy
one-to-one nearest same-class matching within match_dist, in-range source
filter, per-sample coordinate-wise median flow, min 2 matched pairs per
sample) over consecutive GT frame pairs of the chosen split, then compute
scale-carrying readings (metres) the training capture cannot give.

One pass emits TWO json files (E and G).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

CLASS_NAMES = ('Pedestrian', 'Cyclist', 'Car', 'Truck')
VOXEL_M = 0.32          # BEV voxel size
SECTION265_PLACEMENT_M = 0.253   # sec 265: per-clip median-flow ego proxy
SECTION265_EGO_M = 0.86          # sec 265: per-frame uncompensated ego shift
MIN_PAIRS_PER_SAMPLE = 2


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--wb-root',
                   default='/data/lurui/source/r4det_e271dbe_writeback_20261113')
    p.add_argument('--n3-config', default=None,
                   help='default: <wb-root>/configs/r4det/'
                        'TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_'
                        'gpu6base_det_future_write_n3.py')
    p.add_argument('--split', default='train', choices=('train', 'val'))
    p.add_argument('--out-dir', required=True,
                   help='directory for e_median_ceiling_<split>.json and '
                        'g_ego_residual_<split>.json')
    p.add_argument('--max-pairs', type=int, default=0, help='0 = full')
    return p.parse_args()


def percentiles(arr, qs=(5, 10, 25, 50, 75, 90, 95, 99)):
    arr = np.asarray(arr, dtype=np.float64)
    if arr.size == 0:
        return {f'p{q}': None for q in qs}
    return {f'p{q}': round(float(np.percentile(arr, q)), 4) for q in qs}


def frac_below(arr, thr):
    arr = np.asarray(arr, dtype=np.float64)
    if arr.size == 0:
        return None
    return round(float((arr < thr).mean()), 4)


def main():
    args = parse_args()
    wb_root = args.wb_root
    n3_config = args.n3_config or os.path.join(
        wb_root, 'configs/r4det/',
        'TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_gpu6base_det_'
        'future_write_n3.py')

    # bootstrap the WRITEBACK tree only (cwd must be wb_root for the config's
    # getcwd()-based official config load; mirrored from the autopsy probe).
    for p in (wb_root, os.path.join(wb_root, 'tools')):
        if p not in sys.path:
            sys.path.insert(0, p)
    os.environ['PYTHONPATH'] = wb_root + os.pathsep + \
        os.environ.get('PYTHONPATH', '')
    import training_old_version  # noqa: E402
    training_old_version.use_old_version()
    from mmcv import Config  # noqa: E402
    from mmdet3d.datasets import build_dataset  # noqa: E402
    import me_rssm.future_write as fw  # noqa: E402  (wb tree module)

    # builder constants straight from the training code (guard against drift;
    # torch.no_grad's functools.wraps drops __defaults__, so look at __wrapped__)
    fw_fn = getattr(fw.build_batch_future_write_target, '__wrapped__',
                    fw.build_batch_future_write_target)
    fw_defaults = fw_fn.__defaults__ or ()
    assert fw_defaults and fw_defaults[-1] == MIN_PAIRS_PER_SAMPLE, \
        f'builder min_pairs default drifted: {fw_defaults}'
    cfg = Config.fromfile(n3_config)
    match_dist = float(cfg.model.temporal_fusion.future_write_match_dist)
    ds_cfg = dict(cfg.data.train.dataset) \
        if 'dataset' in cfg.data.train else dict(cfg.data.train)
    if args.split == 'val':
        ds_cfg = dict(cfg.data.val)
    ds_cfg = dict(ds_cfg)
    ds_cfg['test_mode'] = True      # keep ALL frames (no empty-GT filtering)
    ds_cfg['pipeline'] = []         # GT-only census, no sensor loading
    ds_cfg.pop('times', None)
    ds_cfg.pop('seq_len', None)
    for k in ('samples_per_gpu', 'workers_per_gpu', 'shuffle', 'sampler',
              'batch_sampler', 'pin_memory', 'persistent_workers',
              'prefetch_factor'):
        ds_cfg.pop(k, None)
    dataset = build_dataset(ds_cfg)
    infos = dataset.data_infos
    pc_range = list(cfg.get('point_cloud_range',
                            [0, -39.68, -4, 69.12, 39.68, 2]))
    x0, y0, _, x1, y1, _ = pc_range

    # accumulators -------------------------------------------------------
    res_norms = []            # per matched pair
    disp_norms = []
    flow_norms = []           # per contributing sample
    cos_df = []               # cos(disp, flow) per pair (flow norm > eps)
    pair_cls = []             # class index per pair
    n_frames = 0
    n_pairs = 0               # consecutive frame pairs examined
    n_samples_skipped_lt2 = 0
    n_samples_degenerate = 0  # contributing samples with ~equal residuals
    t0 = time.time()

    for i in range(1, len(infos)):
        cur_idx = int(infos[i]['image']['image_idx'])
        prev_idx = int(infos[i - 1]['image']['image_idx'])
        if cur_idx - prev_idx != 1:
            continue
        if args.max_pairs and n_pairs >= args.max_pairs:
            break
        n_pairs += 1
        prev_ann = dataset.get_ann_info(i - 1)
        cur_ann = dataset.get_ann_info(i)
        if len(prev_ann['gt_labels_3d']) != len(prev_ann['gt_bboxes_3d']) \
                or len(cur_ann['gt_labels_3d']) != len(cur_ann['gt_bboxes_3d']):
            continue
        src = prev_ann['gt_bboxes_3d'].tensor.cpu().float()
        src_labels = torch.as_tensor(
            np.asarray(prev_ann['gt_labels_3d'])).long()
        dst = cur_ann['gt_bboxes_3d'].tensor.cpu().float()
        dst_labels = torch.as_tensor(
            np.asarray(cur_ann['gt_labels_3d'])).long()

        # exact builder filter: labels >= 0 + source xy in pc_range
        valid_src = (src_labels >= 0) & (src[:, 0] >= x0) & \
            (src[:, 0] <= x1) & (src[:, 1] >= y0) & (src[:, 1] <= y1)
        src, src_labels = src[valid_src], src_labels[valid_src]
        keep_dst = dst_labels >= 0
        dst, dst_labels = dst[keep_dst], dst_labels[keep_dst]
        if src.numel() == 0 or dst.numel() == 0:
            continue
        distance = torch.cdist(src[:, :2], dst[:, :2])
        candidates = torch.nonzero(
            (distance <= match_dist)
            & (src_labels[:, None] == dst_labels[None, :]),
            as_tuple=False)
        if candidates.numel() == 0:
            continue
        pairs = candidates.tolist()
        pairs.sort(key=lambda p: (float(distance[p[0], p[1]]), p[0], p[1]))
        used_src, used_dst, matched = set(), set(), []
        for a, b in pairs:
            if a in used_src or b in used_dst:
                continue
            used_src.add(a)
            used_dst.add(b)
            matched.append((a, b))
        if len(matched) < MIN_PAIRS_PER_SAMPLE:
            n_samples_skipped_lt2 += 1
            continue

        si = torch.tensor([m[0] for m in matched], dtype=torch.long)
        di = torch.tensor([m[1] for m in matched], dtype=torch.long)
        disp = dst[di, :2] - src[si, :2]
        flow = torch.median(disp, dim=0).values
        residual = disp - flow
        rnorm = residual.norm(dim=1)
        if float(rnorm.max() - rnorm.min()) <= 1e-6:
            n_samples_degenerate += 1   # builder: all-zero labels (skipped)
            continue
        res_norms.extend(rnorm.tolist())
        disp_norms.extend(disp.norm(dim=1).tolist())
        fnorm = float(flow.norm())
        flow_norms.append(fnorm)
        cs = torch.cosine_similarity(disp, flow.expand_as(disp), dim=1) \
            if fnorm > 1e-6 else None
        for k, (a, _) in enumerate(matched):
            pair_cls.append(int(src_labels[a]))
            # NaN keeps cos_df aligned with pair_cls when flow ~ 0
            cos_df.append(float(cs[k]) if cs is not None else float('nan'))
        n_frames += 1
        if n_frames % 500 == 0:
            print(f'[E/G] {n_pairs} pairs, {n_frames} contributing samples, '
                  f'{len(res_norms)} pairs, {time.time()-t0:.0f}s',
                  flush=True)

    res_norms = np.asarray(res_norms, dtype=np.float64)
    disp_norms = np.asarray(disp_norms, dtype=np.float64)
    flow_norms = np.asarray(flow_norms, dtype=np.float64)
    cos_df = np.asarray(cos_df, dtype=np.float64)
    pair_cls = np.asarray(pair_cls, dtype=np.int64)
    cos_ok = np.isfinite(cos_df)
    med = float(np.median(res_norms)) if res_norms.size else None

    # ---- E readings ----------------------------------------------------
    # label-flip ambiguity: pairs whose residual sits within a small band of
    # the population median -- under the training batch-pool (2 samples)
    # median split these flip label with pool composition, i.e. noise.
    amb = {}
    if res_norms.size:
        for band in (0.05, 0.10, 0.253):
            amb[f'frac_within_pm{band}m_of_median'] = round(float(
                (np.abs(res_norms - med) < band).mean()), 4)
    # does the label just rank raw displacement magnitude?  AUC of
    # |disp| as score for the population-median-split residual label.
    disp_auc = None
    if res_norms.size and med is not None:
        from sklearn.metrics import roc_auc_score
        y = (res_norms > med).astype(int)
        if 0 < y.sum() < len(y):
            disp_auc = round(float(roc_auc_score(y, disp_norms)), 4)

    e_reading = dict(
        schema='n3_autopsy_median_ceiling_v1', probe='E_median_ceiling',
        split=args.split, generated=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        n3_config=n3_config, match_dist=match_dist,
        n_frame_pairs=n_pairs,
        n_contributing_samples=n_frames,
        n_samples_skipped_lt2=n_samples_skipped_lt2,
        n_samples_degenerate_all_equal_residual=n_samples_degenerate,
        n_matched_pairs=int(res_norms.size),
        constants=dict(voxel_m=VOXEL_M,
                       sec265_median_flow_placement_m=SECTION265_PLACEMENT_M,
                       sec265_per_frame_ego_m=SECTION265_EGO_M),
        residual_norm_m=dict(median=round(med, 4) if med is not None else None,
                             **percentiles(res_norms)),
        disp_norm_m=percentiles(disp_norms),
        flow_norm_m=percentiles(flow_norms),
        sub_resolution_fractions=dict(
            residual_lt_half_voxel=frac_below(res_norms, VOXEL_M / 2),
            residual_lt_voxel=frac_below(res_norms, VOXEL_M),
            residual_lt_sec265_placement=frac_below(
                res_norms, SECTION265_PLACEMENT_M),
            residual_lt_sec265_ego=frac_below(res_norms, SECTION265_EGO_M),
            disp_lt_voxel=frac_below(disp_norms, VOXEL_M),
            disp_lt_sec265_ego=frac_below(disp_norms, SECTION265_EGO_M),
            median_residual_over_voxel=round(med / VOXEL_M, 3)
            if med is not None else None),
        flow_vs_disp_direction=dict(
            n_cos_pairs=int(cos_ok.sum()),
            frac_cos_gt_0=round(float((cos_df[cos_ok] > 0).mean()), 4)
            if cos_ok.any() else None,
            frac_cos_gt_0p5=round(float((cos_df[cos_ok] > 0.5).mean()), 4)
            if cos_ok.any() else None,
            frac_cos_gt_0p9=round(float((cos_df[cos_ok] > 0.9).mean()), 4)
            if cos_ok.any() else None,
            mean_cos=round(float(cos_df[cos_ok].mean()), 4)
            if cos_ok.any() else None),
        label_degeneracy=dict(
            ambiguity_band=amb,
            disp_norm_auc_vs_median_split_label=disp_auc,
            note='disp_norm AUC ~0.5 => label is NOT just raw-displacement '
                 'ranking; high => label ≈ absolute-motion ranking',
        ),
        elapsed_sec=round(time.time() - t0, 1),
        note='builder-exact greedy matching (wb tree semantics); samples '
             'with <2 matched pairs are skipped in training and here; '
             'all-equal-residual samples produce all-zero labels (edge '
             'unavailable) and are counted separately',
    )

    # ---- G readings ----------------------------------------------------
    per_class = {}
    for ci, name in enumerate(CLASS_NAMES):
        m = pair_cls == ci
        r, d = res_norms[m], disp_norms[m]
        per_class[name] = dict(
            n_pairs=int(m.sum()),
            residual_norm_m=dict(
                median=round(float(np.median(r)), 4) if r.size else None,
                **percentiles(r)),
            disp_norm_m=percentiles(d),
            sub_resolution_fractions=dict(
                residual_lt_half_voxel=frac_below(r, VOXEL_M / 2),
                residual_lt_voxel=frac_below(r, VOXEL_M),
                residual_lt_sec265_placement=frac_below(
                    r, SECTION265_PLACEMENT_M),
                disp_lt_voxel=frac_below(d, VOXEL_M)),
            frac_cos_gt_0p9=round(float(
                (cos_df[(pair_cls == ci) & cos_ok] > 0.9).mean()), 4)
            if ((pair_cls == ci) & cos_ok).any() else None,
        )
    g_reading = dict(
        schema='n3_autopsy_ego_residual_v1', probe='G_ego_residual',
        split=args.split, generated=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        n3_config=n3_config, match_dist=match_dist,
        n_matched_pairs=int(res_norms.size),
        constants=dict(voxel_m=VOXEL_M,
                       sec265_median_flow_placement_m=SECTION265_PLACEMENT_M,
                       sec265_per_frame_ego_m=SECTION265_EGO_M),
        pooled_residual_norm_m=dict(
            median=round(med, 4) if med is not None else None,
            **percentiles(res_norms)),
        per_class=per_class,
        verdict_note='compare residual percentiles per class against the '
                     '0.32 m BEV cell and sec-265 constants: residual << '
                     'cell => median-split label direction/magnitude is '
                     'below h-feature spatial resolution',
    )

    os.makedirs(args.out_dir, exist_ok=True)
    e_path = os.path.join(args.out_dir, f'e_median_ceiling_{args.split}.json')
    g_path = os.path.join(args.out_dir, f'g_ego_residual_{args.split}.json')
    with open(e_path, 'w') as fh:
        json.dump(e_reading, fh, indent=2, sort_keys=True)
    with open(g_path, 'w') as fh:
        json.dump(g_reading, fh, indent=2, sort_keys=True)
    print('[E]', json.dumps(dict(
        n_pairs=int(res_norms.size),
        residual_median_m=round(med, 4) if med is not None else None,
        residual_lt_voxel=frac_below(res_norms, VOXEL_M),
        frac_cos_gt_0p9=e_reading['flow_vs_disp_direction']
        ['frac_cos_gt_0p9'])), flush=True)
    print('[G] per-class residual medians:', json.dumps(
        {k: v['residual_norm_m']['median'] for k, v in per_class.items()}),
        flush=True)
    print('saved', e_path)
    print('saved', g_path)


if __name__ == '__main__':
    main()
