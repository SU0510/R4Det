#!/usr/bin/env python3
"""n3v4 line per-class improvement-space forensics (2026-12-09, n3v4 task).

Three read-only probes, one file (background: docs/training_runs_full.md
n3v4 terminal state; remaining gap -1.45 Peak-3 vs det 45.9064, carried by
Cyclist -3.54 / Truck -2.08 at ep18):

  ceiling      P-E: per-class AP tables from both arms' log.json, Overall
               formula check (Ped/Cyc loose + Car/Truck strict, equal-weight
               mean of 4), and Cyclist/Truck recovery pricing (full parity
               and half recovery).  Zero GPU.

  traincensus  P-A train side (pure CPU): replicate the n3v4 write-target
               builder on consecutive train-split GT pairs (recent t-1->t,
               old t-2->t-1, image_idx-continuity gated exactly like the
               dataset), with the frozen n3v4 cfg (match_dist 2.0,
               radar_zero_only=False, neg_filter=True, boundary_margin 3.0).
               Per class: supply/pos/neg composition, matched-pair center
               displacement quantiles, gate near-miss bands for unmatched
               source GT, v2a drop taxonomy, GT L/W/H stats.  The dataset
               __getitem__ reseeds every clip frame with the SAME seed
               (TJ4D_dataset.__getitem__), so clip augmentation is
               clip-consistent and cancels in inter-frame displacement --
               raw-GT census == training-time target geometry.

  classanalyze P-A val side + P-B + P-C (loads p1n3 GPU captures): offline
               bit-faithful reproduction of build_future_write_target from
               the captured fw_frames/fw_valid, validated against the
               captured edge_meta/loss_labels (mismatch rate reported; the
               probe-validity gate).  Per class x edge: pos/neg supply,
               displacement quantiles, per-class existence AUC (P-B),
               per-class BCE contribution shares under the training-time
               pos_weight rule (P-C), and logit health stats.

Run with the n3v4 snapshot root on PYTHONPATH / cwd for traincensus;
classanalyze/ceiling are standalone (numpy only).  OMP<=4 enforced by
caller; zero training; snapshot git untouched.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

CLASS_NAMES = ('Pedestrian', 'Cyclist', 'Car', 'Truck')
PC_RANGE = (0.0, -39.68, -4.0, 69.12, 39.68, 2.0)
MATCH_DIST = 2.0
BOUNDARY_M = 3.0
OCC_THR = 2
TRUNC_THR = 0.8
DISP_QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99)
GATE_BANDS = ((0.0, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, 4.0), (4.0, 6.0),
              (6.0, 100.0))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', required=True,
                   choices=('ceiling', 'traincensus', 'classanalyze'))
    p.add_argument('--out', required=True, help='readings JSON path')
    # ceiling
    p.add_argument('--n3v4-wd',
                   default='/data/lurui/work_dirs/'
                           'n3v4_bnclosure_18e_seed0_20261206')
    p.add_argument('--det-wd',
                   default='/data/lurui/work_dirs/'
                           'official_parity_N3_18e_rssm_bptt0_gpu6base_det'
                           '_seed0_20261128')
    p.add_argument('--epochs', default='18', help='comma list for ceiling')
    # traincensus
    p.add_argument('--snapshot-root',
                   default='/data/lurui/source/r4det_n3v4_20261206')
    p.add_argument('--split', default='train', choices=('train', 'val'))
    p.add_argument('--max-pairs', type=int, default=0, help='0 = full')
    # classanalyze
    p.add_argument('--captures', nargs='*', default=[],
                   help='capture .pt paths (optionally tag=val pairs: '
                        'tag:path)')
    return p.parse_args()


# ---------------------------------------------------------------------------
# shared: bit-faithful reproduction of build_future_write_target (n3v4)
# ---------------------------------------------------------------------------

def in_range(xy, pc_range=PC_RANGE):
    x0, y0, _, x1, y1, _ = pc_range
    return ((xy[:, 0] >= x0) & (xy[:, 0] <= x1) &
            (xy[:, 1] >= y0) & (xy[:, 1] <= y1))


def greedy_match(prev_xy, prev_cls, cur_xy, cur_cls, match_dist=MATCH_DIST):
    """Mirror of the builder's torch.cdist + same-class + argsort + greedy."""
    n = len(prev_xy)
    matched = np.zeros(n, dtype=bool)
    match_j = np.full(n, -1, dtype=int)
    if n == 0 or len(cur_xy) == 0:
        return matched, match_j
    d = np.linalg.norm(prev_xy[:, None, :] - cur_xy[None, :, :], axis=-1)
    same = prev_cls[:, None] == cur_cls[None, :]
    ii, jj = np.nonzero(same & (d <= match_dist))
    if len(ii) == 0:
        return matched, match_j
    order = np.argsort(d[ii, jj], kind='stable')
    used_prev, used_cur = set(), set()
    for k in order.tolist():
        i, j = int(ii[k]), int(jj[k])
        if i in used_prev or j in used_cur:
            continue
        used_prev.add(i)
        used_cur.add(j)
        matched[i] = True
        match_j[i] = j
    return matched, match_j


def build_target_rows(prev_boxes, prev_labels, cur_boxes, cur_labels,
                      occ=None, trunc=None, match_dist=MATCH_DIST,
                      neg_filter=True, boundary_margin=BOUNDARY_M,
                      pc_range=PC_RANGE):
    """Reproduce build_future_write_target with per-row forensics attached.

    Returns a dict of aligned arrays over KEPT rows (the actual candidates):
      center (2,), label (0/1), cls, matched, disp (nan when unmatched),
      min_same_cls_dist (nearest same-class cur center, inf if none),
      drop (None | 'occ' | 'trunc' | 'boundary') -- v2a-dropped negatives.
    plus counts over pre-keep source GT.
    """
    prev = np.asarray(prev_boxes, dtype=np.float64)
    prev_labels = np.asarray(prev_labels, dtype=np.int64)
    valid_label = prev_labels >= 0
    prev = prev[valid_label]
    prev_labels = prev_labels[valid_label]
    if occ is not None:
        occ = np.asarray(occ)[valid_label]
    if trunc is not None:
        trunc = np.asarray(trunc, dtype=np.float64)[valid_label]
    out = dict(n_source_gt=len(prev), rows=None)
    if len(prev) == 0:
        return out
    cur = np.asarray(cur_boxes, dtype=np.float64)
    cur_labels = np.asarray(cur_labels, dtype=np.int64)
    vc = cur_labels >= 0
    cur, cur_labels = cur[vc], cur_labels[vc]
    prev_xy = prev[:, :2]
    matched, match_j = greedy_match(prev_xy, prev_labels, cur[:, :2],
                                    cur_labels, match_dist)
    keep = in_range(prev_xy, pc_range)
    n_inrange = int(keep.sum())
    rows = []
    x0, y0, _, x1, y1, _ = pc_range
    for i in np.nonzero(keep)[0]:
        c = prev_xy[i]
        near_b = (c[0] - x0 <= boundary_margin or x1 - c[0] <= boundary_margin
                  or c[1] - y0 <= boundary_margin
                  or y1 - c[1] <= boundary_margin)
        if matched[i]:
            disp = float(np.linalg.norm(cur[match_j[i], :2] - c))
            d_same = disp
            drop = None
        else:
            disp = float('nan')
            if len(cur):
                dsame = np.linalg.norm(cur[cur_labels == prev_labels[i], :2]
                                       - c, axis=1) \
                    if (cur_labels == prev_labels[i]).any() \
                    else np.array([np.inf])
                d_same = float(dsame.min())
            else:
                d_same = float('inf')
            drop = None
            if neg_filter:
                if occ is not None and occ[i] >= OCC_THR:
                    drop = 'occ'
                elif trunc is not None and trunc[i] >= TRUNC_THR:
                    drop = 'trunc'
                elif near_b:
                    drop = 'boundary'
        rows.append(dict(
            center=(float(c[0]), float(c[1])), label=int(matched[i]),
            cls=int(prev_labels[i]), matched=bool(matched[i]), disp=disp,
            min_same_cls_dist=d_same, drop=drop, near_boundary=bool(near_b)))
    out.update(rows=rows, n_inrange=n_inrange)
    return out


def _quantiles(vals):
    vals = np.asarray([v for v in vals if np.isfinite(v)], dtype=np.float64)
    if len(vals) == 0:
        return None
    qs = {f'p{int(q*100)}': float(np.quantile(vals, q))
          for q in DISP_QUANTILES}
    qs.update(mean=float(vals.mean()), n=int(len(vals)))
    return qs


def _band_counts(vals, bands=GATE_BANDS):
    vals = np.asarray([v for v in vals if np.isfinite(v)], dtype=np.float64)
    out = {}
    for lo, hi in bands:
        out[f'{lo:g}-{hi:g}m'] = int(((vals >= lo) & (vals < hi)).sum())
    return out


def class_agg(rows, fn):
    return {name: fn([r for r in rows if r['cls'] == ci])
            for ci, name in enumerate(CLASS_NAMES)}


def summarize_rows(rows):
    """Per-class summary over build_target_rows rows."""
    def per(rows_c):
        pos = [r for r in rows_c if r['matched']]
        surv_neg = [r for r in rows_c if not r['matched'] and r['drop'] is None]
        dropped = [r for r in rows_c if not r['matched'] and r['drop']]
        nm = _quantiles([r['disp'] for r in pos]) or {}
        near = _band_counts([r['min_same_cls_dist'] for r in surv_neg])
        near_2_4 = sum(near[k] for k in ('2-3m', '3-4m'))
        return dict(
            n=int(len(rows_c)), n_pos=int(len(pos)),
            n_neg_survived=int(len(surv_neg)),
            n_neg_dropped_v2a=int(len(dropped)),
            drop_cause={k: int(sum(1 for r in dropped if r['drop'] == k)
                               ) for k in ('occ', 'trunc', 'boundary')},
            disp_matched=nm,
            neg_min_samecls_dist_bands=near,
            neg_nearmiss_2to4m=int(near_2_4),
            neg_nearmiss_frac=(near_2_4 / max(1, len(surv_neg))),
            n_near_boundary=int(sum(1 for r in rows_c if r['near_boundary'])),
        )
    return class_agg(rows, per)


# ---------------------------------------------------------------------------
# P-E ceiling
# ---------------------------------------------------------------------------

def collect_vals(wd):
    out = {}
    for f in sorted(glob.glob(os.path.join(wd, '*.log.json'))):
        for line in open(f):
            try:
                d = json.loads(line)
            except Exception:
                continue
            if d.get('mode') == 'val' and \
                    'pts_bbox/KITTI/Overall_3D_moderate' in d:
                ep = int(d['epoch'])
                out[ep] = {
                    k.split('/')[-1]: v for k, v in d.items()
                    if k.startswith('pts_bbox/KITTI/') and '_3D_' in k}
                out[ep]['_overall'] = d['pts_bbox/KITTI/Overall_3D_moderate']
    return out


def mode_ceiling(args):
    n3 = collect_vals(args.n3v4_wd)
    det = collect_vals(args.det_wd)
    readings = dict(schema='n3v4_forensics_ceiling_v1', probe='P-E ceiling',
                    overall_formula='mean(Ped_3D_mod_loose, Cyc_3D_mod_loose,'
                                    ' Car_3D_mod_strict, Truck_3D_mod_strict)',
                    per_epoch={})
    for ep in [int(e) for e in args.epochs.split(',')]:
        a, b = n3.get(ep), det.get(ep)
        assert a and b, f'missing val metrics ep{ep}'
        comp_a = (a['Pedestrian_3D_moderate_loose']
                  + a['Cyclist_3D_moderate_loose']
                  + a['Car_3D_moderate_strict']
                  + a['Truck_3D_moderate_strict']) / 4
        comp_b = (b['Pedestrian_3D_moderate_loose']
                  + b['Cyclist_3D_moderate_loose']
                  + b['Car_3D_moderate_strict']
                  + b['Truck_3D_moderate_strict']) / 4
        assert abs(comp_a - a['_overall']) < 5e-3 and \
            abs(comp_b - b['_overall']) < 5e-3, 'Overall formula mismatch'
        per_class_delta = {
            'Pedestrian_loose': a['Pedestrian_3D_moderate_loose']
            - b['Pedestrian_3D_moderate_loose'],
            'Cyclist_loose': a['Cyclist_3D_moderate_loose']
            - b['Cyclist_3D_moderate_loose'],
            'Car_strict': a['Car_3D_moderate_strict']
            - b['Car_3D_moderate_strict'],
            'Truck_strict': a['Truck_3D_moderate_strict']
            - b['Truck_3D_moderate_strict'],
        }
        # each class enters Overall with weight 1/4
        full = a['_overall'] + (
            (b['Cyclist_3D_moderate_loose'] - a['Cyclist_3D_moderate_loose'])
            + (b['Truck_3D_moderate_strict'] - a['Truck_3D_moderate_strict'])
        ) / 4
        half = a['_overall'] + (
            (b['Cyclist_3D_moderate_loose'] - a['Cyclist_3D_moderate_loose']
             ) / 2 + (b['Truck_3D_moderate_strict']
                      - a['Truck_3D_moderate_strict']) / 2) / 4
        readings['per_epoch'][ep] = dict(
            n3v4_overall=a['_overall'], det_overall=b['_overall'],
            n3v4_classes=a, det_classes=b,
            per_class_delta=per_class_delta,
            ceiling_full_parity_overall=full,
            ceiling_full_gain=full - a['_overall'],
            ceiling_half_overall=half,
            ceiling_half_gain=half - a['_overall'],
            note='full parity = Cyclist->det + Truck->det with Ped/Car '
                 'fixed; half = half of each class gap')
    # best-epoch pointers
    readings['n3v4_best'] = dict(
        ep=max(n3, key=lambda e: n3[e]['_overall']),
        overall=max(v['_overall'] for v in n3.values()))
    readings['det_best'] = dict(
        ep=max(det, key=lambda e: det[e]['_overall']),
        overall=max(v['_overall'] for v in det.values()))
    top3_n3 = sorted(n3.items(), key=lambda kv: (kv[1]['_overall'], kv[0]))[-3:]
    top3_det = sorted(det.items(), key=lambda kv: (kv[1]['_overall'], kv[0]))[-3:]
    readings['peak3'] = dict(
        n3v4=dict(mean=float(np.mean([v['_overall'] for _, v in top3_n3])),
                  epochs=[e for e, _ in top3_n3]),
        det=dict(mean=float(np.mean([v['_overall'] for _, v in top3_det])),
                 epochs=[e for e, _ in top3_det]))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(readings, open(args.out, 'w'), indent=2, sort_keys=True)
    print(json.dumps(readings, indent=2, sort_keys=True))


# ---------------------------------------------------------------------------
# P-A train census (CPU)
# ---------------------------------------------------------------------------

def mode_traincensus(args):
    root = args.snapshot_root
    if root not in sys.path:
        sys.path.insert(0, root)
    os.environ['PYTHONPATH'] = root + os.pathsep + os.environ.get(
        'PYTHONPATH', '')
    os.chdir(root)
    import training_old_version  # noqa: F401  (must precede mmdet3d)
    training_old_version.use_old_version()
    import torch
    torch.set_num_threads(4)
    from mmcv import Config
    from mmdet3d.datasets import build_dataset

    cfg = Config.fromfile(os.path.join(
        root, 'configs/r4det/'
              'TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_gpu6base_det'
              '_future_write_n3v3.py'))
    fw_cfg = cfg.model.temporal_fusion.future_write
    match_dist = float(fw_cfg.get('match_dist', 2.0))
    radar_zero_only = bool(fw_cfg.get('radar_zero_only', True))
    neg_filter = bool(fw_cfg.get('neg_filter', False))
    boundary_margin = float(fw_cfg.get('boundary_margin', 3.0))
    ds_cfg = dict(cfg.data.train.dataset) if isinstance(
        cfg.data.train, dict) and 'dataset' in cfg.data.train \
        else dict(cfg.data.train)
    for k in ('samples_per_gpu', 'workers_per_gpu', 'shuffle', 'sampler',
              'batch_sampler', 'pin_memory', 'persistent_workers',
              'prefetch_factor'):
        ds_cfg.pop(k, None)
    ds_cfg['ann_file'] = os.path.join(
        ds_cfg.get('data_root', 'data/TJ4D/'),
        f'TJ4D_infos_{args.split}.pkl')
    ds_cfg['test_mode'] = True  # infos/anns only; no aug path needed
    dataset = build_dataset(ds_cfg)
    infos = dataset.data_infos
    n = len(infos) if not args.max_pairs else min(len(infos) - 2,
                                                  args.max_pairs + 2)

    edges = {'recent': (1, 0), 'old': (2, 1)}  # name: (back, offset from cur)
    agg = {e: [] for e in edges}
    size_rows = []
    n_cont = {e: 0 for e in edges}
    n_disc = {e: 0 for e in edges}
    for i in range(2, n):
        idxs = {'recent': (i - 1, i), 'old': (i - 2, i - 1)}
        for name, (si, ti) in idxs.items():
            lo, hi = infos[si], infos[ti]
            if hi['image']['image_idx'] - lo['image']['image_idx'] != 1:
                n_disc[name] += 1
                continue
            n_cont[name] += 1
            a = dataset.get_ann_info(si)
            b = dataset.get_ann_info(ti)
            pb = a['gt_bboxes_3d'].tensor.numpy()
            pl = np.asarray(a['gt_labels_3d'], dtype=np.int64)
            cb = b['gt_bboxes_3d'].tensor.numpy()
            cl = np.asarray(b['gt_labels_3d'], dtype=np.int64)
            res = build_target_rows(
                pb, pl, cb, cl, occ=a['gt_occluded'],
                trunc=a['gt_truncated'], match_dist=match_dist,
                neg_filter=neg_filter, boundary_margin=boundary_margin)
            if res['rows']:
                agg[name].extend(res['rows'])
            if name == 'recent':
                for r_pb, r_pl in ((pb, pl),):
                    for k in range(len(r_pl)):
                        ci = int(r_pl[k])
                        if 0 <= ci < len(CLASS_NAMES):
                            size_rows.append(dict(
                                cls=ci, w=float(r_pb[k, 3]),
                                l=float(r_pb[k, 4]), h=float(r_pb[k, 5])))

    def size_stats(rows):
        out = {}
        for ci, name in enumerate(CLASS_NAMES):
            sel = [r for r in rows if r['cls'] == ci]
            if not sel:
                out[name] = None
                continue
            out[name] = dict(
                n=len(sel),
                w=_quantiles([r['w'] for r in sel]) or {},
                l=_quantiles([r['l'] for r in sel]) or {},
                h=_quantiles([r['h'] for r in sel]) or {},
                l_gt_2m_frac=float(np.mean([r['l'] > 2.0 for r in sel])),
                l_gt_4m_frac=float(np.mean([r['l'] > 4.0 for r in sel])))
        return out

    readings = dict(
        schema='n3v4_forensics_traincensus_v1', probe='P-A train census',
        split=args.split, n_frames=n,
        cfg=dict(match_dist=match_dist, radar_zero_only=radar_zero_only,
                 neg_filter=neg_filter, boundary_margin=boundary_margin),
        continuity_pairs=n_cont, discontinuity_pairs=n_disc,
        per_edge={name: dict(
            n_pairs=n_cont[name],
            per_class=summarize_rows(agg[name]),
            disp_bands_pos={c: _band_counts(
                [r['disp'] for r in agg[name]
                 if r['cls'] == ci and r['matched']])
                for ci, c in enumerate(CLASS_NAMES)},
        ) for name in edges},
        gt_size_stats=size_stats(size_rows),
        box_col_note='LiDARInstance3DBoxes columns (x,y,z,w,l,h,rot); '
                     'w/l/h = cols 3/4/5',
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(readings, open(args.out, 'w'), indent=2, sort_keys=True)
    slim = {e: {c: {k: v for k, v in d.items() if k != 'disp_bands_pos'}
                for c, d in readings['per_edge'][e]['per_class'].items()}
            for e in readings['per_edge']}
    print(json.dumps(slim, indent=1)[:4000])


# ---------------------------------------------------------------------------
# P-A val side + P-B + P-C (capture analysis)
# ---------------------------------------------------------------------------

def edge_indices(name, num_frames):
    if num_frames == 3:
        return {'old': (0, 1), 'recent': (1, 2)}[name]
    return {'old': None, 'recent': (0, 1)}[name]


def analyze_capture(payload, flags_map, tag):
    np_ = np
    per_edge_rows = {'old': [], 'recent': []}
    auc_rows = {'old': [], 'recent': []}   # (label, logit, cls)
    bce_rows = {'old': [], 'recent': []}   # (label, raw_bce_posweighted, cls)
    logit_health = {'old': [], 'recent': []}
    n_align_bad = 0
    n_batches_used = 0
    n_flags_unknown_samples = 0
    flags_src = 'payload' if flags_map is not None else 'none'
    for rec in payload['records']:
        metas_list = rec.get('edge_meta') or []
        if not metas_list:
            continue
        metas = metas_list[-1]
        frames = rec['fw_frames'][-1] if rec.get('fw_frames') else None
        fw_labels = rec['fw_labels'][-1] if rec.get('fw_labels') else None
        fw_valid = rec['fw_valid'][-1] if rec.get('fw_valid') else None
        logits_arrs = rec.get('logits') or []
        logits_edges = list(rec.get('logits_edge') or [])
        if frames is None or fw_labels is None or fw_valid is None:
            continue
        num_frames = len(frames)
        logits_by_edge = {}
        if logits_arrs and len(logits_arrs) == len(logits_edges):
            for name, arr in zip(logits_edges, logits_arrs):
                logits_by_edge.setdefault(str(name), []).append(arr)
        batch_ok = True
        for meta in metas:
            name = meta['name']
            src, tgt = edge_indices(name, num_frames)
            if src is None:
                batch_ok = False
                break
            lg = logits_by_edge.get(name) or []
            lg = np_.concatenate(lg, 0) if lg else None
            if lg is not None and len(lg) != len(meta['centers']):
                batch_ok = False
                break
        if not batch_ok:
            continue
        n_batches_used += 1
        for meta in metas:
            name = meta['name']
            src, tgt = edge_indices(name, num_frames)
            lg = logits_by_edge.get(name) or []
            lg = np_.concatenate(lg, 0) if lg else None
            m_ids_all = np_.asarray(meta['sample_ids']).astype(int)
            m_c_all = np_.asarray(meta['centers'], dtype=np.float64)
            m_l_all = np_.asarray(meta['labels'], dtype=np.float64)

            def meta_subset(m_c, r_c):
                """meta rows must be a sub-multiset of repro rows (v2a
                drops only remove negatives; flags-unresolvable samples
                reproduce a superset)."""
                used = set()
                for mc in m_c:
                    hit = next((k for k in range(len(r_c))
                                if k not in used and
                                abs(r_c[k][0] - mc[0]) < 1e-3 and
                                abs(r_c[k][1] - mc[1]) < 1e-3), None)
                    if hit is None:
                        return False
                    used.add(hit)
                return True

            all_rows = []
            for s in range(len(frames[src])):
                if not (fw_valid[src][s] and fw_valid[tgt][s]):
                    continue
                pb = np_.asarray(frames[src][s], dtype=np.float64)
                pl = np_.asarray(fw_labels[src][s]).astype(np.int64)
                cb = np_.asarray(frames[tgt][s], dtype=np.float64)
                cl = np_.asarray(fw_labels[tgt][s]).astype(np.int64)
                occ = trunc = None
                if flags_map is not None:
                    fl = flags_map.get(str(rec['image_idxs'][s][src]))
                    if fl is not None:
                        names_a = np_.asarray(fl['names'])
                        nd = names_a != 'DontCare'
                        occ_a = np_.asarray(fl['occluded'])[nd]
                        trn_a = np_.asarray(fl['truncated'])[nd]
                        if len(occ_a) == len(pl) and len(trn_a) == len(pl):
                            occ, trunc = occ_a, trn_a
                        else:
                            n_flags_unknown_samples += 1
                    else:
                        n_flags_unknown_samples += 1
                res = build_target_rows(
                    pb, pl, cb, cl, occ=occ, trunc=trunc,
                    neg_filter=True)
                rows = res['rows'] or []
                # validation vs captured meta (centers + labels), per sample
                m_c = m_c_all[m_ids_all == s]
                m_l = m_l_all[m_ids_all == s]
                r_c = np_.asarray([r['center'] for r in rows]) \
                    if rows else np_.zeros((0, 2))
                r_l = np_.asarray([r['label'] for r in rows],
                                  dtype=np.float64)
                if len(m_c) == len(rows):
                    if len(rows) and not (
                            np_.allclose(r_c, m_c, atol=1e-3)
                            and np_.allclose(r_l, m_l)):
                        n_align_bad += 1
                elif len(m_c) < len(rows):
                    # flags-unresolvable sample: repro is a superset
                    if not meta_subset(m_c, r_c):
                        n_align_bad += 1
                else:
                    n_align_bad += 1
                all_rows.extend(rows)
            per_edge_rows[name].extend(all_rows)
            # call-level loss reproduction (training rule: pos_weight is
            # computed per CALL over the whole edge target, and a call
            # without both classes contributes zero)
            if lg is not None and len(lg) == len(all_rows) and all_rows:
                labels = np_.asarray([r['label'] for r in all_rows])
                cls = np_.asarray([r['cls'] for r in all_rows])
                z = np_.asarray(lg, dtype=np.float64)
                pos = labels > 0.5
                n_pos, n_neg = int(pos.sum()), int((~pos).sum())
                for k in range(len(all_rows)):
                    auc_rows[name].append(
                        (int(labels[k]), float(z[k]), int(cls[k])))
                if n_pos and n_neg:
                    pw = float(np.clip(n_neg / max(n_pos, 1), 0.1, 10.0))
                    # BCEWithLogits(pos_weight=pw): positives pw*softplus(-z),
                    # negatives softplus(z)
                    raw = np_.where(pos, pw, 1.0) * np_.logaddexp(
                        0, np_.where(pos, -z, z))
                    for k in range(len(all_rows)):
                        bce_rows[name].append(
                            (int(labels[k]), float(raw[k]), int(cls[k])))
                    logit_health[name].append(
                        dict(n=len(all_rows), n_pos=n_pos, n_neg=n_neg,
                             pos_weight=pw, logit_std=float(z.std())))
    # aggregates
    out = dict(schema='n3v4_forensics_classanalyze_v1', tag=tag,
               ckpt=payload.get('ckpt'), n_batches_used=n_batches_used,
               alignment_bad=int(n_align_bad),
               flags_unknown_samples=int(n_flags_unknown_samples),
               flags_src=flags_src,
               per_edge={}, pb={}, pc={})
    for name in ('old', 'recent'):
        rows = per_edge_rows[name]
        if not rows:
            continue
        out['per_edge'][name] = dict(
            per_class=summarize_rows(rows),
            disp_bands_pos={c: _band_counts(
                [r['disp'] for r in rows
                 if r['cls'] == ci and r['matched']])
                for ci, c in enumerate(CLASS_NAMES)})
        # P-B per-class AUC
        from sklearn.metrics import roc_auc_score

        def auc(lst):
            if len(lst) < 2:
                return None
            y = np_.asarray([x[0] for x in lst])
            s = np_.asarray([x[1] for x in lst])
            if y.min() == y.max():
                return None
            return float(roc_auc_score(y, s))

        out['pb'][name] = dict(
            auc_overall=auc(auc_rows[name]),
            auc_per_class={
                c: auc([x for x in auc_rows[name] if x[2] == ci])
                for ci, c in enumerate(CLASS_NAMES)},
            n_per_class={c: int(sum(1 for x in auc_rows[name]
                                    if x[2] == ci))
                         for ci, c in enumerate(CLASS_NAMES)},
            n_pos_per_class={c: int(sum(1 for x in auc_rows[name]
                                        if x[2] == ci and x[0] == 1))
                             for ci, c in enumerate(CLASS_NAMES)})
        # P-C per-class BCE contribution (training pos_weight rule, per call)
        # bce_rows entries were appended per call with that call's pos_weight
        # already folded into raw; recompute shares against call totals.
        total = sum(x[1] for x in bce_rows[name])
        out['pc'][name] = dict(
            total_posweighted_bce_sum=float(total),
            per_class_bce_share={
                c: float(sum(x[1] for x in bce_rows[name]
                             if x[2] == ci) / total)
                if total > 0 else None
                for ci, c in enumerate(CLASS_NAMES)},
            per_class_bce_mean={
                c: (lambda lst: float(np_.mean([x[1] for x in lst]))
                    if lst else None)(
                    [x for x in bce_rows[name] if x[2] == ci])
                for ci, c in enumerate(CLASS_NAMES)},
            n_calls=len(logit_health[name]),
            logit_std_mean=(float(np_.mean([h['logit_std']
                                            for h in logit_health[name]]))
                            if logit_health[name] else None),
            pos_weight_mean=(float(np_.mean([h['pos_weight']
                                             for h in logit_health[name]]))
                             if logit_health[name] else None))
    return out


def mode_classanalyze(args):
    import torch
    torch.set_num_threads(4)
    readings = dict(schema='n3v4_forensics_classanalyze_set_v1', arms=[])
    for spec in args.captures:
        tag, path = (spec.split(':', 1) if ':' in spec
                     and not os.path.exists(spec)
                     else (os.path.splitext(os.path.basename(spec))[0], spec))
        payload = torch.load(path, map_location='cpu')
        flags_map = payload.get('flags_map')
        r = analyze_capture(payload, flags_map, tag)
        readings['arms'].append(r)
        out_p = os.path.splitext(args.out)[0] + f'_{tag}.json'
        json.dump(r, open(out_p, 'w'), indent=2, sort_keys=True)
        print(f'== {tag}: align_bad={r["alignment_bad"]} '
              f'batches={r["n_batches_used"]}')
        for name in ('old', 'recent'):
            if name not in r['per_edge']:
                continue
            pc = r['per_edge'][name]['per_class']
            print(f' [{name}]', json.dumps(
                {c: dict(n=pc[c]['n'], pos=pc[c]['n_pos'],
                         neg_s=pc[c]['n_neg_survived'],
                         drop=pc[c]['n_neg_dropped_v2a'],
                         nearmiss=pc[c]['neg_nearmiss_2to4m'])
                 for c in CLASS_NAMES}))
            pb = r['pb'][name]
            print(f'   AUC overall={pb["auc_overall"]} per_class='
                  f'{pb["auc_per_class"]}')
            print(f'   P-C share={r["pc"][name]["per_class_bce_share"]}')
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(readings, open(args.out, 'w'), indent=2, sort_keys=True)


if __name__ == '__main__':
    a = parse_args()
    {'ceiling': mode_ceiling, 'traincensus': mode_traincensus,
     'classanalyze': mode_classanalyze}[a.mode](a)
