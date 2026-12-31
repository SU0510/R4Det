#!/usr/bin/env python3
"""D1 motion-magnitude learnability probe (fw v2 component D1 gate, P3).

Question (docs/fw_v2_design_20261210.md section 3 component D1): can the
RSSM state rows sampled at an object's t-1 center classify the object's
DISPLACEMENT MAGNITUDE (static vs moving tercile)?  The v2 D1 writer would
supervise exactly this label (3-bin motion magnitude from the matched-pair
displacement); it is only worth training if the states already carry
motion information BEYOND coarse correlates.

Data: the h2 ep18 existence-AUC capture (probe_h2_auc_20261208.py, 600
val batches) -- rows (h+z, 512-d) with per-edge target meta (centers /
labels / sample_ids) plus the per-frame GT boxes (fw_frames) needed to
compute displacement.

Row assembly per edge:
  * edge rows are aligned with the LAST edge_meta block of the same
    record (build order e2 then e1 for N=3; rows_edge tags order the
    sample calls); row i <-> meta row i (same target tensor ordering);
  * source-frame GT boxes come from fw_frames at the edge's source index
    (e1: frame 1 of 3 / frame 0 of 2; e2: frame 0 of 3); each row's class
    = class of the nearest source-frame GT to the row center (dist
    < 1.0 m gate, else row dropped);
  * displacement label: match the row center to the TARGET-frame GT
    (nearest, dist < match_dist 2.0) -- by construction positives match;
    displacement = ||matched target center - source center||.  Rows with
    existence label != 1 are dropped (D1 supervises matched pairs only);
  * motion bin: per-class terciles of displacement; binary task =
    top-tercile (moving, y=1) vs bottom-tercile (static, y=0), middle
    dropped (standard tercile contrast, largest separation).

Readings (frozen gates, scale-invariant):
  * rows-AUC: logistic (standardized, 70/30 split seed 0) on the 512-d
    state rows; per class and pooled; E1 and E2 reported separately;
  * base-AUC: class one-hot + normalized source center (x, y) -- the
    "coarse correlate" control (motion is class- and location-correlated);
  * delta = rows-AUC - base-AUC.  GATE: D1 GO iff pooled delta >= +0.02
    AND pooled rows-AUC >= 0.60 (else D1 NO-GO -> v2 = A+B unchanged);
  * permutation control: 5 label shuffles, AUC must fall to ~0.5;
  * combined rows+base vs base reports the incremental state information.

Usage:
  OMP_NUM_THREADS<=4 python tools/analyze_d1_motion_bins_20261209.py \
    --capture <h2_auc_ep18_capture.pt> --readings-out <json>
"""
import argparse
import json
import os

import numpy as np

MATCH_DIST = 2.0
CLASS_GATE_DIST = 1.0
CLASS_NAMES = ('Pedestrian', 'Cyclist', 'Car', 'Truck')


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--capture', required=True)
    p.add_argument('--readings-out', required=True)
    p.add_argument('--tercile', type=float, default=1.0 / 3.0)
    p.add_argument('--max-rows-per-edge', type=int, default=200000,
                   help='subsample cap for the logistic fits (memory)')
    return p.parse_args()


def source_index(edge_name, n_frames):
    if edge_name == 'e1':
        return n_frames - 2
    if edge_name == 'e2':
        return 0
    return None


def nearest(centers, query, max_dist):
    """Nearest center index within max_dist, or -1."""
    if len(centers) == 0:
        return -1
    d = np.linalg.norm(centers[:, :2] - query[None, :2], axis=1)
    i = int(np.argmin(d))
    return i if d[i] <= max_dist else -1


def centers_of_frame(frame, frame_lab=None):
    """frame = list over batch samples of (n_gt, >=7) box arrays.
    Returns (centers (n,2), cls (n,)) with cls = label col 0 (class id)."""
    pts, cls = [], []
    for si, b in enumerate(frame):
        a = np.asarray(b, dtype=np.float32)
        if a.ndim != 2 or a.shape[0] == 0:
            continue
        pts.append(a[:, :2])
        la = np.asarray(frame_lab[si]) if frame_lab is not None else None
        if la is not None and la.shape[0] == a.shape[0]:
            vals = la if la.ndim == 1 else \
                (la[:, 0] if la.ndim == 2 and la.shape[1] > 0 else None)
            cls.append(vals.astype(np.int64) if vals is not None
                       else np.zeros(a.shape[0], np.int64))
        else:
            cls.append(np.zeros(a.shape[0], np.int64))
    if not pts:
        return np.zeros((0, 2), np.float32), np.zeros(0, np.int64)
    return np.concatenate(pts, 0), np.concatenate(cls, 0)


def build_tables(payload):
    """Per-edge rows: dict(edge -> list of (row, cls, disp, center, pc))."""
    tables = {'e1': [], 'e2': []}
    stats = dict(records=0, rows_seen=0, rows_pos=0, no_match=0,
                 class_unresolved=0)
    for rec in payload['records']:
        stats['records'] += 1
        ff = rec.get('fw_frames') or []
        fll = rec.get('fw_labels') or []
        if not ff:
            continue
        frames = ff[-1]  # last build call: list over frames of box lists
        frame_labels = fll[-1] if fll and len(fll) == len(ff) and \
            len(fll[-1]) == len(frames) else None
        n_frames = len(frames)
        metas = (rec.get('edge_meta') or [None])[-1]
        if not metas:
            continue
        meta_by_name = {m['name']: m for m in metas}
        rows_list = rec.get('rows') or []
        tags = rec.get('rows_edge') or []
        centers_list = rec.get('centers_hook') or []
        pc = None
        if rec.get('pc_range') is not None:
            pc = np.asarray(rec['pc_range']).reshape(-1)
        # group sample calls by edge (call order == edge processing order)
        for ci, tag in enumerate(tags):
            meta = meta_by_name.get(tag)
            if meta is None or ci >= len(rows_list) or tag not in tables:
                continue
            rows = np.asarray(rows_list[ci], dtype=np.float32)
            hook_centers = np.asarray(centers_list[ci], dtype=np.float32) \
                if ci < len(centers_list) else None
            src_i = source_index(tag, n_frames)
            tgt_i = n_frames - 1
            if src_i is None or src_i >= n_frames or rows.shape[0] == 0:
                continue
            src_centers, src_cls_all = centers_of_frame(
                frames[src_i],
                frame_labels[src_i] if frame_labels is not None else None)
            tgt_centers, _ = centers_of_frame(frames[tgt_i])
            if len(src_cls_all) != len(src_centers):
                continue
            centers = np.asarray(meta['centers'], dtype=np.float32)
            labels = np.asarray(meta['labels']).reshape(-1)
            if hook_centers is not None and \
                    hook_centers.shape[0] == rows.shape[0]:
                centers = hook_centers
            if centers.shape[0] != rows.shape[0]:
                continue
            for ri in range(rows.shape[0]):
                stats['rows_seen'] += 1
                ctr = centers[ri]
                si = nearest(src_centers, ctr, CLASS_GATE_DIST)
                if si < 0:
                    stats['class_unresolved'] += 1
                    continue
                cls = int(src_cls_all[si])
                if labels[ri] < 0.5:
                    continue  # D1 supervises matched pairs only
                ti = nearest(tgt_centers, ctr, MATCH_DIST)
                if ti < 0:
                    stats['no_match'] += 1
                    continue
                disp = float(np.linalg.norm(
                    tgt_centers[ti][:2] - ctr[:2]))
                tables[tag].append((rows[ri], cls, disp, ctr, pc))
                stats['rows_pos'] += 1
    return tables, stats


def centers_centers_guard(lst):
    return lst


def tercile_task(disp, cls, q):
    """Per-class tercile contrast: y=1 top-q, y=0 bottom-q, middle dropped.
    Returns (y, cls_kept, keep_mask)."""
    y = np.full(len(disp), -1, dtype=np.int64)
    for c in np.unique(cls):
        m = cls == c
        d_c = disp[m]
        hi, lo = np.quantile(d_c, 1 - q), np.quantile(d_c, q)
        idx = np.where(m)[0]
        y[idx[d_c >= hi]] = 1
        y[idx[d_c <= lo]] = 0
    keep = y >= 0
    return y[keep], cls[keep], keep


def logistic_auc(X, y, seed=0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler
    if len(y) < 40 or len(np.unique(y)) < 2:
        return None, 0
    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=0.3, random_state=seed,
                              stratify=y)
    sc = StandardScaler().fit(X[tr])
    clf = LogisticRegression(max_iter=2000, C=1.0)
    clf.fit(sc.transform(X[tr]), y[tr])
    s = clf.decision_function(sc.transform(X[te]))
    return float(roc_auc_score(y[te], s)), len(te)


def base_features(cls, ctr, pc):
    feats = [np.eye(4, dtype=np.float32)[cls]]
    if pc is not None and len(pc) >= 4:
        x_min, y_min, x_max, y_max = pc[0], pc[1], pc[3], pc[4]
        nx = (ctr[:, 1] - y_min) / max(y_max - y_min, 1e-6)
        ny = (ctr[:, 0] - x_min) / max(x_max - x_min, 1e-6)
        feats.append(np.stack([nx, ny], 1).astype(np.float32))
    else:
        feats.append(ctr[:, :2].astype(np.float32))
    return np.concatenate(feats, 1)


def main():
    args = parse_args()
    import torch
    payload = torch.load(args.capture, map_location='cpu')
    tables, stats = build_tables(payload)
    readings = dict(
        schema='d1_motion_bins_readings_v1', capture=args.capture,
        tercile=args.tercile, assembly=stats, edges={})
    for tag, rows in tables.items():
        entry = dict(n_pos_rows=len(rows))
        if len(rows) < 100:
            entry['skipped'] = 'insufficient matched rows'
            readings['edges'][tag] = entry
            continue
        feats = np.stack([r[0] for r in rows], 0)
        cls = np.asarray([r[1] for r in rows])
        disp = np.asarray([r[2] for r in rows])
        ctr = np.stack([r[3] for r in rows], 0)
        pc = rows[0][4]
        y, cls_k, keep_m = tercile_task(disp, cls, args.tercile)
        disp_k = disp[keep_m]
        ctr_k = ctr[keep_m]
        entry['n_task'] = int(len(y))
        entry['n_moving'] = int((y == 1).sum())
        entry['disp_p50'] = float(np.median(disp_k))
        entry['disp_p90'] = float(np.percentile(disp_k, 90))
        # cap rows for the fits
        if len(y) > args.max_rows_per_edge:
            rng = np.random.RandomState(0)
            sel = rng.choice(len(y), args.max_rows_per_edge, replace=False)
        else:
            sel = np.arange(len(y))
        y_s, cls_s = y[sel], cls_k[sel]
        X_rows = feats[sel]
        X_base = base_features(cls_s, ctr_k[sel], pc)
        X_comb = np.concatenate([X_rows, X_base], 1)
        auc_rows, n_te = logistic_auc(X_rows, y_s)
        auc_base, _ = logistic_auc(X_base, y_s)
        auc_comb, _ = logistic_auc(X_comb, y_s)
        # permutation control on the rows fit
        perm = []
        rng = np.random.RandomState(0)
        for _ in range(5):
            y_p = rng.permutation(y_s)
            a, _ = logistic_auc(X_rows, y_p)
            if a is not None:
                perm.append(a)
        entry.update(
            auc_rows=auc_rows, auc_base=auc_base, auc_combined=auc_comb,
            delta=(auc_rows - auc_base if auc_rows is not None and
                   auc_base is not None else None),
            n_test=n_te,
            perm_auc_mean=float(np.mean(perm)) if perm else None,
            per_class={CLASS_NAMES[c]: dict(
                n=int((cls_k == c).sum()),
                disp_p50=float(np.median(disp_k[cls_k == c])))
                for c in np.unique(cls_k)})
        readings['edges'][tag] = entry
    # frozen gate on E1 (primary; E2 reported)
    e1 = readings['edges'].get('e1', {})
    gate = None
    if e1.get('delta') is not None:
        gate = dict(
            delta=e1['delta'], auc_rows=e1['auc_rows'],
            verdict='GO' if (e1['delta'] >= 0.02 and
                             e1['auc_rows'] >= 0.60) else 'NO-GO')
    readings['gate_e1'] = gate
    os.makedirs(os.path.dirname(os.path.abspath(args.readings_out)),
                exist_ok=True)
    with open(args.readings_out, 'w') as fh:
        json.dump(readings, fh, indent=2, sort_keys=True)
    print('[d1]', json.dumps(dict(
        assembly=stats,
        edges={k: {kk: vv for kk, vv in v.items()
                   if kk in ('n_task', 'auc_rows', 'auc_base', 'delta',
                             'perm_auc_mean')}
               for k, v in readings['edges'].items()},
        gate=gate), sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
