#!/usr/bin/env python
"""Existence-triage probe (2026-11-27): frozen linear readout, AUC gates.

Pre-registered protocol: docs/evidence/existence_triage_probe_20261127/PROTOCOL.md
(section 5 gates are copied verbatim below and evaluated on OOF AUC).

  A PASS: radar=0 persistent subset, AUC(hz+f_cur) - pos_rate >= +0.05
          AND AUC(hz+f_cur) - AUC(f_cur-only) >= +0.03
  B PASS: moving-target subset, AUC(hz+f_cur) - AUC(f_cur-only) >= +0.03
          AND AUC(hz-only) >= 0.60
  Decision: A only -> variant A prep; B only -> variant B; both -> larger
  hz+f_cur - f_cur_only increment (if diff < 0.02 take B); neither -> close.

Reads labels_cache.npz + triage_dump.npz, writes result.json + report.md.
CPU-only:

  CUDA_VISIBLE_DEVICES= python probe_readout_20261127.py \
    --labels labels_cache.npz --dump triage_dump.npz --out-dir <this dir>
"""
import argparse
import json
import os

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CLASS_NAMES = ['Pedestrian', 'Cyclist', 'Car', 'Truck']
PC_RANGE = (0.0, -39.68, 69.12, 39.68)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--labels', required=True)
    p.add_argument('--dump', required=True)
    p.add_argument('--out-dir', required=True)
    return p.parse_args()


def oof_scores(X, y, groups, kind, seed=0):
    """Out-of-fold scores. kind: 'lin' (C=0.05), 'lin1' (C=1.0), 'hgb'."""
    oof = np.full(len(y), np.nan)
    gkf = GroupKFold(n_splits=5)
    for tr, te in gkf.split(X, y, groups):
        if kind == 'hgb':
            clf = HistGradientBoostingClassifier(
                max_iter=200, max_leaf_nodes=15, random_state=seed)
        else:
            C = 0.05 if kind == 'lin' else 1.0
            clf = make_pipeline(
                StandardScaler(),
                LogisticRegression(C=C, solver='lbfgs', max_iter=2000))
        clf.fit(X[tr], y[tr])
        oof[te] = clf.predict_proba(X[te])[:, 1]
    assert not np.isnan(oof).any()
    return oof


def feat_matrix(dump, rows, which, cls_of_rows):
    """Rows: index array into dump rows; cls_of_rows: per-row class (bneg rows
    inherit their source positive's class).  Returns (N, D) float32 with a
    4-dim class one-hot appended."""
    cls = cls_of_rows
    onehot = np.zeros((len(rows), 4), np.float32)
    ok = cls >= 0
    onehot[ok, cls[ok]] = 1.0
    if which == 'f_cur':
        base = dump['feat'][rows].astype(np.float32)
    elif which == 'hz':
        base = np.concatenate([dump['h_cur'][rows].astype(np.float32),
                               dump['z_cur'][rows].astype(np.float32)], 1)
    elif which == 'hzf':
        base = np.concatenate([dump['h_cur'][rows].astype(np.float32),
                               dump['z_cur'][rows].astype(np.float32),
                               dump['feat'][rows].astype(np.float32)], 1)
    elif which == 'geom':
        c = dump['center'][rows].astype(np.float32)
        x_n = (c[:, 0] - PC_RANGE[0]) / (PC_RANGE[2] - PC_RANGE[0])
        y_n = (c[:, 1] - PC_RANGE[1]) / (PC_RANGE[3] - PC_RANGE[1])
        r = np.linalg.norm(c, axis=1, keepdims=True)
        base = np.concatenate([x_n[:, None], y_n[:, None], r], 1)
    else:
        raise ValueError(which)
    return np.concatenate([base, onehot], 1)


def evaluate(y, groups, tag):
    """All readouts on one candidate set; returns dict of AUCs + OOF scores."""
    res = {'tag': tag, 'n': int(len(y)), 'n_pos': int(y.sum()),
           'pos_rate': float(y.mean())}
    sets = ['f_cur', 'hz', 'hzf', 'geom']
    outs = {}
    for s in sets:
        X = feat_matrix_cache[s]
        oof = oof_scores(X, y, groups, 'lin')
        outs[s] = oof
        res['auc_%s_lin' % s] = float(roc_auc_score(y, oof))
    for s in ['f_cur', 'hz', 'hzf']:
        res['auc_%s_lin1' % s] = float(
            roc_auc_score(y, oof_scores(feat_matrix_cache[s], y, groups,
                                        'lin1')))
        res['auc_%s_hgb' % s] = float(
            roc_auc_score(y, oof_scores(feat_matrix_cache[s], y, groups,
                                        'hgb')))
    res['auc_const'] = 0.5
    # per-class OOF AUC within class (bneg negatives carry their source
    # positive's class, so class-conditional pools are well-defined)
    percls = {}
    for c, name in enumerate(CLASS_NAMES):
        m = cls_cache == c
        if y[m].sum() > 0 and (1 - y[m]).sum() > 0:
            percls[name] = float(roc_auc_score(y[m], outs['hzf'][m]))
    res['auc_hzf_per_class'] = percls
    return res, outs


def gate_a(res):
    d_base = res['auc_hzf_lin'] - res['pos_rate']
    d_feat = res['auc_hzf_lin'] - res['auc_f_cur_lin']
    return (d_base >= 0.05 and d_feat >= 0.03), d_base, d_feat


def gate_b(res):
    d_feat = res['auc_hzf_lin'] - res['auc_f_cur_lin']
    hz_only = res['auc_hz_lin']
    return (d_feat >= 0.03 and hz_only >= 0.60), d_feat, hz_only


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    labels = np.load(args.labels)
    dump = np.load(args.dump, allow_pickle=False)

    fid = dump['frame_id']
    role = dump['role']
    gidx = dump['gt_index']
    global cls_cache
    cls_cache = dump['cls']

    # ---------------- A arm: radar=0 persistent subset ----------------------
    m_prev = role == 1
    key_prev = fid[m_prev].astype(np.int64) * 1000000 + gidx[m_prev]
    a_key = labels['a_frame'] * 1000000 + labels['a_gtidx']
    lut = {int(k): int(v) for k, v in zip(a_key, labels['a_match'])}
    assert all(int(k) in lut for k in key_prev), 'A rows missing in labels'
    a_match = np.array([lut[int(k)] for k in key_prev], np.int64)
    radar_prev = dump['radar'][m_prev]
    rows_a = np.where(m_prev)[0][radar_prev == 0]
    y_a = a_match[radar_prev == 0].astype(np.int64)
    groups_a = fid[rows_a]

    global feat_matrix_cache
    cls_a = dump['cls'][rows_a]
    feat_matrix_cache = {s: feat_matrix(dump, rows_a, s, cls_a)
                         for s in ['f_cur', 'hz', 'hzf', 'geom']}
    cls_cache = cls_a
    res_a, _ = evaluate(y_a, groups_a, 'A_persistent_radar0')
    ok_a, d_base_a, d_feat_a = gate_a(res_a)
    res_a.update(gate_pass=bool(ok_a), gate_margin_baseline=float(d_base_a),
                 gate_margin_feature=float(d_feat_a))

    # ---------------- B arm: moving positives vs bneg ----------------------
    m_next = role == 2
    key_next = fid[m_next].astype(np.int64) * 1000000 + gidx[m_next]
    b_key = labels['b_frame'] * 1000000 + labels['b_gtidx']
    lut_b = {int(k): int(v) for k, v in zip(b_key, labels['b_moving'])}
    assert all(int(k) in lut_b for k in key_next), 'B rows missing in labels'
    mov = np.array([lut_b[int(k)] for k in key_next], np.int64)
    rows_pos = np.where(m_next)[0][mov == 1]
    rows_neg = np.where(role == 3)[0]
    # bneg sanity: >= 3.0 m from every GT centre of its frame and frame+1
    gt_box = labels['gt_box'].reshape(-1, 7)
    gt_off = labels['gt_off']
    # frame ids are dataset positions (0..N-1), same index space as labels
    n_bad_neg = 0
    keep_neg = []
    for r in rows_neg:
        f = int(fid[r])
        c = dump['center'][r]
        idx = f
        lo, hi = gt_off[idx], gt_off[idx + 1]
        d2min = np.linalg.norm(gt_box[lo:hi, :2] - c, axis=1).min() \
            if hi > lo else 1e9
        lo2, hi2 = gt_off[idx + 1], gt_off[idx + 2]
        if hi2 > lo2:
            d2min = min(d2min, np.linalg.norm(
                gt_box[lo2:hi2, :2] - c, axis=1).min())
        if d2min < 3.0:
            n_bad_neg += 1
        else:
            keep_neg.append(r)
    if n_bad_neg:
        print('WARNING: %d bneg rows violate 3 m rejection; dropped' %
              n_bad_neg)
    rows_neg = np.asarray(keep_neg, np.int64)
    # bneg rows inherit their source positive's class (class-conditional
    # negatives); the source positive is GT[bneg_src] of frame f+1
    gt_lab = labels['gt_lab']
    cls_bneg = np.empty(len(rows_neg), np.int64)
    for k, r in enumerate(rows_neg):
        f = int(fid[r])
        cls_bneg[k] = gt_lab[gt_off[f + 1] + int(gidx[r])]
    rows_b = np.concatenate([rows_pos, rows_neg])
    y_b = np.concatenate([np.ones(len(rows_pos), np.int64),
                          np.zeros(len(rows_neg), np.int64)])
    groups_b = fid[rows_b]

    cls_b = np.concatenate([dump['cls'][rows_pos], cls_bneg])
    feat_matrix_cache = {s: feat_matrix(dump, rows_b, s, cls_b)
                         for s in ['f_cur', 'hz', 'hzf', 'geom']}
    cls_cache = cls_b
    res_b, _ = evaluate(y_b, groups_b, 'B_moving_anticipation')
    ok_b, d_feat_b, hz_only_b = gate_b(res_b)
    res_b.update(gate_pass=bool(ok_b), gate_margin_feature=float(d_feat_b),
                 auc_hz_only=float(hz_only_b),
                 n_bneg_violations=int(n_bad_neg))

    # ------- B sensitivity (non-gating): distribution-matched negatives ----
    # role=4 rows: donor moving-positive locations from other frame pairs,
    # rejected >= 3 m from GT of the feature frame pair; positives identical
    # to the preregistered B positives.  Spatial distribution is matched by
    # construction, so geometry cannot separate; only temporal evidence can.
    rows_neg2_all = np.where(role == 4)[0]
    cls_neg2 = dump['cls'][rows_neg2_all]
    rows_neg2 = rows_neg2_all[cls_neg2 >= 0]
    rows_pos2 = rows_pos[dump['cls'][rows_pos] >= 0]
    rows_b2 = np.concatenate([rows_pos2, rows_neg2])
    y_b2 = np.concatenate([np.ones(len(rows_pos2), np.int64),
                           np.zeros(len(rows_neg2), np.int64)])
    groups_b2 = fid[rows_b2]
    cls_b2 = dump['cls'][rows_b2]
    feat_matrix_cache = {s: feat_matrix(dump, rows_b2, s, cls_b2)
                         for s in ['f_cur', 'hz', 'hzf', 'geom']}
    cls_cache = cls_b2
    res_b2, _ = evaluate(y_b2, groups_b2, 'B_moving_vs_matched_empty')
    d_feat_b2 = res_b2['auc_hzf_lin'] - res_b2['auc_f_cur_lin']
    res_b2.update(gate_margin_feature=float(d_feat_b2),
                  auc_hz_only=res_b2['auc_hz_lin'])

    # ---------------- decision ----------------------------------------------
    if ok_a and not ok_b:
        decision = 'A_ONLY: variant A (persistence-existence 18e prep)'
    elif ok_b and not ok_a:
        decision = 'B_ONLY: variant B (anticipation 18e prep)'
    elif ok_a and ok_b:
        if abs(d_feat_a - d_feat_b) < 0.02:
            decision = 'BOTH_TIE: take B (no persistence shortcut)'
        else:
            decision = ('BOTH: take %s (larger hz+f_cur - f_cur-only '
                        'increment)' % ('A' if d_feat_a > d_feat_b else 'B'))
    else:
        decision = 'NEITHER: close the existence line entirely'

    result = dict(
        protocol='docs/evidence/existence_triage_probe_20261127/PROTOCOL.md',
        checkpoint='/data/lurui/work_dirs/sgcb_laca_sgcb_12e_gpu4_20261105/'
                   'epoch_16.pth',
        dump=os.path.abspath(args.dump),
        n_frames=int(len(np.unique(fid))),
        arm_A=res_a, arm_B=res_b, arm_B_sens=res_b2,
        decision=decision,
    )
    with open(os.path.join(args.out_dir, 'result.json'), 'w') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps(result, indent=2, ensure_ascii=False)[:4000])

    # ---------------- report -------------------------------------------------
    def fmt(res):
        return ('| AUC f_cur-only | AUC hz-only | AUC hz+f_cur | geom | '
                'pos_rate | n (pos) |\n'
                '|---:|---:|---:|---:|---:|---:|\n'
                '| %.4f | %.4f | **%.4f** | %.4f | %.4f | %d (%d) |' % (
                    res['auc_f_cur_lin'], res['auc_hz_lin'],
                    res['auc_hzf_lin'], res['auc_geom_lin'],
                    res['pos_rate'], res['n'], res['n_pos']))

    rep = ['# Existence triage probe: results (2026-11-27, UTC+8)\n',
           'Protocol: PROTOCOL.md (pre-registered). Linear logistic readout '
           '(C=0.05), GroupKFold(5) grouped by feature frame, OOF AUC.\n',
           '## A arm: persistence-existence, radar=0 persistent subset\n',
           fmt(res_a), '',
           'Gate: AUC(hz+f_cur) - pos_rate = %+.4f (need >= +0.05); '
           'AUC(hz+f_cur) - AUC(f_cur) = %+.4f (need >= +0.03) -> **%s**\n' % (
               d_base_a, d_feat_a, 'PASS' if ok_a else 'FAIL'),
           'Per-class hz+f_cur AUC: %s\n' % json.dumps(
               res_a['auc_hzf_per_class']),
           'Sensitivity: lin1(hz+f_cur)=%.4f, hgb(hz+f_cur)=%.4f\n' % (
               res_a['auc_hzf_lin1'], res_a['auc_hzf_hgb']),
           '## B arm: anticipation, moving targets vs empty locations\n',
           fmt(res_b), '',
           'Gate: AUC(hz+f_cur) - AUC(f_cur) = %+.4f (need >= +0.03); '
           'AUC(hz-only) = %.4f (need >= 0.60) -> **%s**\n' % (
               d_feat_b, hz_only_b, 'PASS' if ok_b else 'FAIL'),
           'Sensitivity: lin1(hz+f_cur)=%.4f, hgb(hz+f_cur)=%.4f\n' % (
               res_b['auc_hzf_lin1'], res_b['auc_hzf_hgb']),
           '## B sensitivity (non-gating): distribution-matched negatives\n',
           'Negatives = donor moving-positive locations from other frame '
           'pairs (>=3 m from GT of the feature pair), so spatial '
           'distribution is matched and geometry cannot separate.\n',
           fmt(res_b2), '',
           'AUC(hz+f_cur) - AUC(f_cur) = %+.4f; AUC(hz-only) = %.4f; '
           'geom = %.4f\n' % (d_feat_b2, res_b2['auc_hz_lin'],
                              res_b2['auc_geom_lin']),
           '## Decision\n',
           '**%s**\n' % decision]
    if (d_feat_b2 >= 0.03 and res_b2['auc_hz_lin'] >= 0.60
            and not ok_b):
        rep.append('\n> **SENSITIVITY CONTRADICTION**: under '
                   'distribution-matched negatives the B differential is '
                   '%+.4f (>= +0.03) with hz-only %.4f (>= 0.60). The '
                   'preregistered B arm failed on a degenerate task '
                   '(geometry-separable negatives); the B-arm closure is '
                   'NOT robust and a redesigned preregistration would be '
                   'required before closing B.\n' % (
                       d_feat_b2, res_b2['auc_hz_lin']))
    with open(os.path.join(args.out_dir, 'report.md'), 'w') as f:
        f.write('\n'.join(rep))
    print('\n'.join(rep))


if __name__ == '__main__':
    main()
