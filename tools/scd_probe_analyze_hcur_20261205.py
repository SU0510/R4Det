"""SCD probe analysis for the h_cur/z_cur mini-dump (2026-12-05).

Same protocol/caliber as tools/scd_probe_analyze_20261205.py (frame-disjoint
ridge, 70/30, seed 0, alpha=10, float32 data path / float64 solve, IoU>=0.3
target set) so numbers are directly comparable with the published-state
results. Rows are selected identically (same seed/protocol) so the target
anchor set is row-identical to the main dump.

Adds P6: state -> objectness (GT-overlap binary) AUC on ALL selected rows
(positives iou>=0.1 + 200 random negatives/frame), answering coverage gap 3
(value of states for the classification side) at minimum cost.

Usage:
  OMP_NUM_THREADS=8 python -I scd_probe_analyze_hcur_20261205.py \
      --dump-dir <dir> --out <json>
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '8')
import argparse  # noqa: E402
import glob  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

KEYS = ['bev_a1', 'bev_a3',
        'hcur_a1', 'hcur_a3', 'hcur_a9', 'hcur_d1', 'hcur_d3', 'hcur_d9',
        'zcur_a1', 'zcur_a3', 'zcur_a9', 'zcur_d1', 'zcur_d3', 'zcur_d9',
        'h_a1', 'z_a1', 'hcur_a1_alt', 'zcur_a1_alt']
CLASSES = ('Pedestrian', 'Cyclist', 'Car', 'Truck')
T0 = time.time()


def log(msg):
    print(f'[{time.time() - T0:7.1f}s] {msg}', flush=True)


def load_dump(dump_dir):
    X = {k: [] for k in KEYS}
    meta = {k: [] for k in ('frame', 'iou', 'gt_cls', 'gt_idx',
                            'offset_agt')}
    rms = {'hcur_chan_rms': [], 'zcur_chan_rms': []}
    files = sorted(glob.glob(os.path.join(dump_dir, 'frames', '*.npz')))
    for fi, f in enumerate(files):
        d = np.load(f, allow_pickle=False)
        n = int(d['meta_n_sel'])
        for k in X:
            X[k].append(d[k][:n])
        meta['frame'].append(np.full(n, fi, np.int32))
        for k in ('iou', 'gt_cls', 'gt_idx', 'offset_agt'):
            meta[k].append(d[k][:n])
        for k in rms:
            rms[k].append(d[k].astype(np.float16))
        if fi % 200 == 0:
            log(f'loaded {fi + 1}/{len(files)} frames')
    out_X = {k: np.concatenate(v, 0).astype(np.float16) for k, v in X.items()}
    out_meta = {k: np.concatenate(v, 0) for k, v in meta.items()}
    out_rms = {k: np.stack(v) for k, v in rms.items()}
    return out_X, out_meta, out_rms, len(files)


def ridge_r2(X, Y, train_idx, test_idx, alpha=10.0, return_train=False):
    Xtr = X[train_idx]
    Xte = X[test_idx]
    mu = Xtr.mean(0)
    sd = Xtr.std(0) + 1e-6
    Xtr = (Xtr - mu) / sd
    Xte = (Xte - mu) / sd
    Ytr = Y[train_idx]
    Ymu = Ytr.mean(0)
    Ytr = Ytr - Ymu
    A = (Xtr.T @ Xtr).astype(np.float64)
    A[np.diag_indices_from(A)] += float(alpha)
    W = np.linalg.solve(A, (Xtr.T @ Ytr).astype(np.float64)).astype(np.float32)
    pred = Xte @ W + Ymu
    Yte = Y[test_idx]
    ss_res = ((Yte - pred) ** 2).sum(0)
    ss_tot = ((Yte - Yte.mean(0)) ** 2).sum(0) + 1e-12
    r2 = 1 - ss_res / ss_tot
    if return_train:
        ptr = Xtr @ W + Ymu
        ss_res_tr = ((Y[train_idx] - ptr) ** 2).sum(0)
        r2tr = 1 - ss_res_tr / (((Y[train_idx] - Ymu) ** 2).sum(0) + 1e-12)
        return r2, r2tr
    return r2


def auc_score(y_true, scores):
    """Mann-Whitney AUC (ties handled with mid-ranks)."""
    order = np.argsort(scores, kind='mergesort')
    y = y_true[order]
    s = scores[order]
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float('nan')
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[i:j + 1] = (i + j + 2) / 2.0
        i = j + 1
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) /
                 (n_pos * n_neg))


def main():
    p = __import__('argparse').ArgumentParser()
    p.add_argument('--dump-dir', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--alpha', type=float, default=10.0)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--test-frac', type=float, default=0.3)
    args = p.parse_args()

    X, M, rms, n_files = load_dump(args.dump_dir)
    log(f'load done: {n_files} files, rows/key {next(iter(X.values())).shape[0]}')
    res = {'n_files': n_files, 'probes': {}, 'diagnostics': {}}

    def flush():
        with open(args.out, 'w') as f:
            json.dump(res, f, indent=2)

    n_all = next(iter(X.values())).shape[0]
    frames_all = M['frame']
    rng_split = np.random.RandomState(args.seed)
    perm_f = rng_split.permutation(n_files)
    n_te_f = int(n_files * args.test_frac)
    te_f_set = perm_f[:n_te_f]
    tr_f_set = perm_f[n_te_f:]
    te_m_all = np.isin(frames_all, te_f_set)
    tr_m_all = np.isin(frames_all, tr_f_set)

    # P5-scale: mean over frames of per-frame channel-RMS means
    for k, v in rms.items():
        res['diagnostics'][f'{k}_mean_over_frames'] = \
            float(v.astype(np.float32).mean(axis=1).mean())
    res['diagnostics']['zcur_over_hcur_rms_ratio'] = (
        res['diagnostics']['zcur_chan_rms_mean_over_frames'] /
        max(res['diagnostics']['hcur_chan_rms_mean_over_frames'], 1e-9))
    flush()

    mat_cache = {}
    midx_cache = {}

    def mat(k):
        if k not in mat_cache:
            mat_cache[k] = X[k].astype(np.float32)
        return mat_cache[k]

    # ============ offset regressions on the matched target set =========
    iou = M['iou'].astype(np.float32)
    tgt = (iou >= 0.3) & (M['gt_idx'] >= 0)
    idx = np.nonzero(tgt)[0]
    res['n_target_rows'] = int(len(idx))
    log(f'target rows {len(idx)}')
    frames = M['frame'][idx]
    uniq = np.unique(frames)
    te_m = np.isin(frames, te_f_set)
    tr_m = np.isin(frames, tr_f_set)
    tr = np.nonzero(tr_m)[0]
    te = np.nonzero(te_m)[0]
    Yxy = M['offset_agt'][idx][:, :2].astype(np.float32)
    res['n_rows_train'], res['n_rows_test'] = int(len(tr)), int(len(te))
    flush()

    def midx(k):
        if k not in midx_cache:
            midx_cache[k] = X[k][idx].astype(np.float32)
        return midx_cache[k]

    # ---- P0 controls ----
    r2 = ridge_r2(midx('bev_a3'), Yxy, tr, te, args.alpha)
    res['probes']['P0_positive_bev_a3_xy'] = {
        'r2_xy': float(np.mean(r2)), 'r2_per_dim': r2.tolist()}
    log(f"P0 positive bev_a3 {res['probes']['P0_positive_bev_a3_xy']['r2_xy']:.4f}")
    rng = np.random.RandomState(args.seed)
    perm = rng.permutation(len(idx))
    r2n = ridge_r2(midx('hcur_a1')[perm], Yxy, tr, te, args.alpha)
    res['probes']['P0_negative_hcur_a1_permuted_xy'] = {
        'r2_xy': float(np.mean(r2n))}
    r2n2 = ridge_r2(midx('bev_a3')[perm], Yxy, tr, te, args.alpha)
    res['probes']['P0_negative_bev_a3_permuted_xy'] = {
        'r2_xy': float(np.mean(r2n2))}
    log(f"P0 negative hcur {res['probes']['P0_negative_hcur_a1_permuted_xy']['r2_xy']:.4f}")
    flush()

    # ---- P1: hcur/zcur x granularity (+ published reference) ----
    p1 = {}
    for k in ('hcur_a1', 'zcur_a1', 'hcur_a3', 'zcur_a3',
              'hcur_a9', 'zcur_a9', 'hcur_d1', 'zcur_d1',
              'hcur_d3', 'zcur_d3', 'hcur_d9', 'zcur_d9',
              'h_a1', 'z_a1'):
        if k not in X:
            continue
        r, rtr = ridge_r2(midx(k), Yxy, tr, te, args.alpha,
                          return_train=True)
        p1[k] = {'r2_xy': float(np.mean(r)), 'r2_train': float(np.mean(rtr)),
                 'r2_per_dim': r.tolist()}
        log(f'P1 {k}: {p1[k]["r2_xy"]:+.4f} (train {p1[k]["r2_train"]:+.4f})')
    res['probes']['P1'] = p1
    flush()

    # convention (main vs alt 1pt) on full data
    conv = {}
    for k in ('hcur_a1', 'zcur_a1'):
        ka = k + '_alt'
        if ka in X:
            conv[k] = {'r2_main': p1[k]['r2_xy'] if k in p1 else float(
                ridge_r2(midx(k), Yxy, tr, te, args.alpha).mean()),
                'r2_alt': float(ridge_r2(midx(ka), Yxy, tr, te,
                                         args.alpha).mean())}
    res['probes']['convention_1pt'] = conv
    flush()

    # ---- P1b: incremental over BEV (honest bev_a3 baseline) ----
    bev_a3 = midx('bev_a3')
    bev_a1 = midx('bev_a1')
    p1b = {}
    for bev_name, bev in (('bev_a3', bev_a3), ('bev_a1', bev_a1)):
        r_bev = float(ridge_r2(bev, Yxy, tr, te, args.alpha).mean())
        combos = (('hcur_a1', ['hcur_a1']), ('zcur_a1', ['zcur_a1']),
                  ('hcur_a3', ['hcur_a3']), ('zcur_a3', ['zcur_a3']),
                  ('hcur_a1+zcur_a1', ['hcur_a1', 'zcur_a1']),
                  ('hcur_a1+zcur_a1+h_a1+z_a1',
                   ['hcur_a1', 'zcur_a1', 'h_a1', 'z_a1']))
        for name, keys in combos:
            Xk = np.concatenate([bev] + [midx(kk) for kk in keys], 1)
            r_both = float(ridge_r2(Xk, Yxy, tr, te, args.alpha).mean())
            p1b[f'{bev_name}+{name}'] = {
                'r2_bev': r_bev, 'r2_bev_plus_states': r_both,
                'delta_r2_over_bev': r_both - r_bev}
        # states alone (for the strongest combo)
        Xk = np.concatenate([midx('hcur_a1'), midx('zcur_a1')], 1)
        p1b[f'{bev_name}|states_alone'] = {
            'r2_states_alone': float(
                ridge_r2(Xk, Yxy, tr, te, args.alpha).mean())}
    # published-states reference on identical rows
    Xk = np.concatenate([bev_a3, midx('h_a1'), midx('z_a1')], 1)
    r_bev = float(ridge_r2(bev_a3, Yxy, tr, te, args.alpha).mean())
    p1b['bev_a3+h_a1+z_a1(published_ref)'] = {
        'r2_bev': r_bev,
        'r2_bev_plus_states': float(ridge_r2(Xk, Yxy, tr, te,
                                             args.alpha).mean())}
    p1b['bev_a3+h_a1+z_a1(published_ref)']['delta_r2_over_bev'] = (
        p1b['bev_a3+h_a1+z_a1(published_ref)']['r2_bev_plus_states'] - r_bev)
    res['probes']['P1b_incremental'] = p1b
    for k, v in p1b.items():
        if 'delta' in v:
            log(f'P1b {k}: {v["delta_r2_over_bev"]:+.4f}')
    flush()

    # ---- P2 per class ----
    gt_cls = M['gt_cls'][idx]
    p2 = {}
    for ci, cname in enumerate(CLASSES):
        m = gt_cls == ci
        if m[tr_m].sum() < 100 or m[te_m].sum() < 30:
            p2[cname] = {'n': int(m.sum()), 'skipped': True}
            continue
        itr = np.nonzero(m & tr_m)[0]
        ite = np.nonzero(m & te_m)[0]
        e = {'n': int(m.sum()), 'n_train': int(len(itr)),
             'n_test': int(len(ite))}
        for tag, keys in (('bev_a3', ['bev_a3']),
                          ('hcur_a1', ['hcur_a1']),
                          ('bev_a3+hcur_a1+zcur_a1',
                           ['bev_a3', 'hcur_a1', 'zcur_a1'])):
            Xk = np.concatenate([midx(kk) for kk in keys], 1)
            e[tag] = float(ridge_r2(Xk, Yxy, itr, ite, args.alpha).mean())
        p2[cname] = e
        log(f'P2 {cname}: {e}')
    res['probes']['P2_per_class'] = p2
    flush()

    # ---- P6: objectness AUC (GT-overlap binary, ALL selected rows) ----
    y6 = (M['iou'].astype(np.float32) >= 0.1).astype(np.float32)
    te6 = np.nonzero(te_m_all)[0]
    tr6 = np.nonzero(tr_m_all)[0]
    res['probes']['P6_objectness'] = {
        'n_rows': int(len(y6)), 'pos_frac': float(y6.mean()),
        'n_train': int(len(tr6)), 'n_test': int(len(te6))}
    p6 = {}
    for name, keys in (('hcur_a1', ['hcur_a1']),
                       ('zcur_a1', ['zcur_a1']),
                       ('hcur_a1+zcur_a1', ['hcur_a1', 'zcur_a1']),
                       ('h_a1(published)', ['h_a1']),
                       ('bev_a1', ['bev_a1']),
                       ('bev_a3', ['bev_a3']),
                       ('bev_a1+hcur_a1+zcur_a1',
                        ['bev_a1', 'hcur_a1', 'zcur_a1'])):
        Xk = np.concatenate([mat(kk) for kk in keys], 1)
        Xtr = Xk[tr6]
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        A = (((Xtr - mu) / sd).T @ ((Xtr - mu) / sd)).astype(np.float64)
        A[np.diag_indices_from(A)] += float(args.alpha)
        Ytr = y6[tr6]
        W = np.linalg.solve(A, (((Xtr - mu) / sd).T @
                                (Ytr - Ytr.mean())).astype(np.float64)
                           ).astype(np.float32)
        score = ((Xk[te6] - mu) / sd) @ W
        p6[name] = auc_score(y6[te6], score)
        log(f'P6 AUC {name}: {p6[name]:.4f}')
    res['probes']['P6_objectness']['auc'] = p6
    flush()
    log('ALL DONE')


if __name__ == '__main__':
    main()
