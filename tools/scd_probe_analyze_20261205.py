"""SCD probe analysis (P0/P1/P1b/P2/P2b) over the anchor-level dump.

Reads per-frame npz shards from scd_probe_dump_20261205.py, builds the
anchor-level design matrices and runs frame-disjoint ridge regressions:

  P0  positive control : BEV (decoded 3x3) -> GT-centre offset   (R2 >> 0)
  P0n negative control : h / BEV with rows randomly permuted     (R2 ~ 0)
  P1                   : h / z x {a1,a3,a9,d1,d3,d9} -> offset R2
  P1b                  : incremental R2 of h/z over BEV covariates
  P2/P2b               : per-class (velocity-proxy bins) R2, raw and BEV-
                         augmented, plus h-granularity comparison
  P4                   : frozen-readout candidate-quality proxy (prior only)

Efficiency contract (2026-12-05 revision):
  - BLAS threads pinned via env (OMP/OPENBLAS/MKL=8) BEFORE numpy import
  - all matrices float32; only the (d x d) ridge system is solved in f64
  - rows capped at --max-rows (stratified by gt_cls, applied to the train
    and test row pools separately after the frame-disjoint split)
  - incremental disk write: results json is re-dumped after every probe
  - probe order: P0 controls and P1 main (3x3 anchor/decoded coords) first

All probes fit on a train split of FRAMES and report R2 on held-out frames.
Usage:
  python scd_probe_analyze_20261205.py --dump-dir <dir> --out <json>
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '8')
import argparse  # noqa: E402
import glob  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--dump-dir', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--min-iou', type=float, default=0.3,
                   help='IoU threshold for the regression target set')
    p.add_argument('--alpha', type=float, default=10.0)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--test-frac', type=float, default=0.3)
    p.add_argument('--max-rows', type=int, default=500000,
                   help='cap on regression rows per split, stratified by '
                        'gt_cls (0 = no cap)')
    return p.parse_args()


MAPS = ('h', 'z', 'bev')
GRANS = ('a1', 'a3', 'a9', 'd1', 'd3', 'd9')
CLASSES = ('Pedestrian', 'Cyclist', 'Car', 'Truck')
T0 = time.time()


def log(msg):
    print(f'[{time.time() - T0:7.1f}s] {msg}', flush=True)


def load_dump(dump_dir):
    X = {f'{m}_{g}': [] for m in MAPS for g in GRANS}
    for k in [f'{m}_{g}_alt' for m in ('h', 'z') for g in ('a1', 'd1')]:
        X[k] = []
    meta = {k: [] for k in ('offset_agt', 'offset_dgt', 'iou', 'gt_cls',
                            'anchor_cls', 'frame', 'gt_box', 'anchors',
                            'decoded', 'gt_idx')}
    files = sorted(glob.glob(os.path.join(dump_dir, 'frames', '*.npz')))
    for fi, f in enumerate(files):
        d = np.load(f, allow_pickle=False)
        keep = d['iou'] >= 0.1  # keep matched rows; subselect later
        if keep.sum() == 0:
            continue
        for k in X:
            if k in d.files:
                X[k].append(d[k][keep])
        for k in meta:
            if k == 'frame':
                meta[k].append(np.full(int(keep.sum()), fi, dtype=np.int32))
            else:
                meta[k].append(d[k][keep])
        if fi % 200 == 0:
            log(f'loaded {fi + 1}/{len(files)} frames')
    out_X = {k: np.concatenate(v, 0) for k, v in X.items()
             if v and (not k.endswith('_alt') or len(v) == len(files))}
    out_meta = {k: np.concatenate(v, 0) for k, v in meta.items()}
    return out_X, out_meta, len(files)


def ridge_r2(X, Y, train_idx, test_idx, alpha=10.0, return_train=False):
    """Multi-output ridge; X f32 (n,d), Y f32 (n,k).

    Gram matrix and solve in float64 (d x d, cheap); data path float32.
    Returns per-target test R2 (and train R2).
    """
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
    W = np.linalg.solve(A, (Xtr.T @ Ytr).astype(np.float64))
    W = W.astype(np.float32)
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


def frame_split(n_frames, seed, test_frac):
    rng = np.random.RandomState(seed)
    perm = rng.permutation(n_frames)
    n_test = max(1, int(n_frames * test_frac))
    return perm[n_test:], perm[:n_test]


def stratified_subsample(rows, cls, cap, rng):
    """Per-class proportional subsample of row indices (no replacement)."""
    if cap <= 0 or len(rows) <= cap:
        return rows
    codes, counts = np.unique(cls[rows], return_counts=True)
    quotas = np.floor(cap * counts / len(rows)).astype(np.int64)
    while quotas.sum() < cap:  # distribute remainder
        quotas[np.argmax(counts - quotas)] += 1
    out = []
    for c, q in zip(codes, quotas):
        pool = rows[cls[rows] == c]
        q = min(q, len(pool))
        out.append(rng.choice(pool, size=q, replace=False))
    out = np.concatenate(out)
    rng.shuffle(out)
    return out


def main():
    args = parse_args()
    log(f'BLAS env: ' + ', '.join(
        f'{k}={os.environ.get(k)}' for k in
        ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')))
    X, M, n_files = load_dump(args.dump_dir)
    log(f'load done: {n_files} files, {len(X)} feature keys, '
        f'{next(iter(X.values())).shape[0]} rows/key')
    res = {'n_files': n_files, 'min_iou': args.min_iou,
           'max_rows': args.max_rows, 'n_anchors_kept': 0,
           'probes': {}, 'diagnostics': {}}

    def flush():
        with open(args.out, 'w') as f:
            json.dump(res, f, indent=2)

    # target set: anchors with a same-class GT at IoU >= min_iou
    tgt = (M['iou'] >= args.min_iou) & (M['gt_idx'] >= 0)
    idx = np.nonzero(tgt)[0]
    res['n_anchors_kept'] = int(tgt.sum())
    log(f'target anchors (IoU>={args.min_iou}): {len(idx)}')
    if len(idx) == 0:
        log('NO matched anchors; aborting')
        flush()
        return

    frames = M['frame'][idx]
    uniq = np.unique(frames)
    tr_f, te_f = frame_split(len(uniq), args.seed, args.test_frac)
    tr_m = np.isin(frames, uniq[tr_f])
    te_m = np.isin(frames, uniq[te_f])
    rng_sub = np.random.RandomState(args.seed + 2)
    tr = stratified_subsample(np.nonzero(tr_m)[0],
                              M['gt_cls'][idx], int(args.max_rows * 0.7),
                              rng_sub)
    te = stratified_subsample(np.nonzero(te_m)[0],
                              M['gt_cls'][idx], args.max_rows // 3,
                              np.random.RandomState(args.seed + 3))
    res['n_rows_train'] = int(len(tr))
    res['n_rows_test'] = int(len(te))
    log(f'rows: train {len(tr)} / test {len(te)} (frame-disjoint)')
    flush()

    Yxy = M['offset_agt'][idx][:, :2].astype(np.float32)
    Yxyz = M['offset_agt'][idx][:, :3].astype(np.float32)
    mat_cache = {}

    def mat(k):
        if k not in mat_cache:
            mat_cache[k] = X[k][idx].astype(np.float32)
        return mat_cache[k]

    # ---------------- P0 positive control: BEV d3 (FIRST) -----------
    t = time.time()
    r2 = ridge_r2(mat('bev_d3'), Yxy, tr, te, args.alpha)
    res['probes']['P0_positive_bev_d3_xy'] = {
        'r2_xy': float(np.mean(r2)), 'r2_per_dim': r2.tolist()}
    r2z = ridge_r2(mat('bev_d3'), Yxyz, tr, te, args.alpha)
    res['probes']['P0_positive_bev_d3_xyz'] = {
        'r2_xyz': float(np.mean(r2z)), 'r2_per_dim': r2z.tolist()}
    log(f"P0 positive done: xy {res['probes']['P0_positive_bev_d3_xy']['r2_xy']:.4f}")
    flush()

    # ---------------- P0 negative controls ---------------------------
    rng = np.random.RandomState(args.seed)
    perm = rng.permutation(len(idx))
    r2n = ridge_r2(mat('h_d3')[perm], Yxy, tr, te, args.alpha)
    res['probes']['P0_negative_h_d3_permuted_xy'] = {
        'r2_xy': float(np.mean(r2n)), 'r2_per_dim': r2n.tolist()}
    r2n2 = ridge_r2(mat('bev_d3')[perm], Yxy, tr, te, args.alpha)
    res['probes']['P0_negative_bev_d3_permuted_xy'] = {
        'r2_xy': float(np.mean(r2n2)), 'r2_per_dim': r2n2.tolist()}
    log(f"P0 negative done: h {res['probes']['P0_negative_h_d3_permuted_xy']['r2_xy']:.4f}")
    flush()

    # ---------------- P1: per map/granularity -> offset xy ----------
    # main configs (3x3 anchor/decoded coords) first
    p1 = {}
    main_keys = [k for k in ('h_a3', 'h_d3', 'z_a3', 'z_d3', 'bev_d3')
                 if k in X]
    for k in main_keys:
        r, rtr = ridge_r2(mat(k), Yxy, tr, te, args.alpha, return_train=True)
        p1[k] = {'r2_xy': float(np.mean(r)), 'r2_train': float(np.mean(rtr)),
                 'r2_per_dim': r.tolist()}
        log(f'P1 {k}: r2_xy {p1[k]["r2_xy"]:.4f} '
            f'(train {p1[k]["r2_train"]:.4f})')
    flush()
    for m in MAPS:
        for g in GRANS:
            k = f'{m}_{g}'
            if k not in X or k in p1:
                continue
            r, rtr = ridge_r2(mat(k), Yxy, tr, te, args.alpha,
                              return_train=True)
            p1[k] = {'r2_xy': float(np.mean(r)),
                     'r2_train': float(np.mean(rtr)),
                     'r2_per_dim': r.tolist()}
    res['probes']['P1'] = p1
    log('P1 full grid done')
    flush()

    # row-random split (frame leakage = upper bound), for the key states
    rng_rows = np.random.RandomState(args.seed + 1)
    perm_rows = rng_rows.permutation(len(idx))
    tr_r = perm_rows[:int(len(idx) * 0.7)]
    te_r = perm_rows[int(len(idx) * 0.7):]
    p1r = {}
    for k in ('h_d3', 'h_a1', 'z_d3', 'z_a1', 'bev_d3', 'bev_a1'):
        if k in X:
            r = ridge_r2(mat(k), Yxy, tr_r, te_r, args.alpha)
            p1r[k] = float(np.mean(r))
    res['probes']['P1_rowrandom_split_upperbound'] = p1r
    flush()

    # ---------------- P1b: incremental over BEV ----------------------
    bev = mat('bev_d3')
    r_bev = float(ridge_r2(bev, Yxy, tr, te, args.alpha).mean())
    p1b = {}
    for k in ('h_d3', 'h_d9', 'h_a3', 'z_d3', 'z_d9', 'z_a3'):
        if k not in X:
            continue
        both = np.concatenate([bev, mat(k)], 1)
        r_both = float(ridge_r2(both, Yxy, tr, te, args.alpha).mean())
        r_alone = float(ridge_r2(mat(k), Yxy, tr, te, args.alpha).mean())
        p1b[k] = {'r2_bev': r_bev, 'r2_state_alone': r_alone,
                  'r2_bev_plus_state': r_both,
                  'delta_r2_over_bev': r_both - r_bev}
        log(f'P1b {k}: delta_r2 {p1b[k]["delta_r2_over_bev"]:+.4f}')
    # combined h+z over BEV
    both = np.concatenate([bev, mat('h_d3'), mat('z_d3')], 1)
    r_both = float(ridge_r2(both, Yxy, tr, te, args.alpha).mean())
    p1b['h_d3+z_d3'] = {'r2_bev': r_bev, 'r2_bev_plus_state': r_both,
                        'delta_r2_over_bev': r_both - r_bev}
    res['probes']['P1b_incremental'] = p1b
    log('P1b done')
    flush()

    # ---------------- P2/P2b: per-class bins --------------------------
    gt_cls = M['gt_cls'][idx]
    p2 = {}
    for ci, cname in enumerate(CLASSES):
        m = gt_cls == ci
        if m.sum() < 500 or m[tr_m].sum() < 100 or m[te_m].sum() < 30:
            p2[cname] = {'n': int(m.sum()), 'skipped': True}
            continue
        itr = np.nonzero(m & tr_m)[0]
        ite = np.nonzero(m & te_m)[0]
        itr = stratified_subsample(itr, gt_cls[itr], args.max_rows * 7 // 10,
                                   np.random.RandomState(args.seed + 4))
        ite = stratified_subsample(ite, gt_cls[ite], args.max_rows // 3,
                                   np.random.RandomState(args.seed + 5))
        entry = {'n': int(m.sum()), 'n_train': int(len(itr)),
                 'n_test': int(len(ite))}
        for tag, keys in (('P2_h', ['h_d3']), ('P2b_bev', ['bev_d3']),
                          ('P2b_bev+h+z', ['bev_d3', 'h_d3', 'z_d3']),
                          ('P2b_gran_h_a1', ['h_a1']),
                          ('P2b_gran_h_d1', ['h_d1']),
                          ('P2b_gran_h_d9', ['h_d9'])):
            Xk = np.concatenate([mat(kk) for kk in keys], 1)
            r = ridge_r2(Xk, Yxy, itr, ite, args.alpha).mean()
            entry[tag] = float(r)
        p2[cname] = entry
        log(f'P2 {cname}: h {entry.get("P2_h")}, bev {entry.get("P2b_bev")}')
    res['probes']['P2_P2b_per_class'] = p2
    flush()

    # ---------------- diagnostics: offset magnitude by IoU band -------
    off = M['offset_agt'][idx][:, :2].astype(np.float32)
    dist = np.linalg.norm(off, axis=1)
    for lo, hi in ((0.3, 0.5), (0.5, 0.7), (0.7, 1.01)):
        m = (M['iou'][idx] >= lo) & (M['iou'][idx] < hi)
        if m.sum() > 0:
            res['diagnostics'][f'offset_xy_mean_IoU_{lo}_{hi}'] = (
                float(dist[m].mean()), int(m.sum()))
    flush()

    # ---------------- convention verdict (h/z 1pt, smoke dumps) -------
    conv = {}
    for k in ('h_a1', 'h_d1', 'z_a1', 'z_d1'):
        ka = k + '_alt'
        if k in X and ka in X:
            r_main = ridge_r2(mat(k), Yxy, tr, te, args.alpha).mean()
            r_alt = ridge_r2(mat(ka), Yxy, tr, te, args.alpha).mean()
            conv[k] = {'r2_main': float(r_main), 'r2_alt': float(r_alt)}
    res['probes']['convention_1pt'] = conv
    flush()

    # ---------------- P4: candidate-quality readout (offline) ---------
    # Proxy for a trained linear readout at the concat point: predict the
    # decoded candidate's quality (BEV IoU to its GT / centre error) from
    # state features, all features frozen. Proxy only — never a gate.
    try:
        from mmcv.ops import box_iou_rotated  # noqa: E402
        import torch  # noqa: E402
        torch.set_num_threads(8)
        dec = M['decoded'][idx].astype(np.float32)
        gtb = M['gt_box'][idx].astype(np.float32)
        iou_c = np.zeros(len(idx), dtype=np.float32)
        # pairwise-diagonal only: SMALL batches (64) so the (B,B) matrix
        # costs N*B pair evaluations, not N*B_batch (the 8192-chunk version
        # was ~3.5e9 pair IoUs = the previous run's bottleneck)
        tdec = torch.from_numpy(dec[:, [0, 1, 3, 4, 6]])
        tgtb = torch.from_numpy(gtb[:, [0, 1, 3, 4, 6]])
        batch = 64
        t = time.time()
        for s in range(0, len(idx), batch):
            e = min(s + batch, len(idx))
            iou_m = box_iou_rotated(tdec[s:e], tgtb[s:e])
            iou_c[s:e] = iou_m.diagonal().numpy()
        log(f'P4 diagonal IoU done: {len(idx)} rows in {time.time()-t:.1f}s')
        err_c = np.linalg.norm(M['offset_dgt'][idx][:, :2].astype(np.float32),
                               axis=1)
        p4 = {}
        for k in ('h_d3', 'z_d3', 'bev_d3', 'h_d3+z_d3',
                  'bev_d3+h_d3+z_d3'):
            keys = k.split('+')
            Xk = np.concatenate([mat(kk) for kk in keys], 1)
            r_iou = ridge_r2(Xk, iou_c[:, None].astype(np.float32),
                             tr, te, args.alpha)
            r_err = ridge_r2(Xk, err_c[:, None].astype(np.float32),
                             tr, te, args.alpha)
            p4[k] = {'r2_cand_iou': float(r_iou[0]),
                     'r2_cand_center_err': float(r_err[0])}
            log(f'P4 {k}: iou {p4[k]["r2_cand_iou"]:.4f} '
                f'err {p4[k]["r2_cand_center_err"]:.4f}')
        res['probes']['P4_candidate_quality_proxy'] = p4
    except Exception as e:  # noqa: BLE001
        res['probes']['P4_candidate_quality_proxy'] = {'error': str(e)}
    flush()
    log('ALL DONE')


if __name__ == '__main__':
    main()
