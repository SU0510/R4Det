"""IoU predictability probe (2026-12-06): can candidate quality (decoded-box
same-class rotated IoU) be predicted from available signals, and how much of
the score->IoU ranking oracle gap (C11: +0.186, §280) would a learned
re-ranker capture?

Motivation (§280): monotone recalibration cannot capture the ranking bucket;
the live entry is an IoU/quality re-ranker.  This probe measures, BEFORE any
arm is designed, the R^2 ceiling of IoU prediction and the fraction of the
ranking gap a predictor at that accuracy would capture.

Two readout pools:
  B. c11 CPU dumps (157 frames/arm, deployment-like pool = positives iou>=0.1
     union top300-by-score union top300-by-iou; has pmax) -> geometry-only
     regression + same-row ranking capture fraction (pred vs pmax vs oracle).
     This is the decision readout.
  A. scd dumps (2040 frames/arm; rich bev/h/z features, no scores) ->
     streaming ridge (frame-disjoint) feature->iou_dec R^2 + ranking vs
     oracle/random. Feature-increment readout (does BEV/state add over
     geometry?).

Target y: max same-class rotated BEV IoU(decoded_refined, GT), computed on
CPU from the dumps (box_iou_rotated).  Protocol: frame-disjoint 70/30 split,
seed 0, ridge alpha=10 (same family as the SCD probes).

Gates (pre-registered here, before numbers):
  GO  (design a re-rank arm)  if test R^2 >= 0.30 on the main feature set
      AND pred-ranking captures >= 40% of the (pmax->oracle) gap on the c11
      pool (or, on the scd pool, >= 40% of the (random->oracle) gap).
  WEAK if R^2 in [0.1, 0.3) or capture in [20%, 40%).
  NO-GO otherwise.

CPU only. OMP<=8. Run:
  OMP_NUM_THREADS=8 python -I tools/iou_pred_probe_20261206.py --smoke 4
  OMP_NUM_THREADS=8 python -I tools/iou_pred_probe_20261206.py
"""
import os
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_v, '8')
import argparse  # noqa: E402
import glob  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

T0 = time.time()
CLASSES = ('Pedestrian', 'Cyclist', 'Car', 'Truck')
PC_RANGE = (0.0, -39.68, 69.12, 39.68)


def log(msg):
    print(f'[{time.time() - T0:7.1f}s] {msg}', flush=True)


def iou_dec_per_row(decoded, gt_box, row_cls, gt_cls, box_iou_rotated,
                    LiDARInstance3DBoxes):
    """Max same-class rotated BEV IoU of decoded rows vs GTs.

    decoded (N,7), gt_box (M,7) in (x,y,z,w,l,h,yaw); row_cls (N,) ints,
    gt_cls (M,) ints (-1/unknown -> excluded from matching for safety).
    """
    N = decoded.shape[0]
    y = np.zeros(N, np.float32)
    if gt_box is None or gt_box.shape[0] == 0 or N == 0:
        return y
    d_bev = LiDARInstance3DBoxes(
        np.ascontiguousarray(decoded, np.float32)).bev
    g_bev = LiDARInstance3DBoxes(
        np.ascontiguousarray(gt_box, np.float32)).bev
    iou = box_iou_rotated(d_bev, g_bev).numpy()          # (N,M)
    same = (row_cls[:, None] == gt_cls[None, :]) & (gt_cls[None, :] >= 0)
    iou = iou * same
    return iou.max(axis=1).astype(np.float32)


def geom_feats(decoded, anchors):
    """Deployment-available geometry of each candidate row (N,12)."""
    x, y_, w, l, yaw = (decoded[:, 0], decoded[:, 1], decoded[:, 3],
                        decoded[:, 4], decoded[:, 6])
    ax, ay, aw, al, ayaw = (anchors[:, 0], anchors[:, 1], anchors[:, 3],
                            anchors[:, 4], anchors[:, 6])
    ex, ey = PC_RANGE[2] - PC_RANGE[0], PC_RANGE[3] - PC_RANGE[1]
    return np.stack([
        (x - PC_RANGE[0]) / ex, (y_ - PC_RANGE[1]) / ey,
        w / 10.0, l / 10.0, np.sin(yaw), np.cos(yaw),
        np.log(np.clip(w, 1e-3, None)), np.log(np.clip(l, 1e-3, None)),
        (x - ax) / ex, (y_ - ay) / ey,
        np.log(np.clip(w, 1e-3, None)) - np.log(np.clip(aw, 1e-3, None)),
        np.sin(yaw - ayaw),
    ], axis=1).astype(np.float32)


def ridge_solve(Xtr, ytr, alpha=10.0):
    mu = Xtr.mean(0)
    sd = Xtr.std(0) + 1e-6
    Xtr = (Xtr - mu) / sd
    ymu = ytr.mean()
    A = (Xtr.T @ Xtr).astype(np.float64)
    A[np.diag_indices_from(A)] += float(alpha)
    b = (Xtr.T @ (ytr - ymu)).astype(np.float64)
    W = np.linalg.solve(A, b).astype(np.float32)
    return W, mu, sd, np.float32(ymu)


def rank_readout(y, pred, k=100, rng=None):
    """mean y@k under pred / oracle / random rankings (per frame)."""
    n = len(y)
    kk = min(k, n)
    out = {}
    if kk == 0:
        return {'pred': 0.0, 'oracle': 0.0, 'random': 0.0, 'n': 0}
    out['pred'] = float(np.sort(pred)[::-1][:kk].mean() * 0 +
                        y[np.argsort(-pred, kind='mergesort')[:kk]].mean())
    out['oracle'] = float(y[np.argsort(-y, kind='mergesort')[:kk]].mean())
    if rng is not None:
        out['random'] = float(y[rng.permutation(n)[:kk]].mean())
    out['n'] = int(n)
    return out


# ---------------------------------------------------------------------------
# Part B: c11 dumps (geometry-only, deployment pool, same-row capture)
# ---------------------------------------------------------------------------
def run_part_b(args, box_iou_rotated, LiDARInstance3DBoxes, res):
    import torch
    pools = {
        'dkpdet_ep18': '/data/lurui/work_dirs/c11_ece_cpu_dkpdet_ep18_20261205',
        'fwv1_ep14': '/data/lurui/work_dirs/c11_ece_cpu_fwv1_ep14_20261205',
    }
    for arm, root in pools.items():
        files = sorted(glob.glob(os.path.join(root, 'frames', '*.npz')))
        if args.smoke:
            files = files[:args.smoke]
        rows = {k: [] for k in ('geom', 'cls', 'iou', 'pmax')}
        for f in files:
            d = np.load(f, allow_pickle=False)
            n = int(d['meta_n_sel'])
            dec = d['decoded_ref'][:n].astype(np.float32)
            anc = d['anchors'][:n].astype(np.float32)
            rows['geom'].append(geom_feats(dec, anc))
            rows['cls'].append(d['anchor_cls'][:n].astype(np.int64))
            rows['iou'].append(d['iou_dec'][:n].astype(np.float32))
            rows['pmax'].append(d['pmax'][:n].astype(np.float32))
        G = np.concatenate(rows['geom'], 0)
        C = np.concatenate(rows['cls'], 0)
        Y = np.concatenate(rows['iou'], 0)
        S = np.concatenate(rows['pmax'], 0)
        frame_id = np.concatenate(
            [np.full(len(g), fi, np.int32)
             for fi, g in enumerate(rows['geom'])])
        log(f'B/{arm}: {len(files)} frames, {len(Y)} rows, '
            f'pos_frac(iou>=0.1)={float((Y >= 0.1).mean()):.3f}')
        onehot = np.eye(4, dtype=np.float32)[np.clip(C, 0, 3)]
        X = np.concatenate([G, onehot], 1)
        rng = np.random.RandomState(0)
        uf = np.unique(frame_id)
        perm = rng.permutation(len(uf))
        n_te = int(len(uf) * 0.3)
        te_f, tr_f = set(uf[perm[:n_te]].tolist()), \
            set(uf[perm[n_te:]].tolist())
        tr = np.isin(frame_id, list(tr_f))
        te = ~tr
        W, mu, sd, ymu = ridge_solve(X[tr], Y[tr])
        pred = ((X[te] - mu) / sd @ W + ymu).astype(np.float32)
        r2 = 1 - ((Y[te] - pred) ** 2).sum() / \
            (((Y[te] - Y[te].mean()) ** 2).sum() + 1e-12)
        # spearman(pred, y) on test rows
        ra = np.argsort(np.argsort(pred)).astype(np.float64)
        rb = np.argsort(np.argsort(Y[te])).astype(np.float64)
        sp = float(np.corrcoef(ra, rb)[0, 1]) if ra.std() > 0 else float('nan')
        # same-row ranking capture: per-frame top-100 by pred / pmax / oracle
        # same-row ranking capture: per-frame top-100 by pred / pmax / oracle
        rr = np.random.RandomState(0)
        te_frames = uf[perm[:n_te]]
        agg = {'pred': [], 'score': [], 'oracle': [], 'random': []}
        for fi in te_frames:
            m = frame_id == fi
            y_f, p_f, s_f = Y[m], pred[m & te], S[m]
            # pred rows only exist for test rows; for frames fully in test
            # this is the whole frame pool
            n_f = len(y_f)
            kk = min(100, n_f)
            agg['pred'].append(
                float(y_f[np.argsort(-p_f, kind='mergesort')[:kk]].mean()))
            agg['score'].append(
                float(y_f[np.argsort(-s_f, kind='mergesort')[:kk]].mean()))
            agg['oracle'].append(
                float(y_f[np.argsort(-y_f, kind='mergesort')[:kk]].mean()))
            agg['random'].append(
                float(y_f[rr.permutation(n_f)[:kk]].mean()))
        capture = ((np.mean(agg['pred']) - np.mean(agg['score'])) /
                   (np.mean(agg['oracle']) - np.mean(agg['score']) + 1e-12))
        res['partB'][arm] = {
            'n_frames': len(files), 'n_rows': int(len(Y)),
            'r2_geom_plus_class': float(r2), 'spearman_test': sp,
            'top100': {k: float(np.mean(v)) for k, v in agg.items()},
            'capture_frac_of_score_oracle_gap': float(capture),
        }
        log(f"B/{arm}: R2={r2:.4f} spearman={sp:.4f} "
            f"top100 pred={np.mean(agg['pred']):.4f} "
            f"score={np.mean(agg['score']):.4f} "
            f"oracle={np.mean(agg['oracle']):.4f} "
            f"capture={capture:.3f}")


# ---------------------------------------------------------------------------
# Part A: scd dumps (feature regression, streaming ridge)
# ---------------------------------------------------------------------------
FEAT_BLOCKS = ['bev_a1', 'bev_a3', 'h_a1', 'z_a1', 'h_a3', 'z_a3']


def scd_rows(files):
    """Yield per-frame dicts with features/y/cls/frame split info."""
    for fi, f in enumerate(files):
        d = np.load(f, allow_pickle=False)
        n = int(d['meta_n_sel'])
        dec = d['decoded'][:n].astype(np.float32)
        anc = d['anchors'][:n].astype(np.float32)
        row_cls = d['anchor_cls'][:n].astype(np.int64)
        gt_box = d['gt_box'][:n] if 'gt_box' in d else None
        # gt_box may be per-GT (n_gt) not per-row; decide by shape
        gt_cls = None
        if 'gt_box' in d:
            if d['gt_box'].ndim >= 2 and d['gt_box'].shape[0] != n:
                gt_box = d['gt_box'].astype(np.float32)
                gt_cls = (d['gt_cls'][:n].astype(np.int64)
                          if d['gt_cls'].shape[0] == n else None)
            else:
                gt_box = d['gt_box'][:n].astype(np.float32)
        yield fi, d, n, dec, anc, row_cls, gt_box, gt_cls


def run_part_a(args, box_iou_rotated, LiDARInstance3DBoxes, res):
    pools = {
        'dkpdet_ep18': '/data/lurui/work_dirs/scd_probe_dump_20261205',
        'fwv1_ep14': '/data/lurui/work_dirs/scd_probe_dump_hcur_fwv1_20261205',
    }
    BLOCKS = ('bev_a3', 'h_a1', 'z_a1')   # float16 in RAM, cast at use
    for arm, root in pools.items():
        files = sorted(glob.glob(os.path.join(root, 'frames', '*.npz')))
        if args.smoke:
            files = files[:args.smoke]
        n_files = len(files)
        rng = np.random.RandomState(0)
        perm = rng.permutation(n_files)
        n_te = int(n_files * 0.3)
        te_set = set(perm[:n_te].tolist())

        # schema check + block dims from first frame
        f0 = np.load(files[0], allow_pickle=False)
        n0 = int(f0['meta_n_sel'])
        dims = {k: f0[k][:n0].shape[1] for k in BLOCKS}
        log(f"A/{arm}: {n_files} frames, block dims {dims}, "
            f"gt_box {f0['gt_box'].shape}, gt_cls {f0['gt_cls'].shape}, "
            f"n_sel {n0}")

        # pass 1: per-frame y + geometry + block features
        Y_list, G_list, C_list = [], [], []
        FB = {k: [] for k in BLOCKS}
        for fi, f in enumerate(files):
            d = np.load(f, allow_pickle=False)
            n = int(d['meta_n_sel'])
            dec = d['decoded'][:n].astype(np.float32)
            anc = d['anchors'][:n].astype(np.float32)
            row_cls = d['anchor_cls'][:n].astype(np.int64)
            gt_box = d['gt_box'].astype(np.float32)
            if gt_box.shape[0] == n:      # per-row GT (unexpected) -> per-frame
                pass
            # per-GT class: infer from matched rows (dump has no per-GT cls)
            gt_idx = d['gt_idx'][:n].astype(np.int64)
            ng = gt_box.shape[0]
            gcls = np.full(ng, -1, np.int64)
            for g in range(ng):
                m = gt_idx == g
                if m.any():
                    gcls[g] = np.bincount(row_cls[m], minlength=4).argmax()
            y = iou_dec_per_row(dec, gt_box, row_cls, gcls,
                                box_iou_rotated, LiDARInstance3DBoxes)
            Y_list.append(y)
            G_list.append(geom_feats(dec, anc))
            C_list.append(row_cls)
            for k in BLOCKS:
                FB[k].append(d[k][:n].astype(np.float16))
        Y = np.concatenate(Y_list, 0)
        G = np.concatenate(G_list, 0)
        C = np.concatenate(C_list, 0)
        FB = {k: np.concatenate(v, 0) for k, v in FB.items()}
        frame_id = np.arange(n_files, dtype=np.int32).repeat(
            np.array([len(y) for y in Y_list]))
        del Y_list, G_list, C_list
        onehot = np.eye(4, dtype=np.float32)[np.clip(C, 0, 3)]
        finite = np.isfinite(Y) & np.isfinite(G).all(1) & all(
            np.isfinite(FB[k]).all(1) for k in BLOCKS)
        log(f"A/{arm}: rows={len(Y)} finite={int(finite.sum())} "
            f"pos_frac(iou>=0.1)={float((Y >= 0.1).mean()):.3f}")

        te_m = np.isin(frame_id, list(te_set)) & finite
        tr_m = ~np.isin(frame_id, list(te_set)) & finite
        nz_te = np.nonzero(te_m)[0]

        def eval_variant(name, blocks, use_geom=True):
            parts = [FB[k].astype(np.float32) for k in blocks]
            if use_geom:
                parts += [G, onehot]
            X = np.concatenate(parts, 1) if len(parts) > 1 else parts[0]
            del parts
            W, mu, sd, ymu = ridge_solve(X[tr_m], Y[tr_m])
            p = ((X[te_m] - mu) / sd @ W + ymu).astype(np.float32)
            del X
            r2 = 1 - ((Y[te_m] - p) ** 2).sum() / \
                (((Y[te_m] - Y[te_m].mean()) ** 2).sum() + 1e-12)
            ra = np.argsort(np.argsort(p)).astype(np.float64)
            rb = np.argsort(np.argsort(Y[te_m])).astype(np.float64)
            sp = float(np.corrcoef(ra, rb)[0, 1])
            rr = np.random.RandomState(0)
            agg = {'pred': [], 'oracle': [], 'random': []}
            for fi in np.unique(frame_id[te_m]):
                fm = frame_id == fi
                y_f = Y[fm]
                n_f = len(y_f)
                kk = min(100, n_f)
                pm = np.full(n_f, -1.0, np.float32)
                rows = np.nonzero(fm)[0]
                sel = np.isin(rows, nz_te)
                pm[sel] = p[np.searchsorted(nz_te, rows[sel])]
                agg['pred'].append(float(
                    y_f[np.argsort(-pm, kind='mergesort')[:kk]].mean()))
                agg['oracle'].append(float(
                    y_f[np.argsort(-y_f, kind='mergesort')[:kk]].mean()))
                agg['random'].append(
                    float(y_f[rr.permutation(n_f)[:kk]].mean()))
            cap = ((np.mean(agg['pred']) - np.mean(agg['random'])) /
                   (np.mean(agg['oracle']) - np.mean(agg['random']) + 1e-12))
            out = {'r2': float(r2), 'spearman': sp,
                   'top100': {k: float(np.mean(v)) for k, v in agg.items()},
                   'capture_frac_of_random_oracle_gap': float(cap)}
            log(f"A/{arm} {name}: R2={r2:.4f} sp={sp:.3f} "
                f"pred={out['top100']['pred']:.4f} "
                f"oracle={out['top100']['oracle']:.4f} "
                f"rand={out['top100']['random']:.4f} cap={cap:.3f}")
            return out

        out_a = {}
        out_a['geom+class'] = eval_variant('geom+class', ())
        out_a['bev_a3+geom+class'] = eval_variant('bev_a3+geom+class',
                                                  ('bev_a3',))
        out_a['bev_a3+h_a1+z_a1+geom+class'] = eval_variant(
            'bev_a3+h_a1+z_a1+geom+class', ('bev_a3', 'h_a1', 'z_a1'))
        # per-class R2 on bev_a3+geom
        Xc = np.concatenate(
            [FB['bev_a3'].astype(np.float32), G, onehot], 1)
        per_class = {}
        for ci, cname in enumerate(CLASSES):
            mtr = tr_m & (C == ci)
            mte = te_m & (C == ci)
            if mtr.sum() < 2000 or mte.sum() < 500:
                per_class[cname] = {'n': int((C == ci).sum()), 'skipped': True}
                continue
            W, mu, sd, ymu = ridge_solve(Xc[mtr], Y[mtr])
            p = ((Xc[mte] - mu) / sd @ W + ymu).astype(np.float32)
            r2 = 1 - ((Y[mte] - p) ** 2).sum() / \
                (((Y[mte] - Y[mte].mean()) ** 2).sum() + 1e-12)
            per_class[cname] = {'n': int((C == ci).sum()), 'r2': float(r2)}
            log(f"A/{arm} per-class {cname}: R2={r2:.4f} "
                f"n={int((C == ci).sum())}")
        del Xc
        out_a['per_class_bev_a3_geom'] = per_class
        # negative control: permuted y, all-features variant
        Xall = np.concatenate(
            [FB[k].astype(np.float32) for k in BLOCKS] + [G, onehot], 1)
        rngn = np.random.RandomState(1)
        Yp = Y.copy()
        Yp[tr_m] = Yp[rngn.permutation(np.nonzero(tr_m)[0])]
        W, mu, sd, ymu = ridge_solve(Xall[tr_m], Yp[tr_m])
        p = ((Xall[te_m] - mu) / sd @ W + ymu)
        r2n = 1 - ((Y[te_m] - p) ** 2).sum() / \
            (((Y[te_m] - Y[te_m].mean()) ** 2).sum() + 1e-12)
        out_a['negative_control_permuted_r2'] = float(r2n)
        log(f"A/{arm}: permuted-control R2={r2n:.4f}")
        res['partA'][arm] = out_a
        del FB, Xall, Y, G, C, frame_id, onehot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', type=int, default=0)
    ap.add_argument('--out-dir',
                    default='docs/evidence/iou_pred_probe_20261206')
    args = ap.parse_args()
    import torch  # noqa: F401  (CPU only; fail fast if any .cuda() slips)
    from mmcv.ops import box_iou_rotated  # noqa: E402
    from mmdet3d.core.bbox.structures.lidar_box3d import (  # noqa: E402
        LiDARInstance3DBoxes)
    res = {'partA': {}, 'partB': {}, 'gates': {
        'GO': 'R2>=0.30 AND capture>=0.40', 'smoke': bool(args.smoke)}}
    log('PART B: c11 pools (geometry-only, same-row capture)')
    run_part_b(args, box_iou_rotated, LiDARInstance3DBoxes, res)
    log('PART A: scd pools (feature regression, streaming-free dense)')
    run_part_a(args, box_iou_rotated, LiDARInstance3DBoxes, res)
    os.makedirs(args.out_dir, exist_ok=True)
    suffix = '_smoke' if args.smoke else ''
    with open(os.path.join(args.out_dir, f'results{suffix}.json'), 'w') as f:
        json.dump(res, f, indent=2)
    log(f'DONE -> {args.out_dir}/results{suffix}.json')


if __name__ == '__main__':
    main()
