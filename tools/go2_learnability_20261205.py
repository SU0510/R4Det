"""GO-2 probe step 3: state learnability readout (CPU, 2026-12-05).

Reuses the section 272-274 / existence-triage protocol: per-sample state
feature row = the row with the HIGHEST anchor-IoU among the dump rows
assigned to that GT (gt_idx == g) in the t-1 frame's state dump (the
"object state reading"; an approximation -- rows come from a fixed
pos_iou=0.1/pos_cap=250/200-negatives selection, so GTs without any
selected row are dropped and coverage is reported).  Samples are the
census matched pairs; the label is the GO-2 future-quality binary label.

Readouts (logistic, StandardScaler, GroupKFold(5) OOF AUC grouped by
t-1 frame id, class one-hot appended):
  f_cur        : bev_a1 from the fwv1 dump (current-frame readable proxy)
  unshaped_hz  : h_a1 + z_a1 from the unshaped (DKP-det ep18) dump
  shaped_hz    : hcur_a1 + zcur_a1 from the fwv1 ep14 dump
  control_hz   : hcur_a1 + zcur_a1 from the DKP ep18 hcur dump
                 (same state type, unshaped model -- isolates shaping
                 from state type)
plus each state + f_cur.  Gate: AUC(shaped_hz + f_cur) - AUC(f_cur)
>= +0.02; the unshaped increment is the comparison arm.

Run with the r4det env python, OMP_NUM_THREADS<=8.
"""
import argparse
import json
import os

import numpy as np

PC_RANGE = [0, -40.0, 70.4, 40.0]
CLASS_NAMES = ['Pedestrian', 'Cyclist', 'Car', 'Truck']


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--labels', required=True, help='labels_<tag>.npz')
    p.add_argument('--dump-unshaped', required=True,
                   help='scd_probe_dump_20261205 (DKP ep18, h_a1/z_a1)')
    p.add_argument('--dump-shaped', required=True,
                   help='scd_probe_dump_hcur_fwv1_20261205')
    p.add_argument('--dump-control', default='',
                   help='scd_probe_dump_hcur_20261205 (DKP ep18 hcur)')
    p.add_argument('--out-dir', required=True)
    p.add_argument('--tag', default='fwv1_ep14')
    return p.parse_args()


def oof_auc(X, y, groups, C=0.05, seed=0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    oof = np.full(len(y), np.nan)
    gkf = GroupKFold(n_splits=5)
    for tr, te in gkf.split(X, y, groups):
        if len(np.unique(y[tr])) < 2:
            oof[te] = float(y[tr].mean())
            continue
        clf = make_pipeline(StandardScaler(), LogisticRegression(
            C=C, solver='lbfgs', max_iter=2000, random_state=seed))
        clf.fit(X[tr], y[tr])
        oof[te] = clf.predict_proba(X[te])[:, 1]
    assert not np.isnan(oof).any()
    if len(np.unique(y)) < 2:
        return 0.5, oof
    return float(roc_auc_score(y, oof)), oof


def frame_gt_rows(z, gt_idx, keys):
    """Return the max-anchor-iou row for this GT from a loaded frame
    dump, or None if no row is assigned to this GT."""
    gidx = z['gt_idx']
    m = np.nonzero(gidx == gt_idx)[0]
    if len(m) == 0:
        return None
    iou = z['iou'][m].astype(np.float64)
    best = int(m[int(np.argmax(iou))])
    return np.concatenate([z[k][best].astype(np.float32) for k in keys])


def build_features(labels, dumps, progress=True):
    """dumps: dict name -> dict(dir=..., keys=(...)).  Returns dict
    name -> ((n, D) float32 matrix, coverage mask), frame-grouped reads,
    plus the per-sample history-validity mask of the source frame."""
    n = len(labels['cls'])
    src_frame = labels['src_frame'].astype(np.int64)
    src_gt = labels['src_gt'].astype(np.int64)
    cls = labels['cls'].astype(np.int64)
    onehot = np.zeros((n, 4), np.float32)
    onehot[np.arange(n), cls] = 1.0
    mats = {name: np.zeros(n, object) for name in dumps}
    cov = {name: np.zeros(n, bool) for name in dumps}
    hist_valid = np.zeros(n, bool)
    order = np.argsort(src_frame, kind='stable')
    k = 0
    while k < n:
        f = src_frame[order[k]]
        j = k
        while j < n and src_frame[order[j]] == f:
            j += 1
        for name, d in dumps.items():
            path = os.path.join(d['dir'], 'frames', f'val_{f:05d}.npz')
            z = np.load(path) if os.path.exists(path) else None
            if z is not None and 'meta_frame_valid' in z:
                fv = z['meta_frame_valid']
                hist_valid[order[k:j]] = bool(fv[-1]) if len(fv) else True
            for idx in order[k:j]:
                if z is None:
                    continue
                row = frame_gt_rows(z, int(src_gt[idx]), d['keys'])
                if row is not None:
                    mats[name][idx] = row
                    cov[name][idx] = True
        if progress and (j // 5000) != (k // 5000):
            print(f'  features {j}/{n}', flush=True)
        k = j
    out = {}
    for name in dumps:
        ok = cov[name]
        D = len(mats[name][np.nonzero(ok)[0][0]]) if ok.any() else 0
        X = np.zeros((n, D), np.float32)
        if ok.any():
            X[ok] = np.stack(list(mats[name][ok])).astype(np.float32)
        out[name] = (X, ok)
    return out, onehot, hist_valid


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    lab = np.load(args.labels)
    cls = lab['cls'].astype(np.int64)
    y = lab['label'].astype(np.float64)
    src_frame = lab['src_frame'].astype(np.int64)

    dumps = dict(
        f_cur=dict(dir=args.dump_shaped, keys=('bev_a1',)),
        unshaped_hz=dict(dir=args.dump_unshaped, keys=('h_a1', 'z_a1')),
        shaped_hz=dict(dir=args.dump_shaped,
                       keys=('hcur_a1', 'zcur_a1')),
    )
    if args.dump_control:
        dumps['control_hz'] = dict(dir=args.dump_control,
                                   keys=('hcur_a1', 'zcur_a1'))

    feats, onehot, hist_valid = build_features(lab, dumps)
    groups = src_frame

    result = dict(tag=args.tag, labels=args.labels, n=int(len(y)),
                  gates=dict(shaped_increment_min=0.02), readouts={})
    for name in dumps:
        X, ok = feats[name]
        sub = {'n': int(ok.sum()),
               'coverage': float(ok.mean()),
               'pos_rate': float(y[ok].mean())}
        Xo = np.concatenate([X[ok], onehot[ok]], 1)
        a_main, _ = oof_auc(Xo, y[ok], groups[ok], C=0.05)
        a_sens, _ = oof_auc(Xo, y[ok], groups[ok], C=1.0)
        sub['auc_C0.05'] = a_main
        sub['auc_C1.0'] = a_sens
        result['readouts'][name] = sub
        print(f'[readout] {name}: n={sub["n"]} cov={sub["coverage"]:.3f} '
              f'AUC(C=.05)={a_main:.4f} AUC(C=1)={a_sens:.4f}', flush=True)

    # combination readouts: state + f_cur, on the intersection coverage
    def combo_block(mask, tag):
        n_sub = int(mask.sum())
        Xf = np.concatenate([feats['f_cur'][0][mask], onehot[mask]], 1)
        a_f, _ = oof_auc(Xf, y[mask], groups[mask], C=0.05)
        result['readouts'][f'f_cur_{tag}'] = dict(
            n=n_sub, auc_C0_05=a_f, coverage=float(mask.mean()))
        print(f'[readout] f_cur ({tag}, n={n_sub}): AUC={a_f:.4f}',
              flush=True)
        for sname in ('shaped_hz', 'unshaped_hz', 'control_hz'):
            if sname not in feats:
                continue
            Xs = np.concatenate([feats[sname][0][mask],
                                 feats['f_cur'][0][mask], onehot[mask]], 1)
            a_s, _ = oof_auc(Xs, y[mask], groups[mask], C=0.05)
            inc = a_s - a_f
            result['readouts'][f'{sname}+f_cur_{tag}'] = dict(
                n=n_sub, auc_C0_05=a_s, increment_vs_f_cur=float(inc))
            print(f'[readout] {sname}+f_cur ({tag}): AUC={a_s:.4f} '
                  f'increment={inc:+.4f}', flush=True)

    ok_all = np.ones(len(y), bool)
    for name in dumps:
        ok_all &= feats[name][1]
    combo_block(ok_all, 'allframes')
    combo_block(ok_all & hist_valid, 'histvalid')
    result['n_hist_valid'] = int((ok_all & hist_valid).sum())

    result['gate_shaped'] = bool(
        result['readouts'].get('shaped_hz+f_cur_allframes', {})
        .get('increment_vs_f_cur', -1.0) >= 0.02)
    result['gate_unshaped'] = bool(
        result['readouts'].get('unshaped_hz+f_cur_allframes', {})
        .get('increment_vs_f_cur', -1.0) >= 0.02)
    result['gate_shaped_histvalid'] = bool(
        result['readouts'].get('shaped_hz+f_cur_histvalid', {})
        .get('increment_vs_f_cur', -1.0) >= 0.02)
    path = os.path.join(args.out_dir, f'learnability_{args.tag}.json')
    with open(path, 'w') as f:
        json.dump(result, f, indent=2)
    print('[saved]', path)


if __name__ == '__main__':
    main()
