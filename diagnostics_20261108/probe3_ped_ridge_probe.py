#!/usr/bin/env python
"""Probe 3: Pedestrian stratified linear feature probe (ridge).

Input: ped_probe_features.npz produced by probe2_gate_delta_stats.py
  feat_hz     (M, 512)  published aligned RSSM h/z pooled at the SGCB
                        sampling point (decoded Pedestrian-positive anchor
                        centre)
  feat_level  (M, 256)  fused BEV level feature pooled at the same point
  res_cx, res_cy (M,)   GT - decoded centre residuals (metres)
  frame       (M,)      frame index (split unit)

Protocol: deterministic 70/30 frame-level split (seed 20261108), features
standardised on the train split, ridge alpha selected by 5-fold CV on train
over [1e-2, 1e-1, 1, 10, 100], metrics on the held-out test split:
  - identity baseline: predict 0 -> MAE = mean|y|, R2 <= 0
  - ridge per feature set: (a) h+z aligned states, (b) fused BEV level feat,
    (c) concat (bonus)
Report delta-R2 and delta-MAE vs identity.
"""
import argparse
import json

import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

SPLIT_SEED = 20261108
ALPHAS = [1e-2, 1e-1, 1.0, 10.0, 100.0]


def eval_probe(Xtr, ytr, Xte, yte):
    sc = StandardScaler().fit(Xtr)
    Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)
    groups = np.arange(len(ytr))  # placeholder; frame grouping already done
    cv = GroupKFold(n_splits=5)
    # GroupKFold needs groups; use contiguous blocks of 5 as pseudo-groups so
    # CV folds are non-random but consistent (documented).
    pseudo = (np.arange(len(ytr)) % 5)
    model = RidgeCV(alphas=ALPHAS, cv=list(cv.split(Xtr_s, ytr, pseudo)))
    model.fit(Xtr_s, ytr)
    pred = model.predict(Xte_s)
    mae = float(np.mean(np.abs(pred - yte)))
    ss_res = float(np.sum((yte - pred) ** 2))
    ss_tot = float(np.sum((yte - yte.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float('nan')
    return mae, r2, float(model.alpha_)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--npz', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    z = np.load(args.npz)
    frames = z['frame']
    rng = np.random.default_rng(SPLIT_SEED)
    uniq = np.unique(frames)
    perm = rng.permutation(uniq)
    n_tr = int(round(0.7 * len(perm)))
    tr_frames = set(perm[:n_tr].tolist())
    is_tr = np.array([f in tr_frames for f in frames])

    res = dict(
        n_records=int(len(frames)),
        n_frames=int(len(uniq)),
        n_train=int(is_tr.sum()),
        n_test=int((~is_tr).sum()),
        targets={},
    )
    for tgt in ('res_cx', 'res_cy'):
        y = z[tgt].astype(np.float64)
        ytr, yte = y[is_tr], y[~is_tr]
        ident_mae = float(np.mean(np.abs(yte)))
        ident_r2 = float(1.0 - np.sum(yte ** 2) / np.sum((yte - yte.mean()) ** 2)
                         ) if np.sum((yte - yte.mean()) ** 2) > 0 else 0.0
        entry = dict(identity_mae=ident_mae, identity_r2=ident_r2)
        for name, key in (('hz_aligned', 'feat_hz'),
                          ('bev_level', 'feat_level'),
                          ('concat', None)):
            X = (np.concatenate([z['feat_hz'], z['feat_level']], 1)
                 if key is None else z[key]).astype(np.float64)
            mae, r2, alpha = eval_probe(X[is_tr], ytr, X[~is_tr], yte)
            entry[name] = dict(
                mae=mae, r2=r2, alpha=alpha,
                d_mae_vs_identity=mae - ident_mae,
                d_r2_vs_identity=r2 - ident_r2)
        res['targets'][tgt] = entry

    with open(args.out, 'w') as fp:
        json.dump(res, fp, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == '__main__':
    main()
