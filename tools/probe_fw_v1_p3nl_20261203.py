"""P3-nl (2026-12-03): non-linear readout probe on frozen P3 captures.

Question (§263 open item #1): v1's linearly-readable persistence info in h
declines over training (P3': 0.894@ep4 -> 0.556@ep18) while the write head's
own AUC stays 0.854.  Did the persistence information migrate into a
non-linear subspace, or was it compressed away?

Method: on the SAME frozen captures as P3' (candidate state rows = the write
head's own inputs), fit two probes per checkpoint with identical splits:
  - linear: sklearn LogisticRegression (sanity: must reproduce P3')
  - mlp:    sklearn MLPClassifier, one hidden layer 128 (capacity class of
            the write head itself), fixed seed
Readings are AUCs (scale-invariant); train AUC kept for overfit check.

Pure CPU, reads the capture .pt files, no model forward.
"""
import argparse
import glob
import json
import time

import numpy as np
import torch


def load_xy(path):
    d = torch.load(path, map_location='cpu')
    xs, ys = [], []
    for rec in d['records']:
        for rows, labs, valid in zip(
                rec['rows'], rec['loss_labels'], rec['loss_valid']):
            r = np.asarray(rows, dtype=np.float64)
            l = np.asarray(labs, dtype=np.float64)
            v = np.asarray(valid, dtype=bool)
            if r.size == 0:
                continue
            if v.shape[0] == r.shape[0]:
                r = r[v]
                l = l[v]
            if r.size == 0:
                continue
            xs.append(r)
            ys.append(l)
    if not xs:
        return None, None
    return np.concatenate(xs, 0), np.concatenate(ys, 0)


def auc_score(y, s):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y)
    if len(y) == 0 or y.min() == y.max():
        return None
    return float(roc_auc_score(y, s))


def fit_probe(Xtr, ytr, Xva, yva, kind):
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    if kind == 'linear':
        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=1.0, max_iter=2000, random_state=0))
    else:
        clf = make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(128,), alpha=1e-4,
                          max_iter=300, random_state=0,
                          early_stopping=True, n_iter_no_change=10))
    clf.fit(Xtr, ytr)
    return auc_score(yva, clf.predict_proba(Xva)[:, 1]), \
        auc_score(ytr, clf.predict_proba(Xtr)[:, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cap-dir', default='/data/lurui/work_dirs/fw_v1_autopsy_20261202')
    ap.add_argument('--out', default='/home/lurui/workspace/R4Det/docs/'
                    'evidence/fw_v1_autopsy_20261202/p3nl_readings.json')
    args = ap.parse_args()

    spec = []
    for ep in (2, 4, 6, 8, 10, 12, 14, 16, 18):
        spec.append(('v1', ep,
                     f'{args.cap_dir}/p3_v1_ep{ep}_train.pt',
                     f'{args.cap_dir}/p3_v1_ep{ep}_val.pt'))
    for ep in (12, 18):
        spec.append(('base', ep,
                     f'{args.cap_dir}/p3_base_ep{ep}_train.pt',
                     f'{args.cap_dir}/p3_base_ep{ep}_val.pt'))

    readings = {}
    for arm, ep, tr, va in spec:
        if not (glob.glob(tr) and glob.glob(va)):
            readings[f'{arm}_ep{ep}'] = 'missing'
            continue
        Xtr, ytr = load_xy(tr)
        Xva, yva = load_xy(va)
        if Xtr is None or Xva is None or \
                ytr.min() == ytr.max() or yva.min() == yva.max():
            readings[f'{arm}_ep{ep}'] = 'degenerate'
            continue
        entry = dict(n_train=int(len(ytr)), n_val=int(len(yva)),
                     n_pos_train=int(ytr.sum()), n_pos_val=int(yva.sum()),
                     feat_dim=int(Xtr.shape[1]))
        for kind in ('linear', 'mlp'):
            t0 = time.time()
            va_auc, tr_auc = fit_probe(Xtr, ytr, Xva, yva, kind)
            entry[f'{kind}_val_auc'] = va_auc
            entry[f'{kind}_train_auc'] = tr_auc
            entry[f'{kind}_sec'] = round(time.time() - t0, 1)
        readings[f'{arm}_ep{ep}'] = entry
        print(f'[{arm} ep{ep}] linear {entry["linear_val_auc"]} '
              f'mlp {entry["mlp_val_auc"]} '
              f'(n_train {entry["n_train"]}, '
              f'pos {entry["n_pos_train"]})', flush=True)

    with open(args.out, 'w') as fh:
        json.dump(dict(
            schema='fw_v1_autopsy_p3nl_v1', probe='P3nl_nonlinear_readout',
            generated=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
            method='sklearn LogisticRegression(C=1) vs MLP(128, alpha=1e-4, '
                   'early_stopping) on frozen P3 capture features; identical '
                   'splits as P3; AUC scale-invariant', readings=readings),
            fh, indent=2, sort_keys=True)
    print('saved', args.out)


if __name__ == '__main__':
    main()
