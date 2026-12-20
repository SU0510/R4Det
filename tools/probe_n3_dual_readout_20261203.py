#!/usr/bin/env python3
"""B/P3-n3-final for the n3 arm: linear vs MLP-128 dual readout on frozen
candidate state rows (the write head's own inputs, sampled at matched
source centres with the 3x3-avg context, sample_object_states).

Question (n3 mechanism core doubt): is the median-split residual label
information present in h/z at all, and is it linearly or only non-linearly
readable?  v1 P3-nl precedent: v1 head readable 0.854 while the generic
linear probe decayed 0.894@ep4 -> 0.556@ep18 and MLP did NOT recover it
(d54df28) -- information reorganization + decoder specialization.

Method (identical splits per checkpoint, AUC readings, scale-invariant):
  - linear: sklearn LogisticRegression(C=1, max_iter=2000)
  - mlp:    sklearn MLPClassifier(hidden_layer_sizes=(128,), alpha=1e-4,
            early_stopping) -- capacity class of the write head itself
Fit on the train-subset capture, evaluate on the val capture of the SAME
epoch/ckpt.  Pure CPU; reads p1n3 capture .pt files (rows + loss_labels,
which are call-order aligned across available edges).

Mid-term ep4/6/8/10 captures already on disk can be spliced by passing
them as additional --pair entries; the ep18 pair comes from the final
GPU capture.
"""
import argparse
import json
import time

import numpy as np
import torch


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pair', action='append', default=[],
                   help='ep=N:train.pt:val.pt (repeatable)')
    p.add_argument('--out', required=True)
    return p.parse_args()


def load_xy(payload, with_edge=False):
    """Flatten capture records -> (rows, labels[, edge_tag])."""
    xs, ys, es = [], [], []
    for rec in payload['records']:
        rows_arrs = rec.get('rows') or []
        labels_arrs = rec.get('loss_labels') or []
        edges = list(rec.get('logits_edge') or [])
        if len(edges) != len(labels_arrs):
            # counter-tag bug fallback: rebuild from availability
            edges = None
        for bi, (rows, labs) in enumerate(zip(rows_arrs, labels_arrs)):
            r = np.asarray(rows, dtype=np.float64)
            l = np.asarray(labs, dtype=np.float64).ravel()
            if r.size == 0:
                continue
            if r.shape[0] != l.shape[0]:
                raise AssertionError(
                    f'rows/labels mismatch batch {bi}: {r.shape} vs {l.shape}')
            xs.append(r)
            ys.append(l)
            if with_edge:
                es.extend([edges[bi] if edges else 'unknown'] * len(l))
    if not xs:
        return None, None, None
    feats = np.concatenate(xs, 0)
    labels = np.concatenate(ys, 0)
    if with_edge:
        return feats, labels, np.asarray(es)
    return feats, labels, None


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
    args = parse_args()
    if not args.pair:
        raise SystemExit('--pair ep=N:train.pt:val.pt required (repeatable)')
    specs = []
    for item in args.pair:
        parts = item.split(':', 2)
        if len(parts) != 3:
            raise SystemExit(f'bad --pair {item}')
        ep_token = parts[0].split('=', 1)[-1]  # accept 'N' or 'ep=N'
        specs.append((int(ep_token), parts[1], parts[2]))

    entries = []
    for ep, tr_path, va_path in specs:
        tr = torch.load(tr_path, map_location='cpu')
        va = torch.load(va_path, map_location='cpu')
        Xtr, ytr, _ = load_xy(tr)
        Xva, yva, _ = load_xy(va)
        if Xtr is None or Xva is None or ytr.min() == ytr.max() \
                or yva.min() == yva.max():
            entries.append(dict(epoch=ep, train_pt=tr_path, val_pt=va_path,
                                status='degenerate_or_empty'))
            print(f'[B] ep{ep} degenerate/empty', flush=True)
            continue
        entry = dict(epoch=ep, train_pt=tr_path, val_pt=va_path,
                     n_train=int(len(ytr)), n_val=int(len(yva)),
                     n_pos_train=int(ytr.sum()), n_pos_val=int(yva.sum()),
                     feat_dim=int(Xtr.shape[1]))
        for kind in ('linear', 'mlp'):
            t0 = time.time()
            va_auc, tr_auc = fit_probe(Xtr, ytr, Xva, yva, kind)
            entry[f'{kind}_val_auc'] = va_auc
            entry[f'{kind}_train_auc'] = tr_auc
            entry[f'{kind}_sec'] = round(time.time() - t0, 1)
        entries.append(entry)
        print(f'[B] ep{ep} linear {entry["linear_val_auc"]} '
              f'mlp {entry["mlp_val_auc"]} (n_train {entry["n_train"]})',
              flush=True)

    reading = dict(
        schema='n3_autopsy_dual_readout_v1', probe='B_p3n3_final',
        generated=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        method='LogisticRegression(C=1) vs MLP(128, alpha=1e-4, '
               'early_stopping) on frozen p1n3 capture rows (the write '
               'head\'s own inputs); fit on train-subset capture, eval on '
               'val capture, same ckpt; AUC scale-invariant',
        entries=entries)
    with open(args.out, 'w') as fh:
        json.dump(reading, fh, indent=2, sort_keys=True)
    print('saved', args.out)


if __name__ == '__main__':
    main()
