#!/usr/bin/env python3
"""Trunk (n3pkg consecutive-layout) existence-AUC readings from autopsy
probe captures.

The p1n3 val-loader capture fills logits/loss_labels/prev_labels per
record; assemble_candidates' center-alignment extras are not needed for
the prereg AUC gate (trunk §3: ep6-8 existence AUC >= 0.70), so this
analyzer pools directly over records -- same scale-invariant readout
family as the h2/Q4 AUC readings.

Per-class AUC uses prev_labels (source-GT class per candidate, aligned
row-for-row with the loss labels).
"""
import argparse
import json
import os
import sys

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--captures', nargs='+', required=True)
    ap.add_argument('--readings-out', required=True)
    args = ap.parse_args()

    from sklearn.metrics import roc_auc_score
    logits_all, labels_all, cls_all = [], [], []
    per_capture = []
    for path in args.captures:
        import torch
        payload = torch.load(path, map_location='cpu')
        lg, lb, cl = [], [], []
        for rec in payload['records']:
            a = rec.get('logits')
            b = rec.get('loss_labels')
            c = rec.get('prev_labels')
            if a is None or b is None:
                continue
            # per-call appends make ragged lists -- flatten element-wise
            def _flat(x):
                if x is None:
                    return []
                out = []
                for item in (x if isinstance(x, (list, tuple)) else [x]):
                    try:
                        out.append(np.asarray(item, dtype=np.float64)
                                   .reshape(-1))
                    except (ValueError, TypeError):
                        pass
                return np.concatenate(out, 0) if out else np.zeros(0)
            fa, fb = _flat(a), _flat(b)
            if fa.size == 0 or fa.shape != fb.shape:
                continue
            lg.append(fa)
            lb.append(fb)
            if c is not None:
                cl.append(_flat(c)[:fa.size])
        lg = np.concatenate(lg, 0) if lg else np.zeros(0)
        lb = np.concatenate(lb, 0) if lb else np.zeros(0)
        entry = dict(capture=os.path.basename(path), n_rows=int(lg.size))
        if lg.size and len(np.unique(lb)) == 2:
            entry['auc_overall'] = float(roc_auc_score(lb, lg))
        else:
            entry['auc_overall'] = None
        logits_all.append(lg)
        labels_all.append(lb)
        cls_all.append(np.concatenate(cl, 0) if cl else None)
        per_capture.append(entry)

    logits = np.concatenate([a for a in logits_all if a.size], 0) \
        if any(a.size for a in logits_all) else np.zeros(0)
    labels = np.concatenate([a for a in labels_all if a.size], 0) \
        if any(a.size for a in labels_all) else np.zeros(0)
    reading = dict(
        schema='trunk_auc_v1', n_rows=int(logits.size),
        per_capture=per_capture, auc_overall=None, auc_per_class={})
    if logits.size and len(np.unique(labels)) == 2:
        reading['auc_overall'] = float(roc_auc_score(labels, logits))
        cls = [c for c in cls_all if c is not None]
        if cls:
            cc = np.concatenate(cls, 0)
            if cc.size == logits.size:
                for cid in np.unique(cc):
                    m = cc == cid
                    if m.sum() >= 20 and len(np.unique(labels[m])) == 2:
                        reading['auc_per_class'][int(cid)] = dict(
                            n=int(m.sum()),
                            auc=float(roc_auc_score(labels[m], logits[m])))
    os.makedirs(os.path.dirname(os.path.abspath(args.readings_out)),
                exist_ok=True)
    with open(args.readings_out, 'w') as fh:
        json.dump(reading, fh, indent=2, sort_keys=True)
    print(json.dumps(dict(auc_overall=reading['auc_overall'],
                          n_rows=reading['n_rows'],
                          auc_per_class=reading['auc_per_class']),
                     indent=1, sort_keys=True))


if __name__ == '__main__':
    main()
