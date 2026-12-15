#!/usr/bin/env python3
"""F/edge-decomp for the n3 double-edge future-write arm.

Question: in the N=3 writeback tree the detector builds TWO edges per
sample -- old (t-2 -> t-1, weight 1) and recent (t-1 -> t, weight 2)
(future_write.py build_consecutive_future_write_edges L201-242).  Which
edge actually provides supervision and which edge is noise?  Per edge:
head AUC on its own median-split labels, class-balanced BCE (the exact
training formula, future_write_loss L306-341), logit std, and the share
of the combined weighted loss (weights normalized over available edges,
combine_future_write_edges).

Input: p1n3 capture .pt files from probe_fw_v1_autopsy_20261202.py
(probe='p1n3', wb-tree hooks) -- one or more, e.g. mid-term ep12 plus the
final ep18 capture, so a per-edge trend comes for free.  Pure CPU, no
model forward.

Edge identity per loss call is reconstructed from per-edge label
availability (the step skips unavailable edges, so call k maps to the
k-th AVAILABLE edge; the availability reconstruction follows the fixed
assemble_n3_candidates logic in probe_fw_v1_autopsy_20261202.py).
"""
import argparse
import json
import time

import numpy as np
import torch


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--capture', action='append', default=[],
                   help='ep18-style capture as ep=N:path (repeatable)')
    p.add_argument('--out', required=True)
    p.add_argument('--loss-weight', type=float, default=0.1,
                   help='training loss_weight (n3 config: 0.1)')
    return p.parse_args()


def edge_availability(meta):
    return [bool((m['labels'] > 0.5).any() and (m['labels'] <= 0.5).any())
            for m in meta]


def collect(payload):
    """Return per-edge pooled arrays: dict name -> {logits, labels}."""
    np_ = np
    per_edge = {}
    n_batches = 0
    for rec in payload['records']:
        if not rec.get('edge_meta'):
            continue
        metas = rec['edge_meta'][-1]           # last successful attempt
        logits_arrs = rec.get('logits') or []
        labels_arrs = rec.get('loss_labels') or []
        if not logits_arrs:
            continue
        avail_recon = [m['name'] for m in metas if edge_availability([m])[0]]
        if len(avail_recon) != len(logits_arrs):
            raise AssertionError(
                'available-edge reconstruction mismatch: '
                f'{len(avail_recon)} vs {len(logits_arrs)} calls')
        for name, lg, lb in zip(avail_recon, logits_arrs, labels_arrs):
            e = per_edge.setdefault(name, {'logits': [], 'labels': []})
            e['logits'].append(np_.asarray(lg, dtype=np.float64).ravel())
            e['labels'].append(np_.asarray(lb, dtype=np.float64).ravel())
        n_batches += 1
    out = {}
    for name, e in per_edge.items():
        out[name] = dict(
            logits=np_.concatenate(e['logits'], 0),
            labels=np_.concatenate(e['labels'], 0))
    return out, n_batches


def auc_score(y, s):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y)
    if len(y) == 0 or y.min() == y.max():
        return None
    return float(roc_auc_score(y, s))


def balanced_bce(logits, labels, loss_weight):
    """future_write_loss L306-341 exact formula on valid rows."""
    pos = labels > 0.5
    neg = ~pos
    n_pos, n_neg = int(pos.sum()), int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return None, n_pos, n_neg
    raw = np.logaddexp(0.0, logits) - labels * logits  # BCEWithLogits exact
    return float(loss_weight * 0.5 * (raw[pos].mean() + raw[neg].mean())), \
        n_pos, n_neg


def edge_weights(name):
    """Training weights: old=1, recent=2 (normalized in the combine step)."""
    return {'old': 1.0, 'recent': 2.0}.get(name, 1.0)


def main():
    args = parse_args()
    if not args.capture:
        raise SystemExit('--capture ep=N:path required (repeatable)')
    specs = []
    for item in args.capture:
        ep_token, path = item.split(':', 1)
        ep_token = ep_token.split('=', 1)[-1]  # accept 'N' or 'ep=N'
        specs.append((int(ep_token), path))
    entries = []
    for ep, path in specs:
        payload = torch.load(path, map_location='cpu')
        per_edge, n_batches = collect(payload)
        edge_stats = {}
        weighted = {}
        for name in sorted(per_edge):
            lg = per_edge[name]['logits']
            lb = per_edge[name]['labels']
            loss, n_pos, n_neg = balanced_bce(lg, lb, args.loss_weight)
            edge_stats[name] = dict(
                n=int(len(lb)), n_pos=n_pos, n_neg=n_neg,
                auc=auc_score(lb, lg),
                balanced_bce_weighted=loss,
                balanced_bce_unweighted=(None if loss is None
                                         else loss / args.loss_weight),
                logit_std=round(float(lg.std()), 4) if len(lg) > 1 else None,
                logit_mean=round(float(lg.mean()), 4),
                train_weight=edge_weights(name),
            )
            if loss is not None:
                weighted[name] = loss * edge_weights(name)
        total_w = sum(weighted.values()) or None
        for name in edge_stats:
            edge_stats[name]['loss_share_of_combined'] = (
                round(weighted[name] / total_w, 4)
                if total_w and name in weighted else None)
        entries.append(dict(
            epoch=ep, capture=path, n_batches=n_batches,
            ckpt=payload.get('ckpt'), edge_stats=edge_stats))
        print(f'[F] ep{ep}', json.dumps(
            {k: {kk: vv for kk, vv in v.items()
                 if kk in ('n', 'auc', 'balanced_bce_weighted',
                           'loss_share_of_combined')}
             for k, v in edge_stats.items()}), flush=True)

    reading = dict(
        schema='n3_autopsy_edge_decomp_v1', probe='F_edge_decomp',
        generated=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        loss_weight=args.loss_weight,
        weight_rule='old w=1, recent w=2 (L201-242); combined loss '
                    'normalizes weights over AVAILABLE edges; loss share = '
                    'weight*loss / sum(weight*loss)',
        entries=entries,
        note='AUC/bce computed from captured head logits on the head\'s own '
             'median-split labels; per-edge identity rebuilt from label '
             'availability (counter-tag bug safe, same rule as '
             'assemble_n3_candidates)')
    with open(args.out, 'w') as fh:
        json.dump(reading, fh, indent=2, sort_keys=True)
    print('saved', args.out)


if __name__ == '__main__':
    main()
