#!/usr/bin/env python3
"""n3 label-semantics verification + fair per-edge head readouts (2026-12-03).

Read-only analysis of an existing p1n3 capture.  Establishes, at formula
level, what the n3 (writeback tree) future-write supervision target is, and
computes the metrics that are fair for that target:

  * binary target        = per-step median split of ego-removed relative-motion
                           residual over MATCHED same-class GT pairs
                           (writeback tree me_rssm/future_write.py,
                           build_batch_future_write_target + _median_split_labels)
  * head AUC vs that binary target (the actual training objective readout)
  * Spearman/Pearson(logits, continuous residual) -- the continuous analogue,
   recommended as the fair §262.5 gate metric for n3
  * v1-style existence AUC is NOT computable on this capture: every candidate
   is a matched (persisted) pair, no vanished object is ever scored.

The continuous residual is recomputed from the captured fw_frames with the
writeback tree's own builder (CPU, deterministic); recomputed labels/centres
are cross-checked against the captured edge_meta as a probe-validity gate.

Traps honored: OMP<=4 (caller), training_old_version not needed (builder
module imports torch only), snapshot tree imported read-only, no snapshot
writes, smoke-first workflow (--capture pointing at smoke_p1n3_capture.pt).
"""
import argparse
import json
import os
import sys

import numpy as np

WS = os.path.dirname(os.path.abspath(__file__))
N3SNAP = '/data/lurui/source/r4det_e271dbe_writeback_20261113'
PC_RANGE = (0, -39.68, -4, 69.12, 39.68, 2)
MATCH_DIST = 2.0
MIN_PAIRS = 2
CLASS_NAMES = ('Pedestrian', 'Cyclist', 'Car', 'Truck')


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--capture', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--limit-records', type=int, default=0,
                   help='smoke: cap on records processed (0 = all)')
    return p.parse_args()


def auc_score(y, s):
    y = np.asarray(y).astype(np.int64)
    s = np.asarray(s, dtype=np.float64)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(s, kind='mergesort')
    ranks = np.empty(len(s), dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1)
    # average ranks for ties
    sorted_s = s[order]
    i = 0
    while i < len(sorted_s):
        j = i
        while j + 1 < len(sorted_s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    r_pos = ranks[y == 1].sum()
    return float((r_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def spearman(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 2:
        return None
    rx = np.argsort(np.argsort(x, kind='mergesort'),
                    kind='mergesort').astype(np.float64)
    ry = np.argsort(np.argsort(y, kind='mergesort'),
                    kind='mergesort').astype(np.float64)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    if denom <= 0:
        return None
    return float((rx * ry).sum() / denom)


def pearson(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 2:
        return None
    x = x - x.mean()
    y = y - y.mean()
    denom = np.sqrt((x ** 2).sum() * (y ** 2).sum())
    if denom <= 0:
        return None
    return float((x * y).sum() / denom)


def main():
    args = parse_args()
    import torch

    # Import the writeback tree's builder read-only; assert provenance.
    sys.path.insert(0, N3SNAP)
    from me_rssm.future_write import build_batch_future_write_target \
        as build_target
    import me_rssm.future_write as fw_mod
    assert os.path.realpath(fw_mod.__file__).startswith(
        os.path.realpath(N3SNAP)), fw_mod.__file__

    payload = torch.load(args.capture, map_location='cpu')
    # per-candidate class join reuses the proven assemble join
    sys.path.insert(0, WS)
    import probe_fw_v1_autopsy_20261202 as probe
    rows = probe.assemble_n3_candidates(payload)

    per_edge = {}
    recon = dict(n_records=0, n_edges=0, label_mismatch=0,
                 center_max_abs_diff=0.0, n_pairs_total=0)
    accum = {}

    records = payload['records']
    if args.limit_records:
        records = records[:args.limit_records]
    for ri, rec in enumerate(payload['records']):
        in_scope = (args.limit_records == 0 or ri < args.limit_records)
        if not rec.get('edge_meta'):
            continue
        if not in_scope:
            continue
        recon['n_records'] += 1
        metas = rec['edge_meta'][-1]
        frames = rec['fw_frames'][-1]
        fw_labels = rec['fw_labels'][-1]
        fw_valid = rec['fw_valid'][-1]
        logits_arrs = rec.get('logits') or []
        labels_arrs = rec.get('loss_labels') or []
        logits_edges = list(rec.get('logits_edge') or [])
        # rebuild avail sequence exactly like the proven join does
        avail_recon = [m['name'] for m in metas
                       if (m['labels'] > 0.5).any()
                       and (m['labels'] <= 0.5).any()]
        if len(avail_recon) == len(logits_arrs):
            logits_edges = avail_recon
        if len(logits_arrs) != len(labels_arrs):
            raise AssertionError(f'record {ri}: logits/labels call mismatch')

        frame_valid_t = [torch.as_tensor(fv).bool() for fv in fw_valid]
        for ci, name in enumerate(logits_edges):
            meta = next(m for m in metas if m['name'] == name)
            si = int(meta['source_index'])
            tgt = build_target(
                [torch.as_tensor(np.asarray(f)) for f in frames[si]],
                [torch.as_tensor(np.asarray(l)) for l in fw_labels[si]],
                [torch.as_tensor(np.asarray(f))
                 for f in frames[si + 1]],
                [torch.as_tensor(np.asarray(l)) for l in fw_labels[si + 1]],
                (frame_valid_t[si] & frame_valid_t[si + 1]).tolist(),
                PC_RANGE, 'cpu', match_dist=MATCH_DIST,
                min_pairs_per_sample=MIN_PAIRS)
            meta_lab = np.asarray(meta['labels']).astype(np.float64)
            new_lab = tgt['labels'].numpy().astype(np.float64)
            if len(new_lab) != len(meta_lab):
                raise AssertionError(
                    f'record {ri} edge {name}: pair count drift '
                    f'{len(new_lab)} vs {len(meta_lab)} (recompute failed)')
            mismatch = int((new_lab != meta_lab).sum())
            cdiff = float(np.abs(
                tgt['centers'].numpy() - np.asarray(meta['centers'])).max()) \
                if len(new_lab) else 0.0
            recon['n_edges'] += 1
            recon['label_mismatch'] += mismatch
            recon['center_max_abs_diff'] = max(
                recon['center_max_abs_diff'], cdiff)
            recon['n_pairs_total'] += len(new_lab)

            logits = np.asarray(logits_arrs[ci]).astype(np.float64)
            resid = tgt['residual'].numpy().astype(np.float64)
            sample_ids = np.asarray(meta['sample_ids']).astype(int)
            if len(logits) != len(resid):
                raise AssertionError(
                    f'record {ri} edge {name}: logits/residual length '
                    f'{len(logits)} vs {len(resid)}')
            a = accum.setdefault(name, dict(
                logits=[], labels=[], resid=[], sample_ids=[]))
            a['logits'].append(logits)
            a['labels'].append(meta_lab)
            a['resid'].append(resid)
            a['sample_ids'].append(sample_ids)

    # per-class tags from the proven join (order = records x avail calls)
    cand_cls = []
    for r in rows:
        if r is None or r['logits'] is None:
            continue
        cand_cls.append(r['cand_cls'])
    cand_cls = np.concatenate([c for c in cand_cls if len(c)], 0) \
        if any(len(c) for c in cand_cls) else np.zeros(0, dtype=int)

    def summarize(logits, labels, resid, cls):
        n = len(labels)
        out = dict(
            n=int(n),
            n_pos=int((labels > 0.5).sum()),
            n_neg=int((labels <= 0.5).sum()),
            pos_frac=float((labels > 0.5).mean()) if n else None,
            auc_binary_target=auc_score(labels, logits),
            auc_residual_selfcheck=auc_score(labels, resid),
            spearman_logit_residual=spearman(logits, resid),
            pearson_logit_residual=pearson(logits, resid),
        )
        if cls is not None and len(cls) == n:
            per_class = {}
            for ci, cname in enumerate(CLASS_NAMES):
                m = cls == ci
                if m.sum():
                    per_class[cname] = dict(
                        n=int(m.sum()),
                        auc_binary_target=auc_score(labels[m], logits[m]),
                        spearman_logit_residual=spearman(
                            logits[m], resid[m]))
            out['per_class'] = per_class
        return out

    for name, a in sorted(accum.items()):
        logits = np.concatenate(a['logits'], 0)
        labels = np.concatenate(a['labels'], 0)
        resid = np.concatenate(a['resid'], 0)
        cls = None
        # per-edge class slice: re-walk the global avail-call order
        sel, off = [], 0
        for r in rows:
            if r is None or r['logits'] is None:
                continue
            for ci, nm in enumerate(r['logits_edges']):
                k = len(r['logits_calls'][ci])
                if nm == name:
                    sel.append(cand_cls[off:off + k])
                off += k
        if sel and sum(len(s) for s in sel) == len(labels):
            cls = np.concatenate(sel, 0)
        per_edge[name] = summarize(logits, labels, resid, cls)

    pooled_logits = np.concatenate(
        [np.concatenate(a['logits'], 0) for a in accum.values()], 0) \
        if accum else np.zeros(0)
    pooled_labels = np.concatenate(
        [np.concatenate(a['labels'], 0) for a in accum.values()], 0) \
        if accum else np.zeros(0)
    pooled_resid = np.concatenate(
        [np.concatenate(a['resid'], 0) for a in accum.values()], 0) \
        if accum else np.zeros(0)
    pooled = summarize(pooled_logits, pooled_labels, pooled_resid, None) \
        if len(pooled_logits) else dict(n=0)

    # v1-comparable existence AUC: structurally impossible on this capture
    n_unmatched_scored = 0  # candidates are matched pairs only, by design

    reading = dict(
        schema='fw_v1_autopsy_n3_label_semantics_v1',
        probe='P1-n3 label semantics + fair per-edge head readouts',
        capture=args.capture,
        ckpt=payload.get('ckpt'),
        label_semantics=dict(
            formula=(
                'residual_i = ||(c_target - c_source)_i - median_j(c_target '
                '- c_source)_j|| ; label_i = 1 if residual_i in top '
                'ceil(n/2) of the step-pool else 0; step-pool = all matched '
                'same-class pairs (greedy nearest one-to-one, centre dist '
                '<= 2.0 m, labels>=0, BEV-range filtered) across the batch '
                'for that edge; loss = class-balanced BCE only when both '
                'classes present, edges combined 1/3 old + 2/3 recent'),
            is_binary=True,
            is_existence_or_persistence=False,
            both_classes_are_matched_objects=True,
            source='/data/lurui/source/r4det_e271dbe_writeback_20261113/'
                   'me_rssm/future_write.py: '
                   'build_batch_future_write_target + _median_split_labels',
            semantics_change_vs_preregistration=(
                '§258.1 preregistered persistence labels (unmatched source '
                'GT = negative); §262.1 amended to median-split ego-removed '
                'relative-motion residual because persistence was 96.2% '
                'positive and class-balanced BCE degenerated'),
        ),
        existence_auc_comparable_with_v1=dict(
            computable=False,
            reason=('every n3 candidate is a matched/persisted pair; no '
                    'vanished (unmatched) source GT is ever scored by the '
                    'head in this capture, so a v1-style existence AUC '
                    '(0.854 reference) is undefined here'),
            n_unmatched_candidates_scored=n_unmatched_scored),
        n_candidates=pooled.get('n'),
        per_edge=per_edge,
        pooled=pooled,
        recompute_validation=recon,
        fair_metric_recommendation=(
            'gate §262.5 on n3-native metrics: auc_binary_target (head vs '
            'its own median-split objective) and spearman_logit_residual '
            '(continuous ranking of ego-removed relative motion); do NOT '
            'compare numerically against v1 existence AUC 0.854 (different '
            'label semantics and different candidate population)'),
        cross_card_note=('n3/control train on GPU6, capture on GPU5 '
                         '(cross-card diagnostic, in-place annotation per '
                         '§239 format)'),
    )
    with open(args.out, 'w') as fh:
        json.dump(reading, fh, indent=2, sort_keys=True)
    print('[n3-semantics]', json.dumps(dict(
        n=pooled.get('n'),
        per_edge={k: dict(
            auc=v['auc_binary_target'],
            spearman=v['spearman_logit_residual'])
            for k, v in per_edge.items()},
        label_mismatch=recon['label_mismatch'],
        center_max_abs_diff=recon['center_max_abs_diff'])), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
