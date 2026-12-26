"""D2 final gate (mech gate 2) for the fwv2abd2 arm -- n3 same-target adapter.

The preregistered analyzer (analyze_d2_hard_exist_20261209.py) consumes the
v1-schema capture (single consecutive edge, whole-batch arrays at index 0).
The fwv2abd2 capture is n3 same-target schema: per-edge arrays (e1 source
t-1, e2 source t-2, both targeting the current frame) with per-edge metadata
in ``edge_meta``. This adapter converts each (record, edge) pair into a
pseudo v1 record and reuses the ORIGINAL join/scoring functions unchanged,
so the ruler (GO-2 dump IoU hard/easy split, JOIN_DIST=1.0, HARD_T=0.5,
EASY_T=0.7) and the gate computation are byte-identical to the anchor run
(docs/evidence/fw_v2_probe_night_20261209/d2_hard_exist_fwv1ep14_readings.json,
anchor: hard-pos head AUC 0.590, head_gap_pos -2.84).

Deviation from the original contract (documented, prereg R-note): the dump
is fwv1 ep14's GO-2 quality dump, used as a FIXED difficulty ruler for
cross-arm comparability (the anchor value 0.590 was measured with it); the
original "same model on both sides" note applied to the anchor's own
self-consistent run. cls agreement check is unavailable in the n3 schema
(no prev_labels); the join relies on same-frame + <1 m center matching only.

Run:  python tools/analyze_d2_hard_exist_n3_20261214.py \
        --capture <v2_ep24_d2_capture.pt> --dump-dir <go2 dump dir> \
        --readings-out <out.json>
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_d2_hard_exist_20261209 as base  # noqa: E402


def n3_to_pseudo_records(payload):
    """Convert n3 same-target records into pseudo v1 records (one per edge).

    Alignment contract (asserted): edge_meta entries, per-edge logits and
    per-edge rows are all in edge-execution order; logits_edge tags must
    match meta names index-for-index, else the record is dropped and noted.
    """
    records = []
    notes = dict(records=0, records_used=0, edges=0, dropped_align=0,
                 dropped_no_logits=0)
    for rec in payload['records']:
        notes['records'] += 1
        metas = rec.get('edge_meta') or []
        if not metas:
            continue
        metas = metas[-1]  # last successful attempt
        lg_arrs = rec.get('logits') or []
        rows_arrs = rec.get('rows') or []
        lg_edges = rec.get('logits_edge') or []
        if len(lg_arrs) != len(metas) or len(rows_arrs) != len(metas):
            notes['dropped_align'] += 1
            continue
        if lg_edges and [str(e) for e in lg_edges] != \
                [str(m['name']) for m in metas]:
            notes['dropped_align'] += 1
            continue
        notes['records_used'] += 1
        img_lists = rec.get('image_idxs') or []
        for ci, meta in enumerate(metas):
            lg = lg_arrs[ci]
            rws = rows_arrs[ci]
            centers = np.asarray(meta['centers'], dtype=np.float32)
            labels = np.asarray(meta['labels'], dtype=np.float32).reshape(-1)
            sids = np.asarray(meta['sample_ids']).reshape(-1)
            n = len(labels)
            if not (len(lg) == len(rws) == len(centers) == len(sids) == n):
                notes['dropped_align'] += 1
                continue
            src_idx = int(meta.get('source_index', 0))
            pseudo_imgs = []
            for sid in range(len(img_lists)):
                frames = [int(f) for f in img_lists[sid]]
                if not frames:
                    pseudo_imgs.append([])
                    continue
                src = frames[src_idx] if src_idx < len(frames) else frames[0]
                # join_rows reads img_lists[sid][-2] as the source frame
                pseudo_imgs.append([src, frames[-1]])
            records.append(dict(
                rows=[np.asarray(rws, dtype=np.float32)],
                centers_hook=[centers],
                plabels_hook=[labels],
                sample_ids=[sids],
                logits=[np.asarray(lg, dtype=np.float32).reshape(-1)],
                image_idxs=pseudo_imgs,
            ))
            notes['edges'] += 1
    return records, notes


def main():
    import argparse
    import json
    import torch

    p = argparse.ArgumentParser()
    p.add_argument('--capture', required=True)
    p.add_argument('--dump-dir', required=True)
    p.add_argument('--readings-out', required=True)
    args = p.parse_args()

    payload = torch.load(args.capture, map_location='cpu')
    dump_index = base.load_dump_index(args.dump_dir)
    pseudo_records, notes = n3_to_pseudo_records(payload)

    # reuse the original schema: records carry single whole-batch arrays
    pseudo = dict(records=pseudo_records)
    rows, exist, iou, cls, stats = base.join_rows(pseudo, dump_index)

    # head logits: adapter emits exactly one logits array per pseudo record
    flat_logits = []
    for rec in pseudo_records:
        flat_logits.extend(np.asarray(rec['logits'][0]).reshape(-1).tolist())
    have_head = len(flat_logits) == len(rows)
    logits = np.asarray(flat_logits, np.float32) if have_head else None

    readings = dict(
        schema='d2_hard_exist_readings_v1',
        adapter='n3_same_target_20261214',
        capture=args.capture, dump_dir=args.dump_dir,
        adapter_notes=notes, join=stats, n_joined=int(len(rows)),
        head_logits_aligned=bool(have_head),
        cls_check=False,
        ruler='go2_gtquality_fwv1_ep14 (fixed difficulty ruler, see docstring)',
        subsets={})
    if len(rows) == 0:
        readings['error'] = 'no joined rows'
        json.dump(readings, open(args.readings_out, 'w'), indent=1)
        raise SystemExit('no joined rows')

    subsets = dict(hard=iou < base.HARD_T,
                   mid=(iou >= base.HARD_T) & (iou < base.EASY_T),
                   easy=iou >= base.EASY_T,
                   all=np.ones(len(iou), bool))
    for name, mask in subsets.items():
        m = mask & np.isfinite(iou)
        entry = dict(n=int(m.sum()),
                     n_pos=int(exist[m].sum()),
                     n_neg=int((exist[m] < 0.5).sum()))
        if entry['n'] >= 40 and entry['n_pos'] >= 10 and \
                entry['n_neg'] >= 10:
            a_probe, n_te = base.probe_auc(rows[m], exist[m])
            entry['probe_auc'] = a_probe
            entry['n_test'] = n_te
            if have_head:
                entry['head_auc'] = base.head_auc(logits, exist, m)
        readings['subsets'][name] = entry

    hard = readings['subsets'].get('hard', {})
    easy = readings['subsets'].get('easy', {})
    gate = dict(n_hard=hard.get('n'), n_hard_neg=hard.get('n_neg'),
                head_gap_pos=None, state_difficulty_auc=None, verdict=None)
    if have_head and len(rows):
        pos_m = exist > 0.5
        hard_pos = pos_m & (iou < base.HARD_T)
        easy_pos = pos_m & (iou >= base.EASY_T)
        if hard_pos.sum() >= 20 and easy_pos.sum() >= 20:
            gate['head_gap_pos'] = float(np.median(logits[hard_pos]) -
                                         np.median(logits[easy_pos]))
            gate['n_hard_pos'] = int(hard_pos.sum())
        dm = pos_m & ((iou < base.HARD_T) | (iou >= base.EASY_T))
        if dm.sum() >= 80:
            y_diff = (iou[dm] < base.HARD_T).astype(int)
            a, _ = base.probe_auc(rows[dm], y_diff)
            gate['state_difficulty_auc'] = a
    if gate['head_gap_pos'] is not None:
        # same GO/NO-GO semantics as the anchor analyzer: hard positives
        # must be systematically LESS confident (gap <= -0.25)
        gate['verdict'] = 'GO' if gate['head_gap_pos'] <= -0.25 else 'NO-GO'
    readings['gate'] = gate
    readings['anchors'] = dict(
        hard_head_auc_anchor=0.590, head_gap_pos_anchor=-2.84,
        easy_head_auc_anchor=0.888)

    json.dump(readings, open(args.readings_out, 'w'), indent=1)
    print(json.dumps(dict(join=stats, gate=gate,
                          subsets={k: {kk: vv for kk, vv in v.items()}
                                   for k, v in readings['subsets'].items()}),
                     indent=1, default=float))


if __name__ == '__main__':
    main()
