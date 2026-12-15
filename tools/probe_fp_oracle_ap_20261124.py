#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""FP-category oracle AP bounds on the probe5 dump (CPU, read-only).

Question: at the AP operating region, is the remaining loss dominated by
near-miss geometry, duplicate suppression, other-class confusion, or isolated
background false positives?  This is an *oracle* decomposition: categories are
assigned with GT, so the numbers are diagnostic headroom, not deployable AP.

Inputs (fixed project files):
  * probe5_dump.npz: 480-frame, 300-box/frame final detections + GT, from
    `sgcb_laca_sgcb_12e_gpu4_20261105/epoch_16.pth` (official_parity N3,
    LACA+SGCB v1).  See probe5_dump_meta.json.
  * TJ4D_infos_val.pkl: only used for the sequence/image index mapping in the
    companion FP taxonomy; not needed for AP.

Protocol:
  * 3D IoU via the project's `LiDARInstance3DBoxes.overlaps` (the probe's own
    `iou_def`), score-ranked greedy one-to-one matching.
  * Per-class AP thresholds: Ped/Cyc 0.25, Car/Truck 0.50.
  * 41-point interpolated AP, matching the project's AP40 convention.
  * FP categories:
      duplicate  : IoU >= thr but the GT was already matched by a higher score
      near_miss  : 0.10 <= IoU < thr
      near_other : IoU < 0.10 and BEV centre within 2 m of another-class GT
      isolated   : IoU < 0.10 and not near_other
  * Variants drop one category (or all FPs) with GT oracle.

Output:
  docs/evidence/fp_oracle_ap_20261124.json
  stdout summary table.

This script does not modify the model, data, or any existing record.  It only
reads the archived dump and writes the evidence JSON.
"""
import json
import os
import sys

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
sys.dont_write_bytecode = True

import numpy as np  # noqa: E402
import torch  # noqa: E402

REPO = '/home/lurui/workspace/R4Det'
DUMP = ('/data/lurui/source/r4det_laca_sgcb_20261105/'
        'diagnostics_20261108/probe5_death_chain/probe5_dump.npz')
OUT = REPO + '/docs/evidence/fp_oracle_ap_20261124.json'

CLASSES = ['Pedestrian', 'Cyclist', 'Car', 'Truck']
THR = {'Pedestrian': 0.25, 'Cyclist': 0.25, 'Car': 0.50, 'Truck': 0.50}
CATS = ['duplicate', 'near_miss', 'near_other', 'isolated']


def load_frames():
    z = np.load(DUMP)
    frames = []
    for k in range(len(z['sample_idx'])):
        f = '%05d' % k
        frames.append(dict(
            det=torch.tensor(z['final7_f' + f]).float(),
            lab=torch.tensor(z['finallab_f' + f]).long(),
            sc=z['finalsc_f' + f],
            gt=torch.tensor(z['gt7_f' + f]).float(),
            gl=torch.tensor(z['gtlab_f' + f]).long(),
        ))
    return frames


def precompute_iou(frames):
    """Per frame/class: best 3D IoU and its GT index for every detection."""
    from mmdet3d.core.bbox import LiDARInstance3DBoxes
    cache = []
    for fr in frames:
        per_class = []
        for ci in range(4):
            dm = fr['lab'] == ci
            gm = fr['gl'] == ci
            if int(dm.sum()) and int(gm.sum()):
                ov = LiDARInstance3DBoxes.overlaps(
                    LiDARInstance3DBoxes(fr['det'][dm]),
                    LiDARInstance3DBoxes(fr['gt'][gm])).numpy()
                best = ov.max(1)
                bi = ov.argmax(1)
            else:
                best = np.zeros(int(dm.sum()), dtype=np.float32)
                bi = np.full(int(dm.sum()), -1, dtype=np.int64)
            per_class.append((best, bi))
        cache.append(per_class)
    return cache


def near_other_dist(fr, ci):
    """BEV centre distance to the nearest other-class GT, per detection."""
    d = fr['det'][fr['lab'] == ci]
    nd = np.full(len(d), 1e9, dtype=np.float32)
    if not len(d):
        return nd
    for oc in range(4):
        if oc == ci:
            continue
        go = fr['gt'][fr['gl'] == oc]
        if not len(go):
            continue
        dist = np.hypot(
            d[:, None, 0].numpy() - go[None, :, 0].numpy(),
            d[:, None, 1].numpy() - go[None, :, 1].numpy()).min(1)
        nd = np.minimum(nd, dist)
    return nd


def rows_for_class(frames, cache, ci):
    rows = []
    for fi, fr in enumerate(frames):
        dm = fr['lab'] == ci
        if not int(dm.sum()):
            continue
        best, bi = cache[fi][ci]
        nd = near_other_dist(fr, ci)
        sc = fr['sc'][dm]
        for j in range(len(sc)):
            rows.append((float(sc[j]), float(best[j]),
                         int(bi[j]) if bi[j] >= 0 else -1, fi, float(nd[j])))
    rows.sort(key=lambda x: -x[0])
    return rows


def ap_for(rows, total_gt, thr, drop):
    used = set()
    tp = fp = 0
    pts = []
    cat_counts = {c: 0 for c in CATS}
    for s, best, bi, fi, nd in rows:
        is_tp = best >= thr and bi >= 0 and (fi, bi) not in used
        if is_tp:
            used.add((fi, bi))
            tp += 1
            pts.append((tp, fp))
            continue
        if best >= thr and bi >= 0:
            cat = 'duplicate'
        elif best >= 0.10:
            cat = 'near_miss'
        elif nd <= 2.0:
            cat = 'near_other'
        else:
            cat = 'isolated'
        cat_counts[cat] += 1
        if drop == 'all' or cat in drop:
            continue
        fp += 1
        pts.append((tp, fp))
    if not pts or total_gt == 0:
        return 0.0, 0.0, cat_counts, (0, 0)
    rec = np.array([p[0] / total_gt for p in pts])
    prec = np.array([p[0] / (p[0] + p[1]) for p in pts])
    ap = sum((prec[rec >= r - 1e-12].max() if (rec >= r - 1e-12).any() else 0.0)
             for r in np.linspace(0, 1, 41)) / 40.0
    return float(ap), float(rec[-1]), cat_counts, (tp, fp)


def main():
    frames = load_frames()
    cache = precompute_iou(frames)
    total_gt = {c: int(sum((fr['gl'] == ci).sum() for fr in frames))
                for ci, c in enumerate(CLASSES)}
    rows = {c: rows_for_class(frames, cache, ci) for ci, c in enumerate(CLASSES)}

    variants = [
        ('V0', set()),
        ('drop_duplicate', {'duplicate'}),
        ('drop_near_miss', {'near_miss'}),
        ('drop_near_other', {'near_other'}),
        ('drop_isolated', {'isolated'}),
        ('drop_all_fp', 'all'),
    ]
    result = {'protocol': {
        'dump': DUMP,
        'frames': len(frames),
        'detections': int(sum(len(r) for r in rows.values())),
        'gt': total_gt,
        'iou': 'LiDARInstance3DBoxes.overlaps (3D)',
        'ap': '41-point interpolated, per-class thresholds Ped/Cyc .25 Car/Truck .5',
        'categories_use_gt': True,
        'warning': 'oracle decomposition; not deployable AP; 480/2040 frames',
    }, 'variants': {}}

    print('frames=%d detections=%d gt=%s' % (
        len(frames), sum(len(r) for r in rows.values()), total_gt))
    for name, drop in variants:
        per_class = {}
        for c in CLASSES:
            ap, maxrec, cats, tf = ap_for(rows[c], total_gt[c], THR[c], drop)
            per_class[c] = dict(ap=round(ap, 4), max_recall=round(maxrec, 4),
                                tp=tf[0], fp=tf[1], fp_categories=cats)
        overall = sum(per_class[c]['ap'] for c in CLASSES) / 4.0
        result['variants'][name] = dict(overall=round(overall, 4),
                                        per_class=per_class)
        print('%-16s Overall %6.2f | %s' % (
            name, overall,
            ' '.join('%s %.2f' % (c[:3], per_class[c]['ap']) for c in CLASSES)))

    # Operating-point FP composition: at 75% of each class max recall.
    op = {}
    for c in CLASSES:
        thr = THR[c]
        used = set()
        tp = fp = 0
        cats = {k: 0 for k in CATS}
        # max recall
        all_used = set()
        for s, best, bi, fi, nd in rows[c]:
            if best >= thr and bi >= 0 and (fi, bi) not in all_used:
                all_used.add((fi, bi))
        max_tp = len(all_used)
        target = max(1, int(round(0.75 * max_tp)))
        seen_tp = 0
        for s, best, bi, fi, nd in rows[c]:
            is_tp = best >= thr and bi >= 0 and (fi, bi) not in used
            if is_tp:
                used.add((fi, bi))
                seen_tp += 1
                if seen_tp == target:
                    break
            else:
                if best >= thr and bi >= 0:
                    cat = 'duplicate'
                elif best >= 0.10:
                    cat = 'near_miss'
                elif nd <= 2.0:
                    cat = 'near_other'
                else:
                    cat = 'isolated'
                cats[cat] += 1
                fp += 1
        op[c] = dict(max_tp=max_tp, target_tp=target, tp=seen_tp, fp=fp,
                     precision=round(seen_tp / (seen_tp + fp), 4),
                     fp_categories=cats)
        print('75%% max recall %-10s tp=%d fp=%d precision=%.3f fp=%s' % (
            c, seen_tp, fp, seen_tp / (seen_tp + fp), cats))
    result['at_75pct_max_recall'] = op

    with open(OUT, 'w') as f:
        json.dump(result, f, indent=1)
    print('written', OUT)


if __name__ == '__main__':
    main()
