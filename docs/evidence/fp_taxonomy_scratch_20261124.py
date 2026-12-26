"""Scratch taxonomy of detections per class on the probe5 dump (CPU, read-only).

The archived probes explain misses but never split the ranking/precision loss
(evaluator max recall minus AP). This splits every detection by its best BEV IoU
with a same-class GT box and, for the detections that outrank true positives, by
what they sit on. Counts and PR points only; BEV IoU, not the evaluator's 3D IoU.
Footprint = evaluator footprint ('geo' in tools/probe_static_fp_ap_bound_20261123.py):
slot 3 along yaw, slot 4 across, for GT and detections alike.
Run: CUDA_VISIBLE_DEVICES= python docs/evidence/fp_taxonomy_scratch_20261124.py
"""
import json
import pickle
from collections import Counter

import numpy as np
from shapely.geometry import Polygon

DUMP = ('/data/lurui/source/r4det_laca_sgcb_20261105/'
        'diagnostics_20261108/probe5_death_chain/probe5_dump.npz')
PKL = '/home/lurui/workspace/R4Det/data/TJ4D/TJ4D_infos_val.pkl'
OUT = '/home/lurui/workspace/R4Det/docs/evidence/fp_taxonomy_scratch_20261124.json'
CLASSES = ['Pedestrian', 'Cyclist', 'Car', 'Truck']
THR = {'Pedestrian': 0.25, 'Cyclist': 0.25, 'Car': 0.5, 'Truck': 0.5}  # AP IoU threshold
SCORE = ([(0.3, 9.9), (0.1, 0.3), (0.05, 0.1), (-1.0, 0.05)], ['>=0.3', '0.1-0.3', '0.05-0.1', '<0.05'])
IOU = ([(0.5, 9.9), (0.25, 0.5), (0.1, 0.25), (0.01, 0.1), (-1.0, 0.01)],
       ['>=0.5', '0.25-0.5', '0.1-0.25', '0.01-0.1', '<0.01'])
DIST = ([(0, 20), (20, 40), (40, 70), (70, 1e9)], ['<20', '20-40', '40-70', '>=70'])
INPUT_H = 480  # final_dim_test = (480, 640) in the official config
NEAR = 2.0     # metres: off-GT detection within this of an other-class GT centre
CATS = ['on_gt_2nd+', 'near_miss', 'off_gt_near_other_class', 'off_gt_isolated']


def rect(b):
    c, s = np.cos(b[6]), np.sin(b[6])
    hx, hy = b[3] / 2, b[4] / 2
    return Polygon([(b[0] + hx * c - hy * s, b[1] + hx * s + hy * c),
                    (b[0] + hx * c + hy * s, b[1] + hx * s - hy * c),
                    (b[0] - hx * c + hy * s, b[1] - hx * s - hy * c),
                    (b[0] - hx * c - hy * s, b[1] - hx * s + hy * c)])


def iou(p, q):
    inter = p.intersection(q).area
    return inter / (p.area + q.area - inter) if inter > 0 else 0.0


def which(bins, v):
    for label, (lo, hi) in zip(bins[1], bins[0]):
        if lo <= v < hi:
            return label
    return 'na'


def category(best, thr, near_other):
    if best >= thr:
        return CATS[0]
    if best >= 0.1:
        return CATS[1]
    return CATS[2] if near_other else CATS[3]


z = np.load(DUMP)
infos = pickle.load(open(PKL, 'rb'))  # project-owned info file, read by the training code the same way
by_image_idx = {int(x['image']['image_idx']): x for x in infos}
idx = [str(s) for s in z['sample_idx']]
dets, gts = [], []
for k, sid in enumerate(idx):
    f = '%05d' % k
    det, lab, sc = z['final7_f' + f].astype(np.float64), z['finallab_f' + f], z['finalsc_f' + f]
    g7, gl = z['gt7_f' + f].astype(np.float64), z['gtlab_f' + f]
    info = by_image_idx[int(sid)]
    fy = float(np.array(info['calib']['P2'])[1, 1])
    img_h = float(np.array(info['image']['image_shape'])[0])
    gpolys, gids = {c: [] for c in range(4)}, {c: [] for c in range(4)}
    for j in range(len(g7)):
        c = int(gl[j])
        gpolys[c].append(rect(g7[j]))
        gids[c].append(len(gts))
        gts.append(dict(cls=c, dist=float(g7[j, 0]), n_hit_thr=0, n_hit_01=0,
                        px=float(g7[j, 5]) * fy * (INPUT_H / img_h) / float(g7[j, 0])))
    for row in range(len(det)):
        c = int(lab[row])
        p = rect(det[row])
        best, bg = max(((iou(p, q), gids[c][t]) for t, q in enumerate(gpolys[c])), default=(0.0, -1))
        if bg >= 0 and best >= THR[CLASSES[c]]:
            gts[bg]['n_hit_thr'] += 1
        if bg >= 0 and best >= 0.1:
            gts[bg]['n_hit_01'] += 1
        nd, oc = 1e9, -1
        for oc_ in range(4):
            if oc_ != c:
                for j in np.where(gl == oc_)[0]:
                    d = float(np.hypot(det[row, 0] - g7[j, 0], det[row, 1] - g7[j, 1]))
                    if d < nd:
                        nd, oc = d, int(oc_)
        dets.append(dict(cls=c, score=float(sc[row]), iou=best, gt=bg, near_other=nd <= NEAR,
                         other_cls=oc, dist=float(det[row, 0])))

out = {}
for ci, cname in enumerate(CLASSES):
    thr = THR[cname]
    G = [g for g in gts if g['cls'] == ci]
    order = sorted((d for d in dets if d['cls'] == ci), key=lambda t: -t['score'])
    r = dict(n_det=len(order), n_gt=len(G), iou_thr=thr)

    table = {l: {s: 0 for s in SCORE[1]} for l in IOU[1]}
    for d in order:
        d['cat'] = category(d['iou'], thr, d['near_other'])
        table[which(IOU, d['iou'])][which(SCORE, d['score'])] += 1
    r['A_iou_x_score'] = table

    used, tp = set(), []
    for d in order:
        d['is_tp'] = d['iou'] >= thr and d['gt'] >= 0 and d['gt'] not in used
        if d['is_tp']:
            used.add(d['gt'])
            tp.append(d)
    r['D_greedy_tp'] = len(tp)
    r['D_gt_hit_at_thr_any_score'] = sum(g['n_hit_thr'] >= 1 for g in G)
    r['D_gt_hit_iou_gt_0p1'] = sum(g['n_hit_01'] >= 1 for g in G)
    r['D_extra_dets_on_hit_gt'] = sum(max(0, g['n_hit_thr'] - 1) for g in G)

    targets = {max(1, int(round(frac * len(tp)))): '%.2f' % frac for frac in (0.25, 0.5, 0.75, 1.0)}
    pr, tp_seen, fp_seen, comp, near = {}, 0, 0, Counter(), Counter()
    for d in order:
        if d['is_tp']:
            tp_seen += 1
            if tp_seen in targets:
                pr[targets[tp_seen]] = dict(k=tp_seen, score=round(d['score'], 4), fp_above=fp_seen,
                                            precision=round(tp_seen / (tp_seen + fp_seen), 4),
                                            fp_by_type={c: comp[c] for c in CATS}, near_other_by_class=dict(near))
        else:
            fp_seen += 1
            comp[d['cat']] += 1
            if d['cat'] == CATS[2]:
                near[CLASSES[d['other_cls']]] += 1
    r['D_pr'] = pr

    off = [d for d in order if d['iou'] < 0.1 and d['score'] >= 0.05]
    r['B_off_gt_score_ge_0p05'] = dict(
        n=len(off), dist=dict(Counter(which(DIST, d['dist']) for d in off)),
        near_other=sum(d['near_other'] for d in off),
        near_other_by_class=dict(Counter(CLASSES[d['other_cls']] for d in off if d['near_other'])))

    r['E_gt_px_height_at_input'] = {}
    for gname, gsel in (('matched', lambda g: g['n_hit_01'] >= 1), ('missed', lambda g: g['n_hit_01'] < 1)):
        for dname, dsel in (('all', lambda g: True), ('40-70m', lambda g: 40 <= g['dist'] < 70)):
            v = [g['px'] for g in G if gsel(g) and dsel(g)]
            if v:
                r['E_gt_px_height_at_input']['%s|%s' % (gname, dname)] = dict(
                    n=len(v), median=round(float(np.median(v)), 1), p25=round(float(np.percentile(v, 25)), 1))
    out[cname] = r

json.dump(out, open(OUT, 'w'), indent=1)
for cname in CLASSES:
    r = out[cname]
    print('\n=== %s: %d detections, %d GT, AP-IoU %.2f ===' % (cname, r['n_det'], r['n_gt'], r['iou_thr']))
    print('A. best same-class BEV IoU (rows) x score (cols):  ' + ''.join('%9s' % s for s in SCORE[1]))
    for l in IOU[1]:
        print('   %-9s' % l + ''.join('%9d' % r['A_iou_x_score'][l][s] for s in SCORE[1]))
    b = r['B_off_gt_score_ge_0p05']
    print('B. off-GT (IoU<0.1), score>=0.05: n=%d, of which within 2 m of another-class GT: %d %s; distance: %s'
          % (b['n'], b['near_other'], b['near_other_by_class'], b['dist']))
    print('D. greedy TP %d | GT with a det at IoU>=thr (any score) %d | GT with a det at IoU>0.1 %d | extra dets on hit GT %d'
          % (r['D_greedy_tp'], r['D_gt_hit_at_thr_any_score'], r['D_gt_hit_iou_gt_0p1'], r['D_extra_dets_on_hit_gt']))
    for frac, p in r['D_pr'].items():
        print('   at %3.0f%% of max recall: score>=%.4f  FP above=%d  precision=%.3f  FP above: %s  near-other: %s'
              % (float(frac) * 100, p['score'], p['fp_above'], p['precision'], p['fp_by_type'], p['near_other_by_class']))
    print('E. GT height in px at the 480x640 input:', r['E_gt_px_height_at_input'])
print('\nwritten', OUT)
