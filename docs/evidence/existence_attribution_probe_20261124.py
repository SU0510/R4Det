"""GT-level existence attribution on the probe5 dump (CPU, read-only).

Question: before building any objectness/state mechanism, does radar occupancy
carry information about whether a GT is matched, beyond the current class score
and distance?  This is the cheap half of the 6-group probe: it uses the existing
probe5 dump (no new GPU forward), joins per-GT anchor stats with a greedy
same-class BEV-IoU match, and reports stratified recall + cross-validated AUC.

It cannot test per-FP radar occupancy (the dump stores radar only per GT), so it
does NOT replace the full feature/camera-only probe.  It is a gate: if radar
occupancy adds nothing beyond score/distance at GT level, the state/objectness
route loses its cheapest input evidence.
"""
import json
from collections import Counter

import numpy as np
from shapely.geometry import Polygon
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score

DUMP = ('/data/lurui/source/r4det_laca_sgcb_20261105/'
        'diagnostics_20261108/probe5_death_chain/probe5_dump.npz')
OUT = '/home/lurui/workspace/R4Det/docs/evidence/existence_attribution_probe_20261124.json'
CLASSES = ['Pedestrian', 'Cyclist', 'Car', 'Truck']
THR = {'Pedestrian': 0.25, 'Cyclist': 0.25, 'Car': 0.5, 'Truck': 0.5}
DIST_BINS = [(0, 20), (20, 40), (40, 70), (70, 1e9)]
DIST_LABELS = ['<20', '20-40', '40-70', '>=70']


def rect(b):
    c, s = np.cos(b[6]), np.sin(b[6])
    hx, hy = b[3] / 2, b[4] / 2
    poly = Polygon([(b[0] + hx * c - hy * s, b[1] + hx * s + hy * c),
                    (b[0] + hx * c + hy * s, b[1] + hx * s - hy * c),
                    (b[0] - hx * c + hy * s, b[1] - hx * s - hy * c),
                    (b[0] - hx * c - hy * s, b[1] - hx * s + hy * c)])
    return poly.buffer(0) if not poly.is_valid else poly


def iou(p, q):
    try:
        inter = p.intersection(q).area
    except Exception:
        return 0.0
    return inter / (p.area + q.area - inter) if inter > 0 else 0.0


def dist_bin(d):
    for lo, hi in DIST_BINS:
        if lo <= d < hi:
            return f'{lo:g}-{hi:g}' if hi < 1e9 else f'>={lo:g}'
    return 'na'


def auc(y, s):
    y = np.asarray(y, int)
    if y.min() == y.max():
        return None
    return float(roc_auc_score(y, s))


def cv_auc(X, y, seed=0):
    y = np.asarray(y, int)
    if y.min() == y.max():
        return None
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    pred = np.zeros(len(y), float)
    for tr, te in skf.split(X, y):
        clf = make_pipeline(StandardScaler(),
                            LogisticRegression(max_iter=2000, C=1.0))
        clf.fit(X[tr], y[tr])
        pred[te] = clf.predict_proba(X[te])[:, 1]
    return float(roc_auc_score(y, pred))


z = np.load(DUMP)
rows = []
for k, sid in enumerate(z['sample_idx']):
    f = '%05d' % k
    det = z['final7_f' + f].astype(np.float64)
    lab = z['finallab_f' + f].astype(int)
    sc = z['finalsc_f' + f].astype(np.float64)
    g7 = z['gt7_f' + f].astype(np.float64)
    gl = z['gtlab_f' + f].astype(int)
    n_radar = z['astat_n_radar_f' + f].astype(int)
    score_best = z['astat_max_score_best_f' + f].astype(np.float64)
    score_3m = z['astat_max_score_3m_f' + f].astype(np.float64)
    # greedy same-class matching, score-descending
    matched = np.zeros(len(g7), bool)
    hit01 = np.zeros(len(g7), bool)
    for c in range(4):
        gidx = np.where(gl == c)[0]
        didx = np.where(lab == c)[0]
        if len(gidx) == 0 or len(didx) == 0:
            continue
        gpolys = [rect(g7[j]) for j in gidx]
        dpolys = {int(di): rect(det[di]) for di in didx}
        order = didx[np.argsort(-sc[didx], kind='stable')]
        used = set()
        for di in order:
            vals = [iou(dpolys[int(di)], q) for q in gpolys]
            best = int(np.argmax(vals)); bv = float(vals[best])
            if bv >= 0.1:
                hit01[gidx[best]] = True
            if bv >= THR[CLASSES[c]] and best not in used:
                used.add(best)
                matched[gidx[best]] = True
    for j in range(len(g7)):
        c = int(gl[j])
        d = float(g7[j, 0])
        rows.append(dict(
            cls=c, dist=d, dist_bin=dist_bin(d),
            radar=int(n_radar[j]), score=float(score_best[j]),
            score_3m=float(score_3m[j]),
            matched=bool(matched[j]), hit01=bool(hit01[j]),
        ))

out = {'n_gt': len(rows), 'classes': CLASSES,
       'iou_def': 'BEV rotated IoU; greedy same-class score-descending',
       'per_class': {}, 'overall': {}}

print('=== GT-level existence attribution: n=%d ===' % len(rows))
for ci, cname in enumerate(CLASSES):
    R = [r for r in rows if r['cls'] == ci]
    y = np.array([r['matched'] for r in R], int)
    y01 = np.array([r['hit01'] for r in R], int)
    s = np.array([r['score'] for r in R], float)
    rad = np.array([r['radar'] for r in R], float)
    dist = np.array([r['dist'] for r in R], float)
    rr = dict(n=len(R), matched=int(y.sum()), matched_rate=float(y.mean()),
              hit01=int(y01.sum()), hit01_rate=float(y01.mean()))
    rr['by_radar'] = {}
    for lab_, m in (('radar=0', rad == 0), ('radar>0', rad > 0)):
        if m.any():
            rr['by_radar'][lab_] = dict(n=int(m.sum()), matched=int(y[m].sum()),
                                        rate=float(y[m].mean()),
                                        hit01_rate=float(y01[m].mean()),
                                        score_mean=float(s[m].mean()))
    rr['by_dist'] = {}
    for lab_ in ['<20', '20-40', '40-70', '>=70']:
        m = np.array([r['dist_bin'] == lab_ for r in R])
        if m.any():
            rr['by_dist'][lab_] = dict(n=int(m.sum()), matched=int(y[m].sum()),
                                       rate=float(y[m].mean()),
                                       radar0=float((rad[m] == 0).mean()),
                                       score_mean=float(s[m].mean()))
    # score-only, radar-only, distance/class-only, combined
    rr['auc'] = {
        'score': auc(y, s),
        'radar': auc(y, rad),
        'radar_present': auc(y, (rad > 0).astype(float)),
        'minus_dist': auc(y, -dist),
    }
    X_score = s[:, None]
    X_rad = np.log1p(rad)[:, None]
    X_base = np.column_stack([dist, np.eye(4)[np.full(len(R), ci)]]) if len(R) else None
    X_comb = np.column_stack([s, np.log1p(rad), dist])
    rr['cv_auc'] = {
        'score': cv_auc(X_score, y),
        'radar': cv_auc(X_rad, y),
        'score+radar': cv_auc(np.column_stack([s, np.log1p(rad)]), y),
        'score+radar+dist': cv_auc(X_comb, y),
    }
    # low-score / missed strata: does radar presence separate?
    rr['strata'] = {}
    for slab, sm in (('score<0.05', s < 0.05), ('0.05<=score<0.1', (s >= 0.05) & (s < 0.1)),
                     ('score>=0.1', s >= 0.1)):
        if sm.any():
            d = dict(n=int(sm.sum()), matched=int(y[sm].sum()), rate=float(y[sm].mean()))
            for lab_, rm in (('radar=0', rad == 0), ('radar>0', rad > 0)):
                m = sm & rm
                if m.any():
                    d[lab_] = dict(n=int(m.sum()), matched=int(y[m].sum()),
                                   rate=float(y[m].mean()))
            rr['strata'][slab] = d
    out['per_class'][cname] = rr
    print('\n%s: n=%d matched=%d (%.1f%%) hit@0.1=%.1f%%'
          % (cname, len(R), y.sum(), 100*y.mean(), 100*y01.mean()))
    print('  radar=0: n=%d matched=%.1f%% | radar>0: n=%d matched=%.1f%%'
          % (sum(1 for r in R if r['radar'] == 0),
             100*np.mean([r['matched'] for r in R if r['radar'] == 0]) if any(r['radar'] == 0 for r in R) else float('nan'),
             sum(1 for r in R if r['radar'] > 0),
             100*np.mean([r['matched'] for r in R if r['radar'] > 0]) if any(r['radar'] > 0 for r in R) else float('nan')))
    print('  AUC score=%.3f radar=%.3f -dist=%.3f | cv score=%.3f radar=%.3f score+radar=%.3f score+radar+dist=%.3f'
          % (rr['auc']['score'] or 0, rr['auc']['radar'] or 0, rr['auc']['minus_dist'] or 0,
             rr['cv_auc']['score'] or 0, rr['cv_auc']['radar'] or 0,
             rr['cv_auc']['score+radar'] or 0, rr['cv_auc']['score+radar+dist'] or 0))
    for slab, d in rr['strata'].items():
        print('  %-14s n=%4d matched=%5.1f%%  radar0=%s  radar+ =%s'
              % (slab, d['n'], 100*d['rate'],
                 ('n=%d %.1f%%' % (d['radar=0']['n'], 100*d['radar=0']['rate'])) if 'radar=0' in d else '-',
                 ('n=%d %.1f%%' % (d['radar>0']['n'], 100*d['radar>0']['rate'])) if 'radar>0' in d else '-'))

# pooled model with class one-hot
y = np.array([r['matched'] for r in rows], int)
s = np.array([r['score'] for r in rows], float)
rad = np.array([r['radar'] for r in rows], float)
dist = np.array([r['dist'] for r in rows], float)
onehot = np.eye(4)[np.array([r['cls'] for r in rows])]
out['pooled'] = dict(
    n=len(rows), matched=int(y.sum()), matched_rate=float(y.mean()),
    cv_auc={
        'score+class': cv_auc(np.column_stack([s, onehot]), y),
        'radar+class': cv_auc(np.column_stack([np.log1p(rad), onehot]), y),
        'score+radar+class': cv_auc(np.column_stack([s, np.log1p(rad), onehot]), y),
        'score+radar+dist+class': cv_auc(np.column_stack([s, np.log1p(rad), dist, onehot]), y),
    })
print('\npooled n=%d matched=%.1f%%' % (len(rows), 100*y.mean()))
print('cv AUC score+class=%.3f radar+class=%.3f score+radar+class=%.3f score+radar+dist+class=%.3f'
      % tuple(out['pooled']['cv_auc'][k] or 0 for k in
              ['score+class', 'radar+class', 'score+radar+class', 'score+radar+dist+class']))
json.dump(out, open(OUT, 'w'), indent=1)
print('\nwritten', OUT)
