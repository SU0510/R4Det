"""Can box geometry + current score separate TP from FP on the probe5 dump?

CPU, read-only.  This is the cheap per-detection half of the next-step probe:
it asks whether a learned re-scorer restricted to *existing* box/score features
can recover the AP headroom measured in section 234, before spending GPU time on
h/z / current-feature dumps.  Labels are oracle TP/FP from the archived dump;
cross-validation is grouped by frame, so the number is a separability ceiling,
not a deployable AP.

If geometry+score already recovers most of the isolated/near-miss headroom, a
lightweight objectness residual on existing head outputs is viable.  If it does
not, the missing evidence is in features/state, not in box geometry.
"""
import json
import os
import sys

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
sys.dont_write_bytecode = True

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

REPO = '/home/lurui/workspace/R4Det'
DUMP = ('/data/lurui/source/r4det_laca_sgcb_20261105/'
        'diagnostics_20261108/probe5_death_chain/probe5_dump.npz')
OUT = REPO + '/docs/evidence/geometry_rescore_probe_20261124.json'
CLASSES = ['Pedestrian', 'Cyclist', 'Car', 'Truck']
THR = {'Pedestrian': 0.25, 'Cyclist': 0.25, 'Car': 0.50, 'Truck': 0.50}
CATS = ['duplicate', 'near_miss', 'near_other', 'isolated']


def load():
    z = np.load(DUMP)
    frames = []
    for k in range(len(z['sample_idx'])):
        f = '%05d' % k
        frames.append(dict(
            det=torch.tensor(z['final7_f' + f]).float(),
            lab=torch.tensor(z['finallab_f' + f]).long(),
            sc=z['finalsc_f' + f].astype(np.float64),
            gt=torch.tensor(z['gt7_f' + f]).float(),
            gl=torch.tensor(z['gtlab_f' + f]).long(),
        ))
    return frames


def iou_cache(frames):
    from mmdet3d.core.bbox import LiDARInstance3DBoxes
    cache = []
    for fr in frames:
        per = []
        for ci in range(4):
            dm = fr['lab'] == ci
            gm = fr['gl'] == ci
            if int(dm.sum()) and int(gm.sum()):
                ov = LiDARInstance3DBoxes.overlaps(
                    LiDARInstance3DBoxes(fr['det'][dm]),
                    LiDARInstance3DBoxes(fr['gt'][gm])).numpy()
                best, bi = ov.max(1), ov.argmax(1)
            else:
                best = np.zeros(int(dm.sum()), np.float32)
                bi = np.full(int(dm.sum()), -1, np.int64)
            per.append((best, bi))
        cache.append(per)
    return cache


def near_other(fr, ci):
    d = fr['det'][fr['lab'] == ci]
    nd = np.full(len(d), 9.0, np.float32)
    if not len(d):
        return nd
    for oc in range(4):
        if oc == ci:
            continue
        go = fr['gt'][fr['gl'] == oc]
        if len(go):
            dist = np.hypot(d[:, None, 0].numpy() - go[None, :, 0].numpy(),
                            d[:, None, 1].numpy() - go[None, :, 1].numpy()).min(1)
            nd = np.minimum(nd, dist)
    return nd


def build_rows(frames, cache):
    rows = []
    for fi, fr in enumerate(frames):
        for ci, cname in enumerate(CLASSES):
            dm = fr['lab'] == ci
            n = int(dm.sum())
            if not n:
                continue
            det = fr['det'][dm].numpy().astype(np.float64)
            sc = fr['sc'][dm]
            best, bi = cache[fi][ci]
            nd = near_other(fr, ci)
            # local same-class density within 2 m, excluding self
            xy = det[:, :2]
            dist = np.hypot(xy[:, None, 0] - xy[None, :, 0],
                            xy[:, None, 1] - xy[None, :, 1])
            density = (dist <= 2.0).sum(1) - 1
            # score gap to the next lower same-class detection
            order = np.argsort(-sc)
            nextgap = np.zeros(n)
            for rank, j in enumerate(order):
                nxt = sc[order[rank + 1]] if rank + 1 < n else 0.0
                nextgap[j] = sc[j] - nxt
            for j in range(n):
                x, y, z, l, w, h, yaw = det[j]
                rows.append(dict(
                    fi=fi, ci=ci, cname=cname, j=j,
                    score=float(sc[j]),
                    dist=float(np.hypot(x, y)), z=float(z),
                    l=float(l), w=float(w), h=float(h),
                    yaw=float(yaw), near_other=float(nd[j]),
                    density=float(density[j]), nextgap=float(nextgap[j]),
                    iou=float(best[j]), gt=int(bi[j]),
                ))
    return rows


def mark_tp(rows):
    """Greedy score-descending one-to-one matching, same as AP protocol."""
    for cname in CLASSES:
        ci = CLASSES.index(cname)
        thr = THR[cname]
        rr = [r for r in rows if r['ci'] == ci]
        rr.sort(key=lambda r: -r['score'])
        used = set()
        for r in rr:
            is_tp = r['iou'] >= thr and r['gt'] >= 0 and (r['fi'], r['gt']) not in used
            if is_tp:
                used.add((r['fi'], r['gt']))
                r['tp'] = True
                r['cat'] = 'tp'
            else:
                r['tp'] = False
                if r['iou'] >= thr and r['gt'] >= 0:
                    r['cat'] = 'duplicate'
                elif r['iou'] >= 0.10:
                    r['cat'] = 'near_miss'
                elif r['near_other'] <= 2.0:
                    r['cat'] = 'near_other'
                else:
                    r['cat'] = 'isolated'


def ap_for(rows, total_gt, thr):
    used = set(); tp = fp = 0; pts = []
    for r in rows:
        ok = r['iou'] >= thr and r['gt'] >= 0 and (r['fi'], r['gt']) not in used
        if ok:
            used.add((r['fi'], r['gt'])); tp += 1
            pts.append((tp, fp))
        else:
            fp += 1
            pts.append((tp, fp))
    if not pts or total_gt == 0:
        return 0.0
    rec = np.array([p[0] / total_gt for p in pts])
    prec = np.array([p[0] / (p[0] + p[1]) for p in pts])
    return float(sum((prec[rec >= r - 1e-12].max()
                      if (rec >= r - 1e-12).any() else 0.0)
                     for r in np.linspace(0, 1, 41)) / 40.0)


def features(r):
    # all available without a forward; class one-hot
    return [np.log1p(max(r['score'], 1e-6)), r['dist'], r['z'],
            np.log(max(r['l'], 1e-3)), np.log(max(r['w'], 1e-3)),
            np.log(max(r['h'], 1e-3)), np.sin(r['yaw']), np.cos(r['yaw']),
            r['near_other'], r['density'], r['nextgap']] + list(np.eye(4)[r['ci']])


def main():
    frames = load()
    cache = iou_cache(frames)
    rows = build_rows(frames, cache)
    mark_tp(rows)
    total_gt = {c: int(sum((fr['gl'] == i).sum() for fr in frames))
                for i, c in enumerate(CLASSES)}
    X = np.asarray([features(r) for r in rows], np.float32)
    y = np.asarray([1 if r['tp'] else 0 for r in rows], np.int8)
    groups = np.asarray([r['fi'] for r in rows], np.int64)

    def run_cv(groups, label):
        oof = np.zeros(len(rows), np.float64)
        gkf = GroupKFold(n_splits=5)
        for fold, (tr, te) in enumerate(gkf.split(X, y, groups)):
            clf = HistGradientBoostingClassifier(
                max_iter=250, learning_rate=0.06, max_leaf_nodes=31,
                min_samples_leaf=40, l2_regularization=1.0, random_state=fold)
            clf.fit(X[tr], y[tr])
            oof[te] = clf.predict_proba(X[te])[:, 1]
        for r, sc in zip(rows, oof):
            r['oof'] = float(sc)
        per = {}
        for ci, cname in enumerate(CLASSES):
            rr = sorted([r for r in rows if r['ci'] == ci], key=lambda r: -r['score'])
            ap0 = ap_for(rr, total_gt[cname], THR[cname])
            rr_oof = sorted(rr, key=lambda r: -r['oof'])
            ap1 = ap_for(rr_oof, total_gt[cname], THR[cname])
            per[cname] = (round(ap0, 4), round(ap1, 4), round(ap1 - ap0, 4))
        overall0 = np.mean([v[0] for v in per.values()])
        overall1 = np.mean([v[1] for v in per.values()])
        print('split %-8s overall %.2f -> %.2f (%+0.2f) | %s'
              % (label, overall0, overall1, overall1 - overall0,
                 ' '.join('%s %.1f->%.1f' % (c[:3], v[0], v[1]) for c, v in per.items())))
        return dict(per_class={c: dict(ap_score=v[0], ap_oof=v[1], delta=v[2]) for c, v in per.items()},
                    overall=dict(ap_score=round(float(overall0), 4),
                                 ap_oof=round(float(overall1), 4),
                                 delta=round(float(overall1 - overall0), 4)))

    splits = {}
    for block in (20, 5, 1):
        groups_b = np.asarray([r['fi'] // block for r in rows], np.int64)
        splits['block%d' % block] = run_cv(groups_b, 'block%d' % block)
    result = dict(n_det=len(rows), n_tp=int(y.sum()), n_fp=int((1 - y).sum()),
                  protocol='oracle TP/FP labels; GroupKFold(5); '
                           'HistGradientBoosting on box geometry+score; '
                           'out-of-fold scores; AP = 41-point 3D-IoU protocol; '
                           'primary per_class uses block1 (frame-disjoint); '
                           'blockN groups N adjacent sampled frames to test leakage',
                  splits=splits, per_class={}, overall={})
    oof = np.asarray([r['oof'] for r in rows], np.float64)
    print('\nTP/FP AUC (all): %.4f' % roc_auc_score(y, oof))
    for ci, cname in enumerate(CLASSES):
        rr = sorted([r for r in rows if r['ci'] == ci], key=lambda r: -r['score'])
        ap0 = ap_for(rr, total_gt[cname], THR[cname])
        rr_oof = sorted(rr, key=lambda r: -r['oof'])
        ap1 = ap_for(rr_oof, total_gt[cname], THR[cname])
        yy = np.array([r['tp'] for r in rr], int)
        ss = np.array([r['oof'] for r in rr], float)
        auc = roc_auc_score(yy, ss) if yy.min() != yy.max() else None
        # TP vs each FP category AUC
        cat_auc = {}
        for cat in CATS:
            m = np.array([(r['tp'] or r['cat'] == cat) for r in rr])
            yy2 = np.array([r['tp'] for r in rr], int)[m]
            ss2 = ss[m]
            if yy2.min() != yy2.max():
                cat_auc[cat] = float(roc_auc_score(yy2, ss2))
        # original score AUC too
        auc0 = roc_auc_score(yy, np.array([r['score'] for r in rr], float)) if yy.min() != yy.max() else None
        result['per_class'][cname] = dict(
            n=len(rr), tp=int(yy.sum()), fp=int((1 - yy).sum()),
            ap_score=round(ap0, 4), ap_oof=round(ap1, 4), delta=round(ap1 - ap0, 4),
            auc_score=auc0, auc_oof=auc, auc_tp_vs_cat=cat_auc)
        print('%-12s n=%5d tp=%4d AP score %.2f -> oof %.2f (%+0.2f) | AUC %.3f -> %.3f'
              % (cname, len(rr), yy.sum(), ap0, ap1, ap1 - ap0, auc0 or 0, auc or 0))
        print('   TP vs FP-cat AUC: ' + ' '.join('%s %.3f' % (k, v) for k, v in cat_auc.items()))

    result['overall']['ap_score'] = round(np.mean([result['per_class'][c]['ap_score'] for c in CLASSES]), 4)
    result['overall']['ap_oof'] = round(np.mean([result['per_class'][c]['ap_oof'] for c in CLASSES]), 4)
    result['overall']['delta'] = round(result['overall']['ap_oof'] - result['overall']['ap_score'], 4)
    result['overall']['auc_oof'] = float(roc_auc_score(y, oof))
    print('\nOverall AP score %.2f -> oof %.2f (%+0.2f); TP/FP AUC %.3f'
          % (result['overall']['ap_score'], result['overall']['ap_oof'],
             result['overall']['delta'], result['overall']['auc_oof']))
    json.dump(result, open(OUT, 'w'), indent=1)
    print('written', OUT)


if __name__ == '__main__':
    main()
