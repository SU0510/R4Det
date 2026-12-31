"""Feature/state probe on the 480-frame probe5 subsample (CPU, read-only).

Joins the new per-detection feature dump (f_cur, RSSM h/z, radar count) with
probe5_dump.npz, builds oracle TP/FP labels, and compares linear readouts under
block20 GroupKFold (20 adjacent sampled frames per group).  The gate is
re-scoring AP, not AUC: a feature source must beat the geometry/score control
(block20 46.03) by >= +1.0 AP overall and must not break Ped/Cyc.

Run:
  CUDA_VISIBLE_DEVICES= python docs/evidence/feature_state_probe_20261124.py
"""
import json
import os
import sys

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
sys.dont_write_bytecode = True

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO = '/home/lurui/workspace/R4Det'
PROBE5 = ('/data/lurui/source/r4det_laca_sgcb_20261105/'
          'diagnostics_20261108/probe5_death_chain/probe5_dump.npz')
FEAT = REPO + '/docs/evidence/feature_state_480_20261124/feature_state_dump.npz'
OUT = REPO + '/docs/evidence/feature_state_probe_20261124.json'
CLASSES = ['Pedestrian', 'Cyclist', 'Car', 'Truck']
THR = {'Pedestrian': 0.25, 'Cyclist': 0.25, 'Car': 0.50, 'Truck': 0.50}


def load_feat():
    z = np.load(FEAT)
    n = len(z['sample_idx'])
    frames = []
    for i in range(n):
        f = '%05d' % i
        frames.append(dict(
            sid=str(z['sample_idx'][i]),
            boxes=torch.tensor(z['boxes_f' + f]).float(),
            scores=z['scores_f' + f].astype(np.float32),
            labels=z['labels_f' + f].astype(np.int64),
            f_cur=z['f_cur_f' + f].astype(np.float32),
            h=z['h_f' + f].astype(np.float32),
            z=z['z_f' + f].astype(np.float32),
            radar=z['radar_f' + f].astype(np.float32),
        ))
    return frames


def load_probe5():
    z = np.load(PROBE5)
    n = len(z['sample_idx'])
    frames = []
    for i in range(n):
        f = '%05d' % i
        frames.append(dict(
            sid=str(z['sample_idx'][i]),
            gt=torch.tensor(z['gt7_f' + f]).float(),
            gl=torch.tensor(z['gtlab_f' + f]).long(),
        ))
    return frames


def iou_cache(feat_frames, gt_frames):
    from mmdet3d.core.bbox import LiDARInstance3DBoxes
    cache = []
    for fr, gt in zip(feat_frames, gt_frames):
        per = []
        for ci in range(4):
            dm = fr['labels'] == ci
            gm = gt['gl'] == ci
            if int(dm.sum()) and int(gm.sum()):
                ov = LiDARInstance3DBoxes.overlaps(
                    LiDARInstance3DBoxes(fr['boxes'][dm]),
                    LiDARInstance3DBoxes(gt['gt'][gm])).numpy()
                best, bi = ov.max(1), ov.argmax(1)
            else:
                best = np.zeros(int(dm.sum()), np.float32)
                bi = np.full(int(dm.sum()), -1, np.int64)
            per.append((best, bi))
        cache.append(per)
    return cache


def near_other(fr, gt, ci):
    d = fr['boxes'][fr['labels'] == ci]
    nd = np.full(len(d), 9.0, np.float32)
    if not len(d):
        return nd
    for oc in range(4):
        if oc == ci:
            continue
        go = gt['gt'][gt['gl'] == oc]
        if len(go):
            dist = np.hypot(d[:, None, 0].numpy() - go[None, :, 0].numpy(),
                            d[:, None, 1].numpy() - go[None, :, 1].numpy()).min(1)
            nd = np.minimum(nd, dist)
    return nd


def build_rows(feat_frames, gt_frames, cache):
    rows = []
    for fi, (fr, gt) in enumerate(zip(feat_frames, gt_frames)):
        for ci, cname in enumerate(CLASSES):
            dm = fr['labels'] == ci
            n = int(dm.sum())
            if not n:
                continue
            det = fr['boxes'][dm].numpy().astype(np.float64)
            sc = fr['scores'][dm]
            best, bi = cache[fi][ci]
            nd = near_other(fr, gt, ci)
            xy = det[:, :2]
            dist = np.hypot(xy[:, None, 0] - xy[None, :, 0],
                            xy[:, None, 1] - xy[None, :, 1])
            density = (dist <= 2.0).sum(1) - 1
            order = np.argsort(-sc)
            nextgap = np.zeros(n)
            for rank, j in enumerate(order):
                nxt = sc[order[rank + 1]] if rank + 1 < n else 0.0
                nextgap[j] = sc[j] - nxt
            fcur = fr['f_cur'][dm]
            h = fr['h'][dm]
            zz = fr['z'][dm]
            radar = fr['radar'][dm]
            for j in range(n):
                x, y, z, l, w, hh, yaw = det[j]
                rows.append(dict(
                    fi=fi, ci=ci, cname=cname, j=j,
                    score=float(sc[j]),
                    dist=float(np.hypot(x, y)), z=float(z),
                    l=float(l), w=float(w), h_box=float(hh), yaw=float(yaw),
                    near_other=float(nd[j]), density=float(density[j]),
                    nextgap=float(nextgap[j]),
                    radar=float(radar[j]),
                    f_cur=fcur[j], h_feat=h[j], z_feat=zz[j],
                    iou=float(best[j]), gt=int(bi[j]),
                ))
    return rows


def mark_tp(rows):
    for ci, cname in enumerate(CLASSES):
        thr = THR[cname]
        rr = [r for r in rows if r['ci'] == ci]
        rr.sort(key=lambda r: -r['score'])
        used = set()
        for r in rr:
            ok = r['iou'] >= thr and r['gt'] >= 0 and (r['fi'], r['gt']) not in used
            if ok:
                used.add((r['fi'], r['gt'])); r['tp'] = True
            else:
                r['tp'] = False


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


def geom_vec(r):
    return np.array([
        np.log1p(max(r['score'], 1e-6)), r['dist'], r['z'],
        np.log(max(r['l'], 1e-3)), np.log(max(r['w'], 1e-3)),
        np.log(max(r['h_box'], 1e-3)), np.sin(r['yaw']), np.cos(r['yaw']),
        r['near_other'], r['density'], r['nextgap']], np.float32)


def feature_for(r, name):
    score = np.array([np.log1p(max(r['score'], 1e-6))], np.float32)
    if name == 'score':
        return score
    if name == 'geom':
        return geom_vec(r)
    if name == 'f_cur':
        return np.concatenate([score, r['f_cur']])
    if name == 'f_cur_only':
        return r['f_cur']
    if name == 'hz':
        return np.concatenate([score, r['h_feat'], r['z_feat']])
    if name == 'hz_only':
        return np.concatenate([r['h_feat'], r['z_feat']])
    if name == 'fhz':
        return np.concatenate([score, r['f_cur'], r['h_feat'], r['z_feat']])
    if name == 'radar':
        return np.concatenate([score, [np.log1p(max(r['radar'], 0.0))]])
    raise KeyError(name)


def run_set(rows, total_gt, set_name, groups):
    out = {}
    for ci, cname in enumerate(CLASSES):
        rr = [r for r in rows if r['ci'] == ci]
        y = np.array([1 if r['tp'] else 0 for r in rr], int)
        X = np.asarray([feature_for(r, set_name) for r in rr], np.float32)
        g = np.asarray([r['fi'] // 20 for r in rr], np.int64)
        oof = np.zeros(len(rr), np.float64)
        ok = True
        for tr, te in GroupKFold(n_splits=5).split(X, y, g):
            if len(np.unique(y[tr])) < 2:
                ok = False; break
            clf = make_pipeline(
                StandardScaler(),
                LogisticRegression(C=0.05, max_iter=2000, solver='lbfgs'))
            clf.fit(X[tr], y[tr])
            oof[te] = clf.predict_proba(X[te])[:, 1]
        if not ok:
            out[cname] = dict(ap=None, auc=None)
            continue
        rr2 = [dict(r, oof=float(oof[k])) for k, r in enumerate(rr)]
        rr2.sort(key=lambda r: -r['oof'])
        ap = ap_for(rr2, total_gt[cname], THR[cname])
        auc = roc_auc_score(y, oof) if y.min() != y.max() else None
        out[cname] = dict(ap=ap, auc=auc, n=len(rr), tp=int(y.sum()))
    return out


def main():
    feat = load_feat()
    gt = load_probe5()
    assert len(feat) == len(gt)
    for a, b in zip(feat, gt):
        assert a['sid'] == b['sid'], (a['sid'], b['sid'])
    cache = iou_cache(feat, gt)
    rows = build_rows(feat, gt, cache)
    mark_tp(rows)
    total_gt = {c: int(sum((g['gl'] == i).sum() for g in gt))
                for i, c in enumerate(CLASSES)}
    print('frames=%d rows=%d tp=%d total_gt=%s' % (
        len(feat), len(rows), sum(r['tp'] for r in rows), total_gt))

    # original score AP
    base = {}
    for ci, cname in enumerate(CLASSES):
        rr = sorted([r for r in rows if r['ci'] == ci], key=lambda r: -r['score'])
        base[cname] = ap_for(rr, total_gt[cname], THR[cname])
    print('original score AP: ' + ' '.join('%s %.2f' % (c[:3], 100*base[c]) for c in CLASSES)
          + ' | overall %.2f' % (100*np.mean(list(base.values()))))

    sets = ['score', 'geom', 'radar', 'f_cur_only', 'f_cur', 'hz_only', 'hz', 'fhz']
    result = dict(frames=len(feat), rows=len(rows), total_gt=total_gt,
                  protocol='block20 GroupKFold(5); logistic regression C=0.05; '
                           'OOF scores; 41-point 3D-IoU AP; per-class readout',
                  original_score=base, sets={})
    for s in sets:
        r = run_set(rows, total_gt, s, None)
        overall = np.mean([r[c]['ap'] for c in CLASSES]) if all(r[c]['ap'] is not None for c in CLASSES) else None
        result['sets'][s] = dict(per_class=r, overall=overall)
        print('%-12s overall %6.2f | %s' % (
            s, 100*overall if overall is not None else -1,
            ' '.join('%s %.2f' % (c[:3], 100*r[c]['ap']) if r[c]['ap'] is not None else '%s NA' % c[:3]
                     for c in CLASSES)))
    json.dump(result, open(OUT, 'w'), indent=1)
    print('written', OUT)


if __name__ == '__main__':
    main()
