"""Non-linear readout check for the feature/state probe (block20).

The linear probe in feature_state_probe_20261124.py may underfit 256/512-d
features.  This script reuses its rows and tests PCA(64)+HistGradientBoosting
for f_cur / hz / fhz, with the geometry HGB as the control.  Same block20
GroupKFold and 41-point AP.
"""
import os
import sys
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
sys.path.insert(0, '/home/lurui/workspace/R4Det/docs/evidence')
sys.dont_write_bytecode = True

import json
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import feature_state_probe_20261124 as P

OUT = '/home/lurui/workspace/R4Det/docs/evidence/feature_state_probe_nl_20261124.json'


def run_set(rows, total_gt, name):
    out = {}
    for ci, cname in enumerate(P.CLASSES):
        rr = [r for r in rows if r['ci'] == ci]
        y = np.array([1 if r['tp'] else 0 for r in rr], int)
        X = np.asarray([P.feature_for(r, name) for r in rr], np.float32)
        g = np.asarray([r['fi'] // 20 for r in rr], np.int64)
        oof = np.zeros(len(rr), np.float64)
        for tr, te in GroupKFold(n_splits=5).split(X, y, g):
            clf = make_pipeline(
                StandardScaler(),
                PCA(n_components=min(64, X.shape[1]), random_state=0),
                HistGradientBoostingClassifier(
                    max_iter=200, learning_rate=0.06, max_leaf_nodes=15,
                    min_samples_leaf=40, l2_regularization=1.0,
                    random_state=0))
            clf.fit(X[tr], y[tr])
            oof[te] = clf.predict_proba(X[te])[:, 1]
        rr2 = [dict(r, oof=float(oof[k])) for k, r in enumerate(rr)]
        rr2.sort(key=lambda r: -r['oof'])
        ap = P.ap_for(rr2, total_gt[cname], P.THR[cname])
        auc = roc_auc_score(y, oof) if y.min() != y.max() else None
        out[cname] = dict(ap=ap, auc=auc, n=len(rr), tp=int(y.sum()))
    return out


def main():
    feat = P.load_feat()
    gt = P.load_probe5()
    cache = P.iou_cache(feat, gt)
    rows = P.build_rows(feat, gt, cache)
    P.mark_tp(rows)
    total_gt = {c: int(sum((g['gl'] == i).sum() for g in gt))
                for i, c in enumerate(P.CLASSES)}
    result = dict(protocol='block20 GroupKFold(5); StandardScaler+PCA64+HGB; '
                           'OOF scores; 41-point 3D-IoU AP', sets={})
    for name in ['geom', 'f_cur', 'hz', 'fhz']:
        r = run_set(rows, total_gt, name)
        overall = np.mean([r[c]['ap'] for c in P.CLASSES])
        result['sets'][name] = dict(per_class=r, overall=float(overall))
        print('%-6s overall %6.2f | %s' % (
            name, 100*overall,
            ' '.join('%s %.2f' % (c[:3], 100*r[c]['ap']) for c in P.CLASSES)))
    json.dump(result, open(OUT, 'w'), indent=1)
    print('written', OUT)


if __name__ == '__main__':
    main()
