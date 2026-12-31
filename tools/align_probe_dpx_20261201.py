#!/usr/bin/env python3
"""Clean RANSAC estimator for the rigid+scale+flip map raw-GT -> box frame.

Family: g' = s * R(theta) * F * g + t   (F = optional y-flip, yaw negated).
Hypotheses from pairs of putative correspondences (same-class, top-score
boxes); scoring/refinement by same-class best-IoU. Validation mode runs the
same estimator on val-cache frames (known aligned) to bound the estimator's
own ceiling before any train-frame conclusion is drawn.
"""
import argparse
import glob
import itertools
import os
import random
import sys

import numpy as np

sys.path.insert(0, '/home/lurui/workspace/R4Det/tools')
from pre_nms_geometry import pairwise_iou64  # noqa: E402


def apply_map(G, flip, th, s, tx, ty):
    G2 = G.copy()
    if flip:
        G2[:, 1] *= -1
        G2[:, 6] *= -1
    c, sn = np.cos(th), np.sin(th)
    x = G2[:, 0] * s
    y = G2[:, 1] * s
    G2[:, 0] = x * c - y * sn + tx
    G2[:, 1] = x * sn + y * c + ty
    G2[:, 3:6] *= s
    G2[:, 6] += th
    return G2


def iou_score(B, L, G2, GL):
    if not len(B) or not len(G2):
        return np.zeros(len(G2))
    I, _ = pairwise_iou64(B, G2)
    same = (L[:, None] == GL[None, :])
    return (I * same).max(axis=0)


def estimate_frame(B, L, S, G, GL, iters=600):
    nG = len(G)
    if not nG or not len(B):
        return 0.0, None
    best = (-1.0, None)
    for flip in (0, 1):
        cand = []
        for j in range(nG):
            m = np.where(L == GL[j])[0]
            m = m[np.argsort(-S[m])][:8]
            cand += [(j, int(i)) for i in m]
        rng = random.Random(0)
        seen = set()
        tried = 0
        for (j1, i1), (j2, i2) in itertools.combinations(cand, 2):
            if tried >= iters:
                break
            if j1 == j2:
                continue
            key = (j1, i1, j2, i2)
            if key in seen:
                continue
            seen.add(key)
            tried += 1
            g1 = G[j1, :2].copy()
            g2 = G[j2, :2].copy()
            if flip:
                g1[1] *= -1
                g2[1] *= -1
            u = g2 - g1
            v = B[i2, :2] - B[i1, :2]
            nu, nv = np.linalg.norm(u), np.linalg.norm(v)
            if nu < 2.0 or nv < 0.5:
                continue
            s = nv / nu
            th = np.arctan2(v[1], v[0]) - np.arctan2(u[1], u[0])
            th = (th + np.pi) % (2 * np.pi) - np.pi
            if not (0.9 < s < 1.1 and abs(th) < 0.7):
                continue
            Fg1 = g1 * s
            c, sn = np.cos(th), np.sin(th)
            t = np.array([B[i1, 0] - (Fg1[0] * c - Fg1[1] * sn),
                          B[i1, 1] - (Fg1[0] * sn + Fg1[1] * c)])
            G2 = apply_map(G, flip, th, s, t[0], t[1])
            sc = iou_score(B, L, G2, GL).mean()
            if sc > best[0]:
                best = (sc, (flip, th, s, t[0], t[1]))
    if best[1] is None:
        return 0.0, None
    # coordinate refinement around the best hypothesis
    flip, th, s, tx, ty = best[1]
    sc = best[0]
    for step_th, step_s, step_t in ((0.01, 0.004, 0.1), (0.004, 0.0015, 0.04),
                                    (0.0015, 0.0008, 0.015)):
        for _ in range(40):
            improved = False
            for dth, ds, dtx, dty in [
                    (step_th, 0, 0, 0), (-step_th, 0, 0, 0),
                    (0, step_s, 0, 0), (0, -step_s, 0, 0),
                    (0, 0, step_t, 0), (0, 0, -step_t, 0),
                    (0, 0, 0, step_t), (0, 0, 0, -step_t)]:
                G2 = apply_map(G, flip, th + dth, s + ds, tx + dtx, ty + dty)
                sc2 = iou_score(B, L, G2, GL).mean()
                if sc2 > sc + 1e-9:
                    sc, th, s, tx, ty = sc2, th + dth, s + ds, tx + dtx, ty + dty
                    improved = True
            if not improved:
                break
    return sc, (flip, round(th, 4), round(s, 5), round(tx, 3), round(ty, 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', default='val', choices=('val', 'train'))
    ap.add_argument('--n', type=int, default=25)
    ap.add_argument('--offset', type=int, default=0)
    args = ap.parse_args()
    if args.split == 'val':
        cache = {p.split('_')[-1][:-4]: p for p in glob.glob(
            '/data/lurui/work_dirs/dpx_feature_cache_20261201/val_split/'
            'frame_*.npz')}
        sids = sorted(cache)[:args.n]
    else:
        cache = {p.split('_')[-1][:-4]: p for p in glob.glob(
            '/data/lurui/work_dirs/dpx_feature_cache_20261201/train_split/'
            'frame_*.npz')}
        sys.path.insert(0, '/data/lurui/source/r4det_sgcbq_dpx_20261201')
        import torch
        real = torch.cuda.is_available
        torch.cuda.is_available = lambda: True
        try:
            import training_old_version
            training_old_version.use_old_version()
            from mmcv import Config
            from mmdet3d.datasets import build_dataset
        finally:
            torch.cuda.is_available = real
        try:
            from mmdet.utils import compat_cfg
        except ImportError:
            from mmdet3d.utils import compat_cfg
        os.chdir('/data/lurui/source/r4det_sgcbq_dpx_20261201')
        cfg = compat_cfg(Config.fromfile(
            '/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_laca_'
            'sgcb_dkp18e_seed0_20261122/TJ4D-R4Det_official_parity_N3_18e_'
            'rssm_bptt0_laca_sgcb_decodedkp_18e.py'))
        ds = cfg.data.train
        if ds.get('type') == 'RepeatDataset':
            ds = ds.dataset
        ds.test_mode = True
        dataset = build_dataset(ds)
        sids = [str(i['image']['image_idx']) for i in dataset.data_infos]
        sids = sids[args.offset:args.offset + args.n]
    out = []
    for sid in sids:
        d = np.load(cache[sid], allow_pickle=False)
        sc, prm = estimate_frame(d['box'], d['label'], d['score'],
                                 d['gt_box'], d['gt_label'])
        out.append((sid, sc, prm))
        print('%s nGT=%d score=%.3f %s' % (
            sid, len(d['gt_box']), sc, prm), flush=True)
    scs = [s for _, s, _ in out if _ is not None]
    print('[%s] mean %.3f median %.3f  >=0.6: %d/%d' % (
        args.split, np.mean(scs), np.median(scs),
        sum(1 for s in scs if s >= 0.6), len(scs)))


if __name__ == '__main__':
    main()
