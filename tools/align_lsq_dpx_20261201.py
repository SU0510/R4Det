#!/usr/bin/env python3
"""Per-frame recovery of the rigid map raw-GT -> cached-box frame.

Hypotheses: one same-class (GT, high-score box) correspondence fixes
(theta mod pi, s, t) given the flip bit; score each by mean same-class
best-IoU over GTs; refine the top hypotheses by iterating
match->least-squares on box-centre residuals. Output per-frame params +
quality so the repaired targets can be gated by achieved alignment.
"""
import argparse
import glob
import json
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


def mean_iou(B, L, G2, GL):
    if not len(B) or not len(G2):
        return 0.0
    I, _ = pairwise_iou64(B, G2)
    return float((I * (L[:, None] == GL[None, :])).max(axis=0).mean())


def lsq_refine(B, L, S, G, GL, flip, th, s, tx, ty, rounds=6):
    """Iteratively match GTs to nearest same-class boxes and LSQ the 4 params."""
    for _ in range(rounds):
        G2 = apply_map(G, flip, th, s, tx, ty)
        pairs = []
        for j in range(len(G)):
            m = np.where(L == GL[j])[0]
            if not len(m):
                continue
            d = np.linalg.norm(B[m, :2] - G2[j, :2], axis=1)
            k = m[d.argmin()]
            if d.min() < 2.0:
                pairs.append((j, k))
        if len(pairs) < 2:
            break
        # solve min || s R(th) F g + t - b ||: linear in a,b,tx,ty with
        # s R(th) = [[a, -b], [b, a]]
        A, y = [], []
        for j, k in pairs:
            g = G[j, :2].copy()
            if flip:
                g[1] *= -1
            b = B[k, :2]
            A.append([g[0], -g[1], 1.0, 0.0])
            y.append(b[0])
            A.append([g[1], g[0], 0.0, 1.0])
            y.append(b[1])
        A, y = np.array(A), np.array(y)
        sol, *_ = np.linalg.lstsq(A, y, rcond=None)
        a_, b_, tx, ty = sol
        s = float(np.hypot(a_, b_))
        th = float(np.arctan2(b_, a_))
        if not (0.8 < s < 1.25 and abs(th) < 0.8):
            break
    G2 = apply_map(G, flip, th, s, tx, ty)
    return mean_iou(B, L, G2, GL), (flip, th, s, tx, ty), G2


def estimate_frame(B, L, S, G, GL):
    nG = len(G)
    if not nG or not len(B):
        return 0.0, None, None
    hyps = []
    for flip in (0, 1):
        for j in range(nG):
            m = np.where(L == GL[j])[0]
            m = m[np.argsort(-S[m])][:6]
            for i in m:
                gy = G[j, 6] * (-1 if flip else 1)
                dyaw = (B[i, 6] - gy + np.pi / 2) % np.pi - np.pi / 2
                if abs(dyaw) > 0.55:
                    continue
                g = G[j, :2].copy()
                if flip:
                    g[1] *= -1
                # assume s=1 for the hypothesis translation
                c, sn = np.cos(dyaw), np.sin(dyaw)
                t = np.array([B[i, 0] - (g[0] * c - g[1] * sn),
                              B[i, 1] - (g[0] * sn + g[1] * c)])
                hyps.append((flip, dyaw, 1.0, t[0], t[1]))
    scored = []
    for h in hyps:
        G2 = apply_map(G, *h)
        scored.append((mean_iou(B, L, G2, GL), h))
    scored.sort(key=lambda x: -x[0])
    best = (0.0, None, None)
    for sc0, h in scored[:3]:
        sc, prm, G2 = lsq_refine(B, L, S, G, GL, *h)
        if sc > best[0]:
            best = (sc, prm, G2)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', default='val', choices=('val', 'train'))
    ap.add_argument('--n', type=int, default=25)
    ap.add_argument('--offset', type=int, default=0)
    ap.add_argument('--dump-json', default='')
    args = ap.parse_args()
    if args.split == 'val':
        cache = {p.split('_')[-1][:-4]: p for p in glob.glob(
            '/data/lurui/work_dirs/dpx_feature_cache_20261201/val_split/'
            'frame_*.npz')}
        sids = sorted(cache)[args.offset:args.offset + args.n]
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
        os_cwd = '/data/lurui/source/r4det_sgcbq_dpx_20261201'
        import os
        os.chdir(os_cwd)
        cfg = compat_cfg(Config.fromfile(
            '/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_laca_'
            'sgcb_dkp18e_seed0_20261122/TJ4D-R4Det_official_parity_N3_18e_'
            'rssm_bptt0_laca_sgcb_decodedkp_18e.py'))
        ds = cfg.data.train
        if ds.get('type') == 'RepeatDataset':
            ds = ds.dataset
        ds.test_mode = True
        dataset = build_dataset(ds)
        sids = [str(i['image']['image_idx'])
                for i in dataset.data_infos][args.offset:args.offset + args.n]
    out = {}
    for sid in sids:
        d = np.load(cache[sid], allow_pickle=False)
        sc, prm, _ = estimate_frame(d['box'], d['label'], d['score'],
                                    d['gt_box'], d['gt_label'])
        out[sid] = dict(score=sc, params=prm, n_gt=int(len(d['gt_box'])))
        print('%s nGT=%d score=%.3f %s' % (
            sid, len(d['gt_box']), sc,
            None if prm is None else tuple(round(v, 4) for v in prm)),
            flush=True)
    scs = [v['score'] for v in out.values() if v['params'] is not None]
    print('[%s] mean %.3f median %.3f >=0.5 %d/%d' % (
        args.split, np.mean(scs), np.median(scs),
        sum(1 for s in scs if s >= 0.5), len(scs)))
    if args.dump_json:
        json.dump(out, open(args.dump_json, 'w'), indent=1)


if __name__ == '__main__':
    main()
