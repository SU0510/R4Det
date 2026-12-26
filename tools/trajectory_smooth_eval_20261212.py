#!/usr/bin/env python3
"""Deployable test-time trajectory smoothing of detections (no training, no GT).

Follow-up of tools/track_consistency_oracle_20261212.py (§313.1): the near-miss
centre error of Car is temporally incoherent (ICC 0.36) and averages out along a
track; the oracle arms that use GT put the realisable gain at +1.24 (+-5 frames)
to +1.81 (whole track) Overall.  This prototype repeats the smoothing with
predictions only and measures how much of the oracle survives.

Pipeline (fixed, pre-registered 2026-12-12, no tuning on val; all arms reported):
  1. associate: between consecutive frames of a sequence (image_idx delta == 1),
     per class a strict one-to-one greedy matching by ascending BEV centre
     distance with gate GATE metres.  (A mutual-nearest variant was tried first
     and is broken on this dump: post-NMS keeps ~300 boxes/frame with dense
     near-duplicates, so mutual-nearest chains merge detections of all four
     classes into one 'track' and the polynomial fit moves centres by 6 m
     median.  v2 = same-class, one-to-one, gate 0.5 m.)
  2. smooth: for every detection on a track, refit its centre x/y with a
     degree-DEG polynomial least-squares fit over the track points within a
     half-window W (mode 'centered': |f-f0| <= W; mode 'causal': 0 <= f0-f <= W,
     the deployable variant), evaluated at the detection's own frame.  Sizes, z,
     yaw, scores, labels and the box set are untouched; detections without
     enough track points stay bit-identical.
  3. evaluate: official KITTI evaluator with the official CUDA rotated-IoU
     kernel (CUDA_VISIBLE_DEVICES=<one GPU UUID>), legacy box implementation.

Pre-registered grid: GATE=0.5 (v2, one-to-one), DEG=2, W in {5, 10}, modes {centered, causal},
applied uniformly to all four classes.  Gate for pursuing the model-level arm:
centered W10 >= +0.5 Overall vs actual.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np

# Official caliber: mmdet3d picks the legacy / standard box implementation at import time
# from this switch.  Without it the same detections evaluate to 45.04 instead of 46.82.
import training_old_version  # noqa: E402  (resolved from PYTHONPATH = snapshot root)
training_old_version.use_old_version()
assert training_old_version.get_old_version() is True

CLASS_NAMES = ('Pedestrian', 'Cyclist', 'Car', 'Truck')
PER_CLASS_KEYS = ('Pedestrian_3D_moderate_loose', 'Cyclist_3D_moderate_loose',
                  'Car_3D_moderate_strict', 'Truck_3D_moderate_strict')
K = 'pts_bbox/KITTI/'


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', required=True, help='results pkl from tools/test_vod.py --out')
    ap.add_argument('--config', required=True, help='training config (val dataset + evaluator)')
    ap.add_argument('--gpu-metrics', default=None, help='metrics json of the GPU eval of the same results (parity gate)')
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--tools-dir', required=True, help='repo tools/ dir (kept for parity with the other oracles)')
    ap.add_argument('--gate', type=float, default=0.5, help='max BEV centre distance (m) between consecutive frames of a track')
    ap.add_argument('--deg', type=int, default=2, help='polynomial degree of the trajectory fit')
    ap.add_argument('--windows', default='5,10', help='comma list of half windows in frames')
    ap.add_argument('--modes', default='centered,causal')
    ap.add_argument('--min-points', type=int, default=0, help='min track points for a fit; 0 = deg+2')
    ap.add_argument('--max-frames', type=int, default=0, help='smoke: only first N frames (no parity gate)')
    ap.add_argument('--no-eval', action='store_true')
    return ap.parse_args()


def main():
    ns = parse_args()
    t0 = time.monotonic()
    os.environ.setdefault('OMP_NUM_THREADS', '4')

    import torch  # noqa: E402
    # Repo ops assert torch.cuda.is_available() at import time (they only dlopen a prebuilt .so).
    real_is_available = torch.cuda.is_available
    torch.cuda.is_available = lambda: True
    try:
        from mmcv import Config
        from mmdet3d.datasets import build_dataset
        import mmdet3d
        import pickle
        with open(ns.results, 'rb') as fh:
            results = pickle.load(fh)
    finally:
        torch.cuda.is_available = real_is_available
    snap = os.environ.get('PYTHONPATH', '').split(':')[0]
    assert mmdet3d.__file__.startswith(snap), ('mmdet3d resolved outside PYTHONPATH root', mmdet3d.__file__, snap)
    import mmdet3d.core.bbox.structures.box_3d_mode as _b3m
    assert _b3m.TRAINING_OLD_VERSION is True, 'official caliber requires the legacy box implementation'
    cvd = os.environ.get('CUDA_VISIBLE_DEVICES')
    if not ns.no_eval:
        assert cvd and cvd.startswith('GPU-') and ',' not in cvd, 'official IoU kernel needs CUDA_VISIBLE_DEVICES=<one GPU UUID>'

    cfg = Config.fromfile(ns.config)
    cfg.data.val.test_mode = True
    dataset = build_dataset(cfg.data.val)
    if ns.max_frames:
        assert len(results) >= ns.max_frames, (len(results), ns.max_frames)
        n = ns.max_frames
    else:
        n = len(results)
        assert n == len(dataset), (n, len(dataset))
    idx = np.array([int(dataset.data_infos[f]['image']['image_idx']) for f in range(n)], dtype=np.int64)

    # ---- per-frame detection centres -------------------------------------------
    P_all, L_all = [], []
    for fi in range(n):
        pb = results[fi]['pts_bbox']
        P_all.append(pb['boxes_3d'].tensor.numpy().astype(np.float64).reshape(-1, 7))
        L_all.append(pb['labels_3d'].numpy().astype(np.int64))

    # ---- association: mutual-nearest centre matching on consecutive frames -----
    parent = {}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for fi in range(n):
        for di in range(len(P_all[fi])):
            parent[(fi, di)] = (fi, di)
    n_links = 0
    link_stats = defaultdict(int)
    for fi in range(n - 1):
        if idx[fi + 1] - idx[fi] != 1:          # sequence boundary
            continue
        P0, L0, P1, L1 = P_all[fi], L_all[fi], P_all[fi + 1], L_all[fi + 1]
        if not len(P0) or not len(P1):
            continue
        for c in range(4):
            a = np.nonzero(L1 == c)[0]
            b = np.nonzero(L0 == c)[0]
            if not len(a) or not len(b):
                continue
            D = np.linalg.norm(P1[a][:, None, :2] - P0[b][None, :, :2], axis=2)
            # strict one-to-one greedy matching by ascending distance
            cand = [(float(D[u, v]), u, v) for u in range(len(a)) for v in range(len(b)) if D[u, v] <= ns.gate]
            cand.sort()
            used_a, used_b = set(), set()
            for d, u, v in cand:
                if u in used_a or v in used_b:
                    continue
                used_a.add(u)
                used_b.add(v)
                r0, r1 = find((fi, int(b[v]))), find((fi + 1, int(a[u])))
                if r0 != r1:
                    parent[r1] = r0
                    n_links += 1
                    link_stats[c] += 1

    by_trk = defaultdict(list)
    for fi in range(n):
        for di in range(len(P_all[fi])):
            by_trk[find((fi, di))].append((fi, di))

    # ---- smoothing arms ----------------------------------------------------------
    windows = [int(w) for w in ns.windows.split(',') if w != '']
    modes = [m.strip() for m in ns.modes.split(',') if m.strip()]
    min_points = ns.min_points or (ns.deg + 2)
    arms = ['actual'] + [f'{m}_w{w}' for m in modes for w in windows]
    mods = {a: [dict() for _ in range(n)] for a in arms}   # arm -> frame -> {det_idx: (x, y)}
    n_mod = {a: 0 for a in arms}
    trk_len = {CLASS_NAMES[c]: [] for c in range(4)}
    for trk, nodes in by_trk.items():
        if not nodes:
            continue
        c = int(L_all[nodes[0][0]][nodes[0][1]])
        trk_len[CLASS_NAMES[c]].append(len(nodes))
        if len(nodes) < min_points:
            continue
        f = np.array([nd[0] for nd in nodes], dtype=np.float64)
        xy = np.array([[P_all[nd[0]][nd[1], 0], P_all[nd[0]][nd[1], 1]] for nd in nodes])
        for m in modes:
            for w in windows:
                a = f'{m}_w{w}'
                for k, (fi, di) in enumerate(nodes):
                    f0 = f[k]
                    sel = (np.abs(f - f0) <= w) if m == 'centered' else ((f0 - f >= 0) & (f0 - f <= w))
                    if sel.sum() < min_points:
                        continue
                    t = f[sel] - f0
                    new_xy = []
                    ok = True
                    for coord in range(2):
                        try:
                            cf = np.polyfit(t, xy[sel, coord], ns.deg)
                            new_xy.append(float(np.polyval(cf, 0.0)))
                        except Exception:
                            ok = False
                            break
                    if ok:
                        mods[a][fi][di] = (new_xy[0], new_xy[1])
                        n_mod[a] += 1

    diag = dict(gate_m=ns.gate, deg=ns.deg, windows=windows, modes=modes, min_points=min_points,
                n_dets=int(sum(len(p) for p in P_all)), n_links=n_links,
                n_tracks=len(by_trk),
                tracks_len_ge2={CLASS_NAMES[c]: int(sum(1 for v in trk_len[CLASS_NAMES[c]] if v >= 2)) for c in range(4)},
                track_len_p50={CLASS_NAMES[c]: (float(np.median(trk_len[CLASS_NAMES[c]])) if trk_len[CLASS_NAMES[c]] else None) for c in range(4)},
                n_modified={a: n_mod[a] for a in arms},
                mmdet3d_file=mmdet3d.__file__, box_impl='legacy (training_old_version, official caliber)')
    print('[diag] ' + json.dumps(diag), flush=True)
    os.makedirs(ns.out_dir, exist_ok=True)
    report = dict(protocol=dict(results=ns.results, config=ns.config, frames=n, **diag), eval={})
    with open(os.path.join(ns.out_dir, 'summary.json'), 'w') as fh:
        json.dump(report, fh, indent=2)
    if ns.no_eval:
        return 0

    # ---- official eval per arm (official CUDA rotated-IoU kernel) ---------------
    from mmdet3d.core.bbox.structures.lidar_box3d import LiDARInstance3DBoxes

    def to_tensor(x):
        torch.cuda.is_available = lambda: True
        try:
            return torch.tensor(x, dtype=torch.float32)
        finally:
            torch.cuda.is_available = real_is_available

    for a in arms:
        t1 = time.monotonic()
        out = []
        for fi in range(len(results)):
            pb = results[fi]['pts_bbox']
            P = pb['boxes_3d'].tensor.numpy().astype(np.float32).reshape(-1, 7).copy()
            for di, (nx, ny) in mods[a][fi].items():
                P[di, 0] = np.float32(nx)
                P[di, 1] = np.float32(ny)
            out.append(dict(pts_bbox=dict(
                boxes_3d=LiDARInstance3DBoxes(to_tensor(P)),
                scores_3d=to_tensor(pb['scores_3d'].numpy()),
                labels_3d=torch.tensor(pb['labels_3d'].numpy(), dtype=torch.long))))
        if ns.max_frames:
            out = out[:ns.max_frames]
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            ap = dataset.evaluate(out, metric='kitti')
        with open(os.path.join(ns.out_dir, f'eval_stdout_{a}.txt'), 'w') as fh:
            fh.write(buf.getvalue())
        report['eval'][a] = {k: ap.get(K + k) for k in ('Overall_3D_moderate',) + PER_CLASS_KEYS}
        print(f'[eval] {a}: {report["eval"][a]} ({time.monotonic() - t1:.1f}s)', flush=True)
        with open(os.path.join(ns.out_dir, 'summary.json'), 'w') as fh:
            json.dump(report, fh, indent=2)

    base = report['eval']['actual']['Overall_3D_moderate']
    report['delta_vs_actual'] = {a: {k: report['eval'][a][k] - report['eval']['actual'][k] for k in report['eval']['actual']} for a in arms}
    if ns.gpu_metrics and not ns.max_frames:
        gpu = json.load(open(ns.gpu_metrics))
        g = gpu[K + 'Overall_3D_moderate']
        report['parity'] = dict(gpu_overall=g, actual=base, abs_diff=abs(g - base), pass_=abs(g - base) <= 0.06)
        print('[parity] ' + json.dumps(report['parity']), flush=True)
    with open(os.path.join(ns.out_dir, 'summary.json'), 'w') as fh:
        json.dump(report, fh, indent=2)
    print(f'[done] total {time.monotonic() - t0:.1f}s', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
