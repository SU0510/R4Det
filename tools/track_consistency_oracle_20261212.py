#!/usr/bin/env python3
"""Temporal-consistency oracle for near-miss geometry errors (offline; a GPU is
touched only for the official IoU kernel under --allow-gpu-iou).

Follow-up of tools/geo_attr_oracle_20261212.py.  That probe showed which single
attribute holds near-threshold boxes back (Car: longitudinal centre x; Truck:
length).  This one asks the next question: is that error per-frame noise a
temporal smoother could average out, or a persistent per-object bias that only
better generalization can remove?

GT boxes are associated across consecutive frames into tracks (mutual nearest
centre, same class, distance gate; the infos carry no track ids).  Every
accepted (GT, best same-class survivor) pair carries signed attribute errors
e = pred - gt (yaw folded).  Arm "near_<group>_trk_w<W>": for each near pair
replace the group's attributes by

    GT + mean of the signed errors of the same track's pairs within +-W frames
         (the pair's own frame included)

i.e. the residual of an ideal box smoother: a constant per-object bias survives,
per-frame noise is averaged down.  "near_<group>_gt" are the GT reference arms
of the first oracle (regression check).  All arms are oracles (GT geometry and
GT-based association); numbers are attribution / upper bounds, not deployable AP.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
import time
from collections import Counter, defaultdict

import numpy as np

# Official caliber: mmdet3d picks the legacy / standard box implementation at import time
# from this switch.  Without it the same detections evaluate to 45.04 instead of 46.82.
import training_old_version  # noqa: E402  (resolved from PYTHONPATH = snapshot root)
training_old_version.use_old_version()
assert training_old_version.get_old_version() is True

CLASS_NAMES = ('Pedestrian', 'Cyclist', 'Car', 'Truck')
AP_THR = (0.25, 0.25, 0.50, 0.50)      # Overall_3D_moderate: Ped/Cyc loose, Car/Truck strict
ATTR_IDX = dict(x=0, y=1, z=2, w=3, l=4, h=5, yaw=6)
ALL7 = ('x', 'y', 'z', 'w', 'l', 'h', 'yaw')
GROUPS = dict(xy=('x', 'y'), size=('w', 'l', 'h'), l=('l',), all7=ALL7)
PER_CLASS_KEYS = ('Pedestrian_3D_moderate_loose', 'Cyclist_3D_moderate_loose',
                  'Car_3D_moderate_strict', 'Truck_3D_moderate_strict')
K = 'pts_bbox/KITTI/'
FULL = 10 ** 9


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', required=True, help='results pkl from tools/test_vod.py --out')
    ap.add_argument('--config', required=True, help='training config (val dataset + evaluator)')
    ap.add_argument('--gpu-metrics', default=None, help='metrics json of the GPU eval of the same results (parity gate)')
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--tools-dir', required=True, help='repo tools/ dir holding pre_nms_geometry.py')
    ap.add_argument('--min-iou', type=float, default=0.10)
    ap.add_argument('--gate', type=float, default=2.0, help='max BEV centre distance (m) between consecutive frames of a track')
    ap.add_argument('--windows', default='5', help='comma list of half windows in frames; "" = whole track (e.g. 5,)')
    ap.add_argument('--arms', default='', help='comma list; default = actual + gt refs + trk arms for --windows')
    ap.add_argument('--max-frames', type=int, default=0, help='smoke: only first N frames (no parity gate)')
    ap.add_argument('--allow-cpu-iou', action='store_true',
                    help='evaluate with the CPU numba port instead of the official CUDA kernel (needs '
                         'CUDA_VISIBLE_DEVICES=). NOT for oracle arms: the port returns 0 / out-of-range values when '
                         'a box lies within ~1e-3 m of its GT (found 2026-12-12)')
    ap.add_argument('--no-eval', action='store_true')
    return ap.parse_args()


def wrap_half(a):
    """Angle difference folded to [-pi/2, pi/2): boxes are pi-periodic for IoU."""
    return (a + np.pi / 2) % np.pi - np.pi / 2


def arm_def(name):
    """arm name -> (attrs, half window; None for GT arms)"""
    if name == 'actual':
        return (), None
    if not name.startswith('near_'):
        raise ValueError(name)
    rest = name[len('near_'):]
    if rest.endswith('_gt'):
        return GROUPS[rest[:-3]], None
    if '_trk_w' in rest:
        g, w = rest.split('_trk_w')
        return GROUPS[g], (FULL if w == '' else int(w))
    raise ValueError(name)


def default_arms(windows):
    arms = ['actual']
    arms += [f'near_{g}_gt' for g in GROUPS]
    for w in windows:
        arms += [f'near_{g}_trk_w{"" if w == FULL else w}' for g in GROUPS]
    return arms


def q(v, ps):
    return {f'p{p}': (float(np.percentile(v, p)) if len(v) else None) for p in ps}


def main():
    ns = parse_args()
    t0 = time.monotonic()
    os.environ.setdefault('OMP_NUM_THREADS', '4')
    sys.path.insert(0, ns.tools_dir)
    from pre_nms_geometry import pairwise_iou64  # noqa: E402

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
    if ns.allow_cpu_iou:
        assert cvd == '', 'allow_cpu_iou runs with CUDA_VISIBLE_DEVICES= (CPU only)'
    else:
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

    windows = [FULL if w == '' else int(w) for w in ns.windows.split(',')] if ns.windows != '' else [FULL]
    arms = [a.strip() for a in ns.arms.split(',') if a.strip()] or default_arms(windows)
    assert arms[0] == 'actual', 'first arm must be actual'
    defs = {a: arm_def(a) for a in arms}
    for a, (attrs, w) in defs.items():
        if w is not None and w != FULL:
            assert w in windows, (a, w, windows)

    # ---- per-frame assignment (same rules as the first oracle) -----------------
    G_all, L_all, P_all = [], [], []
    pairs = []                      # accepted (cov / near) pairs
    parent = {}                     # union-find over (frame, gt) nodes = GT tracks
    n_conflict_frames = 0
    for fi in range(n):
        pb = results[fi]['pts_bbox']
        P = pb['boxes_3d'].tensor.numpy().astype(np.float64).reshape(-1, 7)
        L = pb['labels_3d'].numpy().astype(np.int64)
        ann = dataset.get_ann_info(fi)
        G = ann['gt_bboxes_3d'].tensor.numpy().astype(np.float64).reshape(-1, 7)
        GL = np.asarray(ann['gt_labels_3d']).astype(np.int64)
        keep = (GL >= 0) & (GL < 4)
        G_all.append(G[keep])
        L_all.append(GL[keep])
        P_all.append(P)
        G, GL = G_all[-1], L_all[-1]
        for j in range(len(G)):
            parent[(fi, j)] = (fi, j)
        if not len(G) or not len(P):
            continue
        I, _ = pairwise_iou64(P, G)
        assigns = {}
        for j in range(len(G)):
            same = np.nonzero(L == int(GL[j]))[0]
            if not len(same):
                continue
            k = int(np.argmax(I[same, j]))
            assigns.setdefault(int(same[k]), []).append((float(I[same[k], j]), j))
        n_conflict_frames += sum(1 for v in assigns.values() if len(v) > 1)
        for i, cands in assigns.items():
            cands.sort(key=lambda t: (-t[0], t[1]))
            v, j = cands[0]
            c = int(GL[j])
            if v < ns.min_iou:
                continue
            e = P[i] - G[j]
            e[6] = wrap_half(P[i, 6] - G[j, 6])
            pairs.append(dict(fi=fi, j=int(j), i=int(i), iou=v, cls=c,
                              cat='cov' if v >= AP_THR[c] else 'near', e=e))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    # ---- GT tracks --------------------------------------------------------------
    n_links = 0
    for fi in range(n - 1):
        if idx[fi + 1] - idx[fi] != 1:          # sequence boundary
            continue
        G0, L0, G1, L1 = G_all[fi], L_all[fi], G_all[fi + 1], L_all[fi + 1]
        if not len(G0) or not len(G1):
            continue
        D = np.linalg.norm(G0[:, None, :2] - G1[None, :, :2], axis=2)
        for c in range(4):
            a = np.nonzero(L0 == c)[0]
            b = np.nonzero(L1 == c)[0]
            if not len(a) or not len(b):
                continue
            sub = D[np.ix_(a, b)]
            ab = np.argmin(sub, axis=1)
            ba = np.argmin(sub, axis=0)
            for u, j0 in enumerate(a):
                v = int(ab[u])
                if sub[u, v] <= ns.gate and int(ba[v]) == u:
                    r0, r1 = find((fi, int(j0))), find((fi + 1, int(b[v])))
                    if r0 != r1:
                        parent[r1] = r0
                        n_links += 1
    comp_cls, comp_len = {}, Counter()
    for node in parent:
        root = find(node)
        comp_len[root] += 1
        comp_cls[root] = int(L_all[node[0]][node[1]])
    by_trk = defaultdict(list)
    for pid, p in enumerate(pairs):
        by_trk[find((p['fi'], p['j']))].append(pid)

    # ---- arm bookkeeping ---------------------------------------------------------
    mod_boxes = {a: [dict() for _ in range(len(results))] for a in arms}   # arm -> frame -> {box_idx: new_box}
    conv = {a: {c: dict(near=0, converted=0, with_neighbour=0) for c in range(4)} for a in arms}
    for trk, pids in by_trk.items():
        fids = np.array([pairs[pid]['fi'] for pid in pids])
        E = np.stack([pairs[pid]['e'] for pid in pids])            # K x 7 signed errors
        for u, pid in enumerate(pids):
            p = pairs[pid]
            if p['cat'] != 'near':
                continue
            c = p['cls']
            base = P_all[p['fi']][p['i']]
            Gj = G_all[p['fi']][p['j']]
            for a in arms:
                attrs, w = defs[a]
                if not attrs:
                    continue
                conv[a][c]['near'] += 1
                if w is None:                                     # GT reference arm
                    new_e = {at: 0.0 for at in attrs}
                else:                                             # box smoother on the signed errors
                    m = np.abs(fids - p['fi']) <= w
                    conv[a][c]['with_neighbour'] += int(m.sum() > 1)
                    mean_e = E[m].mean(axis=0)
                    new_e = {at: float(mean_e[ATTR_IDX[at]]) for at in attrs}
                b1 = base.copy()
                for at in attrs:
                    b1[ATTR_IDX[at]] = Gj[ATTR_IDX[at]] + new_e[at]
                if 'yaw' in attrs:
                    cands_yaw = [Gj[6] + wrap_half(new_e['yaw']), Gj[6] + np.pi + wrap_half(new_e['yaw'])]
                    b1[6] = min(cands_yaw, key=lambda t: abs(float(wrap_half(t - base[6]))))
                iou = float(pairwise_iou64(b1[None], Gj[None])[0][0])
                mod_boxes[a][p['fi']][p['i']] = b1
                if iou >= AP_THR[c]:
                    conv[a][c]['converted'] += 1

    # ---- diagnostics: per-frame noise or per-object bias? ------------------------
    def decompose(c, a_name, near_only):
        """|signed error| per frame vs after box smoothing (w=5, whole track); ICC over multi-frame tracks."""
        a_i = ATTR_IDX[a_name]
        per, loc5, locall = [], [], []
        track_e, track_res = [], []
        for pids in by_trk.values():
            ps = [pairs[pid] for pid in pids if pairs[pid]['cls'] == c]
            if not ps:
                continue
            fids = np.array([p['fi'] for p in ps])
            e = np.array([p['e'][a_i] for p in ps])
            if len(e) >= 2:
                track_e.append(e)
                track_res.append((fids, e - e.mean()))
            for k, p in enumerate(ps):
                if near_only and p['cat'] != 'near':
                    continue
                per.append(abs(e[k]))
                loc5.append(abs(e[np.abs(fids - fids[k]) <= 5].mean()))
                locall.append(abs(e.mean()))
        multi = np.concatenate(track_e) if track_e else np.zeros(0)
        if len(multi):
            grand, between, within = multi.mean(), 0.0, 0.0
            for e in track_e:
                between += len(e) * (e.mean() - grand) ** 2
                within += ((e - e.mean()) ** 2).sum()
            icc = between / (between + within) if (between + within) > 0 else None
        else:
            icc = None
        x0, x1 = [], []
        for fids, r in track_res:                # lag-1 autocorrelation of the residuals on consecutive frames
            order = np.argsort(fids)
            fids, r = fids[order], r[order]
            step = np.nonzero(np.diff(fids) == 1)[0]
            x0 += r[step].tolist()
            x1 += r[step + 1].tolist()
        ac1 = (float(np.corrcoef(x0, x1)[0, 1]) if len(x0) > 10 and np.std(x0) > 0 and np.std(x1) > 0 else None)
        return dict(n=len(per), per_frame_abs=q(per, (50, 75, 90)), smoothed_w5_abs=q(loc5, (50, 75, 90)),
                    smoothed_whole_track_abs=q(locall, (50, 75, 90)), icc_per_object=icc,
                    lag1_autocorr_residual=ac1, n_lag1=len(x0))

    diag = {CLASS_NAMES[c]: {scope: {a: decompose(c, a, scope == 'near') for a in ALL7}
                             for scope in ('near', 'all_pairs')} for c in range(4)}
    tracks = {CLASS_NAMES[c]: dict(n_tracks=sum(1 for r in comp_cls if comp_cls[r] == c),
                                   length_p50=q([v for r, v in comp_len.items() if comp_cls[r] == c], (50, 90, 100)))
              for c in range(4)}
    report = dict(
        protocol=dict(results=ns.results, config=ns.config, frames=n, min_iou=ns.min_iou, gate_m=ns.gate,
                      ap_thr=dict(zip(CLASS_NAMES, AP_THR)), windows=windows,
                      assignment='per-GT best same-class survivor, one survivor serves one GT (same as geo_attr_oracle)',
                      dedup_conflict_frames=n_conflict_frames, track_links=n_links, gt_nodes=len(parent),
                      track_assoc='mutual nearest BEV centre between consecutive frames, same class, gate; no track ids in infos',
                      trk_arm='near pair attr <- GT + mean signed error of the same track\'s accepted pairs within the window (own frame included)',
                      mmdet3d_file=mmdet3d.__file__, box_impl='legacy (training_old_version, official caliber)'),
        tracks=tracks, error_decomposition=diag,
        conversion={a: {CLASS_NAMES[c]: dict(conv[a][c], rate=conv[a][c]['converted'] / max(1, conv[a][c]['near'])) for c in range(4)} for a in arms},
        eval={})
    print('[protocol]', json.dumps(report['protocol']), flush=True)
    print('[tracks]', json.dumps(tracks), flush=True)
    for c in CLASS_NAMES:
        print(f'[decomp] {c} near: ' + json.dumps({a: diag[c]['near'][a] for a in ('x', 'l')}), flush=True)
        print(f'[decomp] {c} all_pairs: ' + json.dumps({a: diag[c]['all_pairs'][a] for a in ('x', 'l')}), flush=True)
    print('[conversion]', json.dumps(report['conversion']), flush=True)
    print(f'[stats] {time.monotonic() - t0:.1f}s', flush=True)
    os.makedirs(ns.out_dir, exist_ok=True)
    with open(os.path.join(ns.out_dir, 'summary.json'), 'w') as fh:
        json.dump(report, fh, indent=2)
    if ns.no_eval:
        return 0

    # ---- official eval per arm (CPU numba port of the rotated-IoU kernel) ------
    import mmdet3d.core.evaluation.kitti_utils.rotate_iou as rio
    if ns.allow_cpu_iou:
        import numba
        fast = numba.njit(rio.rotate_iou_cpu_numba)

        def rotate_iou_cpu_eval(boxes, qboxes, criterion=-1, device_id=0):
            return fast(np.asarray(boxes, dtype=np.float32), np.asarray(qboxes, dtype=np.float32), criterion)

        rio.rotate_iou_gpu_eval = rotate_iou_cpu_eval
        iou_engine = 'cpu_numba_port (not for near-coincident boxes)'
    else:
        iou_engine = 'cuda_kernel(official)'
    report['protocol']['iou_engine'] = iou_engine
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
            P = pb['boxes_3d'].tensor.numpy().astype(np.float32).reshape(-1, 7)
            if mod_boxes[a][fi]:
                P = P.copy()
                for i, b in mod_boxes[a][fi].items():
                    P[i] = b.astype(np.float32)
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
    report['delta_vs_actual'] = {a: {k: (report['eval'][a][k] - report['eval']['actual'][k]) for k in report['eval']['actual']} for a in arms}
    if ns.gpu_metrics and not ns.max_frames:
        gpu = json.load(open(ns.gpu_metrics))
        g = gpu[K + 'Overall_3D_moderate']
        report['parity'] = dict(gpu_overall=g, cpu_actual=base, abs_diff=abs(g - base), pass_=abs(g - base) <= 0.06)
        print('[parity]', json.dumps(report['parity']), flush=True)
    with open(os.path.join(ns.out_dir, 'summary.json'), 'w') as fh:
        json.dump(report, fh, indent=2)
    print(f'[done] total {time.monotonic() - t0:.1f}s', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
