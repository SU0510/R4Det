#!/usr/bin/env python3
"""Attribute-wise geometry oracle on a post-NMS results pkl (offline; a GPU is touched only
for the IoU kernel under --allow-gpu-iou).

Question: among the surviving boxes that *almost* pass the AP IoU threshold,
which box attribute (x, y, z, w, l, h, yaw) is the one holding them back?

For every GT we take its best same-class survivor (template:
tools/geo_oracle_postnms_20261201.py, same assignment / dedup rules).  Pairs with
IoU in [MIN_IOU, AP threshold) form the "near" set.  For each arm we overwrite
only a subset of the near boxes' attributes with the GT values (score / label /
box count untouched) and report
  * conversion rate: fraction of near boxes whose IoU now reaches the threshold
  * official KITTI AP (same evaluator as training-time val, official CUDA
    rotated-IoU kernel; parity gated against the GPU eval of the same results file).

Arms are oracles (GT geometry is used); numbers are upper bounds / attribution,
not deployable AP.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
import time

import numpy as np

# Official caliber: every repo entry point (tools/test_vod.py, tools/train_vod_runtime.py, the probe
# tools) enables the legacy box implementation BEFORE importing mmdet3d; the box modules read this flag
# at import time.  Without it the same detections evaluate to 45.04 instead of 46.82 (found 2026-12-12).
import training_old_version  # noqa: E402  (resolved from PYTHONPATH = snapshot root)
training_old_version.use_old_version()
assert training_old_version.get_old_version() is True

CLASS_NAMES = ('Pedestrian', 'Cyclist', 'Car', 'Truck')
AP_THR = (0.25, 0.25, 0.50, 0.50)      # Overall_3D_moderate: Ped/Cyc loose, Car/Truck strict
ATTR_IDX = dict(x=0, y=1, z=2, w=3, l=4, h=5, yaw=6)
ALL7 = ('x', 'y', 'z', 'w', 'l', 'h', 'yaw')

# arm name -> (attributes replaced from GT, swap_wl_allowed)
ARMS = {
    'actual': ((), False),
    'near_all7': (ALL7, False),
    'near_xy': (('x', 'y'), False),
    'near_z': (('z',), False),
    'near_h': (('h',), False),
    'near_zh': (('z', 'h'), False),
    'near_size': (('w', 'l', 'h'), False),
    'near_l': (('l',), False),
    'near_yaw': (('yaw',), False),
    'near_yaw_swapwl': (('yaw',), True),
    'near_xyz': (('x', 'y', 'z'), False),
    'near_size_yaw': (('w', 'l', 'h', 'yaw'), False),
    'near_zh_size': (('z', 'w', 'l', 'h'), False),
    'near_except_xy': (('z', 'w', 'l', 'h', 'yaw'), False),
}
PER_CLASS_KEYS = ('Pedestrian_3D_moderate_loose', 'Cyclist_3D_moderate_loose',
                  'Car_3D_moderate_strict', 'Truck_3D_moderate_strict')
K = 'pts_bbox/KITTI/'


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', required=True, help='results pkl from tools/test_vod.py --out')
    ap.add_argument('--config', required=True, help='training config (val dataset + evaluator)')
    ap.add_argument('--gpu-metrics', default=None, help='metrics json of the GPU eval of the same results (parity gate)')
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--tools-dir', required=True, help='repo tools/ dir holding pre_nms_geometry.py')
    ap.add_argument('--min-iou', type=float, default=0.10)
    ap.add_argument('--arms', default=','.join(ARMS))
    ap.add_argument('--max-frames', type=int, default=0, help='smoke: only first N frames (no parity gate)')
    ap.add_argument('--allow-cpu-iou', action='store_true',
                    help='evaluate with the CPU numba port instead of the official CUDA kernel (needs '
                         'CUDA_VISIBLE_DEVICES=). NOT for oracle arms: the port returns 0 / out-of-range values when '
                         'a box lies within ~1e-3 m of its GT (found 2026-12-12); it only matches the kernel on real '
                         'detections')
    ap.add_argument('--no-eval', action='store_true')
    return ap.parse_args()


def wrap_half(a):
    """Angle difference folded to [-pi/2, pi/2): boxes are pi-periodic for IoU."""
    return (a + np.pi / 2) % np.pi - np.pi / 2


def iou_diag(iou_fn, boxes, gts):
    if not len(boxes):
        return np.zeros(0, dtype=np.float64)
    m, _ = iou_fn(np.stack(boxes), np.stack(gts))
    return np.diag(m).astype(np.float64)


def main():
    ns = parse_args()
    t0 = time.monotonic()
    os.environ.setdefault('OMP_NUM_THREADS', '4')
    sys.path.insert(0, ns.tools_dir)
    from pre_nms_geometry import pairwise_iou64  # noqa: E402

    import torch  # noqa: E402
    # Repo ops assert torch.cuda.is_available() at import time (they only dlopen a
    # prebuilt .so).  Nothing is run on GPU: fake the flag for the imports only.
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

    # ---- per-frame assignment + near-set bookkeeping -------------------------
    arms = [a.strip() for a in ns.arms.split(',') if a.strip()]
    assert arms[0] == 'actual', 'first arm must be actual'
    mod_boxes = {a: [dict() for _ in range(len(results))] for a in arms}   # frame -> {box_idx: new_box}
    cover = {c: dict(n_gt=0, cov=0, near=0, far=0, nocand=0) for c in range(4)}
    conv = {a: {c: dict(near=0, converted=0) for c in range(4)} for a in arms}
    errs = {grp: {c: [[] for _ in ALL7] for c in range(4)} for grp in ('near', 'cov')}
    n_conflict_frames = 0

    for fi in range(n):
        pb = results[fi]['pts_bbox']
        P = pb['boxes_3d'].tensor.numpy().astype(np.float64).reshape(-1, 7)
        S = pb['scores_3d'].numpy().astype(np.float64)
        L = pb['labels_3d'].numpy().astype(np.int64)
        ann = dataset.get_ann_info(fi)
        G = ann['gt_bboxes_3d'].tensor.numpy().astype(np.float64).reshape(-1, 7)
        GL = np.asarray(ann['gt_labels_3d']).astype(np.int64)
        keep = (GL >= 0) & (GL < 4)
        G, GL = G[keep], GL[keep]
        if not len(G) or not len(P):
            continue
        I, _ = pairwise_iou64(P, G)
        assigns = {}
        for j in range(len(G)):
            c = int(GL[j])
            cover[c]['n_gt'] += 1
            same = np.nonzero(L == c)[0]
            if not len(same):
                cover[c]['nocand'] += 1
                continue
            k = int(np.argmax(I[same, j]))
            assigns.setdefault(int(same[k]), []).append((float(I[same[k], j]), j))
        n_conflict_frames += sum(1 for v in assigns.values() if len(v) > 1)
        for i, cands in assigns.items():
            cands.sort(key=lambda t: (-t[0], t[1]))
            v, j = cands[0]
            c = int(GL[j])
            if v >= AP_THR[c]:
                cover[c]['cov'] += 1
                grp = 'cov'
            elif v >= ns.min_iou:
                cover[c]['near'] += 1
                grp = 'near'
            else:
                cover[c]['far'] += 1
                continue
            for a_i, a in enumerate(ALL7):
                d = abs(float(P[i, ATTR_IDX[a]]) - float(G[j, ATTR_IDX[a]]))
                if a == 'yaw':
                    d = abs(float(wrap_half(P[i, 6] - G[j, 6])))
                errs[grp][c][a_i].append(d)
            if grp != 'near':
                continue
            for a in arms:
                attrs, swap = ARMS[a]
                if not attrs:
                    continue
                conv[a][c]['near'] += 1
                b1 = P[i].copy()
                for a_name in attrs:
                    b1[ATTR_IDX[a_name]] = G[j, ATTR_IDX[a_name]]
                if 'yaw' in attrs:
                    cands_yaw = [G[j, 6], G[j, 6] + np.pi]
                    b1[6] = min(cands_yaw, key=lambda t: abs(float(wrap_half(t - P[i, 6]))))
                cand_boxes = [b1]
                if swap:
                    b2 = b1.copy()
                    b2[3], b2[4] = b1[4], b1[3]
                    cand_boxes.append(b2)
                ious = [float(pairwise_iou64(cb[None], G[j][None])[0][0]) for cb in cand_boxes]
                bi = int(np.argmax(ious))
                mod_boxes[a][fi][i] = cand_boxes[bi]
                if ious[bi] >= AP_THR[c]:
                    conv[a][c]['converted'] += 1

    def med(v):
        return float(np.median(v)) if len(v) else None

    def p75(v):
        return float(np.percentile(v, 75)) if len(v) else None

    report = dict(
        protocol=dict(results=ns.results, config=ns.config, frames=n, min_iou=ns.min_iou,
                      ap_thr=dict(zip(CLASS_NAMES, AP_THR)), assignment='per-GT best same-class survivor, one survivor serves one GT',
                      dedup_conflict_frames=n_conflict_frames,
                      mmdet3d_file=mmdet3d.__file__, box_impl='legacy (training_old_version, official caliber)'),
        coverage={CLASS_NAMES[c]: dict(cover[c], cov_rate=cover[c]['cov'] / max(1, cover[c]['n_gt'])) for c in range(4)},
        attr_error=dict(
            near={CLASS_NAMES[c]: {a: dict(median=med(errs['near'][c][i]), p75=p75(errs['near'][c][i]), n=len(errs['near'][c][i])) for i, a in enumerate(ALL7)} for c in range(4)},
            covered={CLASS_NAMES[c]: {a: dict(median=med(errs['cov'][c][i]), p75=p75(errs['cov'][c][i]), n=len(errs['cov'][c][i])) for i, a in enumerate(ALL7)} for c in range(4)}),
        conversion={a: {CLASS_NAMES[c]: dict(conv[a][c], rate=conv[a][c]['converted'] / max(1, conv[a][c]['near'])) for c in range(4)} for a in arms},
        eval={})
    print('[coverage]', json.dumps(report['coverage']), flush=True)
    print('[conversion]', json.dumps(report['conversion']), flush=True)
    print(f'[stats] {time.monotonic() - t0:.1f}s', flush=True)
    os.makedirs(ns.out_dir, exist_ok=True)

    if ns.no_eval:
        with open(os.path.join(ns.out_dir, 'summary.json'), 'w') as fh:
            json.dump(report, fh, indent=2)
        return 0

    # ---- official eval per arm (CPU) ------------------------------------------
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
    report['delta_vs_actual'] = {a: {k: (report['eval'][a][k] - report['eval']['actual'][k]) if (report['eval'][a][k] is not None and report['eval']['actual'][k] is not None) else None for k in report['eval']['actual']} for a in arms}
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
