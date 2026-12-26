#!/usr/bin/env python3
"""Where do the CPU numba rotated-IoU port and the official CUDA kernel disagree?

Found 2026-12-12: for the real detections of trunk ep13 the two engines agree to
~1e-8, but an oracle arm that snaps near-miss boxes onto their GT evaluates to
51.27 (CUDA kernel) vs 49.37 (CPU port).  This script drives the evaluator's own
overlap function (kitti_utils.eval.d3_box_overlap, camera-frame 7-column boxes)
with each engine and reports the disagreements on
  * GT against a perturbed copy of itself (identical / yaw+pi / x+1e-6 / x+1e-3 / x+0.5)
  * the real detections against the GT (dense same-class matrices).

usage: CUDA_VISIBLE_DEVICES=GPU-<uuid> python iou_coincident_diag.py --config ... --results ... --frames 300
"""
import argparse
import json

import numpy as np

import training_old_version
training_old_version.use_old_version()
assert training_old_version.get_old_version() is True

THR = (0.25, 0.25, 0.5, 0.5)
PERTURBED = ('identical', 'yaw_plus_pi', 'x_plus_1e-6', 'x_plus_1e-3', 'x_plus_0p5')


def cam7(annos):
    return np.concatenate([annos['location'], annos['dimensions'], annos['rotation_y'][..., None]], 1).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--results', required=True)
    ap.add_argument('--frames', type=int, default=300)
    ns = ap.parse_args()
    import torch
    real = torch.cuda.is_available
    torch.cuda.is_available = lambda: True
    try:
        from mmcv import Config
        from mmdet3d.datasets import build_dataset
        import mmdet3d.core.evaluation.kitti_utils.rotate_iou as rio
        import mmdet3d.core.evaluation.kitti_utils.eval as ev
        import pickle
        with open(ns.results, 'rb') as fh:
            results = pickle.load(fh)
    finally:
        torch.cuda.is_available = real
    cfg = Config.fromfile(ns.config)
    cfg.data.val.test_mode = True
    ds = build_dataset(cfg.data.val)
    CL = list(ds.CLASSES)
    cuda_engine = rio.rotate_iou_gpu_eval
    import numba
    fast = numba.njit(rio.rotate_iou_cpu_numba)

    def port(b, q, criterion=-1, device_id=0):
        return fast(np.asarray(b, np.float32), np.asarray(q, np.float32), criterion)

    def ov(gt, dt, engine):
        """gt x dt IoU matrix from the evaluator's own overlap function"""
        rio.rotate_iou_gpu_eval = cuda_engine if engine == 'cuda' else port
        return ev.d3_box_overlap(gt, dt).astype(np.float64)

    def new_stat(pairs=False):
        return dict(n=0, big=0, flips=0, sum_abs=0.0, max_abs=0.0, cuda_lt_thr=0, port_lt_thr=0, ex=[]) if not pairs \
            else dict(pairs=0, big=0, flips=0, sum_abs=0.0, max_abs=0.0, ex=[])

    def upd(s, a_c, a_p, c, ga, gb, fi=None):
        d = np.abs(a_c - a_p)
        s_key = 'pairs' if 'pairs' in s else 'n'
        s[s_key] += d.size
        s['big'] += int((d > 1e-3).sum())
        s['flips'] += int(((a_c >= THR[c]) != (a_p >= THR[c])).sum())
        s['sum_abs'] += float(d.sum())
        s['max_abs'] = float(max(s['max_abs'], d.max() if d.size else 0.0))
        if s_key == 'n':
            s['cuda_lt_thr'] += int((a_c < THR[c]).sum())
            s['port_lt_thr'] += int((a_p < THR[c]).sum())
        if (d > 1e-3).any() and len(s['ex']) < 2:
            flat = int(np.argmax(d))
            i = j = flat
            if d.ndim != 1:
                i, j = np.unravel_index(flat, d.shape)
            s['ex'].append(dict(frame=fi, iou_cuda=float(a_c.ravel()[flat]), iou_port=float(a_p.ravel()[flat]),
                                gt=np.round(ga[i], 4).tolist(), other=np.round(gb[j], 4).tolist()))

    out = {}
    for k in PERTURBED:
        per = {c: new_stat() for c in range(4)}
        for fi in range(min(ns.frames, len(results))):
            g = ds.data_infos[fi]['annos']
            gl = np.array([CL.index(n) if n in CL else -1 for n in g['name']])
            ok = gl >= 0
            if not ok.any():
                continue
            gc = cam7(g)[ok]
            gl = gl[ok]
            if k == 'identical':
                gb = gc
            elif k == 'yaw_plus_pi':
                gb = np.concatenate([gc[:, :6], gc[:, 6:7] + np.float32(np.pi)], 1)
            else:
                dx = float(k.split('x_plus_')[1].replace('p', '.'))
                gb = np.concatenate([gc[:, :1] + np.float32(dx), gc[:, 1:]], 1)
            for c in range(4):
                gi = np.nonzero(gl == c)[0]
                if not len(gi):
                    continue
                a_c = np.diag(ov(gc[gi], gb[gi], 'cuda'))
                a_p = np.diag(ov(gc[gi], gb[gi], 'port'))
                upd(per[c], a_c, a_p, c, gc[gi], gb[gi], fi)
        for c in range(4):
            if per[c]['n']:
                per[c]['mean_abs'] = per[c]['sum_abs'] / per[c]['n']
        out[k] = {CL[c]: per[c] for c in range(4) if per[c]['n']}
        print(f'[{k}] ' + json.dumps(out[k]), flush=True)

    per = {c: new_stat(pairs=True) for c in range(4)}
    for fi in range(min(ns.frames, len(results))):
        g = ds.data_infos[fi]['annos']
        bd = ds.convert_valid_bboxes(results[fi]['pts_bbox'], ds.data_infos[fi])
        if not len(bd['label_preds']) or not len(g['name']):
            continue
        gc = cam7(g)
        dc = np.concatenate([bd['box3d_camera'][:, :6], bd['box3d_camera'][:, 6:7]], 1).astype(np.float32)
        gl = np.array([CL.index(n) if n in CL else -1 for n in g['name']])
        dl = np.asarray(bd['label_preds'])
        for c in range(4):
            di = np.nonzero(dl == c)[0]
            gi = np.nonzero(gl == c)[0]
            if not len(di) or not len(gi):
                continue
            upd(per[c], ov(gc[gi], dc[di], 'cuda'), ov(gc[gi], dc[di], 'port'), c, gc[gi], dc[di], fi)
    for c in range(4):
        if per[c]['pairs']:
            per[c]['mean_abs'] = per[c]['sum_abs'] / per[c]['pairs']
    out['actual'] = {CL[c]: per[c] for c in range(4) if per[c]['pairs']}
    print('[actual] ' + json.dumps(out['actual']), flush=True)
    print('[json] ' + json.dumps(out), flush=True)
    rio.rotate_iou_gpu_eval = cuda_engine
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
