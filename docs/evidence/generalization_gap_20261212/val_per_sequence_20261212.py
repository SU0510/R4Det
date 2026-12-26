#!/usr/bin/env python3
"""Per-sequence val AP (read-only, official caliber).

Background (§313): val holds only ~11 contiguous sequences and same-config rerun
spread is ~1.4; this readout asks whether a class's val AP is uniformly mediocre
or dragged by a few sequences (which would explain both the level and the noise).

Sequence = run of consecutive image_idx in the val infos.  For each sequence the
dataset's data_infos and the result list are sliced to that range and evaluated
with the official KITTI evaluator (official CUDA rotated-IoU kernel;
CUDA_VISIBLE_DEVICES=<one GPU UUID>, legacy boxes).

usage: python val_per_sequence_20261212.py --results <pkl> --config <cfg> \
           --tools-dir <snap/tools> --out <json> [--label trunk_ep13]
"""
import argparse
import contextlib
import io
import json
import os

import numpy as np

import training_old_version
training_old_version.use_old_version()
assert training_old_version.get_old_version() is True

K = 'pts_bbox/KITTI/'
KEYS = ('Overall_3D_moderate', 'Pedestrian_3D_moderate_loose', 'Cyclist_3D_moderate_loose',
        'Car_3D_moderate_strict', 'Truck_3D_moderate_strict')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', required=True)
    ap.add_argument('--config', required=True)
    ap.add_argument('--tools-dir', required=True)
    ap.add_argument('--gpu-metrics', default=None, help='parity gate: metrics json of the same results on full val')
    ap.add_argument('--out', required=True)
    ap.add_argument('--label', default='')
    ns = ap.parse_args()
    os.environ.setdefault('OMP_NUM_THREADS', '4')

    import torch
    real = torch.cuda.is_available
    torch.cuda.is_available = lambda: True
    try:
        from mmcv import Config
        from mmdet3d.datasets import build_dataset
        import mmdet3d
        import pickle
        with open(ns.results, 'rb') as fh:
            results = pickle.load(fh)
    finally:
        torch.cuda.is_available = real
    snap = os.environ.get('PYTHONPATH', '').split(':')[0]
    assert mmdet3d.__file__.startswith(snap), (mmdet3d.__file__, snap)
    cvd = os.environ.get('CUDA_VISIBLE_DEVICES')
    assert cvd and cvd.startswith('GPU-') and ',' not in cvd, 'needs one GPU UUID (official IoU kernel)'

    cfg = Config.fromfile(ns.config)
    cfg.data.val.test_mode = True
    ds = build_dataset(cfg.data.val)
    assert len(results) == len(ds)
    full_infos = list(ds.data_infos)
    idx = np.array([int(i['image']['image_idx']) for i in full_infos])

    # sequence ranges (runs of consecutive image_idx)
    bounds = [0]
    for f in range(len(idx) - 1):
        if idx[f + 1] - idx[f] != 1:
            bounds.append(f + 1)
    bounds.append(len(idx))
    ranges = [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]

    report = dict(label=ns.label, results=ns.results, n_frames=len(results),
                  n_sequences=len(ranges), sequences=[])
    for si, (a, b) in enumerate(ranges):
        ds.data_infos = full_infos[a:b]
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            ap_dict = ds.evaluate(results[a:b], metric='kitti')
        row = dict(seq=si, frames=[int(idx[a]), int(idx[b - 1])], n=b - a,
                   n_gt={c: int(sum(1 for i in full_infos[a:b]
                                    for n_ in i['annos']['name'] if n_.lower() == c.lower()))
                         for c in ('Pedestrian', 'Cyclist', 'Car', 'Truck')},
                   **{k: ap_dict.get(K + k) for k in KEYS})
        report['sequences'].append(row)
        print(f'[seq {si}] frames {row["frames"]} n={row["n"]} ' +
              ' '.join(f'{k.split("_")[0]}={v:.2f}' if v is not None else f'{k}=nan'
                       for k, v in row.items() if k in KEYS), flush=True)
    ds.data_infos = full_infos
    # sanity: frame-weighted mean of per-seq AP vs full-val AP are different calibers;
    # the full-val number is recorded separately for reference only.
    if ns.gpu_metrics:
        g = json.load(open(ns.gpu_metrics))
        report['full_val_reference'] = {k: g.get(K + k) for k in KEYS}
    with open(ns.out, 'w') as fh:
        json.dump(report, fh, indent=2)
    print('[done] ' + ns.out, flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
