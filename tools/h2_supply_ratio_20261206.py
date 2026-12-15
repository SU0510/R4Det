#!/usr/bin/env python3
"""CPU supply-ratio scan for the fwv1-h2 arm (2026-12-06, read-only).

Motivation verification for prereg docs/fw_h2_prereg_20261206.md (section 1
and section 4 G5): accumulate KEPT (post-denoise) negative supply per edge
over >=400 real train batches by building the SAME targets the training
step builds (build_same_target_future_write_edges with the arm config's
parameters).  No model, no GPU.  The E2/E1 ratio is the direct reading of
the section 277 census prediction (~5x for the h=2 horizon edge).

Usage:
  python tools/h2_supply_ratio_20261206.py --out <json> [--batches 400]
"""
import argparse
import json
import os
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import training_old_version  # noqa: E402
training_old_version.use_old_version()

import numpy as np  # noqa: E402
import torch  # noqa: E402
from mmcv import Config  # noqa: E402
from mmcv.utils import import_modules_from_strings  # noqa: E402

from me_rssm.future_write import build_same_target_future_write_edges

CLASS_NAMES = {0: 'Pedestrian', 1: 'Cyclist', 2: 'Car', 3: 'Truck'}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default=(
        'configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_'
        'laca_sgcb_future_write_h2.py'))
    p.add_argument('--out', default=None)
    p.add_argument('--batches', type=int, default=400)
    return p.parse_args()


def _unwrap(x):
    return x.data[0] if hasattr(x, 'data') else x


def main():
    args = parse_args()
    torch.manual_seed(0)
    np.random.seed(0)
    cfg = Config.fromfile(args.config)
    import_modules_from_strings(**cfg.custom_imports)

    from mmdet3d.datasets import build_dataset, build_dataloader
    dataset = build_dataset(cfg.data.train)
    loader = build_dataloader(
        dataset, samples_per_gpu=cfg.data.samples_per_gpu,
        workers_per_gpu=0, dist=False, shuffle=False)

    tf_cfg = cfg.model.temporal_fusion.future_write
    pc_range = cfg.model.point_cloud_range if hasattr(
        cfg.model, 'point_cloud_range') else None
    device = torch.device('cpu')

    supply = {'e1_pos': 0, 'e1_neg': 0, 'e2_pos': 0, 'e2_neg': 0}
    e1_cls = Counter()
    e2_cls = Counter()
    neg_raw = {'e1': 0, 'e2': 0}
    neg_filtered = {'e1': 0, 'e2': 0}
    valid_batches = 0
    n_batches = 0
    it = iter(loader)
    while valid_batches < args.batches:
        try:
            data = next(it)
        except StopIteration:
            break
        gt3d = _unwrap(data['gt_bboxes_3d'])
        gtl = _unwrap(data['gt_labels_3d'])
        gto = _unwrap(data['gt_occluded'])
        gtt = _unwrap(data['gt_truncated'])
        metas = _unwrap(data['img_metas'])
        n = len(gt3d[0])       # frames (old->new); gt3d is sample-major
        b = len(gt3d)          # samples
        # transpose sample-major -> frame-major (same as R4Det.forward_train)
        frame_boxes = [[gt3d[s][t] for s in range(b)] for t in range(n)]
        frame_labels = [[gtl[s][t] for s in range(b)] for t in range(n)]
        frame_occ = [[gto[s][t] for s in range(b)] for t in range(n)]
        frame_tru = [[gtt[s][t] for s in range(b)] for t in range(n)]
        frame_valid = [torch.tensor(
            [bool(m[t]['is_prev_frame_valid']) for m in metas])
            for t in range(n)]
        # frame_points are irrelevant with radar_zero_only=False
        frame_points = [[None] * b for _ in range(n)]
        edges = build_same_target_future_write_edges(
            frame_boxes, frame_labels, frame_valid, frame_points, pc_range,
            device,
            match_dist=float(tf_cfg['match_dist']),
            radar_zero_only=bool(tf_cfg['radar_zero_only']),
            z_tolerance=float(tf_cfg['z_tolerance']),
            neg_filter=bool(tf_cfg['neg_filter']),
            boundary_margin=float(tf_cfg['boundary_margin']),
            frame_occluded=frame_occ, frame_truncated=frame_tru,
            e1_weight=float(tf_cfg['e1_weight']),
            e2_weight=float(tf_cfg['e2_weight']))
        n_batches += 1
        for edge in edges:
            name = edge['name']
            t = edge['target']
            labels = t['labels']
            pos = int((labels > 0.5).sum())
            neg = int((labels <= 0.5).sum())
            supply[f'{name}_pos'] += pos
            supply[f'{name}_neg'] += neg
            neg_raw[name] += int(t['num_neg_raw'])
            neg_filtered[name] += int(t['num_neg_filtered'])
            for cls_id, count in (t.get('neg_cls_counts') or {}).items():
                (e1_cls if name == 'e1' else e2_cls)[cls_id] += int(count)
        if any(bool(v.any()) for v in frame_valid[:2]):
            valid_batches += 1
        if n_batches % 50 == 0:
            print(f'[supply] {n_batches} batches ({valid_batches} valid): '
                  f'e1_neg={supply["e1_neg"]} e2_neg={supply["e2_neg"]}',
                  flush=True)
    ratio = (supply['e2_neg'] / supply['e1_neg']
             if supply['e1_neg'] > 0 else None)
    print(f'[supply] FINAL: e1_neg={supply["e1_neg"]} '
          f'e2_neg={supply["e2_neg"]} ratio={ratio}')
    print(f'[supply] e1 kept-neg per class: '
          f'{ {CLASS_NAMES.get(k, k): v for k, v in sorted(e1_cls.items())} }')
    print(f'[supply] e2 kept-neg per class: '
          f'{ {CLASS_NAMES.get(k, k): v for k, v in sorted(e2_cls.items())} }')
    result = dict(
        config=args.config, batches_scanned=n_batches,
        valid_batches=valid_batches, supply=supply,
        e2_over_e1_neg_ratio=ratio,
        e1_neg_per_class={CLASS_NAMES.get(k, str(k)): v
                          for k, v in sorted(e1_cls.items())},
        e2_neg_per_class={CLASS_NAMES.get(k, str(k)): v
                          for k, v in sorted(e2_cls.items())},
        neg_raw=neg_raw, neg_filtered=neg_filtered,
        note='kept (post-denoise) negatives over real train batches, same '
             'targets as the training step; section 277 predicts ~5x',
        finished_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, 'w') as f:
            json.dump(result, f, indent=2)
        print(f'[supply] evidence -> {args.out}')


if __name__ == '__main__':
    main()
