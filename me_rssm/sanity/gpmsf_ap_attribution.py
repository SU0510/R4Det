#!/usr/bin/env python3
"""Decompose ``pts_bbox/KITTI/Overall_3D_moderate`` into its four class terms.

Why this exists
---------------
``Overall_3D_moderate`` is NOT a four-class mean of the per-class *strict*
numbers quoted in the run tables.  ``mmdet3d/core/evaluation/kitti_utils/eval.py``
builds it as::

    mean(mAP3d[:2, :, 1], mAP3d[2:4, :, 0])          # rows follow TJ4DDataset.CLASSES

and ``TJ4DDataset.CLASSES = ('Pedestrian', 'Cyclist', 'Car', 'Truck')`` with
``min_overlaps[0] = 0.5`` ("strict") and ``min_overlaps[1] = 0.25`` ("loose")::

    Overall_3D_moderate = (Ped_3D_moderate_loose      # IoU 0.25
                         + Cyc_3D_moderate_loose      # IoU 0.25
                         + Car_3D_moderate_strict     # IoU 0.5
                         + Truck_3D_moderate_strict   # IoU 0.5) / 4

This script verifies that identity against the raw curve of every run and then
reports, per run, the ep12-16 window mean of each of the four terms with the
resulting deltas (run - same-seed baseline, run - 3-seed baseline mean) and the
share of the Overall delta each term contributes (term_delta / 4).

Read-only: it only reads ``<work_dir>/curve_report.json`` (GP-MSF runs) or the
newest ``<work_dir>/*.log.json`` val rows (legacy runs).

Usage
-----
    python me_rssm/sanity/gpmsf_ap_attribution.py \
        --run bptt0=/data/lurui/work_dirs/gpmsf_formal24e_dense_bptt0_seed0 \
        --run armA=/data/lurui/work_dirs/gpmsf_formal24e_armA_dense_bptt1_seed0 \
        --run base_s0=/data/lurui/work_dirs/fgfull_N4_no2d_igdr_2x4_24e_seed0 \
        --run base_s1=/data/lurui/work_dirs/fgfull_N4_no2d_igdr_2x4_24e_seed1 \
        --run base_s2=/data/lurui/work_dirs/fgfull_N4_no2d_igdr_2x4_24e_seed2 \
        --window 12 16 --baseline-seeds base_s0 base_s1 base_s2
"""

import argparse
import glob
import json
import os

import numpy as np

KEY = 'pts_bbox/KITTI/'
# Order matters only for reporting; the identity itself is order-insensitive.
TERMS = (
    ('Ped@0.25', 'Pedestrian_3D_moderate_loose'),
    ('Cyc@0.25', 'Cyclist_3D_moderate_loose'),
    ('Car@0.5', 'Car_3D_moderate_strict'),
    ('Truck@0.5', 'Truck_3D_moderate_strict'),
)
OVERALL = 'Overall_3D_moderate'


def load_curve(work_dir):
    """Return the list of per-epoch val dicts for one run directory."""
    curve_path = os.path.join(work_dir, 'curve_report.json')
    if os.path.exists(curve_path):
        with open(curve_path) as handle:
            return json.load(handle)['full_epoch_curve']
    logs = sorted(glob.glob(os.path.join(work_dir, '*.log.json')))
    if not logs:
        raise SystemExit(f'no curve_report.json / *.log.json under {work_dir}')
    text = open(logs[0]).read()
    decoder = json.JSONDecoder()
    rows, idx = [], 0
    while idx < len(text):
        while idx < len(text) and text[idx] in ' \n\r\t,[]':
            idx += 1
        if idx >= len(text):
            break
        obj, idx = decoder.raw_decode(text, idx)
        if isinstance(obj, dict) and obj.get('mode') == 'val' and 'epoch' in obj:
            rows.append(obj)
    return rows


def window_mean(curve, key, lo, hi):
    vals = [row[key] for row in curve if lo <= row['epoch'] <= hi and key in row]
    return (float(np.mean(vals)), len(vals)) if vals else (None, 0)


def all_epoch_peak(curve, key):
    best = None
    for row in curve:
        if key in row and (best is None or row[key] > best[1]):
            best = (row['epoch'], row[key])
    return best


def check_identity(curve, label):
    worst = 0.0
    checked = 0
    for row in curve:
        reported = row.get(KEY + OVERALL)
        terms = [row.get(KEY + key) for _, key in TERMS]
        if reported is None or any(v is None for v in terms):
            continue
        worst = max(worst, abs(float(np.mean(terms)) - reported))
        checked += 1
    print(f'  identity check {label}: rows={checked} max|mean(terms)-Overall|={worst:.2e}')
    return worst


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run', action='append', required=True,
                        metavar='NAME=WORK_DIR', help='repeatable; order is kept')
    parser.add_argument('--window', nargs=2, type=int, default=[12, 16],
                        metavar=('LO', 'HI'))
    parser.add_argument('--baseline-seeds', nargs='+', default=[],
                        help='run names averaged into the seed baseline')
    parser.add_argument('--same-seed', default=None,
                        help='run name used for the same-seed delta column')
    args = parser.parse_args()

    runs = {}
    for spec in args.run:
        name, _, work_dir = spec.partition('=')
        runs[name] = load_curve(work_dir)

    lo, hi = args.window
    print(f'window = ep{lo}-{hi}')
    for name, curve in runs.items():
        check_identity(curve, name)

    table = {}
    for name, curve in runs.items():
        row = {}
        for term, key in TERMS:
            row[term] = window_mean(curve, KEY + key, lo, hi)[0]
        row['Overall'] = window_mean(curve, KEY + OVERALL, lo, hi)[0]
        row['peak'] = all_epoch_peak(curve, KEY + OVERALL)
        table[name] = row

    print('\n=== window means ===')
    header = f"{'run':>12s} " + ' '.join(f'{term:>10s}' for term, _ in TERMS) + f"{'Overall':>10s}"
    print(header)
    for name, row in table.items():
        print(f'{name:>12s} ' + ' '.join(f'{row[term]:10.4f}' for term, _ in TERMS)
              + f"{row['Overall']:10.4f}")

    if args.baseline_seeds:
        seeds = [table[n] for n in args.baseline_seeds]
        mean = {term: float(np.mean([s[term] for s in seeds])) for term, _ in TERMS}
        sd = {term: float(np.std([s[term] for s in seeds], ddof=1)) if len(seeds) > 1 else 0.0
              for term, _ in TERMS}
        print('\n=== seed baseline (mean +- sd over seeds) ===')
        print(' '.join(f'{term}={mean[term]:.4f}+-{sd[term]:.2f}' for term, _ in TERMS)
              + f" Overall={np.mean([s['Overall'] for s in seeds]):.4f}")

    for name, row in table.items():
        if name in args.baseline_seeds:
            continue
        refs = []
        if args.same_seed and args.same_seed in table:
            refs.append((args.same_seed, table[args.same_seed]))
        if args.baseline_seeds:
            seed_mean = {term: float(np.mean([table[n][term] for n in args.baseline_seeds]))
                         for term, _ in TERMS}
            seed_mean['Overall'] = float(np.mean([table[n]['Overall'] for n in args.baseline_seeds]))
            refs.append(('3seed', seed_mean))
        for ref_name, ref in refs:
            print(f'\n=== {name} - {ref_name} ===')
            total = 0.0
            for term, _ in TERMS:
                delta = row[term] - ref[term]
                total += delta / 4.0
                print(f'  {term:>10s}: component {delta:+7.3f}   share of Overall {delta / 4.0:+6.3f}')
            print(f'  Overall delta (from terms) = {total:+.4f} '
                  f'(reported curves: {row["Overall"] - ref["Overall"]:+.4f})')

    print('\n=== all-epoch peak (Overall_3D_moderate) ===')
    for name, row in table.items():
        print(f'  {name:>12s}: {row["peak"][1]:.4f} @ep{row["peak"][0]}')


if __name__ == '__main__':
    main()
