#!/usr/bin/env python3
"""Summarize the 18e-horizon / ep12-stop ObjectBEV run without relabeling."""

import argparse
import json
import math
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

PRIMARY = 'pts_bbox/KITTI/Overall_3D_moderate'
CURVES = {
    'overall_3d_moderate': PRIMARY,
    'overall_bev_moderate': 'pts_bbox/KITTI/Overall_BEV_moderate',
    'overall_2d_moderate': 'pts_bbox/KITTI/Overall_2D_moderate',
    'overall_3d_easy': 'pts_bbox/KITTI/Overall_3D_easy',
    'overall_3d_hard': 'pts_bbox/KITTI/Overall_3D_hard',
    'car_3d_moderate_strict': 'pts_bbox/KITTI/Car_3D_moderate_strict',
    'truck_3d_moderate_strict': 'pts_bbox/KITTI/Truck_3D_moderate_strict',
    'pedestrian_3d_moderate_loose': 'pts_bbox/KITTI/Pedestrian_3D_moderate_loose',
    'cyclist_3d_moderate_loose': 'pts_bbox/KITTI/Cyclist_3D_moderate_loose',
}


def _finite(value):
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def _mean(values):
    return float(np.mean(values)) if values else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--log-json', required=True)
    parser.add_argument('--work-dir', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--diagnostics', default=None)
    args = parser.parse_args()

    rows = [json.loads(line) for line in open(args.log_json)
            if line.strip()]
    val_by_epoch = {}
    train_by_epoch = defaultdict(list)
    nonfinite = []
    for row in rows:
        if PRIMARY in row and _finite(row.get(PRIMARY)):
            val_by_epoch[int(row['epoch'])] = row
        elif row.get('mode') == 'train':
            train_by_epoch[int(row['epoch'])].append(row)
        for key, value in row.items():
            if key.endswith('loss') or key.startswith('object_bev.'):
                if isinstance(value, (int, float)) and not math.isfinite(value):
                    nonfinite.append({'epoch': row.get('epoch'), 'key': key,
                                      'value': value})

    epochs = sorted(val_by_epoch)
    per_epoch = []
    for epoch in epochs:
        row = val_by_epoch[epoch]
        per_epoch.append({
            'epoch': epoch,
            'metrics': {key: float(value) for key, value in row.items()
                        if isinstance(value, (int, float)) and
                        key.startswith('pts_bbox/')},
            'curves': {name: row.get(key) for name, key in CURVES.items()},
        })

    curve_summary = {}
    for name, key in CURVES.items():
        values = [(epoch, val_by_epoch[epoch][key]) for epoch in epochs
                  if _finite(val_by_epoch[epoch].get(key))]
        peak_epoch, peak_value = max(values, key=lambda item: item[1])
        observed_1_12 = [value for epoch, value in values
                         if 1 <= epoch <= 12]
        saved = [(epoch, value) for epoch, value in values
                 if 2 <= epoch <= 12 and epoch % 2 == 0 and
                 os.path.isfile(os.path.join(
                     args.work_dir, 'epoch_{}.pth'.format(epoch)))]
        best_saved = max(saved, key=lambda item: item[1]) if saved else None
        curve_summary[name] = {
            'per_epoch': {str(epoch): value for epoch, value in values},
            'observed_ep1_12_mean': _mean(observed_1_12),
            'observed_ep1_12_n': len(observed_1_12),
            'single_point_ep12': val_by_epoch.get(12, {}).get(key),
            'fixed_window_ep12_16': {
                'status': 'N/A',
                'n': 0,
                'reason': 'early stop at ep12; not a five-epoch window mean',
            },
            'all_epoch_peak': {
                'value': peak_value,
                'epoch': peak_epoch,
            },
            'best_saved': None if best_saved is None else {
                'value': best_saved[1],
                'epoch': best_saved[0],
            },
        }

    train_curves = {}
    for epoch in sorted(train_by_epoch):
        keys = sorted({key for row in train_by_epoch[epoch]
                       for key in row
                       if key.startswith('object_bev.') and
                       isinstance(row[key], (int, float))})
        summary = {}
        for key in keys:
            values = [row[key] for row in train_by_epoch[epoch]
                      if _finite(row.get(key))]
            summary[key] = {
                'mean': _mean(values),
                'last': values[-1] if values else None,
            }
        grad = [row['grad_norm'] for row in train_by_epoch[epoch]
                if _finite(row.get('grad_norm'))]
        if grad:
            summary['grad_norm'] = {
                'mean': _mean(grad),
                'median': float(np.median(grad)),
                'p95': float(np.percentile(grad, 95)),
                'max': max(grad),
                'fraction_above_clip_35': float(np.mean(
                    np.asarray(grad) > 35.0)),
                'n': len(grad),
            }
        train_curves[str(epoch)] = summary

    primary = curve_summary['overall_3d_moderate']
    result = {
        'status': 'complete_ep1_12' if epochs == list(range(1, 13))
        else 'incomplete',
        'log_json': str(Path(args.log_json).resolve()),
        'work_dir': str(Path(args.work_dir).resolve()),
        'epochs_observed': epochs,
        'fixed_window_ep12_16': primary['fixed_window_ep12_16'],
        'single_point_ep12_primary': primary['single_point_ep12'],
        'observed_ep1_12_primary_mean': primary['observed_ep1_12_mean'],
        'all_epoch_primary_peak': primary['all_epoch_peak'],
        'best_saved_primary': primary['best_saved'],
        'curve_summary': curve_summary,
        'per_epoch_full_metrics': per_epoch,
        'train_diagnostics_by_epoch': train_curves,
        'nonfinite_values': nonfinite,
    }
    if args.diagnostics:
        result['diagnostics'] = json.load(open(args.diagnostics))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, 'w') as handle:
        json.dump(result, handle, indent=2, sort_keys=True)
    print(json.dumps({
        'status': result['status'],
        'epochs': epochs,
        'fixed_window_ep12_16': result['fixed_window_ep12_16'],
        'single_point_ep12_primary': result['single_point_ep12_primary'],
        'observed_ep1_12_primary_mean': result[
            'observed_ep1_12_primary_mean'],
        'all_epoch_primary_peak': result['all_epoch_primary_peak'],
        'best_saved_primary': result['best_saved_primary'],
        'output': str(Path(args.out).resolve()),
    }, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
