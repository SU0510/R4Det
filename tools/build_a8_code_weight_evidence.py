#!/usr/bin/env python3
"""Deterministic A8 settlement against the matched N3/BPTT0 seed0 baseline."""

import argparse
import glob
import json
import os
import statistics


PRIMARY = 'pts_bbox/KITTI/Overall_3D_moderate'
PROTECTED = {
    'overall_bev_moderate': 'pts_bbox/KITTI/Overall_BEV_moderate',
    'overall_2d_moderate': 'pts_bbox/KITTI/Overall_2D_moderate',
    'pedestrian_3d_moderate_loose':
        'pts_bbox/KITTI/Pedestrian_3D_moderate_loose',
    'cyclist_3d_moderate_loose':
        'pts_bbox/KITTI/Cyclist_3D_moderate_loose',
}
HEADLINE = {
    'overall_3d_moderate': PRIMARY,
    'overall_bev_moderate': 'pts_bbox/KITTI/Overall_BEV_moderate',
    'overall_2d_moderate': 'pts_bbox/KITTI/Overall_2D_moderate',
    'car_3d_moderate_strict': 'pts_bbox/KITTI/Car_3D_moderate_strict',
    'truck_3d_moderate_strict': 'pts_bbox/KITTI/Truck_3D_moderate_strict',
    'pedestrian_3d_moderate_loose':
        'pts_bbox/KITTI/Pedestrian_3D_moderate_loose',
    'cyclist_3d_moderate_loose':
        'pts_bbox/KITTI/Cyclist_3D_moderate_loose',
}


def load_vals(path):
    rows = {}
    with open(path, encoding='utf-8') as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get('mode') == 'val' and PRIMARY in row:
                rows[int(row['epoch'])] = row
    return rows


def window_mean(rows, start, end, key):
    values = [float(rows[epoch][key]) for epoch in range(start, end + 1)]
    return statistics.mean(values), len(values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-log-json', required=True)
    parser.add_argument('--arm-log-json', required=True)
    parser.add_argument('--arm-work-dir', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--allow-partial', action='store_true')
    args = parser.parse_args()

    baseline = load_vals(args.baseline_log_json)
    arm = load_vals(args.arm_log_json)
    missing_base = [e for e in range(1, 25) if e not in baseline]
    if missing_base:
        raise SystemExit(f'baseline missing val epochs: {missing_base}')
    if not args.allow_partial:
        missing_arm = [e for e in range(1, 25) if e not in arm]
        if missing_arm:
            raise SystemExit(f'arm missing val epochs: {missing_arm}')

    saved_epochs = []
    for path in glob.glob(os.path.join(args.arm_work_dir, 'epoch_*.pth')):
        stem = os.path.splitext(os.path.basename(path))[0]
        try:
            saved_epochs.append(int(stem.split('_')[-1]))
        except ValueError:
            continue
    saved_epochs = sorted(set(saved_epochs))

    windows = {}
    for name, (start, end) in {'ep12-16': (12, 16), 'ep12-18': (12, 18)}.items():
        rows = {}
        for metric in sorted(baseline[12]):
            if not metric.startswith('pts_bbox/KITTI/'):
                continue
            b_mean, n_base = window_mean(baseline, start, end, metric)
            a_epochs = [e for e in range(start, end + 1) if e in arm]
            if not a_epochs:
                continue
            a_vals = [float(arm[e][metric]) for e in a_epochs]
            a_mean = statistics.mean(a_vals)
            rows[metric] = {
                'baseline_mean': round(b_mean, 6),
                'arm_mean': round(a_mean, 6),
                'delta': round(a_mean - b_mean, 6),
                'n_baseline': n_base,
                'n_arm': len(a_epochs),
            }
        windows[name] = rows

    peak_epoch, peak_value = max(
        ((epoch, float(row[PRIMARY])) for epoch, row in arm.items()),
        key=lambda item: item[1])
    saved_arm = {e: arm[e] for e in saved_epochs if e in arm}
    if saved_arm:
        best_saved_epoch, best_saved_value = max(
            ((epoch, float(row[PRIMARY])) for epoch, row in saved_arm.items()),
            key=lambda item: item[1])
    else:
        best_saved_epoch = best_saved_value = None

    headline = {}
    for name, key in HEADLINE.items():
        headline[name] = {
            window: windows[window][key]
            for window in ('ep12-16', 'ep12-18')
        }

    primary_16 = windows['ep12-16'][PRIMARY]['delta']
    primary_18 = windows['ep12-18'][PRIMARY]['delta']
    protection = {
        name: {
            window: windows[window][key]['delta']
            for window in ('ep12-16', 'ep12-18')
        }
        for name, key in PROTECTED.items()
    }
    primary_ok = primary_16 >= 1.0 and primary_18 >= 1.0
    protection_ok = all(
        delta >= -1.0
        for deltas in protection.values()
        for delta in deltas.values())
    if primary_ok and protection_ok:
        verdict = 'AP_GO'
    elif primary_ok:
        verdict = 'MIXED_OR_FAIL'
    else:
        verdict = 'FAIL'

    result = {
        'experiment': 'geometry A8 z/height code_weight',
        'baseline_log_json': os.path.abspath(args.baseline_log_json),
        'arm_log_json': os.path.abspath(args.arm_log_json),
        'arm_work_dir': os.path.abspath(args.arm_work_dir),
        'available_epochs': sorted(arm),
        'saved_epochs': saved_epochs,
        'windows': windows,
        'headline': headline,
        'full_peak': {
            'value': round(peak_value, 6),
            'epoch': peak_epoch,
        },
        'best_saved': {
            'value': round(best_saved_value, 6)
            if best_saved_value is not None else None,
            'epoch': best_saved_epoch,
        },
        'gate': {
            'primary_16_delta': primary_16,
            'primary_18_delta': primary_18,
            'primary_ok': primary_ok,
            'protection': protection,
            'protection_ok': protection_ok,
            'verdict': verdict,
        },
        'scope': (
            'single seed0 screen; mechanism z/h audit must be reported '
            'separately and is required for a mechanism claim'),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w', encoding='utf-8') as handle:
        json.dump(result, handle, indent=2, sort_keys=True)
        handle.write('\n')
    print(json.dumps({
        'verdict': verdict,
        'ep12-16': primary_16,
        'ep12-18': primary_18,
        'full_peak': result['full_peak'],
        'best_saved': result['best_saved'],
        'out': os.path.abspath(args.out),
    }, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
