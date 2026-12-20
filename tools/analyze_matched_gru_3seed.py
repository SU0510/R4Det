#!/usr/bin/env python
"""Predeclared analysis for the corrected-dataflow matched GRU 3-seed run."""

import argparse
import glob
import json
import math
from pathlib import Path
import statistics
import sys


WINDOW = (12, 16)
SECONDARY_WINDOW = (12, 18)
T975_DF2 = 4.302652729749464
PRIMARY = 'pts_bbox/KITTI/Overall_3D_moderate'
METRICS = {
    'overall_3d_moderate': PRIMARY,
    'overall_bev_moderate': 'pts_bbox/KITTI/Overall_BEV_moderate',
    'overall_2d_moderate': 'pts_bbox/KITTI/Overall_2D_moderate',
    'car_3d_moderate_strict': 'pts_bbox/KITTI/Car_3D_moderate_strict',
    'truck_3d_moderate_strict': 'pts_bbox/KITTI/Truck_3D_moderate_strict',
    'pedestrian_3d_moderate_loose': 'pts_bbox/KITTI/Pedestrian_3D_moderate_loose',
    'cyclist_3d_moderate_loose': 'pts_bbox/KITTI/Cyclist_3D_moderate_loose',
}
CLASS_GUARD = (
    'car_3d_moderate_strict',
    'truck_3d_moderate_strict',
    'pedestrian_3d_moderate_loose',
    'cyclist_3d_moderate_loose',
)


def load_epochs(work_dir):
    records = {}
    for path in glob.glob(str(Path(work_dir) / '*.log.json')):
        with open(path) as handle:
            for line in handle:
                try:
                    record = json.loads(line)
                except Exception:
                    continue
                if record.get('mode') != 'val' or 'epoch' not in record:
                    continue
                epoch = int(record['epoch'])
                if epoch in records:
                    old = records[epoch]
                    if any(record.get(key) != value for key, value in old.items()):
                        raise ValueError('conflicting validation records in {} at epoch {}'.format(
                            work_dir, epoch))
                records[epoch] = record
    return records


def window_mean(records, metric, window):
    epochs = range(window[0], window[1] + 1)
    missing = [epoch for epoch in epochs if metric not in records.get(epoch, {})]
    if missing:
        raise ValueError('{} lacks {} in epochs {}'.format(
            metric, window, missing))
    return statistics.mean(float(records[epoch][metric]) for epoch in epochs)


def full_peak(records, metric):
    available = [(epoch, float(record[metric]))
                 for epoch, record in records.items() if metric in record]
    if not available:
        raise ValueError('no values for {}'.format(metric))
    return max(available, key=lambda item: (item[1], -item[0]))


def paired_delta(control_records, treatment_records, metric, window):
    control = window_mean(control_records, metric, window)
    treatment = window_mean(treatment_records, metric, window)
    return {
        'control_ep{}-{}_mean'.format(*window): control,
        'treatment_ep{}-{}_mean'.format(*window): treatment,
        'delta_treatment_minus_control': treatment - control,
    }


def summarize_pair(control_records, treatment_records, metric, window):
    rows = [
        paired_delta(control_records[seed], treatment_records[seed], metric, window)
        for seed in sorted(control_records)
    ]
    deltas = [row['delta_treatment_minus_control'] for row in rows]
    mean = statistics.mean(deltas)
    sd = statistics.stdev(deltas) if len(deltas) > 1 else 0.0
    se = sd / math.sqrt(len(deltas)) if len(deltas) > 1 else 0.0
    half_width = T975_DF2 * se
    return {
        'metric': metric,
        'window': list(window),
        'seeds': list(sorted(control_records)),
        'per_seed': rows,
        'n': len(deltas),
        'delta_mean': mean,
        'delta_sample_std': sd,
        'delta_se': se,
        'ci95_low': mean - half_width,
        'ci95_high': mean + half_width,
        'positive_seeds': sum(delta > 0 for delta in deltas),
        'negative_seeds': sum(delta < 0 for delta in deltas),
        'zero_seeds': sum(delta == 0 for delta in deltas),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--rssm-root', default=(
            '/data/lurui/work_dirs/'
            'fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed'))
    parser.add_argument(
        '--gru-root', default=(
            '/data/lurui/work_dirs/'
            'fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_gru_seed'))
    parser.add_argument('--out', required=True)
    args = parser.parse_args()

    # The RSSM directory suffixes differ historically; resolve exact paths here
    # while keeping the GRU paths uniform and explicit.
    rssm_paths = [
        '/data/lurui/work_dirs/'
        'fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed0_20261022',
        '/data/lurui/work_dirs/'
        'fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed1_20261027',
        '/data/lurui/work_dirs/'
        'fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed2_20261028',
    ]
    gru_paths = [
        args.gru_root + '{}_20261101'.format(seed) for seed in range(3)
    ]
    rssm = {seed: load_epochs(path) for seed, path in enumerate(rssm_paths)}
    gru = {seed: load_epochs(path) for seed, path in enumerate(gru_paths)}

    for arm, records in (('rssm', rssm), ('gru', gru)):
        for seed, seed_records in records.items():
            missing = [epoch for epoch in range(1, 25)
                       if epoch not in seed_records]
            if missing:
                raise ValueError('{} seed {} missing val epochs {}'.format(
                    arm, seed, missing))

    primary = summarize_pair(gru, rssm, PRIMARY, WINDOW)
    secondary_window = summarize_pair(
        gru, rssm, PRIMARY, SECONDARY_WINDOW)
    guards = {
        key: summarize_pair(gru, rssm, METRICS[key], WINDOW)
        for key in METRICS if key != 'overall_3d_moderate'
    }
    guard_2d = guards['overall_2d_moderate']['delta_mean']
    guard_bev = guards['overall_bev_moderate']['delta_mean']
    class_deltas = {
        key: guards[key]['delta_mean'] for key in CLASS_GUARD
    }
    guard_ok = (
        guard_2d >= -0.10 and guard_bev >= -0.10
        and all(value >= -0.30 for value in class_deltas.values())
    )
    if primary['delta_mean'] >= 0.30 and primary['positive_seeds'] >= 2 and guard_ok:
        verdict = 'RSSM_SPECIFIC_PASS'
    elif (primary['ci95_low'] >= -0.30
          and primary['ci95_high'] <= 0.30):
        verdict = 'PRACTICAL_EQUIVALENCE_SIMPLIFY'
    elif primary['delta_mean'] <= -0.30 and primary['negative_seeds'] >= 2:
        verdict = 'GRU_FAVORED'
    else:
        verdict = 'UNRESOLVED'

    peaks = {}
    for seed in range(3):
        peaks[seed] = {
            'rssm': dict(zip(('epoch', 'value'), full_peak(rssm[seed], PRIMARY))),
            'gru': dict(zip(('epoch', 'value'), full_peak(gru[seed], PRIMARY))),
        }

    result = {
        'schema_version': 1,
        'analysis': 'matched corrected-dataflow RSSM vs GRU',
        'sign': 'treatment RSSM minus control GRU',
        'primary_window': list(WINDOW),
        'secondary_window': list(SECONDARY_WINDOW),
        'rssm_paths': rssm_paths,
        'gru_paths': gru_paths,
        'primary': primary,
        'secondary_ep12_18_descriptive': secondary_window,
        'guards': guards,
        'guard_ok': guard_ok,
        'guard_thresholds': {
            'overall_2d_moderate_min': -0.10,
            'overall_bev_moderate_min': -0.10,
            'each_class_3d_moderate_min': -0.30,
        },
        'full_run_peaks': peaks,
        'verdict': verdict,
        'epochs_are_not_independent': True,
        'mechanism_scope': (
            'This comparison identifies the complete RSSM temporal package '
            'against the complete matched GRU package. It does not isolate '
            'posterior sampling, prior, KL, or reconstruction.'),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w') as handle:
        json.dump(result, handle, indent=2, sort_keys=True)
        handle.write('\n')
    print(json.dumps({
        'verdict': verdict,
        'delta_mean': primary['delta_mean'],
        'ci95': [primary['ci95_low'], primary['ci95_high']],
        'positive_seeds': primary['positive_seeds'],
        'guard_ok': guard_ok,
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    sys.exit(main())
