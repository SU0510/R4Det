#!/usr/bin/env python3
"""Compare paired RSSM/GRU ep24 history-counterfactual batteries."""

import argparse
import json
import math
from pathlib import Path
import statistics


ARMS = ('current_only', 'shuffle_history', 'reverse_history')
METRICS = {
    'overall_3d_moderate': 'pts_bbox/KITTI/Overall_3D_moderate',
    'overall_bev_moderate': 'pts_bbox/KITTI/Overall_BEV_moderate',
    'overall_2d_moderate': 'pts_bbox/KITTI/Overall_2D_moderate',
    'car_3d_moderate_strict': 'pts_bbox/KITTI/Car_3D_moderate_strict',
    'truck_3d_moderate_strict': 'pts_bbox/KITTI/Truck_3D_moderate_strict',
    'pedestrian_3d_moderate_loose': 'pts_bbox/KITTI/Pedestrian_3D_moderate_loose',
    'cyclist_3d_moderate_loose': 'pts_bbox/KITTI/Cyclist_3D_moderate_loose',
}
T975_DF2 = 4.302652729749464


def load(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    tmp.replace(path)


def validate(report, arm):
    if report.get('status') != 'full_val_complete':
        raise ValueError('{} battery is incomplete'.format(arm))
    if report.get('evaluated_count') != 2040:
        raise ValueError('{} battery did not evaluate 2040 frames'.format(arm))
    if report.get('checkpoint_epoch') != 24:
        raise ValueError('{} battery is not ep24'.format(arm))
    check = report.get('checks', {}).get('identity', {})
    if not check.get('bit_exact'):
        raise ValueError('{} identity gate failed'.format(arm))
    missing = [name for name in ('reference',) + ARMS
               if name not in report.get('arms', {})]
    if missing:
        raise ValueError('{} missing arms {}'.format(arm, missing))


def paired_report(rssm, gru):
    per_arm = {}
    for arm in ARMS:
        metrics = {}
        for name, key in METRICS.items():
            rssm_delta = float(rssm['ap_deltas'][arm][key])
            gru_delta = float(gru['ap_deltas'][arm][key])
            metrics[name] = dict(
                rssm_delta=rssm_delta, gru_delta=gru_delta,
                difference_gru_minus_rssm=gru_delta - rssm_delta)
        per_arm[arm] = metrics
    return per_arm


def aggregate(per_seed):
    result = {}
    for arm in ARMS:
        result[arm] = {}
        for metric in METRICS:
            rows = [seed[arm][metric] for seed in per_seed.values()]
            for field in ('rssm_delta', 'gru_delta',
                          'difference_gru_minus_rssm'):
                values = [row[field] for row in rows]
                mean = statistics.mean(values)
                std = statistics.stdev(values) if len(values) > 1 else 0.0
                half = T975_DF2 * std / math.sqrt(len(values)) if len(values) > 1 else 0.0
                result[arm].setdefault(metric, {})[field] = dict(
                    values=values, mean=mean, sample_std=std,
                    ci95=[mean - half, mean + half])
    return result


def markdown(result):
    lines = ['# Paired temporal-history battery', '',
             'Ep24 frozen checkpoints. Deltas are each arm minus its own reference.',
             'Difference is GRU intervention delta minus RSSM intervention delta.', '']
    for arm in ARMS:
        lines += ['## {}'.format(arm), '',
                  '| metric | RSSM delta | GRU delta | GRU-RSSM |',
                  '|---|---:|---:|---:|']
        for metric in METRICS:
            row = result['aggregate'][arm][metric]
            lines.append('|{}|{:.4f}|{:.4f}|{:+.4f}|'.format(
                metric, row['rssm_delta']['mean'], row['gru_delta']['mean'],
                row['difference_gru_minus_rssm']['mean']))
        lines.append('')
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rssm-reports', nargs=3, required=True)
    parser.add_argument('--gru-reports', nargs=3, required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    per_seed = {}
    sources = {}
    for seed, (rssm_path, gru_path) in enumerate(
            zip(args.rssm_reports, args.gru_reports)):
        rssm = load(rssm_path)
        gru = load(gru_path)
        validate(rssm, 'RSSM seed{}'.format(seed))
        validate(gru, 'GRU seed{}'.format(seed))
        per_seed[str(seed)] = paired_report(rssm, gru)
        sources[str(seed)] = dict(rssm_report=str(Path(rssm_path).resolve()),
                                  gru_report=str(Path(gru_path).resolve()))
    result = dict(
        schema_version=1, scope='paired ep24 history counterfactual battery',
        arms=list(ARMS), metrics=METRICS, sources=sources, per_seed=per_seed,
        aggregate=aggregate(per_seed), all_epoch_peak='not applicable',
        interval_mean='not applicable')
    write_json(args.out, result)
    print(markdown(result))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
