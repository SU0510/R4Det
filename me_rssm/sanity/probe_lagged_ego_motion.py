#!/usr/bin/env python3
"""Measure whether t-1 Doppler ego motion is a valid causal action for t.

The proposed strict-prior warp needs an action that is available before the
current observation.  TJ4D has no ego pose, so the only candidate is a
lagged estimate of ego velocity from the previous frame's radar Doppler.

This probe is checkpoint-free.  It replays the real val point cloud history,
builds the same seven-channel velocity canvas used by DC-RSSM-2, and runs the
same robust static-cell ego-velocity solve on every frame.  It then compares
the previous-frame solve against the current-frame solve on every contiguous
pair.

Pre-registered before running (physical scale, not tuned):

* PASS: solve rate >= 0.95, median vector error <= 0.10 m/s,
  q90 vector error <= 0.30 m/s, q90 angular error <= 5 deg.
* PARTIAL: solve rate >= 0.90, median vector error <= 0.20 m/s,
  q90 vector error <= 0.60 m/s, q90 angular error <= 10 deg.
* otherwise FAIL.

The displacement error is also reported at the nominal 0.1 s frame interval.
Because the BEV cell size is roughly 0.3 m, an error well below 0.03 m means
the lagged and current-frame ego warps are operationally indistinguishable.

Example:
  python me_rssm/sanity/probe_lagged_ego_motion.py \
    --config me_rssm/configs/TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head_no2d_igdr_dcrssm2.py \
    --num-samples 160 \
    --output docs/evidence/lagged_ego_motion_probe_20261102.json
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mmcv import Config  # noqa: E402
from mmdet3d.datasets import build_dataset  # noqa: E402

from me_rssm.sanity.probe_doppler_action_data import (  # noqa: E402
    build_operators,
    motion_canvas,
)
from me_rssm.sanity.probe_ego_alignment_toggle import (  # noqa: E402
    static_mask_from_canvas,
)
from tools import bev_region_utils as bru  # noqa: E402


PASS_THRESHOLDS = {
    'solve_rate_min': 0.95,
    'median_vector_error_max': 0.10,
    'q90_vector_error_max': 0.30,
    'q90_angle_deg_max': 5.0,
}
PARTIAL_THRESHOLDS = {
    'solve_rate_min': 0.90,
    'median_vector_error_max': 0.20,
    'q90_vector_error_max': 0.60,
    'q90_angle_deg_max': 10.0,
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--num-samples', type=int, default=160)
    parser.add_argument('--output', required=True)
    parser.add_argument('--static-q', type=float, default=0.9)
    parser.add_argument('--min-static-cells', type=int, default=32)
    parser.add_argument('--nominal-dt', type=float, default=0.1)
    parser.add_argument('--seed', type=int, default=0)
    return parser.parse_args()


def finite_summary(values):
    """Return robust descriptive statistics for finite values."""
    array = np.asarray(values, dtype=np.float64)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return {
            'n': 0,
            'mean': None,
            'median': None,
            'q10': None,
            'q90': None,
            'max': None,
        }
    return {
        'n': int(array.size),
        'mean': float(array.mean()),
        'median': float(np.median(array)),
        'q10': float(np.quantile(array, 0.10)),
        'q90': float(np.quantile(array, 0.90)),
        'max': float(array.max()),
    }


def correlation(xs, ys):
    """Pearson correlation, or None when either side is constant."""
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    finite = np.isfinite(x) & np.isfinite(y)
    x, y = x[finite], y[finite]
    if x.size < 2 or np.std(x) == 0.0 or np.std(y) == 0.0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def pair_metrics(previous, current, nominal_dt):
    """Vector/angle/displacement disagreement for one causal lag pair."""
    prev = torch.as_tensor(previous, dtype=torch.float64)
    cur = torch.as_tensor(current, dtype=torch.float64)
    if prev.shape != (2,) or cur.shape != (2,):
        raise ValueError('ego velocities must both have shape (2,)')
    diff = prev - cur
    prev_speed = float(prev.norm())
    cur_speed = float(cur.norm())
    denom = float(prev.norm() * cur.norm())
    cosine = float(torch.dot(prev, cur) / denom) if denom > 1e-12 else 1.0
    cosine = max(-1.0, min(1.0, cosine))
    vector_error = float(diff.norm())
    return {
        'previous_speed_mps': prev_speed,
        'current_speed_mps': cur_speed,
        'speed_error_mps': abs(prev_speed - cur_speed),
        'vector_error_mps': vector_error,
        'relative_vector_error': vector_error / max(cur_speed, 1e-6),
        'angle_error_deg': math.degrees(math.acos(cosine)),
        'displacement_error_m': vector_error * float(nominal_dt),
    }


def _passes(metrics, solve_rate, thresholds):
    return (
        solve_rate >= thresholds['solve_rate_min']
        and metrics['vector_error_mps']['n'] > 0
        and metrics['vector_error_mps']['median']
        <= thresholds['median_vector_error_max']
        and metrics['vector_error_mps']['q90']
        <= thresholds['q90_vector_error_max']
        and metrics['angle_error_deg']['q90']
        <= thresholds['q90_angle_deg_max']
    )


def decide_verdict(metrics, solve_rate):
    """Apply the frozen PASS/PARTIAL/FAIL contract."""
    if _passes(metrics, solve_rate, PASS_THRESHOLDS):
        return 'LAG_ACTION_PASS'
    if _passes(metrics, solve_rate, PARTIAL_THRESHOLDS):
        return 'LAG_ACTION_PARTIAL'
    if metrics['vector_error_mps']['n'] == 0:
        return 'LAG_ACTION_INSUFFICIENT'
    return 'LAG_ACTION_FAIL'


def main():
    args = parse_args()
    if args.num_samples <= 0:
        raise ValueError('--num-samples must be positive')
    if args.nominal_dt <= 0.0:
        raise ValueError('--nominal-dt must be positive')

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    config = Config.fromfile(args.config)
    config.data.val.pop('samples_per_gpu', None)
    config.data.val.pop('workers_per_gpu', None)
    dataset = build_dataset(config.data.val)
    voxel_layer, pfn, scatter = build_operators(config)
    pc_range = [float(value) for value in voxel_layer.point_cloud_range]

    count = min(args.num_samples, len(dataset))
    indices = sorted(set(
        np.linspace(0, len(dataset) - 1, count, dtype=int).tolist()))

    records = []
    per_sample = []
    frames_processed = 0
    valid_velocity_frames = 0
    empty_canvases = 0
    failed_solves = 0

    for sample_index in indices:
        sample = dataset[sample_index]
        points_list = bru.unwrap(sample.get('points'))
        if not isinstance(points_list, (list, tuple)):
            points_list = [points_list]

        previous = None
        sample_pairs = 0
        for frame_index, points in enumerate(points_list):
            frames_processed += 1
            canvas, _ = motion_canvas(voxel_layer, pfn, scatter, points)
            if canvas is None:
                empty_canvases += 1
                previous = None
                continue

            _, velocity, _ = static_mask_from_canvas(
                canvas,
                pc_range,
                args.static_q,
                args.min_static_cells,
                None,
            )
            if velocity is None:
                failed_solves += 1
                previous = None
                continue

            valid_velocity_frames += 1
            current = velocity.detach().float().cpu()
            if previous is not None:
                metrics = pair_metrics(
                    previous, current, args.nominal_dt)
                metrics.update({
                    'sample_index': int(sample_index),
                    'frame_index': int(frame_index),
                    'previous_velocity_mps': previous.tolist(),
                    'current_velocity_mps': current.tolist(),
                })
                records.append(metrics)
                sample_pairs += 1
            previous = current

        per_sample.append({
            'sample_index': int(sample_index),
            'frames': len(points_list),
            'lag_pairs': sample_pairs,
        })

    solve_rate = (
        valid_velocity_frames / frames_processed if frames_processed else 0.0)
    summary = {
        'vector_error_mps': finite_summary(
            [row['vector_error_mps'] for row in records]),
        'speed_error_mps': finite_summary(
            [row['speed_error_mps'] for row in records]),
        'relative_vector_error': finite_summary(
            [row['relative_vector_error'] for row in records]),
        'angle_error_deg': finite_summary(
            [row['angle_error_deg'] for row in records]),
        'displacement_error_m': finite_summary(
            [row['displacement_error_m'] for row in records]),
    }
    verdict = decide_verdict(summary, solve_rate)
    result = {
        'config': args.config,
        'num_samples_requested': args.num_samples,
        'num_samples_processed': len(indices),
        'frames_processed': frames_processed,
        'valid_velocity_frames': valid_velocity_frames,
        'solve_rate': solve_rate,
        'empty_canvases': empty_canvases,
        'failed_solves': failed_solves,
        'lag_pairs': len(records),
        'nominal_dt_s': args.nominal_dt,
        'static_q': args.static_q,
        'min_static_cells': args.min_static_cells,
        'pass_thresholds': PASS_THRESHOLDS,
        'partial_thresholds': PARTIAL_THRESHOLDS,
        'summary': summary,
        'correlations': {
            'speed': correlation(
                [row['previous_speed_mps'] for row in records],
                [row['current_speed_mps'] for row in records]),
            'vx': correlation(
                [row['previous_velocity_mps'][0] for row in records],
                [row['current_velocity_mps'][0] for row in records]),
            'vy': correlation(
                [row['previous_velocity_mps'][1] for row in records],
                [row['current_velocity_mps'][1] for row in records]),
        },
        'verdict': verdict,
        'per_sample': per_sample,
        'pairs': records,
    }

    output = os.path.abspath(args.output)
    os.makedirs(os.path.dirname(output), exist_ok=True)
    with open(output, 'w') as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps({
        'verdict': verdict,
        'solve_rate': solve_rate,
        'lag_pairs': len(records),
        'summary': summary,
        'correlations': result['correlations'],
    }, indent=2))
    print('[json]', output)


if __name__ == '__main__':
    main()
