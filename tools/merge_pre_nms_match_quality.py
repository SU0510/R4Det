#!/usr/bin/env python3
"""Strictly merge complete pre-NMS match-quality shards."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools.audit_pre_nms_match_quality import correlate_arrays
from tools.audit_pre_nms_recall import select_indices, write_json


ARRAY_KEYS = ('label', 'score', 'quality', 'iou_any', 'iou_same',
              'gt_class_score', 'matched')


def aggregate_matches(frames):
    result = {}
    for stage in ('pre_nms', 'after_nms', 'post_nms'):
        stage_result = {}
        for class_name in ('Pedestrian', 'Cyclist', 'Car', 'Truck'):
            stage_result[class_name] = {
                key: int(sum(frame['matches'][stage]['by_class'][class_name][key]
                             for frame in frames))
                for key in ('valid_gt', 'tp', 'fn')
            }
        stage_result['all'] = {
            key: int(sum(frame['matches'][stage][key] for frame in frames))
            for key in ('valid_gt', 'tp', 'fn')
        }
        result[stage] = stage_result
    return result


def merge(reports, expected_size=2040):
    if not reports:
        raise ValueError('no shards')
    first = reports[0]
    count = first['num_shards']
    if len(reports) != count or sorted(r['shard_index'] for r in reports) != list(range(count)):
        raise ValueError('missing or duplicate shard')
    common = ('schema_version', 'dataset_size', 'num_shards', 'sources',
              'source_commit', 'config', 'checkpoint', 'checkpoint_epoch')
    frames = []
    packed = {key: [] for key in ARRAY_KEYS}
    for report in reports:
        if report['status'] != 'complete' or report['schema_version'] != 1:
            raise ValueError('incomplete or unsupported shard')
        if any(report[key] != first[key] for key in common):
            raise ValueError('shard provenance mismatch')
        if report['state_digest_before'] != report['state_digest_after']:
            raise ValueError('model state changed during shard')
        expected = select_indices(expected_size, report['shard_index'], count)
        if report['dataset_indices'] != expected or report['n_frames'] != len(expected):
            raise ValueError('shard coverage mismatch')
        if [frame['dataset_index'] for frame in report['frames']] != expected:
            raise ValueError('shard frame order mismatch')
        frames.extend(report['frames'])
        arrays = np.load(Path(report['path']).parent / 'candidate_quality.npz')
        for key in ARRAY_KEYS:
            packed[key].append(arrays[key])
    frames.sort(key=lambda frame: frame['dataset_index'])
    if [frame['dataset_index'] for frame in frames] != list(range(expected_size)):
        raise ValueError('merged frame coverage mismatch')
    merged_arrays = {key: np.concatenate(value) for key, value in packed.items()}
    if not len(merged_arrays['score']):
        raise ValueError('empty candidate arrays')
    result = {key: first[key] for key in common}
    result.update(
        status='complete', n_frames=len(frames), dataset_indices=list(range(expected_size)),
        cuda_visible_devices='5,6,7', gpu_id=None,
        elapsed_seconds=sum(report['elapsed_seconds'] for report in reports),
        aggregate_matches=aggregate_matches(frames),
        correlations=correlate_arrays(merged_arrays),
        frames=frames,
        shards=[{
            'shard_index': report['shard_index'],
            'cuda_visible_devices': report['cuda_visible_devices'],
            'n_frames': report['n_frames'],
            'elapsed_seconds': report['elapsed_seconds'],
            'candidate_rows': len(np.load(Path(report['path']).parent /
                                          'candidate_quality.npz')['score']),
        } for report in sorted(reports, key=lambda item: item['shard_index'])],
    )
    return result, merged_arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shards', nargs='+', required=True)
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--expected-size', type=int, default=2040)
    args = parser.parse_args()
    reports = []
    for shard_path in args.shards:
        path = Path(shard_path)
        report = json.loads(path.read_text())
        report['path'] = str(path)
        reports.append(report)
    result, arrays = merge(reports, args.expected_size)
    out = Path(args.out_dir)
    out.mkdir(parents=False, exist_ok=False)
    np.savez_compressed(out / 'candidate_quality.npz', **arrays)
    write_json(out / 'report.json', result)
    lines = ['# Pre-NMS official-match audit', '',
             'Read-only candidate-space matching; not AP.', '',
             '| stage | class | valid GT | TP | FN | TP rate |',
             '|---|---|---:|---:|---:|---:|']
    for stage in ('pre_nms', 'after_nms', 'post_nms'):
        for class_name in ('all', 'Pedestrian', 'Cyclist', 'Car', 'Truck'):
            row = result['aggregate_matches'][stage][class_name]
            rate = row['tp'] / row['valid_gt'] if row['valid_gt'] else 0.0
            lines.append('|{}|{}|{}|{}|{}|{:.4f}%|'.format(
                stage, class_name, row['valid_gt'], row['tp'], row['fn'],
                rate * 100.0))
    (out / 'summary.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
