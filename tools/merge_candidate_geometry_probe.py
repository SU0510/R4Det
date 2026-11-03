#!/usr/bin/env python3
"""Merge candidate geometry-probe shards with provenance checks."""

import argparse
import json
from pathlib import Path

import numpy as np


def merge(reports, arrays):
    if not reports:
        raise ValueError('no shards')
    first = reports[0]
    count = first['num_shards']
    if len(reports) != count or sorted(r['shard_index'] for r in reports) != list(range(count)):
        raise ValueError('missing or duplicate shard')
    common = ('schema_version', 'arm', 'split', 'config', 'checkpoint',
              'checkpoint_epoch', 'dataset_size', 'fit_frames', 'per_gt',
              'num_shards')
    for report in reports:
        if report['status'] != 'complete':
            raise ValueError('incomplete shard')
        if any(report[key] != first[key] for key in common):
            raise ValueError('shard provenance mismatch')
        if report['state_digest_before'] != report['state_digest_after']:
            raise ValueError('model state changed in shard')
        if report['parity_checks'] < 1:
            raise ValueError('wrapper parity missing')
    merged = {}
    for key in arrays[0]:
        merged[key] = np.concatenate([array[key] for array in arrays], axis=0)
    indices = merged['dataset_index'].tolist()
    unique_indices = sorted(set(indices))
    expected = sorted(index for report in reports for index in report['dataset_indices'])
    if not set(unique_indices).issubset(expected):
        raise ValueError('candidate rows reference unrequested frames')
    result = {
        key: first[key] for key in common
    }
    result.update(
        status='complete',
        candidate_rows=int(len(merged['label'])),
        n_frames=sum(report['n_frames'] for report in reports),
        frames_with_candidates=len(unique_indices),
        dataset_indices=expected,
        cuda_visible_devices='5,6,7',
        state_digest=first['state_digest_before'],
        parity_checks=sum(report['parity_checks'] for report in reports),
        elapsed_seconds=sum(report['elapsed_seconds'] for report in reports),
        shards=[{
            'shard_index': report['shard_index'],
            'gpu': report['cuda_visible_devices'],
            'n_frames': report['n_frames'],
            'candidate_rows': report['candidate_rows'],
        } for report in sorted(reports, key=lambda item: item['shard_index'])],
    )
    return result, merged


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reports', nargs='+', required=True)
    parser.add_argument('--out-dir', required=True)
    args = parser.parse_args()
    reports = []
    arrays = []
    for value in args.reports:
        report_path = Path(value).resolve()
        report = json.loads(report_path.read_text())
        reports.append(report)
        arrays.append(np.load(report_path.parent / 'rows.npz'))
    result, merged = merge(reports, arrays)
    out = Path(args.out_dir)
    out.mkdir(parents=False, exist_ok=False)
    np.savez_compressed(out / 'rows.npz', **merged)
    (out / 'report.json').write_text(
        json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
