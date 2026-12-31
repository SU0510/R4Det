#!/usr/bin/env python3
"""Compare classification-score and IoU-branch ranking retention.

This is a read-only offline analysis over the candidate union already retained
by pre-NMS.  It measures which ranker preserves one-to-one matched candidates
and same-class geometry-pass candidates, but is not a raw-candidate
counterfactual and does not estimate AP.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

CLASS_NAMES = ('Pedestrian', 'Cyclist', 'Car', 'Truck')
MIXED_THRESHOLDS = np.asarray([.25, .25, .5, .5], dtype=np.float32)


def compute_retention(report, arrays, ks=(300, 500, 1000)):
    """Compute score/quality retention over target-GT frames."""
    frames = [frame for frame in report['frames'] if frame['valid_moderate_gt'] > 0]
    total_rows = len(arrays['score'])
    if not frames:
        raise ValueError('no target-GT frames')
    for key in ('label', 'score', 'quality', 'iou_same', 'matched'):
        if len(arrays[key]) != total_rows:
            raise ValueError(f'candidate array length mismatch: {key}')

    scopes = ('all',) + CLASS_NAMES
    counts = {scope: {'candidates': 0, 'matched': 0, 'iou_pass': 0} for scope in scopes}
    for scope in scopes:
        for k in ks:
            for ranker in ('score', 'quality'):
                for metric in ('matched', 'iou_pass'):
                    counts[scope][f'{ranker}_retained_{metric}_k{k}'] = 0

    offset = 0
    for frame in frames:
        count = int(frame['pre_candidate_count'])
        stop = offset + count
        if count <= 0 or stop > total_rows:
            raise ValueError('invalid candidate count/frame alignment')
        label = arrays['label'][offset:stop]
        score = arrays['score'][offset:stop]
        quality = arrays['quality'][offset:stop]
        matched = arrays['matched'][offset:stop]
        iou_pass = arrays['iou_same'][offset:stop] > MIXED_THRESHOLDS[label]
        order_score = np.argsort(-score, kind='stable')
        order_quality = np.argsort(-quality, kind='stable')
        for scope in scopes:
            mask = (np.ones(count, dtype=bool) if scope == 'all'
                    else label == CLASS_NAMES.index(scope))
            counts[scope]['candidates'] += int(mask.sum())
            counts[scope]['matched'] += int((mask & matched).sum())
            counts[scope]['iou_pass'] += int((mask & iou_pass).sum())
            for k in ks:
                chosen_score = np.zeros(count, dtype=bool)
                chosen_quality = np.zeros(count, dtype=bool)
                chosen_score[order_score[:k]] = True
                chosen_quality[order_quality[:k]] = True
                for ranker, chosen in (('score', chosen_score), ('quality', chosen_quality)):
                    for metric, values in (('matched', matched), ('iou_pass', iou_pass)):
                        counts[scope][f'{ranker}_retained_{metric}_k{k}'] += int(
                            (mask & values & chosen).sum())
        offset = stop
    if offset != total_rows:
        raise ValueError('unused candidate rows after frame alignment')

    def ratio(numerator, denominator):
        return None if denominator == 0 else numerator / denominator

    result = {
        'scope': ('retention re-ranking within the already applied pre-NMS candidate union; '
                  'not a raw-candidate counterfactual and not AP'),
        'n_frames_with_target_gt': len(frames),
        'candidates_per_frame': sorted({int(frame['pre_candidate_count']) for frame in frames}),
        'ks': list(ks),
        'by_scope': {},
    }
    for scope in scopes:
        values = counts[scope]
        entry = {key: int(values[key]) for key in ('candidates', 'matched', 'iou_pass')}
        for k in ks:
            entry[f'k{k}'] = {}
            for metric in ('matched', 'iou_pass'):
                denominator = values[metric]
                for ranker in ('score', 'quality'):
                    numerator = values[f'{ranker}_retained_{metric}_k{k}']
                    entry[f'k{k}'][f'{ranker}_{metric}_retained'] = int(numerator)
                    entry[f'k{k}'][f'{ranker}_{metric}_retention'] = ratio(numerator, denominator)
        result['by_scope'][scope] = entry
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', required=True)
    parser.add_argument('--arrays', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--ks', nargs='+', type=int, default=(300, 500, 1000))
    args = parser.parse_args()
    report = json.loads(Path(args.report).read_text())
    with np.load(args.arrays) as packed:
        arrays = {key: packed[key] for key in ('label', 'score', 'quality', 'iou_same', 'matched')}
    result = compute_retention(report, arrays, tuple(args.ks))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
