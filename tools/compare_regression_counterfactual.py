#!/usr/bin/env python3
"""Compare paired safe candidate audits for the regression-only counterfactual."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np


STAGES = ('raw', 'pre_nms', 'score_eligible', 'after_nms', 'post_nms')
CLASSES = ('Pedestrian', 'Cyclist', 'Car', 'Truck')
RANGES = (
    ('near', 0.0, 30.0),
    ('mid', 30.0, 50.0),
    ('far', 50.0, float('inf')),
)
GEOMETRY_FIELDS = (
    'center_xy', 'center_x', 'center_y', 'bottom_z',
    'width', 'length', 'height', 'yaw_mod_pi',
)


def load_report(path):
    report = json.loads(Path(path).read_text())
    if report.get('status') != 'complete' or report.get('n_frames') != 2040:
        raise ValueError('expected one complete 2040-frame report: {}'.format(path))
    return report


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    temporary.replace(path)


def frame_rows(report):
    rows = {}
    for frame in report['frames']:
        sample = str(frame['sample_idx'])
        for row in frame['gt_rows']:
            key = (sample, int(row['gt_index']))
            if key in rows:
                raise ValueError('duplicate GT row {}'.format(key))
            rows[key] = row
    return rows


def validate_pair(reference, candidate):
    reference_rows = frame_rows(reference)
    candidate_rows = frame_rows(candidate)
    if set(reference_rows) != set(candidate_rows):
        raise ValueError('paired GT identities differ')
    for key, before in reference_rows.items():
        after = candidate_rows[key]
        if int(before['label']) != int(after['label']):
            raise ValueError('paired GT label differs at {}'.format(key))
        if abs(float(before['range_m']) - float(after['range_m'])) > 1e-5:
            raise ValueError('paired GT range differs at {}'.format(key))
        if not np.allclose(
                np.asarray(before['gt_box'], dtype=np.float64),
                np.asarray(after['gt_box'], dtype=np.float64),
                atol=1e-5, rtol=0.0):
            raise ValueError('paired GT box differs at {}'.format(key))
    return reference_rows, candidate_rows


def selected_keys(rows, class_name='all', range_filter=None):
    selected = []
    for key, row in rows.items():
        if class_name != 'all' and CLASSES[int(row['label'])] != class_name:
            continue
        if range_filter is not None:
            lower, upper = range_filter
            distance = float(row['range_m'])
            if not lower <= distance < upper:
                continue
        selected.append(key)
    return selected


def coverage_summary(reference, candidate, keys):
    stages = {}
    for stage in STAGES:
        counts = Counter()
        for key in keys:
            before = bool(reference[key][stage]['geometry_mixed'])
            after = bool(candidate[key][stage]['geometry_mixed'])
            counts['total'] += 1
            counts['both'] += int(before and after)
            counts['reference_only'] += int(before and not after)
            counts['candidate_only'] += int(after and not before)
            counts['neither'] += int(not before and not after)
            counts['reference'] += int(before)
            counts['candidate'] += int(after)
        total = counts['total']
        stages[stage] = dict(
            total=total,
            reference=counts['reference'],
            candidate=counts['candidate'],
            both=counts['both'],
            reference_only=counts['reference_only'],
            candidate_only=counts['candidate_only'],
            neither=counts['neither'],
            reference_rate=counts['reference'] / total if total else None,
            candidate_rate=counts['candidate'] / total if total else None,
            candidate_minus_reference_pp=(
                counts['candidate'] - counts['reference']) * 100.0 / total
            if total else None,
        )
    return stages


def yaw_mod_pi_error(prediction, target):
    difference = float(prediction[6] - target[6])
    return abs((difference + math.pi / 2.0) % math.pi - math.pi / 2.0)


def geometry_errors(row, stage):
    prediction = row[stage].get('best_pred_box')
    if prediction is None:
        return None
    prediction = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(row['gt_box'], dtype=np.float64)
    return {
        'center_xy': float(np.linalg.norm(prediction[:2] - target[:2])),
        'center_x': float(abs(prediction[0] - target[0])),
        'center_y': float(abs(prediction[1] - target[1])),
        'bottom_z': float(abs(prediction[2] - target[2])),
        'width': float(abs(prediction[3] - target[3])),
        'length': float(abs(prediction[4] - target[4])),
        'height': float(abs(prediction[5] - target[5])),
        'yaw_mod_pi': yaw_mod_pi_error(prediction, target),
    }


def geometry_summary(reference, candidate, keys):
    result = {}
    for stage in ('raw', 'pre_nms'):
        paired = []
        for key in keys:
            before = geometry_errors(reference[key], stage)
            after = geometry_errors(candidate[key], stage)
            if before is not None and after is not None:
                paired.append((before, after, reference[key], candidate[key]))
        stage_result = dict(count=len(paired), fields={})
        for field in GEOMETRY_FIELDS:
            before = np.asarray([item[0][field] for item in paired])
            after = np.asarray([item[1][field] for item in paired])
            stage_result['fields'][field] = dict(
                reference_mae=float(before.mean()) if len(before) else None,
                candidate_mae=float(after.mean()) if len(after) else None,
                reference_rmse=float(np.sqrt(np.square(before).mean()))
                if len(before) else None,
                candidate_rmse=float(np.sqrt(np.square(after).mean()))
                if len(after) else None,
                candidate_minus_reference_mae=float((after - before).mean())
                if len(before) else None,
                candidate_improved_fraction=float((after < before).mean())
                if len(before) else None,
            )
        before_iou = np.asarray([
            float(item[2][stage]['max_iou']) for item in paired])
        after_iou = np.asarray([
            float(item[3][stage]['max_iou']) for item in paired])
        stage_result['max_iou'] = dict(
            reference_mean=float(before_iou.mean()) if len(paired) else None,
            candidate_mean=float(after_iou.mean()) if len(paired) else None,
            candidate_minus_reference=float((after_iou - before_iou).mean())
            if len(paired) else None,
            candidate_improved_fraction=float((after_iou > before_iou).mean())
            if len(paired) else None,
        )
        result[stage] = stage_result
    return result


def compare_match_quality(reference_path, candidate_path):
    reference = load_report(reference_path)
    candidate = load_report(candidate_path)
    if set(reference['dataset_indices']) != set(candidate['dataset_indices']):
        raise ValueError('paired match-quality frame identities differ')
    result = {}
    for stage in ('pre_nms', 'after_nms', 'post_nms'):
        result[stage] = {}
        for name in ('all',) + CLASSES:
            before = reference['aggregate_matches'][stage][name]
            after = candidate['aggregate_matches'][stage][name]
            if before['valid_gt'] != after['valid_gt']:
                raise ValueError(
                    'paired match-quality GT count differs at '
                    '{} {}'.format(stage, name))
            result[stage][name] = dict(
                valid_gt=before['valid_gt'],
                reference_tp=before['tp'],
                candidate_tp=after['tp'],
                candidate_minus_reference_tp=after['tp'] - before['tp'],
                reference_tp_rate=(
                    before['tp'] / before['valid_gt']
                    if before['valid_gt'] else None),
                candidate_tp_rate=(
                    after['tp'] / after['valid_gt']
                    if after['valid_gt'] else None),
            )
    return dict(
        reference_report=str(Path(reference_path).resolve()),
        candidate_report=str(Path(candidate_path).resolve()),
        groups=result,
    )


def compare(reference_path, candidate_path, reference_match=None,
            candidate_match=None):
    reference_report = load_report(reference_path)
    candidate_report = load_report(candidate_path)
    reference, candidate = validate_pair(reference_report, candidate_report)
    groups = {}
    for name in ('all',) + CLASSES:
        keys = selected_keys(reference, name)
        groups[name] = dict(
            coverage=coverage_summary(reference, candidate, keys),
            geometry=geometry_summary(reference, candidate, keys),
        )
    ranges = {}
    for name, lower, upper in RANGES:
        keys = selected_keys(reference, 'all', (lower, upper))
        ranges[name] = dict(
            coverage=coverage_summary(reference, candidate, keys),
            geometry=geometry_summary(reference, candidate, keys),
        )
    result = dict(
        schema_version=1,
        scope=(
            'Paired safe candidate coverage and best-candidate geometry; '
            'diagnostic only, not official AP'),
        reference_report=str(Path(reference_path).resolve()),
        candidate_report=str(Path(candidate_path).resolve()),
        reference_config=reference_report['config'],
        candidate_config=candidate_report['config'],
        reference_checkpoint=reference_report['checkpoint'],
        candidate_checkpoint=candidate_report['checkpoint'],
        groups=groups,
        ranges=ranges,
    )
    if (reference_match is None) != (candidate_match is None):
        raise ValueError(
            'reference and candidate match-quality reports must be paired')
    if reference_match is not None:
        result['match_quality'] = compare_match_quality(
            reference_match, candidate_match)
    return result


def markdown(result):
    lines = [
        '# Regression-only RSSM counterfactual',
        '',
        result['scope'],
        '',
        '| group | raw Δpp | top-k Δpp | NMS Δpp | final Δpp | raw IoU Δ |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for name, group in result['groups'].items():
        coverage = group['coverage']
        deltas = [
            coverage[stage]['candidate_minus_reference_pp']
            for stage in ('raw', 'pre_nms', 'after_nms', 'post_nms')
        ]
        iou_delta = group['geometry']['raw']['max_iou'][
            'candidate_minus_reference']
        lines.append('|{}|{}|{}|'.format(
            name,
            '|'.join('{:.4f}'.format(value) for value in deltas),
            '{:+.6f}'.format(iou_delta)))
    lines += [
        '',
        '| range | GT | raw Δpp | top-k Δpp | final Δpp |',
        '|---|---:|---:|---:|---:|',
    ]
    for name, group in result['ranges'].items():
        coverage = group['coverage']
        lines.append('|{}|{}|{}|'.format(
            name,
            coverage['raw']['total'],
            '|'.join('{:+.4f}'.format(
                coverage[stage]['candidate_minus_reference_pp'])
                for stage in ('raw', 'pre_nms', 'post_nms'))))
    lines += [
        '',
        'Best-candidate geometry MAE, raw stage:',
        '',
        '| group | center_xy | x | y | z | width | length | height | yaw/pi |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for name, group in result['groups'].items():
        fields = group['geometry']['raw']['fields']
        lines.append('|{}|{}|'.format(
            name,
            '|'.join('{:+.6f}'.format(
                fields[field]['candidate_minus_reference_mae'])
                for field in GEOMETRY_FIELDS)))
    if result.get('match_quality'):
        lines += [
            '',
            'Official-style one-to-one candidate TP:',
            '',
            '| class | pre-NMS ΔTP | after-NMS ΔTP | final ΔTP |',
            '|---|---:|---:|---:|',
        ]
        for name in ('all',) + CLASSES:
            match = result['match_quality']['groups']
            lines.append('|{}|{}|'.format(
                name,
                '|'.join('{:+d}'.format(
                    match[stage][name]['candidate_minus_reference_tp'])
                    for stage in ('pre_nms', 'after_nms', 'post_nms'))))
    lines += [
        '',
        'Negative geometry deltas are improvements. Candidate coverage is not '
        'official moderate recall; final AP is evaluated separately.',
    ]
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-report', required=True)
    parser.add_argument('--candidate-report', required=True)
    parser.add_argument('--reference-match')
    parser.add_argument('--candidate-match')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    result = compare(
        args.reference_report, args.candidate_report,
        reference_match=args.reference_match,
        candidate_match=args.candidate_match)
    out = Path(args.out)
    write_json(out.with_suffix('.json'), result)
    out.with_suffix('.md').write_text(markdown(result))
    print(markdown(result))


if __name__ == '__main__':
    main()
