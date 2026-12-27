#!/usr/bin/env python3
"""Offline diagnosis of pre-NMS coverage losses from a completed audit.

This script is read-only.  It separates official moderate-valid GT from all
four-class GT and decomposes uncovered raw Truck boxes by replacing one
geometric factor at a time with GT.  The repair IoUs are counterfactual
diagnostics, not deployable predictions or AP estimates.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools.pre_nms_geometry import pairwise_iou64

CLASS_NAMES = ('Pedestrian', 'Cyclist', 'Car', 'Truck')
STAGES = ('raw', 'pre_nms', 'score_eligible', 'after_nms', 'post_nms')
MIXED_THRESHOLDS = {0: .25, 1: .25, 2: .5, 3: .5}
TARGET_NAMES = {name.lower(): i for i, name in enumerate(CLASS_NAMES)}
REPAIRS = {
    'gt_width': (3,),
    'gt_length': (4,),
    'gt_height': (5,),
    'gt_dimensions': (3, 4, 5),
    'gt_yaw': (6,),
    'gt_xy': (0, 1),
    'gt_z': (2,),
    'gt_xy_dimensions': (0, 1, 3, 4, 5),
    'gt_dimensions_yaw': (3, 4, 5, 6),
    'gt_xy_dimensions_yaw': (0, 1, 3, 4, 5, 6),
}


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def moderate_flags(annos):
    """Reproduce TJ4D clean_data's camera-range moderate assignment."""
    names = [str(name) for name in annos['name']]
    indices = [i for i, name in enumerate(names) if name != 'DontCare']
    names = [names[i] for i in indices]
    result = {}
    details = []
    for index, name in zip(indices, names):
        difficulty = int(annos['difficulty'][index])
        distance = float(np.linalg.norm(np.asarray(annos['location'][index], dtype=np.float64)))
        if difficulty >= 0:
            difficulty = 0 if 0 < distance <= 50 else 1 if distance <= 70 else 2
        result[index] = difficulty in (0, 1)
        details.append(dict(annotation_index=index, name=name,
                            difficulty=difficulty, distance=distance))
    return result, details


def align_moderate(report_frame, info_annos):
    """Align audit rows (target classes only) with original annotation rows."""
    flags, details = moderate_flags(info_annos)
    target_rows = [row for row in details if row['name'].lower() in TARGET_NAMES]
    if len(target_rows) != len(report_frame['gt_rows']):
        raise ValueError('audit GT rows do not align with val annotations')
    for audit_row, annotation_row in zip(report_frame['gt_rows'], target_rows):
        expected = TARGET_NAMES[annotation_row['name'].lower()]
        if audit_row['label'] != expected:
            raise ValueError('audit GT class order does not align with annotations')
    return [bool(flags[row['annotation_index']]) for row in target_rows], target_rows


def _count_by_class(rows):
    return {name: sum(row['label'] == i for row in rows) for i, name in enumerate(CLASS_NAMES)}


def _iou(gt, prediction):
    values, _ = pairwise_iou64(np.asarray(gt, dtype=np.float64).reshape(1, 7),
                              np.asarray(prediction, dtype=np.float64).reshape(1, 7))
    return float(values[0, 0])


def _repair_row(gt, prediction):
    gt = np.asarray(gt, dtype=np.float64)
    prediction = np.asarray(prediction, dtype=np.float64)
    raw_iou = _iou(gt, prediction)
    ious = {}
    for name, dimensions in REPAIRS.items():
        repaired = prediction.copy()
        repaired[list(dimensions)] = gt[list(dimensions)]
        ious[name] = _iou(gt, repaired)
    return dict(raw_iou=raw_iou, repair_iou=ious,
                center_xy_error_m=float(np.linalg.norm(prediction[:2] - gt[:2])),
                z_error_m=float(abs(prediction[2] - gt[2])),
                width_relative_error=float(prediction[3] / gt[3] - 1),
                length_relative_error=float(prediction[4] / gt[4] - 1),
                height_relative_error=float(prediction[5] / gt[5] - 1),
                yaw_abs_error_rad=float(abs((prediction[6] - gt[6] + math.pi / 2)
                                            % math.pi - math.pi / 2)))


def _percentiles(values):
    values = np.asarray(values, dtype=np.float64)
    return {str(q): float(np.percentile(values, q)) for q in (10, 25, 50, 75, 90)}


def analyze(report, infos):
    moderate_rows = []
    transition_losses = {left + '->' + right: [] for left, right in zip(STAGES, STAGES[1:])}
    strict_raw_loss = []
    truck_probe = []
    for frame in report['frames']:
        info = infos[frame['dataset_index']]
        moderate, annotation_rows = align_moderate(frame, info['annos'])
        for row, valid, annotation in zip(frame['gt_rows'], moderate, annotation_rows):
            row = dict(row)
            row.update(dataset_index=frame['dataset_index'], sample_idx=frame['sample_idx'],
                       official_moderate=bool(valid), official_difficulty=annotation['difficulty'],
                       camera_range_m=annotation['distance'])
            moderate_rows.append(row)
            if not valid:
                continue
            for left, right in zip(STAGES, STAGES[1:]):
                if row[left]['geometry_mixed'] and not row[right]['geometry_mixed']:
                    transition_losses[left + '->' + right].append(row)
            if row['label'] == 3 and not row['raw']['geometry_mixed']:
                best = row['raw'].get('best_pred_box')
                if best is None:
                    raise ValueError('uncovered Truck has no raw best prediction')
                probe = _repair_row(row['gt_box'], best)
                probe.update(dataset_index=frame['dataset_index'], sample_idx=frame['sample_idx'],
                             gt_index=row['gt_index'],
                             raw_best_label=int(row['raw']['best_pred_label']),
                             raw_best_score=float(row['raw']['best_pred_score']))
                truck_probe.append(probe)
            if (row['label'] in (2, 3) and row['raw']['geometry_at']['0.5']
                    and not row['pre_nms']['geometry_at']['0.5']):
                strict_raw_loss.append(row)

    loss_summary = {}
    for name, rows in transition_losses.items():
        source = 'pre_nms' if name.startswith('pre_nms') else 'raw'
        loss_summary[name] = dict(
            count=len(rows), by_class=_count_by_class(rows),
            source_best_argmax_same_class=sum(
                row[source]['best_pred_label'] == row['label'] for row in rows))

    class_valid = {}
    for index, name in enumerate(CLASS_NAMES):
        rows = [row for row in moderate_rows if row['label'] == index]
        class_valid[name] = dict(count=len(rows), moderate=sum(row['official_moderate'] for row in rows))

    probe_summary = None
    if truck_probe:
        repair_counts = {}
        for name in REPAIRS:
            passed = sum(row['repair_iou'][name] >= .5 for row in truck_probe)
            repair_counts[name] = dict(
                pass_count=passed, pass_rate=passed / len(truck_probe),
                iou_percentiles=_percentiles([row['repair_iou'][name] for row in truck_probe]))
        by_best_label = {}
        for label_index, label_name in enumerate(CLASS_NAMES):
            rows = [row for row in truck_probe if row['raw_best_label'] == label_index]
            if rows:
                by_best_label[label_name] = dict(
                    count=len(rows),
                    raw_iou_median=float(np.median([row['raw_iou'] for row in rows])),
                    repair_pass_rate={name: sum(item['repair_iou'][name] >= .5 for item in rows) / len(rows)
                                      for name in REPAIRS})
        probe_summary = dict(
            count=len(truck_probe), repair_counts=repair_counts, by_raw_best_label=by_best_label,
            raw_iou_percentiles=_percentiles([row['raw_iou'] for row in truck_probe]),
            errors={name: _percentiles([row[name] for row in truck_probe]) for name in (
                'center_xy_error_m', 'z_error_m', 'width_relative_error',
                'length_relative_error', 'height_relative_error', 'yaw_abs_error_rad')},
            raw_best_argmax_truck=sum(row['raw_best_label'] == 3 for row in truck_probe),
            raw_best_argmax_by_class={name: sum(row['raw_best_label'] == i for row in truck_probe)
                                      for i, name in enumerate(CLASS_NAMES)})

    return dict(
        schema_version=1,
        scope='read-only diagnosis; repair IoUs are counterfactual and not AP',
        official_rule='TJ4D clean_data: valid difficulty 0/1; camera range <=50 easy, <=70 moderate, >70 hard',
        gt=dict(total=len(moderate_rows),
                official_moderate=sum(row['official_moderate'] for row in moderate_rows),
                official_hard=sum(not row['official_moderate'] for row in moderate_rows),
                by_class=class_valid),
        transition_losses=loss_summary,
        strict_0_5_raw_to_pre=dict(count=len(strict_raw_loss), by_class=_count_by_class(strict_raw_loss)),
        truck_raw_uncovered_probe=probe_summary,
        truck_probe_rows=truck_probe)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', required=True)
    parser.add_argument('--infos', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    report_path = Path(args.report).resolve()
    infos_path = Path(args.infos).resolve()
    report = json.loads(report_path.read_text())
    import pickle
    with infos_path.open('rb') as stream:
        infos = pickle.load(stream)
    if len(infos) != report['dataset_size']:
        raise ValueError('val annotation count differs from audit dataset size')
    result = analyze(report, infos)
    result.update(report=str(report_path), infos=str(infos_path),
                  report_sha256=sha256_file(report_path), infos_sha256=sha256_file(infos_path))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + '\n')
    print(json.dumps({key: result[key] for key in (
        'gt', 'transition_losses', 'strict_0_5_raw_to_pre', 'truck_raw_uncovered_probe')},
        indent=2, sort_keys=True, allow_nan=False))


if __name__ == '__main__':
    main()
