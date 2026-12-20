#!/usr/bin/env python3
"""Fit and evaluate candidate-local RSSM/GRU geometry probes."""

import argparse
import json
from pathlib import Path

import numpy as np


CLASSES = ('Pedestrian', 'Cyclist', 'Car', 'Truck')
THRESHOLDS = np.asarray([0.25, 0.25, 0.50, 0.50], dtype=np.float32)
RANGES = (
    ('near', 0.0, 30.0),
    ('mid', 30.0, 50.0),
    ('far', 50.0, float('inf')),
)
TARGET_NAMES = (
    'dx', 'dy', 'dz', 'log_w_ratio', 'log_l_ratio', 'log_h_ratio',
    'sin_dyaw', 'cos_dyaw',
)


def load_rows(path):
    values = np.load(path)
    return {key: values[key] for key in values.files}


def select_rows(rows, selector):
    selector = np.asarray(selector, dtype=bool)
    return {
        key: value[selector]
        if value.ndim > 0 and value.shape[0] == selector.size else value
        for key, value in rows.items()
    }


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    temporary.replace(path)


def wrap_angle(value):
    return (value + np.pi) % (2.0 * np.pi) - np.pi


def geometry_descriptor(rows):
    anchor = np.asarray(rows['anchor_box'], dtype=np.float32)
    raw = np.asarray(rows['raw_box'], dtype=np.float32)
    label = np.asarray(rows['label'], dtype=np.int64)
    score = np.asarray(rows['class_score'], dtype=np.float32)
    distance = np.asarray(rows['range_m'], dtype=np.float32)
    eps = np.float32(1e-4)

    def encode(box):
        return np.stack([
            box[:, 0] / 50.0, box[:, 1] / 40.0, box[:, 2] / 5.0,
            np.log(np.maximum(box[:, 3], eps)),
            np.log(np.maximum(box[:, 4], eps)),
            np.log(np.maximum(box[:, 5], eps)),
            np.sin(box[:, 6]), np.cos(box[:, 6]),
        ], axis=1).astype(np.float32)

    delta = np.stack([
        (raw[:, 0] - anchor[:, 0]) / 6.0,
        (raw[:, 1] - anchor[:, 1]) / 6.0,
        (raw[:, 2] - anchor[:, 2]) / 3.0,
        np.log(np.maximum(raw[:, 3], eps) / np.maximum(anchor[:, 3], eps)),
        np.log(np.maximum(raw[:, 4], eps) / np.maximum(anchor[:, 4], eps)),
        np.log(np.maximum(raw[:, 5], eps) / np.maximum(anchor[:, 5], eps)),
        np.sin(wrap_angle(raw[:, 6] - anchor[:, 6])),
        np.cos(wrap_angle(raw[:, 6] - anchor[:, 6])),
    ], axis=1).astype(np.float32)
    one_hot = np.eye(len(CLASSES), dtype=np.float32)[label]
    return np.concatenate([
        encode(anchor), encode(raw), delta, one_hot,
        score[:, None], distance[:, None] / 70.0,
    ], axis=1)


def target_residual(rows):
    raw = np.asarray(rows['raw_box'], dtype=np.float32)
    gt = np.asarray(rows['gt_box'], dtype=np.float32)
    eps = np.float32(1e-4)
    dyaw = wrap_angle(gt[:, 6] - raw[:, 6])
    return np.stack([
        gt[:, 0] - raw[:, 0], gt[:, 1] - raw[:, 1], gt[:, 2] - raw[:, 2],
        np.log(np.maximum(gt[:, 3], eps) / np.maximum(raw[:, 3], eps)),
        np.log(np.maximum(gt[:, 4], eps) / np.maximum(raw[:, 4], eps)),
        np.log(np.maximum(gt[:, 5], eps) / np.maximum(raw[:, 5], eps)),
        np.sin(dyaw), np.cos(dyaw),
    ], axis=1).astype(np.float32)


def apply_residual(raw, residual):
    boxes = np.asarray(raw, dtype=np.float64).copy()
    residual = np.asarray(residual, dtype=np.float64)
    boxes[:, :3] += residual[:, :3]
    boxes[:, 3:6] *= np.exp(np.clip(residual[:, 3:6], -3.0, 3.0))
    boxes[:, 3:6] = np.maximum(boxes[:, 3:6], 1e-4)
    boxes[:, 6] += np.arctan2(residual[:, 6], residual[:, 7])
    boxes[:, 6] = wrap_angle(boxes[:, 6])
    return boxes.astype(np.float32)


def paired_iou(boxes, rows):
    from tools.pre_nms_geometry import pairwise_iou64
    output = np.zeros(len(boxes), dtype=np.float32)
    dataset_index = np.asarray(rows['dataset_index'], dtype=np.int64)
    gt_index = np.asarray(rows['gt_index'], dtype=np.int64)
    gt_box = np.asarray(rows['gt_box'], dtype=np.float32)
    for frame_id in np.unique(dataset_index):
        frame_rows = np.flatnonzero(dataset_index == frame_id)
        unique_gt, inverse = np.unique(gt_index[frame_rows], return_inverse=True)
        # Gather one GT box per unique index through the first occurrence.
        first = []
        for value in unique_gt:
            first.append(frame_rows[np.flatnonzero(gt_index[frame_rows] == value)[0]])
        targets = gt_box[np.asarray(first)]
        iou, _ = pairwise_iou64(boxes[frame_rows], targets)
        output[frame_rows] = iou[np.arange(len(frame_rows)), inverse].astype(np.float32)
    if not np.isfinite(output).all() or np.any(output < -1e-6) or np.any(output > 1.0 + 1e-6):
        raise ArithmeticError('nonphysical paired IoU')
    return np.clip(output, 0.0, 1.0)


def fit_probe(train_rows, val_rows, feature_keys):
    import torch
    from sklearn.linear_model import RidgeCV
    from sklearn.preprocessing import StandardScaler

    threshold = THRESHOLDS[np.asarray(train_rows['label'], dtype=np.int64)]
    base_iou = np.asarray(train_rows['base_iou'], dtype=np.float32)
    fit = (base_iou >= 0.02) & (base_iou <= threshold + 0.10)
    if fit.sum() < 1000:
        raise ValueError('too few fitting rows: {}'.format(int(fit.sum())))
    blocks = [geometry_descriptor(train_rows)]
    for key in feature_keys:
        value = np.asarray(train_rows[key], dtype=np.float32)
        if value.ndim != 2 or value.shape[1] == 0:
            raise ValueError('missing/invalid feature block {}'.format(key))
        blocks.append(value)
    x_fit = np.concatenate(blocks, axis=1)[fit]
    y_fit = target_residual(train_rows)[fit]
    x_scaler = StandardScaler(copy=False)
    y_scaler = StandardScaler(copy=False)
    x_fit = x_scaler.fit_transform(x_fit)
    y_fit = y_scaler.fit_transform(y_fit)
    model = RidgeCV(
        alphas=(0.1, 1.0, 10.0, 100.0), cv=3).fit(x_fit, y_fit)

    val_threshold = THRESHOLDS[np.asarray(val_rows['label'], dtype=np.int64)]
    validation = np.asarray(val_rows['base_iou'], dtype=np.float32) >= 0.02
    blocks = [geometry_descriptor(val_rows)]
    for key in feature_keys:
        blocks.append(np.asarray(val_rows[key], dtype=np.float32))
    x_val = np.concatenate(blocks, axis=1)[validation]
    x_val = x_scaler.transform(x_val)
    prediction = y_scaler.inverse_transform(model.predict(x_val))
    raw = np.asarray(val_rows['raw_box'], dtype=np.float32)[validation]
    corrected = apply_residual(raw, prediction)
    selected_rows = select_rows(val_rows, validation)
    before = np.asarray(selected_rows['base_iou'], dtype=np.float32)
    after = paired_iou(corrected, selected_rows)
    target = target_residual(selected_rows)
    error = prediction - target
    component_rmse = np.sqrt(np.square(error).mean(axis=0))
    component_mae = np.abs(error).mean(axis=0)
    return dict(
        alpha=float(model.alpha_),
        fit_rows=int(fit.sum()),
        validation_rows=int(validation.sum()),
        feature_dim=int(x_fit.shape[1]),
        component_rmse={name: float(value) for name, value in zip(TARGET_NAMES, component_rmse)},
        component_mae={name: float(value) for name, value in zip(TARGET_NAMES, component_mae)},
    ), selected_rows, before, after, corrected, val_threshold[validation]


def summarize(rows, before, after, thresholds, selector):
    mask = np.asarray(selector, dtype=bool)
    n = int(mask.sum())
    if n == 0:
        return dict(count=0)
    b = before[mask].astype(np.float64)
    a = after[mask].astype(np.float64)
    tau = thresholds[mask].astype(np.float64)
    cross = (b < tau) & (a >= tau)
    regress = (b >= tau) & (a < tau)
    return dict(
        count=n,
        mean_iou_before=float(b.mean()),
        mean_iou_after=float(a.mean()),
        mean_iou_delta=float((a - b).mean()),
        median_iou_delta=float(np.median(a - b)),
        improved_fraction=float((a > b).mean()),
        degraded_fraction=float((a < b).mean()),
        threshold_crossings=int(cross.sum()),
        threshold_regressions=int(regress.sum()),
        net_threshold_crossings=int(cross.sum() - regress.sum()),
        crossing_rate=float(cross.mean()),
        regression_rate=float(regress.mean()),
    )


def build_gate(details):
    p1 = details['RSSM']['P1']['by_class']
    rssm_p0 = details['RSSM']['P0']['by_class']
    shifted = details['RSSM']['P1_shift']['by_class']
    p2 = details['GRU']['P2']['by_class']
    gru_p0 = details['GRU']['P0']['by_class']
    gate = {
        'P1_minus_P0_overall_moderate': (
            p1['all']['moderate']['mean_iou_delta'] -
            rssm_p0['all']['moderate']['mean_iou_delta']),
        'P1_minus_shift_overall_moderate': (
            p1['all']['moderate']['mean_iou_delta'] -
            shifted['all']['moderate']['mean_iou_delta']),
        'P2_minus_P0_overall_moderate': (
            p2['all']['moderate']['mean_iou_delta'] -
            gru_p0['all']['moderate']['mean_iou_delta']),
        'P1_car_uplift_over_P0': (
            p1['Car']['moderate']['mean_iou_delta'] -
            rssm_p0['Car']['moderate']['mean_iou_delta']),
        'P1_truck_uplift_over_P0': (
            p1['Truck']['moderate']['mean_iou_delta'] -
            rssm_p0['Truck']['moderate']['mean_iou_delta']),
        'P1_net_crossings': p1['all']['moderate']['net_threshold_crossings'],
    }
    gate['incremental_ge_gr_uplift'] = (
        gate['P1_minus_P0_overall_moderate'] >=
        gate['P2_minus_P0_overall_moderate'])
    gate['passed'] = bool(
        gate['P1_minus_P0_overall_moderate'] >= 0.010 and
        gate['P1_minus_shift_overall_moderate'] > 0.0 and
        gate['P1_car_uplift_over_P0'] >= 0.0 and
        gate['P1_truck_uplift_over_P0'] >= 0.0 and
        gate['P1_net_crossings'] > 0 and
        gate['incremental_ge_gr_uplift'])
    return gate


def render_markdown(probes, details, gate):
    lines = [
        '# Candidate geometry probe', '',
        'Held-out validation decoded IoU. Diagnostic, not AP.', '',
        '| arm | probe | alpha | mean IoU | Δ vs P0 | net crossings | Car Δ vs P0 | Truck Δ vs P0 |',
        '|---|---|---:|---:|---:|---:|---:|---:|',
    ]
    for architecture in ('RSSM', 'GRU'):
        base = details[architecture]['P0']['by_class']
        base_overall = base['all']['moderate']['mean_iou_delta']
        for name in details[architecture]:
            summary = details[architecture][name]['by_class']
            overall = summary['all']['moderate']
            lines.append('|{}|{}|{:.4g}|{:.6f}|{:+.6f}|{:d}|{:+.6f}|{:+.6f}|'.format(
                architecture, name, probes[architecture][name]['alpha'],
                overall['mean_iou_after'],
                overall['mean_iou_delta'] - base_overall,
                overall['net_threshold_crossings'],
                summary['Car']['moderate']['mean_iou_delta'] -
                base['Car']['moderate']['mean_iou_delta'],
                summary['Truck']['moderate']['mean_iou_delta'] -
                base['Truck']['moderate']['mean_iou_delta']))
    lines += ['', 'Gate: `{}`'.format('PASS' if gate['passed'] else 'FAIL'), '',
              '```json', json.dumps(gate, indent=2, sort_keys=True), '```']
    return '\n'.join(lines) + '\n'


def evaluate_probes(rows, before, after, thresholds):
    label = np.asarray(rows['label'], dtype=np.int64)
    moderate = np.asarray(rows['moderate'], dtype=bool)
    distance = np.asarray(rows['range_m'], dtype=np.float32)
    groups = {}
    for name in ('all',) + CLASSES:
        selector = (np.ones(len(label), dtype=bool) if name == 'all'
                    else label == CLASSES.index(name))
        groups[name] = dict(
            all=summarize(rows, before, after, thresholds, selector),
            moderate=summarize(
                rows, before, after, thresholds, selector & moderate),
        )
    ranges = {}
    for name, lower, upper in RANGES:
        selector = (distance >= lower) & (distance < upper) & moderate
        ranges[name] = summarize(rows, before, after, thresholds, selector)
    near = (before < thresholds) & (before >= thresholds - 0.10) & moderate
    return dict(by_class=groups, by_range=ranges,
                near_threshold=summarize(
                    rows, before, after, thresholds, near))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rssm-train', required=True)
    parser.add_argument('--rssm-val', required=True)
    parser.add_argument('--gru-train', required=True)
    parser.add_argument('--gru-val', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()

    rssm_train = load_rows(args.rssm_train)
    rssm_val = load_rows(args.rssm_val)
    gru_train = load_rows(args.gru_train)
    gru_val = load_rows(args.gru_val)
    if not np.all(rssm_train['split'] == 0) or not np.all(rssm_val['split'] == 1):
        raise ValueError('RSSM split labels are inconsistent')
    if not np.all(gru_train['split'] == 0) or not np.all(gru_val['split'] == 1):
        raise ValueError('GRU split labels are inconsistent')

    probes = {}
    details = {}
    for architecture, train_rows, val_rows, definitions in (
            ('RSSM', rssm_train, rssm_val, (
                ('P0', ()),
                ('P1', ('rssm_h', 'rssm_z')),
                ('P1_shift', ('rssm_h_shift', 'rssm_z_shift')),
                ('P1_innovation', ('rssm_h', 'rssm_z', 'innovation')),
            )),
            ('GRU', gru_train, gru_val, (('P0', ()), ('P2', ('gru_prev',))))):
        probes[architecture] = {}
        details[architecture] = {}
        for name, keys in definitions:
            print('[probe] fit {} {}'.format(architecture, name), flush=True)
            fit, rows, before, after, corrected, thresholds = fit_probe(
                train_rows, val_rows, keys)
            probes[architecture][name] = fit
            details[architecture][name] = evaluate_probes(
                rows, before, after, thresholds)

    gate = build_gate(details)
    result = dict(
        schema_version=2,
        scope='Candidate-local ridge probe; diagnostic only, not detector AP',
        definitions={
            'P0': 'pre-temporal local BEV + candidate geometry descriptor',
            'P1': 'P0 + RSSM h/z',
            'P1_shift': 'P0 + spatially rolled RSSM h/z control',
            'P1_innovation': 'P1 + RSSM observation innovation (secondary)',
            'P2': 'P0 + matched GRU previous raw BEV feature',
        },
        probes=probes,
        details=details,
        gate=gate,
    )
    out = Path(args.out)
    write_json(out.with_suffix('.json'), result)
    markdown = render_markdown(probes, details, gate)
    out.with_suffix('.md').write_text(markdown)
    print(markdown, end='')


if __name__ == '__main__':
    main()
