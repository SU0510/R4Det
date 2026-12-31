"""Contracts for candidate-local geometry probe collection and scoring."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.analyze_candidate_geometry_probe import (
    apply_residual, build_gate, geometry_descriptor, paired_iou, render_markdown,
    select_rows, summarize, target_residual, write_json)
from tools.collect_candidate_geometry_probe import _sample_map
from tools.merge_candidate_geometry_probe import merge


def _rows(n=2):
    return {
        'dataset_index': np.asarray([0, 0], dtype=np.int64),
        'gt_index': np.asarray([0, 1], dtype=np.int64),
        'label': np.asarray([2, 3], dtype=np.int64),
        'moderate': np.asarray([True, True]),
        'range_m': np.asarray([20.0, 40.0], dtype=np.float32),
        'raw_box': np.asarray([
            [1.0, 0.0, 0.0, 2.0, 4.0, 1.5, 0.1],
            [5.0, 1.0, 0.0, 2.5, 6.0, 2.0, 0.2],
        ], dtype=np.float32),
        'anchor_box': np.asarray([
            [0.0, 0.0, 0.0, 2.0, 4.0, 1.5, 0.0],
            [4.0, 1.0, 0.0, 2.5, 6.0, 2.0, 0.1],
        ], dtype=np.float32),
        'gt_box': np.asarray([
            [1.2, 0.1, 0.1, 2.1, 4.2, 1.6, 0.15],
            [5.2, 1.1, 0.1, 2.6, 6.1, 2.1, 0.25],
        ], dtype=np.float32),
        'class_score': np.asarray([0.8, 0.7], dtype=np.float32),
        'base_iou': np.asarray([0.45, 0.40], dtype=np.float32),
    }


def test_anchor_to_local_feature_mapping_uses_xy_head_layout():
    # [1,C,H=2,W=3], two anchors per cell. Anchor 7 -> cell 3 -> row 1 col 0.
    feature = torch.arange(6, dtype=torch.float32).reshape(1, 1, 2, 3)
    sampled = _sample_map(feature, torch.tensor([7]), num_anchors=2,
                          height=2, width=3)
    assert sampled.tolist() == [[3.0]]
    # Canonical fusion [H=3,W=2] is transposed into head [2,3].
    canonical = torch.arange(6, dtype=torch.float32).reshape(1, 1, 3, 2)
    sampled = _sample_map(canonical, torch.tensor([2]), num_anchors=2,
                          height=2, width=3)
    assert sampled.tolist() == [[2.0]]


def test_geometry_descriptor_and_target_are_finite_and_aligned():
    rows = _rows()
    descriptor = geometry_descriptor(rows)
    target = target_residual(rows)
    assert descriptor.shape[0] == target.shape[0] == 2
    assert np.isfinite(descriptor).all()
    assert np.isfinite(target).all()
    assert target[0, 0] == pytest.approx(0.2, abs=1e-6)


def test_apply_residual_round_trips_target():
    rows = _rows()
    target = target_residual(rows)
    corrected = apply_residual(rows['raw_box'], target)
    assert np.allclose(corrected[:, :3], rows['gt_box'][:, :3], atol=1e-5)
    assert np.allclose(corrected[:, 3:6], rows['gt_box'][:, 3:6], atol=1e-5)
    assert np.allclose(
        np.sin(corrected[:, 6]), np.sin(rows['gt_box'][:, 6]), atol=1e-5)
    assert np.allclose(
        np.cos(corrected[:, 6]), np.cos(rows['gt_box'][:, 6]), atol=1e-5)


def _shard_report(dataset_indices=(0, 2)):
    return {
        'schema_version': 1,
        'status': 'complete',
        'arm': 'RSSM',
        'split': 'train',
        'config': 'config.py',
        'checkpoint': 'epoch_24.pth',
        'checkpoint_epoch': 24,
        'dataset_size': 10,
        'fit_frames': 2,
        'per_gt': 16,
        'num_shards': 1,
        'shard_index': 0,
        'dataset_indices': list(dataset_indices),
        'n_frames': len(dataset_indices),
        'candidate_rows': 3,
        'state_digest_before': 'digest',
        'state_digest_after': 'digest',
        'parity_checks': 1,
        'elapsed_seconds': 1.0,
        'cuda_visible_devices': '5',
    }


def test_merge_allows_repeated_frames_across_candidate_rows():
    report = _shard_report()
    arrays = [{
        'dataset_index': np.asarray([0, 0, 2], dtype=np.int64),
        'label': np.asarray([2, 2, 3], dtype=np.int64),
    }]
    merged, rows = merge([report], arrays)
    assert merged['candidate_rows'] == 3
    assert merged['n_frames'] == 2
    assert merged['frames_with_candidates'] == 2
    assert rows['label'].tolist() == [2, 2, 3]

    arrays[0]['dataset_index'] = np.asarray([0, 1, 2], dtype=np.int64)
    with pytest.raises(ValueError, match='unrequested frames'):
        merge([report], arrays)


def test_write_json_creates_parent_directory(tmp_path):
    output = tmp_path / 'nested' / 'result.json'
    write_json(output, {'status': 'complete'})
    assert output.read_text() == '{\n  "status": "complete"\n}\n'


def test_select_rows_ignores_empty_arm_placeholders():
    rows = _rows()
    rows['empty_arm'] = np.empty((0, 0), dtype=np.float16)
    selected = select_rows(rows, np.asarray([True, False]))
    assert selected['label'].tolist() == [2]
    assert selected['raw_box'].shape == (1, 7)
    assert selected['empty_arm'].shape == (0, 0)


def test_gate_compares_class_uplift_against_p0():
    def class_summary(overall, car, truck, crossings):
        return {'by_class': {
            'all': {'moderate': {
                'mean_iou_delta': overall,
                'net_threshold_crossings': crossings,
            }},
            'Car': {'moderate': {'mean_iou_delta': car}},
            'Truck': {'moderate': {'mean_iou_delta': truck}},
        }}

    details = {
        'RSSM': {
            'P0': class_summary(-0.20, -0.21, -0.16, -10),
            'P1': class_summary(-0.16, -0.15, -0.18, 2),
            'P1_shift': class_summary(-0.18, -0.19, -0.17, -5),
        },
        'GRU': {
            'P0': class_summary(-0.10, -0.11, -0.10, -6),
            'P2': class_summary(-0.18, -0.19, -0.17, -4),
        },
    }
    gate = build_gate(details)
    assert gate['P1_car_uplift_over_P0'] == pytest.approx(0.06)
    assert gate['P1_truck_uplift_over_P0'] == pytest.approx(-0.02)
    assert gate['P2_minus_P0_overall_moderate'] == pytest.approx(-0.08)
    assert gate['passed'] is False

    details['RSSM']['P1'] = class_summary(-0.16, -0.15, -0.15, 2)
    gate = build_gate(details)
    assert gate['P1_truck_uplift_over_P0'] == pytest.approx(0.01)
    assert gate['passed'] is True


def test_markdown_class_deltas_are_zero_for_p0():
    def class_summary(overall, car, truck):
        return {'by_class': {
            'all': {'moderate': {
                'mean_iou_after': 0.3,
                'mean_iou_delta': overall,
                'net_threshold_crossings': -2,
            }},
            'Car': {'moderate': {'mean_iou_delta': car}},
            'Truck': {'moderate': {'mean_iou_delta': truck}},
        }}

    details = {
        'RSSM': {
            'P0': class_summary(-0.20, -0.21, -0.16),
            'P1': class_summary(-0.16, -0.15, -0.15),
        },
        'GRU': {'P0': class_summary(-0.20, -0.21, -0.16)},
    }
    probes = {'RSSM': {'P0': {'alpha': 1.0}, 'P1': {'alpha': 10.0}},
              'GRU': {'P0': {'alpha': 1.0}}}
    markdown = render_markdown(probes, details, {'passed': True})
    p0 = next(line for line in markdown.splitlines() if '|RSSM|P0|' in line)
    p1 = next(line for line in markdown.splitlines() if '|RSSM|P1|' in line)
    assert p0.endswith('|+0.000000|+0.000000|')
    assert p1.endswith('|+0.060000|+0.010000|')


def test_paired_iou_and_crossing_summary():
    rows = _rows()
    iou = paired_iou(rows['gt_box'], rows)
    assert np.allclose(iou, 1.0, atol=1e-5)
    before = np.asarray([0.2, 0.6], dtype=np.float32)
    after = np.asarray([0.3, 0.49], dtype=np.float32)
    thresholds = np.asarray([0.25, 0.5], dtype=np.float32)
    result = summarize(rows, before, after, thresholds, np.ones(2, dtype=bool))
    assert result['threshold_crossings'] == 1
    assert result['threshold_regressions'] == 1
    assert result['net_threshold_crossings'] == 0
