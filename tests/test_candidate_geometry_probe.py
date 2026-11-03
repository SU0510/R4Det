"""Contracts for candidate-local geometry probe collection and scoring."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.analyze_candidate_geometry_probe import (
    apply_residual, geometry_descriptor, paired_iou, summarize,
    target_residual)
from tools.collect_candidate_geometry_probe import _sample_map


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
