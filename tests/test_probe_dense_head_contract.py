"""CPU tests for dense-head eligibility calculations, not AP tests."""
import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location(
    'head_contract_probe', Path(__file__).resolve().parents[1] / 'tools/probe_dense_head_contract.py')
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


def test_identical_and_contained_rectangles():
    assert probe.nearest_axis_iou([2., 4.], [2., 4.]) == 1
    assert probe.nearest_axis_iou([2., 4.], [4., 8.]) == .25


def test_disjoint_rectangles():
    assert probe.nearest_axis_iou([2., 4.], [2., 4.], [3., 0.]) == 0


def test_nearest_yaw_swaps_xy_only_after_quarter_turn():
    wh = np.asarray([[2., 4.]] * 4)
    np.testing.assert_array_equal(
        probe.nearest_bev_wh(wh, [0., np.pi / 2, np.pi, -np.pi / 2]),
        [[2., 4.], [4., 2.], [2., 4.], [4., 2.]])


def test_grid_nearest_cell_matches_brute_force_maximum():
    rng = np.random.RandomState(15)
    x = np.linspace(0, 12, 7)
    y = np.linspace(-5, 5, 9)
    xy = np.stack(np.meshgrid(x, y), -1).reshape(-1, 2)
    for _ in range(30):
        gt = rng.uniform([-2., -7.], [14., 7.])
        wh = rng.uniform(.2, 6, 2)
        anchor_wh = rng.uniform(.2, 6, 2)
        nearest = [x[np.abs(x-gt[0]).argmin()], y[np.abs(y-gt[1]).argmin()]]
        actual = probe.nearest_axis_iou(anchor_wh, wh, gt-nearest)
        exhaustive = probe.nearest_axis_iou(anchor_wh, wh, gt-xy).max()
        np.testing.assert_allclose(actual, exhaustive)


def test_centred_overlap_upper_bounds_offset_overlap():
    rng = np.random.RandomState(4)
    a, b = rng.uniform(.1, 12, (2, 80, 2))
    offsets = rng.uniform(-5, 5, (80, 2))
    upper = probe.nearest_axis_iou(a, b)
    values = probe.nearest_axis_iou(a, b, offsets)
    assert np.all(values <= upper + 1e-12)
    np.testing.assert_allclose(values, probe.nearest_axis_iou(b, a, offsets))


def test_legacy_quality_blind_to_prediction_size_z_and_yaw():
    target = np.asarray([[20., 0., -1., 2., 4., 2., 0.]])
    prediction = target.copy()
    prediction[:, 2] += 100
    prediction[:, 3:6] *= 2
    prediction[:, 6] += 1
    assert probe.legacy_quality(prediction, target)[0] == 1


def test_large_anchor_can_fail_minimum_even_with_perfect_centre():
    upper = probe.nearest_axis_iou([2.66, 10.76], [2., 4.])
    assert upper < .35


def test_swapping_xy_and_quarter_turn_preserves_nearest_footprint():
    original = probe.nearest_bev_wh(np.asarray([1.84, 4.56]), np.pi / 2)
    corrected = probe.nearest_bev_wh(np.asarray([4.56, 1.84]), 0.)
    np.testing.assert_allclose(original, corrected)
