"""CPU tests for dense-head eligibility calculations, not AP tests."""
import importlib.util
import os
from pathlib import Path
import subprocess
import sys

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
    # This is an equivalence only.  The legacy-convention probe shows the
    # source sizes already follow GT tensor order, so swapping is not a fix.
    original = probe.nearest_bev_wh(np.asarray([1.84, 4.56]), np.pi / 2)
    swapped = probe.nearest_bev_wh(np.asarray([4.56, 1.84]), 0.)
    np.testing.assert_allclose(original, swapped)


def test_probe_uses_training_old_box_convention():
    """The probe must match TJ4DDataset.get_ann_info in a fresh process."""
    root = Path(__file__).resolve().parents[1]
    probe_path = root / 'tools' / 'probe_dense_head_contract.py'
    script = f"""
import numpy as np
import runpy

probe = runpy.run_path({str(probe_path)!r}, run_name='probe_contract')
import training_old_version
assert training_old_version.get_old_version() is True
from mmdet3d.core.bbox.structures import box_3d_mode
assert box_3d_mode.TRAINING_OLD_VERSION is True
from mmdet3d.core.bbox import Box3DMode
from mmdet3d.datasets.TJ4D_dataset import TJ4DDataset

rect = np.eye(4, dtype=np.float32)
transform = np.eye(4, dtype=np.float32)
annos = dict(
    name=np.array(['Car']),
    location=np.array([[10., 0., 30.]], dtype=np.float32),
    dimensions=np.array([[4., 2., 1.5]], dtype=np.float32),
    rotation_y=np.array([0.3], dtype=np.float32),
    bbox=np.array([[0., 0., 10., 10.]], dtype=np.float32),
)
info = dict(calib=dict(R0_rect=rect, Tr_velo_to_cam=transform), annos=annos)
dataset = TJ4DDataset.__new__(TJ4DDataset)
dataset.data_infos = [info]
dataset.box_mode_3d = Box3DMode.LIDAR
dataset.CLASSES = ['Car']
dataset_gt = dataset.get_ann_info(0)['gt_bboxes_3d'].tensor.numpy()
camera_boxes = np.concatenate(
    [annos['location'], annos['dimensions'], annos['rotation_y'][:, None]],
    axis=1)
probe_gt = probe['camera_boxes_to_lidar'](camera_boxes, rect, transform)
np.testing.assert_allclose(probe_gt, dataset_gt, rtol=0, atol=1e-6)
np.testing.assert_allclose(dataset_gt[0, 3:6], [1.5, 4., 2.], atol=1e-6)
"""
    env = os.environ.copy()
    env['PYTHONPATH'] = os.pathsep.join(
        [str(root), env.get('PYTHONPATH', '')]).rstrip(os.pathsep)
    subprocess.run(
        [sys.executable, '-c', script], cwd=root, env=env,
        check=True, capture_output=True, text=True)
