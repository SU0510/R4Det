"""Regression tests for data-flow contracts violated by historical bugs."""

from pathlib import Path
import importlib
import inspect
import math
import os
import subprocess
import sys
import textwrap
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Box3DMode snapshots this flag at import time.  Pin the whole contract suite
# to the same legacy branch used by every training entrypoint so test order
# cannot silently change point/box rotation semantics.
import training_old_version
training_old_version.use_old_version()

import mmdet3d.datasets.pipelines.BEVAug3D as bev_module
from mmdet3d.core.bbox import (
    Box3DMode, CameraInstance3DBoxes, LiDARInstance3DBoxes)
from mmdet3d.core.points import LiDARPoints

depth_module = importlib.import_module(
    'mmdet3d.models.img2bev.forward_projection.GeometryDepth_Net')
GeometryDepth_Net = depth_module.GeometryDepth_Net


def _expected_bev_transform(points, angle, translation, scale, flip_x, flip_y):
    """Apply R -> T -> S -> F in the same order as the pipeline."""
    cos, sin = np.cos(angle), np.sin(angle)
    rotation = np.array([[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]])
    transformed = (rotation @ points.T).T
    transformed = (transformed + translation) * scale
    if flip_x:
        transformed[:, 0] *= -1.0
    if flip_y:
        transformed[:, 1] *= -1.0
    return transformed


@pytest.mark.parametrize('flip_x,flip_y', [(False, False), (True, False), (False, True)])
def test_bev_aug_points_boxes_and_projection_share_one_transform(
        monkeypatch, flip_x, flip_y):
    angle, scale = 0.3, 1.2
    translation = np.array([1.0, -0.5, 0.25], dtype=np.float32)
    monkeypatch.setattr(
        bev_module.np.random, 'normal',
        lambda scale, size: translation.copy())

    original_center = np.array([[6.0, 2.0, 0.4]], dtype=np.float32)
    points = LiDARPoints(torch.from_numpy(original_center.copy()))
    boxes = LiDARInstance3DBoxes(
        torch.tensor([[6.0, 2.0, 0.4, 2.0, 4.0, 1.6, 0.2]]),
        box_dim=7, origin=(0.5, 0.5, 0))
    transform = bev_module.GlobalRotScaleTransFlipAll(
        dict(
            rot_range=(angle, angle),
            scale_ratio_range=(scale, scale),
            translation_std=(1.0, 1.0, 1.0),
            flip_dx_ratio=float(flip_x),
            flip_dy_ratio=float(flip_y),
        ), is_train=True)

    results = transform({'points': points, 'gt_bboxes_3d': boxes})
    from mmdet3d.core.bbox.structures import box_3d_mode
    # Legacy LiDAR boxes rotate row-vector points with p @ R(+angle), which is
    # the column-vector map R(-angle) @ p.  The current branch uses +angle.
    effective_angle = (
        -angle if box_3d_mode.TRAINING_OLD_VERSION else angle)
    expected = _expected_bev_transform(
        original_center.astype(np.float64), effective_angle, translation,
        scale, flip_x, flip_y)

    assert np.allclose(results['points'].tensor[0, :3].numpy(), expected[0], atol=1e-5)
    assert np.allclose(results['gt_bboxes_3d'].tensor[0, :3].numpy(), expected[0], atol=1e-5)

    homogeneous = np.concatenate([original_center.T, np.ones((1, 1))], axis=0)
    assert np.allclose(
        results['lidar_aug_matrix'] @ homogeneous,
        np.concatenate([expected.T, np.ones((1, 1))], axis=0),
        atol=1e-5)

    # The inverse BEV transform in final_lidar2img must recover exactly the
    # original camera projection after the same points have been augmented.
    lidar2cam = np.array([
        [0.0, -1.0, 0.0, 0.2],
        [0.0, 0.0, -1.0, 1.5],
        [1.0, 0.0, 0.0, -0.5],
        [0.0, 0.0, 0.0, 1.0],
    ])
    cam2img = np.array([
        [700.0, 0.0, 320.0, 0.0],
        [0.0, 700.0, 240.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ])
    original_h = np.concatenate([original_center.T, np.ones((1, 1))], axis=0)
    augmented_h = np.concatenate([expected.T, np.ones((1, 1))], axis=0)
    final_lidar2img = cam2img @ lidar2cam @ np.linalg.inv(
        results['lidar_aug_matrix'])
    original_projection = cam2img @ lidar2cam @ original_h
    augmented_projection = final_lidar2img @ augmented_h
    assert np.allclose(
        original_projection[:2] / original_projection[2],
        augmented_projection[:2] / augmented_projection[2],
        atol=1e-5)


def test_motion_aligned_rssm_initializes_as_identity_alignment():
    from mmdet3d.models.fusion_layers.rssm_fusion import (
        MotionAlignedRSSMFusion)

    channels = 4
    kernel_size = 3
    deform_groups = 1
    fusion = MotionAlignedRSSMFusion(
        in_channels=channels,
        out_channels=channels,
        latent_dim=channels,
        hidden_dim=8,
        action_dim=0,
        align_kernel_size=kernel_size,
        align_deform_groups=deform_groups,
    )
    fusion.eval()

    offset_channels = 2 * deform_groups * kernel_size * kernel_size
    centre = kernel_size // 2
    for prefix in ('align_h_', 'align_z_'):
        offset_mask = getattr(fusion, f'{prefix}offset_mask')
        deform_conv = getattr(fusion, f'{prefix}deform_conv')
        assert torch.count_nonzero(offset_mask.weight) == 0
        assert torch.count_nonzero(
            offset_mask.bias[:offset_channels]) == 0
        assert torch.count_nonzero(
            offset_mask.bias[offset_channels:]) == 0

        expected_weight = torch.zeros_like(deform_conv.weight)
        for channel in range(channels):
            expected_weight[channel, channel, centre, centre] = 2.0
        assert torch.equal(deform_conv.weight, expected_weight)

    state = torch.randn(2, channels, 7, 9, requires_grad=True)
    feat = torch.randn(2, channels, 7, 9)
    with torch.no_grad():
        aligned_h = fusion._deform_align(
            state, feat, fusion.align_h_offset_mask,
            fusion.align_h_deform_conv)
        aligned_z = fusion._deform_align(
            state, feat, fusion.align_z_offset_mask,
            fusion.align_z_deform_conv)

    assert torch.allclose(aligned_h[:, :, 1:-1, 1:-1],
                          state[:, :, 1:-1, 1:-1], atol=1e-5)
    assert torch.allclose(aligned_z[:, :, 1:-1, 1:-1],
                          state[:, :, 1:-1, 1:-1], atol=1e-5)

    # sigmoid(0) has a non-zero derivative.  Check the actual modulated
    # deformable path, not just the raw bias, so a saturated mask regresses.
    fusion.zero_grad()
    aligned_h_grad = fusion._deform_align(
        state, feat, fusion.align_h_offset_mask,
        fusion.align_h_deform_conv)
    aligned_h_grad[:, :, 1:-1, 1:-1].square().mean().backward()
    mask_grad = fusion.align_h_offset_mask.bias.grad[offset_channels:]
    assert mask_grad is not None
    assert torch.count_nonzero(mask_grad) > 0


def test_legacy_bev_transform_matches_points_and_boxes_only():
    """The old Box3D branch must expose the same projection matrix contract."""
    script = textwrap.dedent(r"""
        import numpy as np
        import torch

        import training_old_version
        training_old_version.use_old_version()

        import mmdet3d.datasets.pipelines.BEVAug3D as bev_module
        from mmdet3d.core.bbox import LiDARInstance3DBoxes
        from mmdet3d.core.points import LiDARPoints

        angle, scale = 0.3, 1.2
        translation = np.array([1.0, -0.5, 0.25], dtype=np.float32)
        bev_module.np.random.normal = (
            lambda scale, size: translation.copy())
        bev_module.np.random.rand = lambda: 0.25

        def make_transform():
            return bev_module.GlobalRotScaleTransFlipAll(dict(
                rot_range=(angle, angle),
                scale_ratio_range=(scale, scale),
                translation_std=(1.0, 1.0, 1.0),
                flip_dx_ratio=1.0,
                flip_dy_ratio=1.0,
            ), is_train=True)

        original = np.array([[6.0, 2.0, 0.4]], dtype=np.float32)
        homogeneous = np.concatenate(
            [original.T, np.ones((1, 1))], axis=0)

        for include_points in (True, False):
            points = LiDARPoints(torch.from_numpy(original.copy()))
            boxes = LiDARInstance3DBoxes(
                torch.tensor([[6.0, 2.0, 0.4, 2.0, 4.0, 1.6, 0.2]]),
                box_dim=7, origin=(0.5, 0.5, 0))
            data = {'gt_bboxes_3d': boxes}
            if include_points:
                data['points'] = points
            out = make_transform()(data)
            box_center = out['gt_bboxes_3d'].tensor[0, :3].numpy()
            projected = (out['lidar_aug_matrix'] @ homogeneous)[:3, 0]
            assert np.allclose(projected, box_center, atol=1e-5)
            if include_points:
                point = out['points'].tensor[0, :3].numpy()
                assert np.allclose(point, box_center, atol=1e-5)
        print('legacy bev transform ok')
    """)
    result = subprocess.run(
        [sys.executable, '-c', script], cwd=ROOT, text=True,
        capture_output=True, env=os.environ.copy())
    assert result.returncode == 0, result.stderr[-4000:]
    assert 'legacy bev transform ok' in result.stdout


class _CaptureRelativeLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.masks = []
        self.gts = []

    def forward(self, pred_depth, gt_depth, sampling_mask, num_samples):
        self.masks.append(sampling_mask.detach().clone())
        self.gts.append(gt_depth.detach().clone())
        return pred_depth.sum() * 0.0


def _bare_depth_net():
    net = GeometryDepth_Net.__new__(GeometryDepth_Net)
    nn.Module.__init__(net)
    return net


def test_relative_depth_global_branch_excludes_dilated_foreground(monkeypatch):
    net = _bare_depth_net()
    net.loss_depth_type = 'kld'
    net.loss_prob_weight = 1.0
    net.loss_abs_weight = 0.0
    net.loss_sam2_weight = 0.0
    net.relative_loss_weight = 1.0
    net.cam_depth_range = (1.0, 80.0, 1.0)
    net.downsample = 2
    net.relative_loss = _CaptureRelativeLoss()

    monkeypatch.setattr(
        GeometryDepth_Net, 'get_klv_depth_loss',
        lambda self, depth_labels, depth_preds, rangeview_logit:
        depth_preds.sum() * 0.0)
    monkeypatch.setattr(
        depth_module, 'get_downsample_depths_torch',
        lambda depth_labels, down, processing: torch.ones(
            (1, 1, 4, 4), dtype=depth_labels.dtype))

    depth_labels = torch.ones((1, 1, 8, 8))
    depth_preds = torch.ones((1, 4, 4, 4))
    precise_depth = torch.ones((1, 1, 4, 4))
    my_gt_depth = torch.ones((1, 4, 4))
    segmentation = np.zeros((8, 8), dtype=np.bool_)
    segmentation[1, 1] = True

    losses = net.get_depth_loss(
        depth_labels, depth_preds, precise_depth,
        rangeview_logit=torch.ones((1, 1, 4, 4)),
        my_gt_depth=my_gt_depth,
        img_metas=[{'sample_idx': 0, 'segmentation': segmentation}])

    edge_mask, global_mask = net.relative_loss.masks
    foreground = torch.zeros((1, 4, 4), dtype=torch.bool)
    foreground[0, 0, 0] = True
    dilated = torch.nn.functional.max_pool2d(
        foreground[:, None].float(), kernel_size=5, stride=1, padding=2
    ).squeeze(1).bool()
    base = my_gt_depth.bool()
    assert torch.equal(edge_mask, dilated & base)
    assert torch.equal(global_mask, ~dilated & base)
    assert not torch.equal(global_mask, base)
    assert 'loss_depth_relative' in losses


def test_relative_depth_uses_bin_support_and_preserves_targets(monkeypatch):
    net = _bare_depth_net()
    net.loss_depth_type = 'kld'
    net.loss_prob_weight = 1.0
    net.loss_abs_weight = 0.0
    net.loss_sam2_weight = 0.0
    net.relative_loss_weight = 1.0
    net.cam_depth_range = (1.0, 73.0, 1.0)
    net.downsample = 2
    net.relative_loss = _CaptureRelativeLoss()

    monkeypatch.setattr(
        GeometryDepth_Net, 'get_klv_depth_loss',
        lambda self, depth_labels, depth_preds, rangeview_logit:
        depth_preds.sum() * 0.0)
    monkeypatch.setattr(
        depth_module, 'get_downsample_depths_torch',
        lambda depth_labels, down, processing: torch.ones(
            (1, 1, 4, 4), dtype=depth_labels.dtype))

    depth_labels = torch.ones((1, 1, 8, 8))
    depth_preds = torch.ones((1, 4, 4, 4))
    precise_depth = torch.ones((1, 1, 4, 4))
    my_gt_depth = torch.tensor([[
        [0.49, 0.50, 0.51, 1.00],
        [2.00, 3.00, 4.00, 5.00],
        [6.00, 7.00, 8.00, 9.00],
        [65.0, 69.12, 72.50, 72.51],
    ]])

    net.get_depth_loss(
        depth_labels, depth_preds, precise_depth,
        rangeview_logit=torch.ones((1, 1, 4, 4)),
        my_gt_depth=my_gt_depth,
        img_metas=[{
            'sample_idx': 0,
            'segmentation': np.zeros((8, 8), dtype=np.bool_),
        }])

    expected_mask = depth_module._depth_bin_support_mask(
        my_gt_depth, net.cam_depth_range)
    edge_mask, global_mask = net.relative_loss.masks
    assert not edge_mask.any()
    assert torch.equal(global_mask, expected_mask)
    assert global_mask[0, 3, 0]
    assert global_mask[0, 3, 2]
    assert not global_mask[0, 0, 0]
    assert not global_mask[0, 3, 3]
    assert torch.equal(net.relative_loss.gts[0], my_gt_depth)
    assert torch.equal(net.relative_loss.gts[1], my_gt_depth)


def test_bce_depth_loss_call_signature_matches_implementation(monkeypatch):
    net = _bare_depth_net()
    net.D = 2
    labels = torch.tensor([
        [1.0, 0.0],
        [1.0, 0.0],
        [0.0, 1.0],
        [0.0, 0.0],
    ])
    monkeypatch.setattr(
        GeometryDepth_Net, 'get_downsampled_gt_depth',
        lambda self, depths: (depths, labels))

    prediction = torch.full((1, 2, 2, 2), 0.25, requires_grad=True)
    loss = net.get_bce_depth_loss(
        torch.ones((1, 1, 2, 2)), prediction, rangeview_logit=None)
    assert loss.ndim == 0
    assert torch.isfinite(loss)


def test_image_crop_filters_masks_with_boxes_and_labels():
    from mmdet3d.datasets.pipelines.ImageAug3D2 import ImageAug3D2
    from mmdet3d.datasets.structures.mask import BitmapMasks

    transform = ImageAug3D2(dict(
        final_dim=(100, 100),
        final_dim_test=(100, 100),
        resize_lim=(1.0, 1.0),
        bot_pct_lim=(0.0, 0.0),
        top_pct_lim=(0.0, 0.0),
        rot_lim=(0.0, 0.0),
        rand_flip=False,
    ), is_train=False)

    masks = np.zeros((3, 100, 100), dtype=np.uint8)
    masks[0, 0, 0] = 1
    masks[1, 20, 20] = 2
    masks[2, 90, 90] = 3
    boxes_3d = LiDARInstance3DBoxes(torch.tensor([
        [5.0, 5.0, 0.5, 2.0, 4.0, 1.5, 0.0],
        [20.0, 20.0, 0.5, 2.0, 4.0, 1.5, 0.0],
        [50.0, 50.0, 0.5, 2.0, 4.0, 1.5, 0.0],
    ]), box_dim=7)
    results = dict(
        gt_bboxes=np.array([
            [0.0, 0.0, 5.0, 5.0],
            [20.0, 20.0, 30.0, 30.0],
            [110.0, 110.0, 120.0, 120.0],
        ], dtype=np.float32),
        gt_labels=np.array([0, 1, 2], dtype=np.int64),
        gt_bboxes_3d=boxes_3d,
        gt_labels_3d=np.array([0, 1, 2], dtype=np.int64),
        gt_masks=BitmapMasks(masks, 100, 100),
        centers_2d=np.array([[1, 1], [25, 25], [99, 99]], dtype=np.float32),
        depths=np.array([10.0, 20.0, 30.0], dtype=np.float32),
    )

    out = transform.gt_bboxes_transform(
        results, img=None, resize=1.0, resize_dims=(100, 100),
        crop=(10, 10, 110, 110), flip=False, rotate=0.0)

    assert out['gt_labels'].tolist() == [1]
    assert out['gt_labels_3d'].tolist() == [1]
    assert out['gt_bboxes_3d'].tensor.shape[0] == 1
    assert out['gt_masks'].masks.shape[0] == 1
    assert out['gt_masks'].masks[0, 20, 20] == 2
    assert out['centers_2d'].shape[0] == 1
    assert out['depths'].tolist() == [20.0]


def test_generate_bev_from_boxes_without_visualization_side_effects():
    from mmdet3d.datasets.pipelines.loading_custom import GenerateBevFromBoxes

    transform = GenerateBevFromBoxes(
        box_key='derived_2d_boxes',
        point_cloud_range=[0, 0, 0, 20, 20, 4],
        grid_size=[20, 20, 1],
        class_sizes={'Car': [4.0, 2.0]},
        depth_heuristic={'y_max': 100.0, 'd_min': 2.0, 'd_max': 20.0},
        save_vis=False,
    )
    out = transform(dict(
        derived_2d_boxes=np.array([[5.0, 5.0, 15.0, 15.0]], dtype=np.float32),
        gt_labels=np.array([0], dtype=np.int64),
        gt_names=np.array(['Car']),
        cam2img=np.eye(4, dtype=np.float32),
        lidar2cam=np.eye(4, dtype=np.float32),
        sample_idx=0,
    ))
    assert out['bev_semantic_mask'].shape == (20, 20)
    assert out['bev_semantic_mask'].any()


def test_vlsam_matching_is_thresholded_and_one_to_one():
    from mmdet3d.datasets.pipelines import loading_custom

    matcher = loading_custom._match_official_to_vlsam
    official = np.array([[0, 0, 10, 10], [0, 0, 10, 10]], dtype=np.float32)
    labels = np.array([0, 0], dtype=np.int64)
    candidate = np.array([[0, 0, 10, 10]], dtype=np.float32)
    candidate_labels = np.array([0], dtype=np.int64)
    matches, ious = matcher(official, labels, candidate, candidate_labels, 0.5)
    assert matches.tolist() == [0, -1]
    assert ious.tolist() == pytest.approx([1.0, 0.0])

    low_overlap = np.array([[8, 0, 18, 10]], dtype=np.float32)
    matches, ious = matcher(
        official[:1], labels[:1], low_overlap, candidate_labels, 0.5)
    assert matches.tolist() == [-1]
    assert ious.tolist() == pytest.approx([0.0])


def test_vod_vlsam_unmatched_gt_gets_zero_mask_without_side_effect(
        monkeypatch, tmp_path):
    import json
    import cv2
    from mmdet3d.datasets.pipelines.loading_custom import LoadVLSAMAnnotationsvod

    ann_root = tmp_path / 'annotations'
    mask_root = tmp_path / 'masks'
    ann_root.mkdir()
    mask_root.mkdir()
    mask = np.zeros((40, 40), dtype=np.uint8)
    mask[0:10, 0:10] = 255
    assert cv2.imwrite(str(mask_root / 'mask.png'), mask)
    with open(ann_root / 'sample.json', 'w') as handle:
        json.dump([dict(class_name='Car', mask_path='mask.png')], handle)

    loader = LoadVLSAMAnnotationsvod(
        ann_root_path=str(ann_root), mask_root_path=str(mask_root),
        iou_threshold=0.5, save_vis=False)
    out = loader(dict(
        gt_bboxes=np.array([[50, 50, 60, 60]], dtype=np.float32),
        gt_labels=np.array([2], dtype=np.int64),
        img_shape=(60, 60, 3),
        filename='sample.png',
    ))

    assert out['gt_masks'].masks.shape == (1, 60, 60)
    assert not out['gt_masks'].masks.any()
    assert out['vlsam_match_debug']['matched_indices'].tolist() == [-1]


def test_fcn_mask_loss_ignores_unmatched_zero_masks():
    from mmdet3d.models.roi_heads.mask_heads.fcn_mask_head import FCNMaskHead

    head = FCNMaskHead(
        num_classes=2, num_convs=0, in_channels=2, conv_out_channels=2,
        roi_feat_size=2).eval()
    torch.manual_seed(0)
    mask_pred = torch.randn(2, 2, 2, 2)
    mask_targets = torch.zeros(2, 2, 2)
    mask_targets[0, 0, 0] = 1.0
    labels = torch.tensor([0, 0])

    filtered = head.loss(mask_pred, mask_targets, labels)['loss_mask']
    valid_only = head.loss(
        mask_pred[:1], mask_targets[:1], labels[:1])['loss_mask']
    assert torch.allclose(filtered, valid_only, atol=0, rtol=0)

    differentiable = mask_pred.clone().requires_grad_(True)
    ignored = head.loss(
        differentiable, torch.zeros_like(mask_targets), labels)['loss_mask']
    assert float(ignored) == 0.0
    ignored.backward()
    assert torch.equal(differentiable.grad, torch.zeros_like(mask_pred))


def test_vod_vlsam_empty_gt_keeps_single_mask_field():
    from mmdet3d.datasets.pipelines.loading_custom import LoadVLSAMAnnotationsvod

    out = dict(
        gt_bboxes=np.zeros((0, 4), dtype=np.float32),
        gt_labels=np.zeros((0,), dtype=np.int64),
        img_shape=(20, 20, 3),
        mask_fields=['gt_masks'],
    )
    loader = LoadVLSAMAnnotationsvod(save_vis=False)
    loader(out)
    assert out['mask_fields'] == ['gt_masks']


def test_invalid_3d_labels_filter_python_list_fields_aligned():
    from mmdet3d.datasets.pipelines.loading import LoadAnnotations3D

    loader = LoadAnnotations3D(
        with_bbox_3d=True, with_label_3d=True, with_attr_label=True)
    boxes = torch.arange(21, dtype=torch.float32).view(3, 7)
    results = {
        'ann_info': {
            'gt_bboxes_3d': boxes,
            'gt_labels_3d': np.array([0, -1, 1], dtype=np.int64),
            'attr_labels': ['keep-0', 'drop', 'keep-1'],
        },
        'bbox3d_fields': [],
    }
    out = loader(results)
    assert out['gt_labels_3d'].tolist() == [0, 1]
    assert out['gt_bboxes_3d'].tolist() == boxes[[0, 2]].tolist()
    assert out['attr_labels'] == ['keep-0', 'keep-1']


def test_igdr_always_treats_roi_values_as_logits():
    r4det_module = importlib.import_module('mmdet3d.models.detectors.R4Det')
    logits = torch.tensor([-1.0, 0.2, 1.0])
    assert torch.equal(
        r4det_module._binarize_mask_logits(logits),
        logits.sigmoid() > 0.5)


def test_rangeview_minmax_preserves_constant_samples_and_is_finite():
    r4det_module = importlib.import_module('mmdet3d.models.detectors.R4Det')
    constant = torch.full((2, 3, 4, 4), 0.7)
    out = r4det_module._per_sample_minmax_or_identity(constant)
    assert torch.isfinite(out).all()
    assert torch.equal(out, constant)

    varied = torch.arange(2 * 3 * 4 * 4, dtype=torch.float32).reshape(2, 3, 4, 4)
    varied_out = r4det_module._per_sample_minmax_or_identity(varied)
    assert varied_out.min().item() == pytest.approx(0.0)
    assert varied_out.max().item() == pytest.approx(1.0)


def test_img_roi_results_support_bbox_only_and_mask_heads():
    r4det_module = importlib.import_module('mmdet3d.models.detectors.R4Det')
    bbox_only = ['bbox-0', 'bbox-1']
    assert r4det_module._img_roi_bbox_results(
        bbox_only, with_mask=False) == bbox_only

    masked = [('bbox-0', 'mask-0'), ('bbox-1', 'mask-1')]
    assert r4det_module._img_roi_bbox_results(
        masked, with_mask=True) == ['bbox-0', 'bbox-1']


def test_hard_mask_downsample_is_area_aligned():
    r4det_module = importlib.import_module('mmdet3d.models.detectors.R4Det')
    mask = torch.zeros((1, 1, 8, 16))
    mask[0, 0, 0, 0] = 1.0
    mask[0, 0, 7, 15] = 1.0

    downsampled = r4det_module._downsample_binary_mask(mask, (1, 2))

    expected = torch.tensor([[[[1.0 / 64.0, 1.0 / 64.0]]]])
    assert torch.allclose(downsampled, expected)
    assert downsampled.sum() == pytest.approx(mask.sum() / 64.0)


def _bare_r4det(seq_len=3):
    r4det_module = importlib.import_module('mmdet3d.models.detectors.R4Det')
    model = r4det_module.R4Det.__new__(r4det_module.R4Det)
    model.seq_len = seq_len
    return model


def test_simple_test_requires_paired_gt_boxes_and_labels():
    model = _bare_r4det()
    with pytest.raises(ValueError, match='gt_bboxes_3d.*gt_labels_3d'):
        model.simple_test([], [], gt_bboxes_3d=[])
    with pytest.raises(ValueError, match='gt_bboxes and gt_labels'):
        model.simple_test([], [], gt_bboxes=[])


def test_simple_test_validates_gt_outer_and_sequence_layout():
    model = _bare_r4det(seq_len=3)
    boxes = LiDARInstance3DBoxes(torch.empty((0, 7)))
    labels = torch.empty((0,), dtype=torch.long)
    metas = [[{'is_prev_frame_valid': True} for _ in range(3)]
             for _ in range(2)]
    points = [[None, None, None] for _ in range(2)]

    with pytest.raises(ValueError, match='one item per image'):
        model.simple_test(
            points, metas,
            gt_bboxes_3d=[[boxes, boxes, boxes]],
            gt_labels_3d=[[labels, labels, labels]])
    with pytest.raises(ValueError, match='seq_len=3'):
        model.simple_test(
            points, metas,
            gt_bboxes_3d=[[boxes, boxes] for _ in range(2)],
            gt_labels_3d=[[labels, labels] for _ in range(2)])


def test_simple_test_rejects_gt_box_label_count_mismatch():
    model = _bare_r4det(seq_len=3)
    box = LiDARInstance3DBoxes(torch.empty((0, 7)))
    empty_labels = torch.empty((0,), dtype=torch.long)
    one_label = torch.zeros((1,), dtype=torch.long)
    metas = [[{'is_prev_frame_valid': True} for _ in range(3)]
             for _ in range(2)]
    points = [[None, None, None] for _ in range(2)]
    boxes = [[box, box, box] for _ in range(2)]
    labels = [[empty_labels, empty_labels, empty_labels],
              [empty_labels, one_label, empty_labels]]

    with pytest.raises(ValueError, match='count mismatch.*image 1, frame 1'):
        model.simple_test(
            points, metas, gt_bboxes_3d=boxes, gt_labels_3d=labels)


def test_generate_bev_mask_uses_independent_hw_limits():
    r4det_module = importlib.import_module('mmdet3d.models.detectors.R4Det')
    model = r4det_module.R4Det.__new__(r4det_module.R4Det)
    model.bev_grid_shape = [10, 5]
    model.bev_cell_size = [1.0, 1.0]
    model.xbound = [0.0, 10.0, 1.0]
    model.ybound = [0.0, 5.0, 1.0]
    boxes = LiDARInstance3DBoxes(torch.tensor([
        [8.5, 2.5, 0.5, 2.0, 0.6, 1.5, 0.0],
    ]), box_dim=7)

    mask = model.generate_bev_mask([boxes], 1, torch.device('cpu'), 0.3)[0]
    assert mask.shape == (1, 10, 5)
    assert mask[0, 8, 2]


def test_depth_bin_support_matches_gaussian_and_one_hot_boundaries():
    values = torch.tensor([
        0.0, 0.499, 0.5, 0.999,
        1.0, 4.49, 4.5, 4.51,
    ])
    expected = torch.tensor([
        False, False, True, True,
        True, True, True, False,
    ])
    support = depth_module._depth_bin_support_mask(
        values, (1.0, 5.0, 1.0))
    assert torch.equal(support, expected)

    net = _bare_depth_net()
    net.D = 4
    net.downsample = 1
    net.data_config = {'final_dim': (2, 4), 'final_dim_test': (2, 4)}
    net.grid_config = {'dbound': [1.0, 5.0, 1.0]}
    _, one_hot = net.get_downsampled_gt_depth(
        values.view(1, 1, 2, 4))
    assert torch.equal(one_hot.sum(dim=-1) > 0, expected)
    assert torch.equal(
        one_hot[2], torch.tensor([1.0, 0.0, 0.0, 0.0]))
    assert torch.equal(
        one_hot[6], torch.tensor([0.0, 0.0, 0.0, 1.0]))


def test_kld_uses_the_same_depth_bin_support(monkeypatch):
    net = _bare_depth_net()
    net.D = 4
    net.downsample = 1
    net.cam_depth_range = (1.0, 5.0, 1.0)
    net.constant_std = 0.5
    net.use_radar_depth = False
    net.alpha = 0.0
    values = torch.tensor([
        0.499, 0.5, 4.5, 4.51,
        0.0, 1.0, 4.49, 0.0,
    ]).view(1, 2, 4)

    monkeypatch.setattr(
        depth_module, 'generate_guassian_depth_target',
        lambda *args, **kwargs: (
            torch.full((1, 2, 4, 4), 0.25), values))
    captured = {}

    def fake_kl_div(log_prob, target, reduction, log_target):
        captured['rows'] = log_prob.shape[0]
        return log_prob.sum() * 0

    monkeypatch.setattr(depth_module.F, 'kl_div', fake_kl_div)
    loss = net.get_klv_depth_loss(
        torch.zeros((1, 1, 2, 4)),
        torch.full((1, 4, 2, 4), 0.25, requires_grad=True),
        None)
    assert loss.ndim == 0
    assert captured['rows'] == 4


def test_empty_foreground_kld_is_finite_and_differentiable():
    net = _bare_depth_net()
    net.downsample = 2
    net.cam_depth_range = (1.0, 5.0, 1.0)
    net.constant_std = 0.5
    net.use_radar_depth = True
    net.alpha = 0.0
    labels = torch.zeros((1, 1, 4, 4))
    predictions = torch.rand((1, 4, 2, 2), requires_grad=True)
    loss = net.get_klv_depth_loss(labels, predictions, None)
    assert loss.ndim == 0
    assert float(loss) == 0.0
    loss.backward()
    assert predictions.grad is not None
    assert torch.isfinite(predictions.grad).all()


def test_tj4d_history_failure_invalidates_earlier_frames(monkeypatch):
    from mmdet3d.datasets.TJ4D_dataset import TJ4DDataset

    dataset = TJ4DDataset.__new__(TJ4DDataset)
    dataset.seq_len = 3
    dataset.test_mode = False
    dataset.data_infos = [
        {'image': {'image_idx': idx}} for idx in range(3)
    ]
    captures = {}

    def prepare(idx):
        return None if idx == 1 else {'sample_idx': idx}

    dataset.prepare_train_data = prepare
    dataset._rand_another = lambda idx: idx
    dataset._create_empty_frame_data = lambda current: {'empty': True}
    dataset._pack_final_data = (
        lambda frames, valid: captures.setdefault('valid', list(valid)))

    dataset[2]
    assert captures['valid'] == [False, False, True]


def test_mixed_validity_batch_norm_context_preserves_other_modes():
    r4det_module = importlib.import_module('mmdet3d.models.detectors.R4Det')
    model = nn.Sequential(nn.BatchNorm1d(2), nn.Dropout(0.5)).train()
    bn, dropout = model[0], model[1]
    running_mean = bn.running_mean.clone()
    running_var = bn.running_var.clone()

    with r4det_module._batch_norm_eval_if_mixed(
            model, torch.tensor([True, False])):
        assert not bn.training
        assert dropout.training
        model(torch.tensor([[1.0, 2.0], [10.0, 20.0]]))

    assert bn.training
    assert torch.equal(bn.running_mean, running_mean)
    assert torch.equal(bn.running_var, running_var)


@pytest.mark.parametrize('module_name,downsample_attr', [
    ('FFE', 'downsample'),
    ('FFD', 'Up_to_2'),
    ('FFD_final', 'Up_to_2'),
])
def test_mrf3net_shape_guard_checks_both_spatial_axes(
        module_name, downsample_attr):
    mrf_module = importlib.import_module('mmdet3d.models.necks.MRF3Net')

    class _StopAtResize(nn.Module):
        def forward(self, value):
            raise RuntimeError('resize-called')

    module = getattr(mrf_module, module_name).__new__(
        getattr(mrf_module, module_name))
    nn.Module.__init__(module)
    setattr(module, downsample_attr, _StopAtResize())
    low = torch.zeros((1, 1, 8, 8))
    high = torch.zeros((1, 1, 4, 8))
    with pytest.raises(RuntimeError, match='resize-called'):
        module(low, high)


def test_frpn_bev_mask_loss_rejects_equal_size_axis_swap():
    frpn_module = importlib.import_module(
        'mmdet3d.models.img2bev.forward_projection.BEV_FRPN')
    frpn = frpn_module.FRPN.__new__(frpn_module.FRPN)
    nn.Module.__init__(frpn)

    pred = torch.zeros((1, 1, 6, 4), requires_grad=True)
    target = torch.zeros((1, 1, 4, 6))
    with pytest.raises(ValueError, match='identical shapes'):
        frpn.get_bev_mask_loss(target, pred)


def test_mrf_range_view_loss_rejects_equal_size_axis_swap():
    mrf_module = importlib.import_module('mmdet3d.models.necks.MRF3Net')
    mrf = mrf_module.MRF3Net.__new__(mrf_module.MRF3Net)
    nn.Module.__init__(mrf)

    pred = torch.zeros((1, 1, 60, 80), requires_grad=True)
    box_mask = torch.zeros((1, 1, 80, 60))
    seg_mask = torch.zeros((1, 1, 60, 80))
    with pytest.raises(ValueError, match='identical shapes'):
        mrf.get_range_view_mask_loss(box_mask, seg_mask, pred)

    with pytest.raises(ValueError, match='identical shapes'):
        mrf.get_range_view_mask_loss(
            torch.zeros((1, 1, 60, 80)),
            torch.zeros((1, 1, 80, 60)),
            pred)


def test_rssm_kl_exposes_differentiable_per_sample_values():
    rssm_module = importlib.import_module(
        'mmdet3d.models.fusion_layers.rssm_fusion')
    model = rssm_module.BEVRSSMTemporalFusion.__new__(
        rssm_module.BEVRSSMTemporalFusion)
    nn.Module.__init__(model)
    model.min_std = 0.1
    model.min_logstd = math.log(0.1)
    model.free_nats = 0.0
    mu_q = torch.tensor([1.0, 2.0]).view(2, 1, 1, 1).requires_grad_()
    logstd_q = torch.zeros((2, 1, 1, 1), requires_grad=True)
    mu_p = torch.zeros((2, 1, 1, 1), requires_grad=True)
    logstd_p = torch.zeros((2, 1, 1, 1), requires_grad=True)

    kl, _ = model.kl_loss(mu_q, logstd_q, mu_p, logstd_p)

    per_sample = model._last_kl_per_sample
    assert per_sample.shape == (2,)
    assert per_sample[1] > per_sample[0]
    assert float(kl) == pytest.approx(float(per_sample.mean()))
    per_sample[0].backward()
    assert mu_q.grad[0] != 0 and mu_q.grad[1] == 0


def test_motion_aligned_rssm_exposes_effective_per_sample_history_loss():
    rssm_module = importlib.import_module(
        'mmdet3d.models.fusion_layers.rssm_fusion')
    model = rssm_module.MotionAlignedRSSMFusion(
        in_channels=4, out_channels=4, latent_dim=2, hidden_dim=8,
        action_dim=0, kl_scale=0.25, norm_cfg=None,
        act_cfg=dict(type='ReLU')).eval()

    with torch.no_grad():
        output = model(torch.randn(2, 4, 5, 6), deterministic=True)

    per_sample = model._last_latent_loss_per_sample
    assert per_sample.shape == (2,)
    assert float(output[2]) == pytest.approx(float(per_sample.mean()))


def test_balanced_predictive_loss_ignores_invalid_prediction_samples():
    rssm_module = importlib.import_module(
        'mmdet3d.models.fusion_layers.rssm_fusion')
    model = rssm_module.BalancedPredictiveRSSMFusion(
        in_channels=4, out_channels=4, latent_dim=2, hidden_dim=8,
        action_dim=0, kl_scale=0.0, pred_weight=1.0, norm_cfg=None,
        act_cfg=dict(type='ReLU')).train()

    first = torch.randn(2, 4, 5, 6)
    model(first, deterministic=True,
          sample_valid=torch.tensor([True, False]))

    # Zero predictor: make the expected loss easy to compute independently,
    # and mark both previous frames valid. The current invalid sample must
    # still be excluded from the prediction loss.
    model._pred_buffer = torch.zeros_like(model._pred_buffer)
    model._pred_buffer_valid = torch.tensor([True, True])
    current = torch.randn(2, 4, 5, 6)
    current_valid = torch.tensor([True, False])
    output = model(current, deterministic=True,
                   sample_valid=current_valid)

    with torch.no_grad():
        current_encoding = model.encoder(current)
        expected = torch.nn.functional.smooth_l1_loss(
            torch.zeros_like(current_encoding[0]),
            current_encoding[0].detach())
    assert float(output[2]) == pytest.approx(float(expected), rel=1e-5)
    assert float(model._last_latent_loss_per_sample[1]) == 0.0
    assert torch.equal(model._pred_buffer_valid, current_valid)

    model._pred_buffer_valid = torch.tensor([True, True])
    model.reset_for_samples(torch.tensor([False, True]))
    assert torch.equal(
        model._pred_buffer_valid, torch.tensor([True, False]))


def test_balanced_predictive_diagnostics_use_only_valid_samples():
    rssm_module = importlib.import_module(
        'mmdet3d.models.fusion_layers.rssm_fusion')
    model = rssm_module.BalancedPredictiveRSSMFusion(
        in_channels=4, out_channels=4, latent_dim=2, hidden_dim=8,
        action_dim=0, kl_scale=1.0, pred_weight=0.0,
        beta_dyn=1.0, beta_rep=0.1, free_nats_per_cell=1.0,
        norm_cfg=None, act_cfg=dict(type='ReLU'))

    def inputs(invalid_shift):
        mu_q = torch.zeros(2, 2, 3, 3)
        logstd_q = torch.zeros_like(mu_q)
        mu_p = torch.zeros_like(mu_q)
        logstd_p = torch.zeros_like(mu_q)
        mu_q[0].fill_(0.7)
        mu_p[0].fill_(-0.2)
        logstd_q[0].fill_(-0.3)
        logstd_p[0].fill_(-0.5)
        mu_q[1].fill_(invalid_shift)
        mu_p[1].fill_(-invalid_shift)
        logstd_q[1].fill_(invalid_shift * 0.25)
        logstd_p[1].fill_(-invalid_shift * 0.5)
        return mu_q, logstd_q, mu_p, logstd_p

    valid = torch.tensor([True, False])
    kl_a, stats_a = model.kl_loss(
        *inputs(0.0), sample_valid=valid)
    kl_b, stats_b = model.kl_loss(
        *inputs(100.0), sample_valid=valid)
    diagnostic_keys = (
        'stat_kl_raw_mean', 'stat_kl_effective_mean',
        'stat_clamped_ratio', 'stat_mu_diff_sq',
        'stat_posterior_std', 'stat_prior_std',
        'stat_kl_dyn_mean', 'stat_kl_rep_mean')
    for key in diagnostic_keys:
        assert torch.equal(stats_a[key], stats_b[key]), key
    assert torch.equal(kl_a, kl_b)

    kl_none, stats_none = model.kl_loss(
        *inputs(100.0), sample_valid=torch.tensor([False, False]))
    assert float(kl_none) == 0.0
    for key in diagnostic_keys:
        assert torch.isfinite(stats_none[key])
        assert float(stats_none[key]) == 0.0



def test_rssm_forward_kwargs_preserve_sample_validity_on_every_frame():
    r4det_module = importlib.import_module('mmdet3d.models.detectors.R4Det')
    valid = torch.tensor([True, False])
    points = [torch.zeros((1, 4))]
    fusion = SimpleNamespace(accepts_sample_valid=True)

    kwargs = r4det_module._rssm_forward_kwargs(points, valid, fusion)
    assert kwargs['sample_valid'] is valid

    # Legacy fusions keep their old call signature.
    assert r4det_module._rssm_forward_kwargs(
        points, valid, SimpleNamespace()) == {}

    # The two optional contracts compose rather than overwrite each other.
    fusion = SimpleNamespace(
        accepts_sample_valid=True, accepts_obs_valid=True)
    kwargs = r4det_module._rssm_forward_kwargs(points, valid, fusion)
    assert kwargs == {'obs_points': points, 'sample_valid': valid}


def test_masked_rssm_history_losses_ignore_invalid_placeholders():
    r4det_module = importlib.import_module('mmdet3d.models.detectors.R4Det')
    prediction = torch.tensor([
        [[[1.0]]],
        [[[100.0]]],
    ])
    target = torch.zeros_like(prediction)
    valid = torch.tensor([True, False])
    recon = r4det_module._masked_sample_mse(prediction, target, valid)
    kl = r4det_module._masked_sample_mean(
        torch.tensor([2.0, 1000.0]), valid)
    assert float(recon) == pytest.approx(1.0)
    assert float(kl) == pytest.approx(2.0)


def test_rssm_stats_are_averaged_with_the_same_frame_weights_as_losses():
    r4det_module = importlib.import_module('mmdet3d.models.detectors.R4Det')
    averaged = r4det_module._average_rssm_stats([
        {'stat_kl_scaled_mean': torch.tensor(1.0),
         'stat_pred_weighted_mean': torch.tensor(3.0)},
        {'stat_kl_scaled_mean': torch.tensor(5.0),
         'stat_pred_weighted_mean': torch.tensor(7.0)},
    ])
    assert float(averaged['stat_kl_scaled_mean']) == pytest.approx(3.0)
    assert float(averaged['stat_pred_weighted_mean']) == pytest.approx(5.0)
    with pytest.raises(ValueError, match='stats keys differ'):
        r4det_module._average_rssm_stats([
            {'stat_kl_scaled_mean': torch.tensor(1.0)},
            {'stat_pred_weighted_mean': torch.tensor(3.0)},
        ])


def test_latent_primary_history_uses_combined_loss_not_reconstruction():
    r4det_module = importlib.import_module('mmdet3d.models.detectors.R4Det')
    latent_loss = torch.tensor(3.0)
    reconstruction = torch.tensor(101.0)
    selected = r4det_module._make_rssm_history_loss(
        True, latent_loss, reconstruction, kl_loss=None)
    assert selected[0] is latent_loss
    assert selected[1] is None

    legacy = r4det_module._make_rssm_history_loss(
        False, None, reconstruction, kl_loss=torch.tensor(7.0))
    assert legacy[0] is reconstruction
    assert float(legacy[1]) == pytest.approx(7.0)


def test_balanced_predictive_mixed_validity_keeps_diagnostics_in_sync():
    rssm_module = importlib.import_module(
        'mmdet3d.models.fusion_layers.rssm_fusion')
    model = rssm_module.BalancedPredictiveRSSMFusion(
        in_channels=4, out_channels=4, latent_dim=2, hidden_dim=8,
        action_dim=0, kl_scale=0.7, pred_weight=1.0, norm_cfg=None,
        act_cfg=dict(type='ReLU')).train()
    valid = torch.tensor([True, False])
    first = torch.randn(2, 4, 5, 6)
    second = torch.randn(2, 4, 5, 6)
    model(first, deterministic=True, sample_valid=valid)
    output = model(second, deterministic=True, sample_valid=valid)
    _, _, combined, _, _, stats = output
    assert float(combined) == pytest.approx(
        float(stats['stat_kl_scaled_mean']
              + stats['stat_pred_weighted_mean']), rel=1e-6, abs=1e-6)
    assert float(combined) == pytest.approx(
        float(model._last_latent_loss_per_sample[valid].mean()),
        rel=1e-6, abs=1e-6)


def test_rssm_resets_state_when_spatial_shape_changes():
    rssm_module = importlib.import_module(
        'mmdet3d.models.fusion_layers.rssm_fusion')
    model = rssm_module.BEVRSSMTemporalFusion(
        in_channels=4, out_channels=4, hidden_dim=8, latent_dim=2,
        action_dim=0, norm_cfg=dict(type='BN'),
        act_cfg=dict(type='ReLU')).eval()

    with torch.no_grad():
        first = model(torch.randn(1, 4, 4, 4), deterministic=True)[0]
        second = model(torch.randn(1, 4, 8, 4), deterministic=True)[0]

    assert first.shape == (1, 4, 4, 4)
    assert second.shape == (1, 4, 8, 4)
    assert model.h_state.shape == (1, 4, 8, 4)
    assert model.z_state.shape == (1, 2, 8, 4)


def test_preprocessing_rejects_partially_present_optional_metadata():
    r4det_module = importlib.import_module('mmdet3d.models.detectors.R4Det')
    model = r4det_module.R4Det.__new__(r4det_module.R4Det)
    model.training = True
    with pytest.raises(KeyError, match='gt_depths'):
        model.preprocessing_information(
            [dict(gt_depths=np.zeros((2, 2), dtype=np.float32)), dict()],
            torch.device('cpu'))


def test_preprocessing_rejects_partially_present_eval_gt():
    r4det_module = importlib.import_module('mmdet3d.models.detectors.R4Det')
    model = r4det_module.R4Det.__new__(r4det_module.R4Det)
    model.training = False
    boxes = LiDARInstance3DBoxes(torch.zeros((0, 7)))
    labels = torch.empty((0,), dtype=torch.long)
    with pytest.raises(KeyError, match='gt_bboxes_3d'):
        model.preprocessing_information(
            [dict(gt_bboxes_3d=boxes, gt_labels_3d=labels), dict()],
            torch.device('cpu'))


@pytest.mark.parametrize('module_name,class_name', [
    ('mmdet3d.datasets.kitti_dataset', 'KittiDataset'),
    ('mmdet3d.datasets.vod_dataset', 'VoDDataset'),
    ('mmdet3d.datasets.TJ4D_dataset', 'TJ4DDataset'),
])
def test_dataset_export_preserves_full_heading(module_name, class_name):
    dataset_cls = getattr(importlib.import_module(module_name), class_name)
    original = CameraInstance3DBoxes(torch.tensor(
        [[5.0, 0.2, 10.0, 4.0, 2.0, 1.6, 0.7]]), box_dim=7)
    lidar = original.convert_to(Box3DMode.LIDAR, np.eye(4))
    original_lidar_yaw = lidar.tensor[0, 6].item()

    dataset = dataset_cls.__new__(dataset_cls)
    dataset.pcd_limit_range = [-100, -100, -100, 100, 100, 100]
    rect = np.eye(4, dtype=np.float32)
    info = {
        'image': {'image_idx': 1, 'image_shape': (1000, 1000)},
        'calib': {
            'R0_rect': rect,
            'Tr_velo_to_cam': rect.copy(),
            'P2': np.array([
                [700, 0, 500, 0],
                [0, 700, 500, 0],
                [0, 0, 1, 0],
                [0, 0, 0, 1],
            ], dtype=np.float32),
        },
    }
    result = dataset.convert_valid_bboxes({
        'boxes_3d': lidar.clone(),
        'scores_3d': torch.tensor([0.9]),
        'labels_3d': torch.tensor([0]),
    }, info)

    assert result['box3d_camera'].shape == (1, 7)
    assert result['box3d_lidar'].shape == (1, 7)
    camera_yaw_error = np.arctan2(
        np.sin(result['box3d_camera'][0, 6] - original.tensor[0, 6].item()),
        np.cos(result['box3d_camera'][0, 6] - original.tensor[0, 6].item()))
    lidar_yaw_error = np.arctan2(
        np.sin(result['box3d_lidar'][0, 6] - original_lidar_yaw),
        np.cos(result['box3d_lidar'][0, 6] - original_lidar_yaw))
    assert abs(camera_yaw_error) < 1e-5
    assert abs(lidar_yaw_error) < 1e-5
    assert np.allclose(
        result['box3d_camera'][0, :6], original.tensor[0, :6].numpy())


def test_igdr_camera_points_apply_the_bev_augmentation():
    r4det_module = importlib.import_module('mmdet3d.models.detectors.R4Det')
    lidar2cam = torch.tensor([
        [0.0, -1.0, 0.0, 1.0],
        [0.0, 0.0, -1.0, 2.0],
        [1.0, 0.0, 0.0, -0.5],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=torch.float32)
    lidar_aug = torch.tensor([
        [0.0, -1.0, 0.0, 3.0],
        [1.0, 0.0, 0.0, -2.0],
        [0.0, 0.0, 1.0, 0.5],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=torch.float32)
    points_cam = torch.tensor([0.2, 0.4, 8.0, 1.0])

    actual_matrix = r4det_module._camera_to_augmented_lidar_matrix(
        lidar2cam, lidar_aug)
    actual = actual_matrix @ points_cam
    expected = lidar_aug @ torch.linalg.inv(lidar2cam) @ points_cam
    assert torch.allclose(actual, expected)
    assert not torch.allclose(
        torch.linalg.inv(lidar2cam) @ points_cam, expected)


@pytest.mark.parametrize('use_softlabel', [False, True])
def test_gen2d_mask_clips_partially_visible_boxes(use_softlabel):
    from mmdet3d.datasets.pipelines.gen2DMask import gen2DMask

    transform = gen2DMask(use_softlabel=use_softlabel, is_train=True)
    out = transform(dict(
        img_shape=(10, 12),
        gt_bboxes=np.array([
            [-0.6, -1.2, 3.2, 3.4],
            [10.2, 7.8, 13.0, 10.6],
            [20.0, 20.0, 25.0, 25.0],
        ], dtype=np.float32),
        gt_labels=np.array([0, 1, 2], dtype=np.int64),
    ))
    mask = out['bbox_Mask']
    assert mask.shape == (10, 12)
    assert np.isfinite(mask).all()
    assert 0.0 <= mask.min() <= mask.max() <= 1.0
    if not use_softlabel:
        assert mask[:4, :4].all()
        assert mask[8:10, 10:12].all()
        assert mask.sum() == 22
        # A negative x1 used to wrap and paint the right-hand border.
        assert not mask[:4, 11].any()


def test_image_aug_rotation_reclips_aligned_annotations():
    from mmdet3d.datasets.pipelines.ImageAug3D2 import ImageAug3D2
    from mmdet3d.datasets.structures.mask import BitmapMasks

    transform = ImageAug3D2(dict(
        final_dim=(10, 10),
        final_dim_test=(10, 10),
        resize_lim=(1.0, 1.0),
        bot_pct_lim=(0.0, 0.0),
        top_pct_lim=(0.0, 0.0),
        rot_lim=(45.0, 45.0),
        rand_flip=False,
    ), is_train=False)
    masks = np.zeros((2, 10, 10), dtype=np.uint8)
    masks[0, 0, 0] = 1
    masks[1, 5, 5] = 2
    results = dict(
        gt_bboxes=np.array([
            [0.0, 4.0, 2.0, 6.0],
            [4.0, 4.0, 6.0, 6.0],
        ], dtype=np.float32),
        gt_labels=np.array([0, 1], dtype=np.int64),
        gt_bboxes_3d=LiDARInstance3DBoxes(torch.tensor([
            [5.0, 5.0, 0.5, 2.0, 4.0, 1.5, 0.0],
            [20.0, 20.0, 0.5, 2.0, 4.0, 1.5, 0.0],
        ]), box_dim=7),
        gt_labels_3d=np.array([0, 1], dtype=np.int64),
        gt_masks=BitmapMasks(masks, 10, 10),
        centers_2d=np.array([[1.0, 5.0], [5.0, 5.0]], dtype=np.float32),
        depths=np.array([10.0, 20.0], dtype=np.float32),
    )

    out = transform.gt_bboxes_transform(
        results, img=None, resize=1.0, resize_dims=(10, 10),
        crop=(0, 0, 10, 10), flip=False, rotate=45.0)

    boxes = out['gt_bboxes'].numpy()
    assert (boxes[:, [0, 2]] >= 0).all()
    assert (boxes[:, [0, 2]] <= 10).all()
    assert (boxes[:, [1, 3]] >= 0).all()
    assert (boxes[:, [1, 3]] <= 10).all()
    num_boxes = len(boxes)
    assert len(out['gt_labels']) == num_boxes
    assert len(out['gt_bboxes_3d']) == num_boxes
    assert len(out['gt_labels_3d']) == num_boxes
    assert len(out['gt_masks']) == num_boxes
    assert len(out['centers_2d']) == num_boxes
    assert len(out['depths']) == num_boxes


def test_empty_precise_depth_mask_is_finite_and_differentiable(monkeypatch):
    net = _bare_depth_net()
    net.loss_depth_type = 'bce'
    net.loss_prob_weight = 1.0
    net.loss_abs_weight = 1.0
    net.loss_sam2_weight = 0.0
    net.relative_loss_weight = 0.0
    net.cam_depth_range = (1.0, 5.0, 1.0)
    net.downsample = 1
    monkeypatch.setattr(
        GeometryDepth_Net, 'get_bce_depth_loss',
        lambda self, depth_labels, depth_preds, rangeview_logit:
        depth_preds.sum() * 0.0)
    monkeypatch.setattr(
        depth_module, 'get_downsample_depths_torch',
        lambda depth_labels, down, processing: torch.zeros_like(
            depth_labels))

    precise_depth = torch.ones(
        (1, 1, 2, 2), dtype=torch.float32, requires_grad=True)
    losses = net.get_depth_loss(
        depth_labels=torch.zeros((1, 1, 2, 2)),
        depth_preds=torch.zeros((1, 4, 2, 2), requires_grad=True),
        precise_depth=precise_depth,
        rangeview_logit=None,
        img_metas=[{'sample_idx': 0}])

    assert all(torch.isfinite(value).all() for value in losses.values())
    losses['depth_loss_abs'].backward()
    assert precise_depth.grad is not None
    assert torch.equal(precise_depth.grad, torch.zeros_like(precise_depth))


def test_unknown_depth_loss_type_fails_loudly():
    net = _bare_depth_net()
    net.loss_depth_type = 'unknown'
    with pytest.raises(ValueError, match='Unsupported loss_depth_type'):
        net.get_depth_loss(
            depth_labels=torch.zeros((1, 1, 2, 2)),
            depth_preds=torch.zeros((1, 4, 2, 2)),
            precise_depth=torch.zeros((1, 1, 2, 2)),
            rangeview_logit=None,
            img_metas=[{'sample_idx': 0}])


def test_ranking_loss_empty_pairs_stays_graph_connected():
    from mmdet3d.models.losses.relative_depth_loss import SigmoidRankingLoss

    prediction = torch.randn((1, 2, 2), requires_grad=True)
    loss = SigmoidRankingLoss()(
        prediction,
        torch.ones((1, 2, 2)),
        torch.zeros((1, 2, 2), dtype=torch.bool))
    assert loss.item() == 0.0
    assert loss.grad_fn is not None
    loss.backward()
    assert prediction.grad is not None
    assert torch.equal(prediction.grad, torch.zeros_like(prediction))


def test_bce_pos_weight_follows_tensor_device():
    if not torch.cuda.is_available():
        pytest.skip('CUDA is required for the device-placement regression')
    mrf_module = importlib.import_module('mmdet3d.models.necks.MRF3Net')
    frpn_module = importlib.import_module(
        'mmdet3d.models.img2bev.forward_projection.BEV_FRPN')

    mrf = mrf_module.MRF3Net.__new__(mrf_module.MRF3Net)
    nn.Module.__init__(mrf)
    pred = torch.zeros((2, 2), device='cuda', requires_grad=True)
    target = torch.ones_like(pred)
    mrf._bce_loss(pred, target).backward()

    frpn = frpn_module.FRPN(in_channels=4).cuda()
    pred = torch.zeros((1, 1, 2, 2), device='cuda', requires_grad=True)
    target = torch.ones_like(pred)
    losses = frpn.get_bev_mask_loss(target, pred)
    sum(losses.values()).backward()
    assert torch.isfinite(pred.grad).all()


def test_load_segmentation_rejects_unsupported_modes():
    from mmdet3d.datasets.pipelines.loadSegmentation import loadSegmentation

    with pytest.raises(NotImplementedError, match='KITTI'):
        loadSegmentation(dataset='kitti', seg_type='detectron2')
    with pytest.raises(NotImplementedError, match='segmentation type'):
        loadSegmentation(dataset='TJ4D', seg_type='unknown')
    with pytest.raises(ValueError, match='segmentation dataset'):
        loadSegmentation(dataset='unknown', seg_type='detectron2')


def test_radar_depth_has_no_debug_files_and_ignores_invalid_depth(
        monkeypatch, tmp_path):
    from mmdet3d.datasets.pipelines.radar2depth import CreateDepthFromRaDAR

    monkeypatch.chdir(tmp_path)
    transform = CreateDepthFromRaDAR(filter_min=1.0, filter_max=80.0)
    points = LiDARPoints(torch.tensor([
        [1.0, 1.0, 5.0],
        [2.0, 2.0, 0.0],
        [3.0, 3.0, -1.0],
    ]))
    eye4 = np.eye(4, dtype=np.float32)
    eye3 = np.eye(3, dtype=np.float32)
    out = transform(dict(
        img_shape=(8, 8),
        points=points,
        cam_aware=(eye3, np.zeros(3), eye4, eye3, np.zeros(3)),
        cam2img=eye4.copy(),
        lidar2cam=eye4.copy(),
        lidar2img=eye4.copy(),
        lidar_aug_matrix=eye4.copy(),
    ))
    depth = out['radar_depth']
    assert depth[0, 0] == pytest.approx(5.0)
    assert np.isfinite(depth).all()
    assert depth.sum() == pytest.approx(5.0)
    assert not (tmp_path / 'lidar2img.npy').exists()
    assert not (tmp_path / 'pts_hom.npy').exists()


@pytest.mark.parametrize('module_name,class_name', [
    ('mmdet3d.datasets.kitti_dataset', 'KittiDataset'),
    ('mmdet3d.datasets.vod_dataset', 'VoDDataset'),
    ('mmdet3d.datasets.TJ4D_dataset', 'TJ4DDataset'),
])
def test_2d_submission_does_not_reverse_dimensions(module_name, class_name):
    dataset_cls = getattr(importlib.import_module(module_name), class_name)
    source = inspect.getsource(dataset_cls.bbox2result_kitti2d)
    assert "anno['dimensions'][::-1]" not in source


def test_boolean_supervision_flags_guard_losses_by_truthiness():
    r4det_module = importlib.import_module('mmdet3d.models.detectors.R4Det')
    source = inspect.getsource(r4det_module.R4Det.extract_feat)
    assert 'use_props_supervision is not None' not in source
    assert 'use_msk2d_supervision is not None' not in source


def test_tj4d_current_frame_retry_recomputes_history_validity(monkeypatch):
    from mmdet3d.datasets.TJ4D_dataset import TJ4DDataset

    dataset = TJ4DDataset.__new__(TJ4DDataset)
    dataset.seq_len = 3
    dataset.test_mode = False
    dataset.data_infos = [
        {'image': {'image_idx': idx}} for idx in range(5)
    ]
    captures = {}

    def prepare(idx):
        return None if idx == 1 else {'sample_idx': idx}

    dataset.prepare_train_data = prepare
    dataset._rand_another = lambda idx: 4
    dataset._create_empty_frame_data = lambda current: {'empty': True}
    dataset._pack_final_data = (
        lambda frames, valid: captures.setdefault('valid', list(valid)))

    dataset[1]
    # The initial window around idx=1 starts out of range. Retrying at idx=4
    # must recompute all three contiguous frames, not reuse the stale mask.
    assert captures['valid'] == [True, True, True]


@pytest.mark.parametrize('module_name,class_name', [
    ('mmdet3d.datasets.kitti_dataset', 'KittiDataset'),
    ('mmdet3d.datasets.vod_dataset', 'VoDDataset'),
    ('mmdet3d.datasets.TJ4D_dataset', 'TJ4DDataset'),
])
@pytest.mark.parametrize('prefix_kind', ['with_suffix', 'without_suffix'])
def test_3d_result_pickle_prefix_is_never_dropped(
        module_name, class_name, prefix_kind, monkeypatch, tmp_path):
    module = importlib.import_module(module_name)
    dataset_cls = getattr(module, class_name)
    dataset = dataset_cls.__new__(dataset_cls)
    dataset.data_infos = [{
        'image': {'image_idx': 3, 'image_shape': (10, 20, 3)}
    }]
    dataset.convert_valid_bboxes = lambda pred_dicts, info: {'bbox': []}

    writes = []
    monkeypatch.setattr(
        module.mmcv, 'dump', lambda annos, path: writes.append(str(path)))
    prefix = tmp_path / (
        'result.pkl' if prefix_kind == 'with_suffix' else 'result')
    dataset.bbox2result_kitti([{}], ['Car'], pklfile_prefix=str(prefix))

    expected = str(tmp_path / 'result.pkl')
    assert writes == [expected]


@pytest.mark.parametrize('module_name,class_name', [
    ('mmdet3d.datasets.kitti_dataset', 'KittiDataset'),
    ('mmdet3d.datasets.vod_dataset', 'VoDDataset'),
    ('mmdet3d.datasets.TJ4D_dataset', 'TJ4DDataset'),
])
@pytest.mark.parametrize('suffix', ['', '.pkl', '.pickle'])
def test_2d_result_pickle_prefix_is_never_dropped(
        module_name, class_name, suffix, monkeypatch, tmp_path):
    module = importlib.import_module(module_name)
    dataset_cls = getattr(module, class_name)
    dataset = dataset_cls.__new__(dataset_cls)
    dataset.data_infos = [{'image': {'image_idx': 3}}]

    writes = []
    monkeypatch.setattr(
        module.mmcv, 'dump', lambda annos, path: writes.append(str(path)))
    prefix = tmp_path / f'result{suffix}'
    dataset.bbox2result_kitti2d([[]], ['Car'], pklfile_prefix=str(prefix))

    expected = str(tmp_path / (f'result{suffix}' if suffix else 'result.pkl'))
    assert writes == [expected]
def test_kitti_format_results_keeps_mixed_branch_outputs(monkeypatch):
    from mmdet3d.datasets.kitti_dataset import KittiDataset

    dataset = KittiDataset.__new__(KittiDataset)
    dataset.CLASSES = ('Car', )
    monkeypatch.setattr(
        dataset, 'bbox2result_kitti',
        lambda *args, **kwargs: ['3d-result'])
    monkeypatch.setattr(
        dataset, 'bbox2result_kitti2d',
        lambda *args, **kwargs: ['2d-result'])

    result_files, tmp_dir = dataset.format_results(
        [{'pts_bbox': {}, 'img_bbox': {}}],
        pklfile_prefix='/tmp/result')

    assert tmp_dir is None
    assert result_files == {
        'pts_bbox': ['3d-result'],
        'img_bbox': ['2d-result'],
    }


def test_vod_format_results_accepts_img_only(monkeypatch):
    from mmdet3d.datasets.vod_dataset import VoDDataset

    dataset = VoDDataset.__new__(VoDDataset)
    dataset.CLASSES = ('Car', )
    monkeypatch.setattr(
        dataset, 'bbox2result_kitti2d',
        lambda *args, **kwargs: ['2d-result'])

    result_files, tmp_dir = dataset.format_results(
        [{'img_bbox': {}}], pklfile_prefix='/tmp/result')

    assert tmp_dir is None
    assert result_files == {'img_bbox': ['2d-result']}
def test_lidar_depth_keeps_reloaded_raw_points_before_camera_projection(
        monkeypatch):
    from mmdet3d.datasets.pipelines.lidar2depth import CreateDepthFromLiDAR

    # CreateDepthFromLiDAR re-reads the raw velodyne file rather than using
    # the in-memory points already transformed by GlobalRotScaleTransFlipAll.
    # Its projection therefore must not apply inv(lidar_aug_matrix) again.
    lidar_aug = torch.tensor([
        [1.1, -0.2, 0.0, 1.0],
        [0.3, 0.9, 0.0, -0.5],
        [0.0, 0.0, 1.0, 0.25],
        [0.0, 0.0, 0.0, 1.0],
    ])
    raw_points = torch.tensor([
        [20.0, 2.0, 1.0],
        [8.0, -3.0, 0.5],
    ])

    transform = CreateDepthFromLiDAR(data_root='/dataset', dataset='kitti')
    captured = {}

    def capture_points(self, points, rots, trans, intrins, post_rots,
                       post_trans):
        captured['points'] = points.clone()
        return torch.zeros((points.shape[0], 1, 3))

    monkeypatch.setattr(type(transform), 'project_points', capture_points)
    monkeypatch.setattr(
        'numpy.fromfile',
        lambda path, dtype: torch.cat([
            raw_points, torch.zeros((raw_points.shape[0], 1))
        ], dim=1).numpy())

    transform(dict(
        img=np.zeros((4, 5, 3), dtype=np.uint8),
        img_path='root/training/image_2/000000.png',
        lidar_points={'lidar_path': '000000.bin'},
        cam_aware=[None] * 5,
        lidar_aug_matrix=lidar_aug.numpy(),
    ))

    assert torch.allclose(captured['points'], raw_points, atol=1e-5)


def test_lidar_depth_uses_rounded_bounds_and_nearest_duplicate(
        monkeypatch):
    from mmdet3d.datasets.pipelines.lidar2depth import CreateDepthFromLiDAR

    transform = CreateDepthFromLiDAR(data_root='/dataset', dataset='kitti')
    monkeypatch.setattr(
        type(transform), 'project_points',
        lambda self, points, rots, trans, intrins, post_rots, post_trans:
        torch.tensor([
            [2.1, 2.2, 10.0],
            [2.2, 2.4, 2.0],
            [4.6, 2.2, 5.0],
        ], dtype=torch.float32))
    monkeypatch.setattr(
        'numpy.fromfile',
        lambda path, dtype: np.zeros((3, 4), dtype=np.float32))

    results = transform(dict(
        img=np.zeros((5, 5, 3), dtype=np.uint8),
        img_path='root/training/image_2/000000.png',
        lidar_points={'lidar_path': '000000.bin'},
        cam_aware=[None] * 5,
    ))

    depth = results['gt_depths']
    assert depth.shape == (5, 5)
    assert depth[2, 2] == pytest.approx(2.0)
    assert depth[:, 4].sum() == pytest.approx(0.0)
    assert torch.isfinite(depth).all()


def test_tj4d_lidar_depth_resolves_absolute_pts_path_without_string_replace(
        tmp_path, monkeypatch):
    from mmdet3d.datasets.pipelines.lidar2depth import CreateDepthFromLiDAR

    # Both "calib" and "txt" occur in unrelated directory names; the loader
    # must resolve calib/velodyne from path components rather than rewriting
    # the whole calib filename with str.replace.
    dataset_root = tmp_path / 'dataset_calib_txt' / 'TJ4D'
    split_root = dataset_root / 'training'
    (split_root / 'calib').mkdir(parents=True)
    (split_root / 'velodyne').mkdir(parents=True)
    pts_path = split_root / 'velodyne' / '000001.bin'
    pts_path.write_bytes(b'')
    (split_root / 'calib' / '000001.txt').write_text('\n'.join([
        'placeholder',
        'placeholder',
        'P2: 1000 0 320 0 0 1000 240 0 0 0 1 0',
        'placeholder',
        'R0_rect: 1 0 0 0 1 0 0 0 1',
        'Tr_velo_to_cam: 1 0 0 0 0 1 0 0 0 0 1 0',
    ]))

    transform = CreateDepthFromLiDAR(
        data_root=str(dataset_root), dataset='TJ4D')
    observed = {}

    def capture_points(self, points, rots, trans, intrins, post_rots,
                       post_trans):
        return torch.zeros((points.shape[0], 1, 3))

    def read_points(path, dtype):
        observed['path'] = path
        return np.zeros((1, 8), dtype=np.float32)

    monkeypatch.setattr(type(transform), 'project_points', capture_points)
    monkeypatch.setattr('numpy.fromfile', read_points)

    eye4 = torch.eye(4)
    transform(dict(
        img=np.zeros((4, 5, 3), dtype=np.uint8),
        pts_filename=str(pts_path),
        cam_aware=[None, None, eye4, torch.eye(3), torch.zeros(3)],
    ))

    assert observed['path'] == str(pts_path)


def test_radar_depth_keeps_nearest_duplicate_return():
    from mmdet3d.datasets.pipelines.radar2depth import CreateDepthFromRaDAR

    transform = CreateDepthFromRaDAR(filter_min=0.5, filter_max=20.0)
    points = LiDARPoints(torch.tensor([
        [15.0, 15.0, 10.0],
        [3.0, 3.0, 2.0],
    ]))
    eye4 = np.eye(4, dtype=np.float32)
    eye3 = np.eye(3, dtype=np.float32)
    out = transform(dict(
        img_shape=(5, 5),
        points=points,
        cam_aware=(eye3, np.zeros(3), eye4, eye3, np.zeros(3)),
        cam2img=eye4.copy(),
        lidar2cam=eye4.copy(),
        lidar2img=eye4.copy(),
        lidar_aug_matrix=eye4.copy(),
    ))
    radar_depth = out['radar_depth']
    assert radar_depth[1, 1] == pytest.approx(2.0)
    assert radar_depth.sum() == pytest.approx(2.0)


def test_image_depth_transform_uses_crop_output_geometry_and_nearest_depth():
    from mmdet3d.datasets.pipelines.ImageAug3D2 import ImageAug3D2

    transform = ImageAug3D2.__new__(ImageAug3D2)
    points = np.array([
        [6.0, 6.0, 10.0],
        [6.4, 6.4, 5.0],
        [3.2, 3.1, 7.0],
        [-0.2, 1.0, 4.0],
    ], dtype=np.float32)
    depth_map, coords = transform._depth_transform(
        points.copy(), resize=0.5, resize_dims=(3, 3),
        crop=(0, 0, 4, 4), flip=False, rotate=0.0)

    assert depth_map.shape == (4, 4, 1)
    assert depth_map[3, 3, 0] == pytest.approx(5.0)
    assert depth_map[1, 1, 0] == pytest.approx(7.0)
    assert depth_map[0, 0, 0] == pytest.approx(0.0)
    assert coords[-1, 0] == -1


def test_image_aug_uses_actual_integer_resize_scale():
    """Post transforms must match the rounded PIL resize dimensions."""
    from mmdet3d.datasets.pipelines.ImageAug3D2 import ImageAug3D2

    transform = ImageAug3D2({
        'resize_lim': (0.5, 0.5),
        'final_dim': (3, 5),
        'final_dim_test': (3, 5),
        'bot_pct_lim': (0.0, 0.0),
        'top_pct_lim': (0.0, 0.0),
        'rot_lim': (0.0, 0.0),
        'rand_flip': False,
    }, is_train=True)
    image = np.zeros((7, 9, 3), dtype=np.uint8)
    _, _, post_rot, post_trans = transform.img_transform(
        image,
        None,
        torch.eye(2),
        torch.zeros(2),
        resize=0.5,
        resize_dims=(5, 3),
        crop=(0, 0, 5, 3),
        flip=False,
        rotate=0,
    )
    expected = torch.tensor([5.0 / 9.0, 3.0 / 7.0])
    assert torch.allclose(torch.diag(post_rot), expected, atol=1e-6)
    assert torch.allclose(post_trans, torch.zeros(2), atol=1e-6)

    points = np.array([[19.0, 2.0, 4.0]], dtype=np.float32)
    depth_map, coords = transform._depth_transform(
        points,
        resize=0.5,
        resize_dims=(7, 5),
        crop=(0, 0, 7, 5),
        flip=False,
        rotate=0,
        src_shape=(10, 20),
    )
    assert coords[0, 0] == 6
    assert coords[0, 1] == 1
    assert depth_map[1, 6, 0] == pytest.approx(4.0)

    box_transform = ImageAug3D2({
        'resize_lim': (0.5, 0.5),
        'final_dim': (5, 7),
        'final_dim_test': (5, 7),
        'bot_pct_lim': (0.0, 0.0),
        'top_pct_lim': (0.0, 0.0),
        'rot_lim': (0.0, 0.0),
        'rand_flip': False,
    }, is_train=True)
    box_results = box_transform.gt_bboxes_transform(
        {
            'ori_shape': (10, 20, 3),
            'gt_bboxes': np.array([[10.0, 2.0, 18.0, 8.0]],
                                  dtype=np.float32),
        },
        img=None,
        resize=0.5,
        resize_dims=(7, 5),
        crop=(0, 0, 7, 5),
        flip=False,
        rotate=0,
    )
    assert np.allclose(
        box_results['gt_bboxes'].numpy(),
        np.array([[3.5, 1.0, 6.3, 4.0]], dtype=np.float32),
        atol=1e-6)


def test_post_rot_hw_scale_handles_anisotropic_resize_with_rotation():
    from mmdet3d.models.fusion_layers.geometry_multiscale_fusion import (
        _post_rot_hw_scale)

    scale_x, scale_y = 0.6, 0.25
    angle = math.pi / 2
    resize = torch.diag(torch.tensor([scale_x, scale_y]))
    rotation = torch.tensor([
        [math.cos(angle), -math.sin(angle)],
        [math.sin(angle), math.cos(angle)],
    ])
    post_rot = torch.eye(3)
    post_rot[:2, :2] = rotation @ resize

    hw_scale = _post_rot_hw_scale(post_rot.view(1, 1, 3, 3))
    assert torch.allclose(
        hw_scale.view(2), torch.tensor([scale_y, scale_x]), atol=1e-6)



def test_invalid_3d_labels_filter_every_aligned_2d_field():
    from mmdet3d.datasets.pipelines.loading import LoadAnnotations3D

    boxes = LiDARInstance3DBoxes(torch.tensor([
        [1.0, 1.0, 0.5, 2.0, 3.0, 1.5, 0.0],
        [5.0, 1.0, 0.5, 2.0, 3.0, 1.5, 0.0],
    ]), box_dim=7)
    polygon = [[0, 0, 2, 0, 2, 2, 0, 2]]
    results = dict(
        img_info={'height': 10, 'width': 10},
        bbox_fields=[],
        bbox3d_fields=[],
        mask_fields=[],
        ann_info=dict(
            gt_bboxes_3d=boxes,
            gt_labels_3d=np.array([-1, 0], dtype=np.int64),
            bboxes=np.array([
                [0.0, 0.0, 2.0, 2.0],
                [4.0, 4.0, 6.0, 6.0],
            ], dtype=np.float32),
            labels=np.array([-1, 0], dtype=np.int64),
            masks=[polygon, polygon],
            centers2d=np.array([[1.0, 1.0], [5.0, 5.0]]),
            depths=np.array([10.0, 20.0], dtype=np.float32),
        ),
    )
    transform = LoadAnnotations3D(
        with_bbox_3d=True,
        with_label_3d=True,
        with_bbox=True,
        with_label=True,
        with_mask=True,
        with_bbox_depth=True,
        poly2mask=False,
    )
    out = transform(results)

    for field in ('gt_labels_3d', 'gt_bboxes_3d', 'gt_bboxes',
                  'gt_labels', 'gt_masks', 'centers2d', 'centers_2d',
                  'depths'):
        assert len(out[field]) == 1
    assert out['gt_labels_3d'][0] == 0
    assert out['gt_bboxes_3d'].tensor[0, 0] == pytest.approx(5.0)
    assert out['centers_2d'][0, 0] == pytest.approx(5.0)
    assert out['depths'][0] == pytest.approx(20.0)


def test_shape_aware_inference_handles_no_direction_classifier():
    import mmcv
    from mmdet3d.models.dense_heads.shape_aware_head import ShapeAwareHead

    class _IdentityCoder:

        def decode(self, anchors, deltas):
            return anchors.clone()

    model = ShapeAwareHead.__new__(ShapeAwareHead)
    model.test_cfg = mmcv.Config(dict(
        nms_pre=-1, score_thr=0.9, max_num=5,
        use_rotate_nms=False, nms_thr=0.1))
    model.use_sigmoid_cls = True
    model.box_code_size = 7
    model.bbox_coder = _IdentityCoder()
    anchors = torch.tensor([
        [1.0, 1.0, 0.5, 2.0, 4.0, 1.5, 0.0],
        [8.0, 1.0, 0.5, 2.0, 4.0, 1.5, 0.0],
    ])
    boxes, scores, labels = model.get_bboxes_single(
        [torch.full((2, 2), -20.0)],
        [anchors.clone()],
        [None],
        [anchors],
        {'box_type_3d': LiDARInstance3DBoxes},
        cfg=model.test_cfg,
    )
    assert len(boxes) == len(scores) == len(labels) == 0


def test_shape_aware_loss_accepts_no_direction_classifier(monkeypatch):
    shape_module = importlib.import_module(
        'mmdet3d.models.dense_heads.shape_aware_head')
    ShapeAwareHead = shape_module.ShapeAwareHead
    model = ShapeAwareHead.__new__(ShapeAwareHead)
    nn.Module.__init__(model)
    model.anchor_generator = type(
        '_AnchorGenerator', (), {'num_levels': 1})()
    model.use_sigmoid_cls = True
    model.cls_out_channels = 2
    model.num_classes = 2
    model.sampling = False
    model.featmap_sizes = [(1, 1)]
    model.get_anchors = (
        lambda featmap_sizes, input_metas, device:
        [[[torch.zeros((1, 7), device=device)]]])

    monkeypatch.setattr(
        ShapeAwareHead, 'anchor_target_3d',
        lambda *args, **kwargs: (
            [torch.zeros((1,), dtype=torch.long)],
            [torch.ones((1,))],
            [torch.zeros((1, 7))],
            [torch.zeros((1, 7))],
            [torch.zeros((1,), dtype=torch.long)],
            [torch.zeros((1,))],
            1, 0))
    captured = {}

    def _fake_multi_apply(func, *args, **kwargs):
        captured['dir_inputs'] = args[2]
        return [torch.tensor(1.0)], [torch.tensor(1.0)], [None]

    monkeypatch.setattr(shape_module, 'multi_apply', _fake_multi_apply)
    boxes = LiDARInstance3DBoxes(torch.tensor([
        [1.0, 1.0, 0.5, 2.0, 4.0, 1.5, 0.0],
    ]), box_dim=7)
    losses = model.loss(
        [torch.zeros((1, 2, 1, 1))],
        [torch.zeros((1, 7, 1, 1))],
        None,
        [boxes],
        [torch.tensor([0])],
        [{'box_type_3d': LiDARInstance3DBoxes}],
    )
    from mmdet.models.detectors.base import BaseDetector

    assert captured['dir_inputs'] == [None]
    assert set(losses) == {'loss_cls', 'loss_bbox'}
    total, _ = BaseDetector._parse_losses(None, losses)
    assert torch.isfinite(total)


def test_lss_frustum_cache_separates_train_eval_and_dtype():
    from mmdet3d.models.img2bev.forward_projection.ViewTransformerLSS import (
        ViewTransformerLSS)

    model = ViewTransformerLSS.__new__(ViewTransformerLSS)
    nn.Module.__init__(model)
    model.data_config = {
        'final_dim': (16, 20),
        'final_dim_test': (8, 10),
    }
    model.downsample = 4
    model.grid_config = {'dbound': (1.0, 4.0, 1.0)}
    model.is_already_init = False
    model._frustum_cache = {}

    def _params(dtype):
        rot = torch.eye(3, dtype=dtype).view(1, 1, 3, 3)
        trans = torch.zeros((1, 1, 3), dtype=dtype)
        intrins = torch.eye(4, dtype=dtype).view(1, 1, 4, 4)
        post_rots = torch.eye(3, dtype=dtype).view(1, 1, 3, 3)
        post_trans = torch.zeros((1, 1, 3), dtype=dtype)
        bda = torch.eye(4, dtype=dtype).view(1, 1, 4, 4)
        return rot, trans, intrins, post_rots, post_trans, bda

    model.train()
    train_geom = model.get_geometry(*_params(torch.float64))
    assert train_geom.shape == (1, 1, 3, 4, 5, 3)
    assert train_geom.dtype == torch.float64

    model.eval()
    eval_geom = model.get_geometry(*_params(torch.float64))
    assert eval_geom.shape == (1, 1, 3, 2, 2, 3)

    model.train()
    second_train_geom = model.get_geometry(*_params(torch.float64))
    assert second_train_geom.shape == train_geom.shape
    assert len(model._frustum_cache) == 2


def test_backward_projection_never_uses_undefined_pv_logits():
    r4det_module = importlib.import_module('mmdet3d.models.detectors.R4Det')
    source = inspect.getsource(r4det_module.R4Det.extract_feat)
    assert 'rangeview_logit_sigmoid = None' in source
    assert 'backward_use_pv_logits=True requires' in source

def test_srp_computes_rangeview_for_history_frames_without_losses():
    r4det_module = importlib.import_module('mmdet3d.models.detectors.R4Det')
    source = inspect.getsource(r4det_module.R4Det.extract_feat)
    assert 'needs_rangeview_forward = (' in source
    assert 'curr_frame_supervision or self.use_sa_radarnet' in source


def test_full_resolution_depth_target_is_aligned_to_feature_map(monkeypatch):
    net = _bare_depth_net()
    net.loss_depth_type = 'bce'
    net.loss_prob_weight = 1.0
    net.loss_abs_weight = 1.0
    net.loss_sam2_weight = 0.0
    net.relative_loss_weight = 1.0
    net.cam_depth_range = (1.0, 5.0, 1.0)
    net.downsample = 2
    net.relative_loss = _CaptureRelativeLoss()
    monkeypatch.setattr(
        GeometryDepth_Net, 'get_bce_depth_loss',
        lambda self, depth_labels, depth_preds, rangeview_logit:
        depth_preds.sum() * 0.0)
    monkeypatch.setattr(
        depth_module, 'get_downsample_depths_torch',
        lambda depth_labels, down, processing: torch.ones(
            (1, 1, 4, 4), dtype=depth_labels.dtype))

    precise_depth = torch.ones(
        (1, 1, 4, 4), dtype=torch.float32, requires_grad=True)
    my_gt_depth = torch.full((1, 8, 8), 3.0)
    segmentation = np.zeros((8, 8), dtype=np.bool_)
    segmentation[2:4, 2:4] = True
    losses = net.get_depth_loss(
        depth_labels=torch.zeros((1, 1, 8, 8)),
        depth_preds=torch.zeros((1, 4, 4, 4)),
        precise_depth=precise_depth,
        rangeview_logit=None,
        my_gt_depth=my_gt_depth,
        img_metas=[{'sample_idx': 0, 'segmentation': segmentation}])

    assert all(torch.isfinite(value).all() for value in losses.values())
    assert net.relative_loss.masks[0].shape == (1, 4, 4)
    assert net.relative_loss.masks[1].shape == (1, 4, 4)


@pytest.mark.parametrize('class_aware_anchors', [False, True])
def test_anchor_target_passes_bev_mask_only_to_capable_assigner(
        class_aware_anchors):
    from mmdet3d.models.dense_heads.train_mixins import AnchorTrainMixin

    captured = {}

    class _Assigner:
        supports_bev_semantic_mask = True
        ignore_iof_thr = -1

        def assign(self, anchors, gt_bboxes, gt_bboxes_ignore, gt_labels,
                   **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                gt_inds=anchors.new_zeros((anchors.shape[0], ),
                                          dtype=torch.long),
                max_overlaps=anchors.new_zeros((anchors.shape[0], )))

    class _Sampler:

        def sample(self, assign_result, anchors, gt_bboxes):
            return SimpleNamespace(
                pos_inds=anchors.new_empty((0, ), dtype=torch.long),
                neg_inds=torch.arange(anchors.shape[0],
                                      device=anchors.device))

    assigner = _Assigner()
    model = type('_Model', (AnchorTrainMixin, ), {})()
    model.bbox_assigner = [assigner] if class_aware_anchors else assigner
    model.bbox_sampler = _Sampler()
    model.bbox_coder = None
    model.box_code_size = 7
    model.assign_per_class = False
    model.dir_offset = 0.0
    model.dir_limit_offset = 0.0
    model.train_cfg = SimpleNamespace(pos_weight=-1)
    anchors = torch.zeros((4, 7))
    mask = torch.zeros((3, 3))
    result = model.anchor_target_3d_single(
        [anchors] if class_aware_anchors else anchors,
        torch.tensor([[0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0]]),
        None,
        torch.tensor([0]),
        {},
        mask,
        num_classes=2)

    assert captured['bev_semantic_mask'] is mask
    assert result[-2].numel() == 0


def test_anchor_target_empty_gt_preserves_ignore_regions():
    from mmdet3d.models.dense_heads.train_mixins import AnchorTrainMixin

    class _IoU:

        def __call__(self, anchors, ignored, mode):
            assert mode == 'iof'
            return anchors.new_tensor([[0.9], [0.7], [0.2], [0.0]])

    assigner = SimpleNamespace(
        ignore_iof_thr=0.5,
        ignore_wrt_candidates=True,
        iou_calculator=_IoU())
    model = type('_Model', (AnchorTrainMixin, ), {})()
    model.bbox_assigner = assigner
    model.bbox_sampler = None
    model.bbox_coder = None
    model.box_code_size = 7
    model.dir_offset = 0.0
    model.dir_limit_offset = 0.0
    model.train_cfg = SimpleNamespace(pos_weight=-1)
    anchors = torch.zeros((4, 7))
    result = model.anchor_target_single_assigner(
        assigner,
        anchors,
        torch.empty((0, 7)),
        torch.zeros((1, 7)),
        torch.empty((0, ), dtype=torch.long),
        {})

    assert result[-2].numel() == 0
    assert result[-1].tolist() == [2, 3]
    assert result[1].tolist() == [0.0, 0.0, 1.0, 1.0]


def test_semantic_assigner_accepts_tensor_anchors_and_rejects_outside_cells():
    from mmdet3d.core.bbox.assigners.semantic_guided_assigner import (
        SemanticGuidedAssigner)

    assigner = SemanticGuidedAssigner(
        point_cloud_range=(0, 0, 0, 10, 10, 4),
        grid_size=(10, 10, 1),
        promote_to_positive_thr=0.1,
        pos_iou_thr=0.99,
        neg_iou_thr=0.99,
        min_pos_iou=0.99,
        iou_calculator=dict(type='BboxOverlapsNearest3D'))
    anchors = torch.tensor([
        [1.0, 1.0, 0.5, 2.0, 2.0, 1.0, 0.0],
        [-0.01, 1.0, 0.5, 2.0, 2.0, 1.0, 0.0],
        [8.0, 8.0, 0.5, 1.0, 1.0, 1.0, 0.0],
    ])
    gt_bboxes = anchors[:1].clone()
    semantic_mask = torch.zeros((10, 10))
    # Old `.long()` truncation mapped x=-0.01 to cell 0 and could promote it.
    semantic_mask[0, 0] = 1.0
    result = assigner.assign(
        anchors, gt_bboxes, None, torch.tensor([0]),
        bev_semantic_mask=semantic_mask)

    assert assigner.supports_bev_semantic_mask
    assert result.gt_inds.tolist() == [1, 0, 0]


def test_igdr_masked_attention_and_mask_pooling():
    r4det_module = importlib.import_module('mmdet3d.models.detectors.R4Det')
    module = r4det_module.IGDRModule(
        3, 3, residual_scale=0.1, attention_temperature=0.01)
    torch.manual_seed(0)
    rc_bev = torch.randn((2, 3, 4, 4))
    instance_features = torch.randn((5, 3, 2, 2))
    support = torch.zeros((2, 5, 4, 4))
    support[0, 0, 1, 2] = 0.8
    out = module(rc_bev, instance_features, support)
    changed = instance_features.clone()
    changed[1:] += 50.0
    out_changed = module(rc_bev, changed, support)
    assert torch.allclose(out, out_changed)
    assert torch.isfinite(out).all()
    masks = torch.randn((5, 7, 7))
    out_masked = module(
        rc_bev, instance_features, support, instance_masks=masks)
    assert torch.isfinite(out_masked).all()
    assert torch.equal(
        module(rc_bev, instance_features, torch.zeros_like(support)),
        rc_bev)


def test_igdr_has_no_instance_mixture_without_any_roi_support():
    r4det_module = importlib.import_module('mmdet3d.models.detectors.R4Det')
    module = r4det_module.IGDRModule(3, 3)
    with torch.no_grad():
        module.conv_gamma.weight.zero_()
        module.conv_gamma.bias.fill_(2.0)
        module.conv_beta.weight.zero_()
        module.conv_beta.bias.fill_(1.0)

    rc_bev = torch.randn((2, 3, 4, 4))
    instance_features = torch.randn((5, 3, 2, 2))
    empty_support = torch.zeros((2, 5, 4, 4))
    out = module(rc_bev, instance_features, empty_support)
    assert torch.equal(out, rc_bev)

    partial_support = empty_support.clone()
    partial_support[0, 0, 1, 2] = 1.0
    partial_out = module(rc_bev, instance_features, partial_support)
    assert torch.equal(partial_out[0, :, 0, 0], rc_bev[0, :, 0, 0])
    assert not torch.equal(partial_out[0, :, 2, 1], rc_bev[0, :, 2, 1])


def test_gp_msf_native_fpn_lattice_origin_matches_actual_backbone():
    """The configured ResNet50+FPN puts level-cell zero at image pixel zero.

    A delta-kernel backbone/FPN makes the lattice observable without relying
    on random weights: an impulse at image pixel (16, 16) must land at P2/P3/P4
    cells (4, 4)/(2, 2)/(1, 1), i.e. origin 0 and strides 4/8/16.
    """
    from mmdet.models.backbones import ResNet
    from mmdet.models.necks import FPN

    backbone = ResNet(
        depth=50,
        num_stages=4,
        out_indices=(0, 1, 2, 3),
        norm_cfg=dict(type='BN', requires_grad=False),
        norm_eval=True,
        style='caffe')
    backbone.eval()
    neck = FPN(
        in_channels=[256, 512, 1024, 2048],
        out_channels=8,
        norm_cfg=dict(type='BN', requires_grad=False),
        num_outs=5)
    neck.eval()

    with torch.no_grad():
        for module in list(backbone.modules()) + list(neck.modules()):
            if isinstance(module, nn.Conv2d):
                module.weight.zero_()
                kh, kw = module.kernel_size
                module.weight[:, :, kh // 2, kw // 2] = (
                    1.0 / module.in_channels)
                if module.bias is not None:
                    module.bias.zero_()
            elif isinstance(module, nn.BatchNorm2d):
                module.running_mean.zero_()
                module.running_var.fill_(1.0)
                module.weight.fill_(1.0)
                module.bias.zero_()

    image = torch.zeros((1, 3, 64, 64))
    image[0, :, 16, 16] = 1.0
    with torch.no_grad():
        features = neck(backbone(image))[:3]

    assert [tuple(f.shape[-2:]) for f in features] == [
        (16, 16), (8, 8), (4, 4)]

    peaks = []
    for feature in features:
        index = int(feature.flatten(2).argmax())
        peaks.append(divmod(index, feature.shape[-1]))
    assert peaks == [(4, 4), (2, 2), (1, 1)]


def test_gp_msf_native_image_sampling_uses_origin_and_stride():
    from mmdet3d.models.fusion_layers.geometry_multiscale_fusion import (
        GeometryPairedMultiScaleFusion)

    fusion = GeometryPairedMultiScaleFusion(
        img_channels=1,
        rad_channels=1,
        out_channels=1,
        embed_dim=1,
        num_heads=1,
        num_offsets=2,
        height_refs=(1.0,),
        radar_level_channels=(1,),
        radar_level_steps=(1.0,),
        radar_base_shape=(4, 4),
        image_num_levels=1,
        image_level_strides=(2,),
        image_level_origins=((0.0, 0.0),),
        image_channels=1,
        image_size=(4, 8),
        depth_downsample=2,
        bev_shape=(1, 1),
        query_chunk=0,
        grad_checkpoint=False,
    )
    fusion.eval()

    # A native stride-2 lattice has cell centres at full-image pixel
    # coordinates 0, 2, 4, 6.  Resize-style ``u + 0.5`` semantics would put
    # u=2 between cells and contaminate the read.
    feat = torch.zeros((1, 1, 2, 4))
    feat[0, 0, 0, 1] = 1.0
    lidar2img = torch.eye(4)
    ctx = dict(
        b=1,
        num_views=1,
        device=torch.device('cpu'),
        dtype=torch.float32,
        img_src=[feat],
        lidar2img=lidar2img.view(1, 1, 4, 4),
        post_rots=torch.eye(2).view(1, 1, 2, 2),
        inv_post_rot=torch.eye(2).view(1, 1, 2, 2),
        post_trans=torch.zeros(1, 1, 2),
        new_hw=torch.tensor([[[4.0, 8.0]]]),
        z_scale=torch.ones(1, 1),
        z_shift=torch.zeros(1, 1),
        depth_stats=None,
    )
    q_ift = torch.zeros(1, 1, 1, 1)

    exact_addr = torch.tensor([[[[[2.0, 0.0]]]]])
    exact, ok, _, _ = fusion._image_terms(ctx, exact_addr, q_ift)
    assert ok.all()
    assert torch.allclose(exact, torch.ones_like(exact))

    # One source pixel to the right is half a native feature cell.
    midpoint_addr = torch.tensor([[[[[3.0, 0.0]]]]])
    midpoint, ok, _, _ = fusion._image_terms(ctx, midpoint_addr, q_ift)
    assert ok.all()
    assert torch.allclose(midpoint, torch.full_like(midpoint, 0.5))

    # A quarter-cell offset must interpolate as 0.75, not snap/extrapolate.
    quarter_addr = torch.tensor([[[[[2.5, 0.0]]]]])
    quarter, ok, _, _ = fusion._image_terms(ctx, quarter_addr, q_ift)
    assert ok.all()
    assert torch.allclose(quarter, torch.full_like(quarter, 0.75))


def test_gp_msf_predicted_depth_sampling_matches_lss_frustum():
    from mmdet3d.models.fusion_layers.geometry_multiscale_fusion import (
        GeometryPairedMultiScaleFusion)
    from mmdet3d.models.img2bev.forward_projection.ViewTransformerLSS import (
        ViewTransformerLSS)

    image_size = (4, 8)
    fusion = GeometryPairedMultiScaleFusion(
        img_channels=1,
        rad_channels=1,
        out_channels=1,
        embed_dim=1,
        num_heads=1,
        num_offsets=2,
        height_refs=(1.0,),
        radar_level_channels=(1,),
        radar_level_steps=(1.0,),
        radar_base_shape=(4, 4),
        image_num_levels=1,
        image_level_strides=(2,),
        image_level_origins=((0.0, 0.0),),
        image_channels=1,
        image_size=image_size,
        depth_downsample=2,
        bev_shape=(1, 1),
        query_chunk=0,
        grad_checkpoint=False,
    ).eval()

    lss = ViewTransformerLSS(
        grid_config=dict(
            xbound=[0.0, 1.0, 1.0],
            ybound=[0.0, 1.0, 1.0],
            zbound=[0.0, 1.0, 1.0],
            dbound=[1.0, 2.0, 1.0]),
        data_config=dict(final_dim=image_size),
        downsample=2)
    frustum = lss.create_frustum()
    frustum_x = frustum[0, 0, :, 0]
    assert torch.allclose(frustum_x, torch.linspace(0.0, 7.0, 4))

    # Predicted depth stores the expected metric depth in channel 0.  Select
    # that channel as the descriptor so f_depth directly exposes the sampled
    # depth-map value.
    class _SelectExpectedDepth(nn.Module):
        def forward(self, value):
            return value[..., 1:2]

    fusion.depth_score = _SelectExpectedDepth()
    depth_stats = torch.zeros((1, 2, 2, 4))
    depth_stats[:, 0] = (
        torch.arange(2.0).view(2, 1) * 10.0 +
        torch.arange(4.0).view(1, 4))

    addr = torch.stack([
        frustum_x,
        torch.zeros_like(frustum_x),
    ], dim=-1).view(1, 1, 4, 1, 2)
    ctx = dict(
        b=1,
        num_views=1,
        device=torch.device('cpu'),
        dtype=torch.float32,
        img_src=[torch.zeros((1, 1, 2, 4))],
        lidar2img=torch.eye(4).view(1, 1, 4, 4),
        post_rots=torch.eye(2).view(1, 1, 2, 2),
        inv_post_rot=torch.eye(2).view(1, 1, 2, 2),
        post_trans=torch.zeros(1, 1, 2),
        new_hw=torch.tensor([[[4.0, 8.0]]]),
        z_scale=torch.ones(1, 1),
        z_shift=torch.zeros(1, 1),
        depth_stats=depth_stats,
    )
    _, ok, _, depth_score = fusion._image_terms(
        ctx, addr, torch.zeros((1, 1, 4, 1)))
    assert ok.all()
    assert torch.allclose(
        depth_score.reshape(-1), torch.arange(4.0) / 50.0)

    # Also pin an off-lattice query on both axes.  Under LSS's
    # endpoint-inclusive frustum this is depth cell (x=1.5, y=0.5), yielding
    # 6.5 here, not resize-style (u/stride, v/stride) = (1.75, 0.75).
    probe_addr = torch.tensor([[[[[3.5, 1.5]]]]])
    _, _, _, probe_score = fusion._image_terms(
        ctx, probe_addr, torch.zeros((1, 1, 1, 1)))
    assert probe_score.item() == pytest.approx(6.5 / 50.0)


def test_igdr_pixel_mapping_uses_depth_cells_and_augmented_rays():
    r4det_module = importlib.import_module('mmdet3d.models.detectors.R4Det')

    pixels_x, pixels_y = r4det_module._pixel_to_depth_indices(
        torch.tensor([3.0, 9.0]),
        torch.tensor([1.0, 7.0]),
        image_hw=(8, 10),
        depth_hw=(2, 3))

    # Source pixels cover [i, i + 1); their centres therefore map to depth
    # cell floor((i + 0.5) * depth_size / image_size).
    assert pixels_x.tolist() == [1, 2]
    assert pixels_y.tolist() == [0, 1]

    # A rotated augmented intrinsics matrix must be inverted as a matrix,
    # rather than treating its diagonal as positive focal lengths.
    augmented_intrinsics = torch.tensor([
        [0.0, -100.0, 8.0],
        [100.0, 0.0, 4.0],
        [0.0, 0.0, 1.0],
    ])
    ray_x, ray_y = r4det_module._camera_rays_from_pixels(
        torch.tensor([9.0]), torch.tensor([7.0]),
        augmented_intrinsics)
    assert ray_x.item() == pytest.approx(0.03)
    assert ray_y.item() == pytest.approx(-0.01)



def test_r4det_training_branches_use_current_frame_metas():
    r4det_module = importlib.import_module('mmdet3d.models.detectors.R4Det')
    R4Det = r4det_module.R4Det
    model = R4Det.__new__(R4Det)
    nn.Module.__init__(model)

    captured = {}

    class _RPN:

        def forward_train(self, feats, img_metas, *args, **kwargs):
            captured['rpn'] = img_metas
            return {}, [torch.zeros((1, 5))]

    class _Assigner:

        def assign(self, *args, **kwargs):
            return SimpleNamespace()

    class _Sampler:

        def sample(self, *args, **kwargs):
            return SimpleNamespace(
                pos_bboxes=torch.zeros((0, 5)),
                pos_gt_labels=torch.empty((0, ), dtype=torch.long))

    class _ROIHead:
        with_bbox = True
        with_mask = True
        bbox_assigner = _Assigner()
        bbox_sampler = _Sampler()

        def _bbox_forward_train(self, img_feats, sampling_results,
                                gt_bboxes, gt_labels, img_metas):
            captured['bbox'] = img_metas
            return {
                'loss_bbox': {},
                'bbox_feats': torch.zeros((1, 1, 2, 2)),
            }

        def _mask_forward_train(self, img_feats, sampling_results,
                                bbox_feats, gt_masks, img_metas):
            captured['mask'] = img_metas
            return {'loss_mask': {}}

    model.seq_len = 2
    model.training = True
    model.temporal_fusion = None
    model.img_rpn_head = _RPN()
    model.train_cfg = {'rpn_proposal': {}}
    model.test_cfg = SimpleNamespace(img_rpn={})
    model.img_roi_head = _ROIHead()
    model.igdr_fusion = None
    model.use_box3d_supervision = True
    model.use_depth_supervision = False
    model.use_props_supervision = False
    model.use_msk2d_supervision = False

    def _capture_pts(feats, gt_bboxes_3d, gt_labels_3d, img_metas,
                     gt_bboxes_ignore=None, bev_semantic_mask=None):
        captured['pts'] = img_metas
        return {}, None

    model.forward_pts_train = _capture_pts

    def _extract_feat(points, img=None, img_metas=None, **kwargs):
        captured['extract'] = img_metas
        return {
            'img_feats': [torch.zeros((1, 1, 2, 2))],
            'pts_feats': [torch.zeros((1, 1, 2, 2))],
            'gt_depths': None,
            'pd_depths': None,
            'gt_bev_mask': None,
            'bev_mask_logit': {'former': None, 'latter': None},
            'bbox_Mask': None,
            'segmentation': None,
            'rangeview_logit': None,
            'precise_depth': None,
        }

    model.extract_feat = _extract_feat

    history_meta = {'frame_id': 'history', 'is_prev_frame_valid': False}
    current_meta = {'frame_id': 'current', 'is_prev_frame_valid': True}
    model.forward_train(
        points=[[torch.zeros((1, 3)), torch.zeros((1, 3))]],
        img_metas=[[history_meta, current_meta]],
        gt_bboxes_3d=[[
            torch.zeros((0, 7)),
            torch.zeros((0, 7)),
        ]],
        gt_labels_3d=[[
            torch.empty((0, ), dtype=torch.long),
            torch.empty((0, ), dtype=torch.long),
        ]],
        gt_bboxes=[[
            torch.zeros((0, 4)),
            torch.zeros((0, 4)),
        ]],
        gt_labels=[[
            torch.empty((0, ), dtype=torch.long),
            torch.empty((0, ), dtype=torch.long),
        ]],
        img=torch.zeros((1, 2, 3, 4, 4)))

    for branch in ('extract', 'rpn', 'bbox', 'mask', 'pts'):
        assert captured[branch] is not None
        assert captured[branch][0]['frame_id'] == 'current'



def test_dice_loss_uses_same_smoothing_in_numerator_and_denominator():
    frpn_module = importlib.import_module(
        'mmdet3d.models.img2bev.forward_projection.BEV_FRPN')

    empty = torch.zeros((2, 8))
    assert frpn_module.dice_loss(empty, empty).item() == pytest.approx(0.0)

    prediction = torch.zeros((1, 8))
    target = torch.ones((1, 8))
    assert frpn_module.dice_loss(prediction, target).item() > 0.0

    identical = torch.full((1, 8), 0.5)
    assert frpn_module.dice_loss(identical, identical).item() == pytest.approx(
        0.0)


def test_lss_voxel_pooling_floors_negative_boundary_indices(monkeypatch):
    lss_module = importlib.import_module(
        'mmdet3d.models.img2bev.forward_projection.ViewTransformerLSS')
    captured = {}

    def fake_bev_pool(values, geom, batch, depth, x_size, y_size):
        captured['values'] = values
        captured['geom'] = geom
        return values.new_zeros((
            batch, values.shape[1], int(depth), int(x_size), int(y_size)))

    monkeypatch.setattr(lss_module, 'bev_pool', fake_bev_pool)
    transform = lss_module.ViewTransformerLSS(
        grid_config={
            'xbound': [0.0, 0.64, 0.32],
            'ybound': [0.0, 0.32, 0.32],
            'zbound': [0.0, 1.0, 1.0],
            'dbound': [1.0, 2.0, 1.0],
        },
        data_config={'final_dim': (1, 1), 'final_dim_test': (1, 1)},
        downsample=1)

    # One valid point and one point 0.01 m below the x lower bound.  Integer
    # truncation used to map the latter to voxel zero.
    geom = torch.tensor([
        [-0.01, 0.16, 0.5],
        [0.32, 0.16, 0.5],
        [10.0, 0.16, 0.5],
    ]).view(1, 1, 1, 1, 3, 3)
    values = torch.arange(3.0).view(1, 1, 1, 1, 3, 1)
    output = transform.voxel_pooling(geom, values)

    assert tuple(captured['values'].shape) == (1, 1)
    assert captured['geom'].tolist() == [[1.0, 0.0, 0.0, 0.0]]
    assert tuple(output.shape) == (1, 1, 2, 1, 1)


def test_depth_one_hot_matches_gaussian_bin_centres():
    net = _bare_depth_net()
    net.D = 4
    net.downsample = 2
    net.data_config = {'final_dim': (4, 4), 'final_dim_test': (4, 4)}
    net.grid_config = {'dbound': [1.0, 5.0, 1.0]}

    depth_labels = torch.tensor([[[
        [1.0, 0.0, 2.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [4.0, 0.0, 5.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
    ]]])
    values, labels = net.get_downsampled_gt_depth(depth_labels)

    expected = torch.tensor([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 0.0, 0.0],
    ])
    assert torch.equal(labels, expected)
    assert values.flatten().tolist() == pytest.approx(
        [0.5, 1.5, 3.5, 4.5])


def test_binary_segmentation_uses_nearest_image_augmentation(monkeypatch):
    from mmdet3d.datasets.pipelines.ImageAug3D2 import ImageAug3D2

    transform = ImageAug3D2(dict(
        final_dim=(7, 7),
        final_dim_test=(7, 7),
        resize_lim=(1.0, 1.0),
        bot_pct_lim=(0.0, 0.0),
        top_pct_lim=(0.0, 0.0),
        rot_lim=(0.0, 0.0),
        rand_flip=False,
    ), is_train=False)
    resize_dims = (8, 7)
    crop = (0, 0, 7, 7)
    flip = True
    rotate = 25.0
    monkeypatch.setattr(
        transform, 'sample_augmentation',
        lambda _: (1.0, resize_dims, crop, flip, rotate))

    segmentation = np.zeros((9, 11), dtype=np.float32)
    segmentation[:, ::2] = 1.0
    data = dict(
        img=np.zeros((9, 11, 3), dtype=np.uint8),
        ori_shape=(9, 11, 3),
        focal_length=1.0,
        baseline=0.1,
        cam2img=np.eye(4, dtype=np.float32),
        lidar2cam=np.eye(4, dtype=np.float32),
        segmentation=segmentation,
    )
    output = transform(data)

    expected_pil = Image.fromarray(segmentation)
    expected_pil = expected_pil.resize(
        resize_dims, resample=Image.NEAREST)
    expected_pil = expected_pil.crop(crop)
    expected_pil = expected_pil.transpose(method=Image.FLIP_LEFT_RIGHT)
    expected_pil = expected_pil.rotate(
        rotate, resample=Image.NEAREST, fillcolor=0)
    expected = np.array(expected_pil).astype(np.bool_)

    assert output['segmentation'].dtype == np.bool_
    assert np.array_equal(output['segmentation'], expected)
    assert np.unique(expected).tolist() == [False, True]


def test_empty_gt_masks_keep_augmented_metadata():
    from mmdet3d.datasets.pipelines.ImageAug3D2 import ImageAug3D2
    from mmdet3d.datasets.structures.mask import BitmapMasks

    transform = ImageAug3D2(
        dict(final_dim_test=(5, 5)), is_train=False)
    data = dict(
        img=np.zeros((10, 10, 3), dtype=np.uint8),
        ori_shape=(10, 10, 3),
        focal_length=1.0,
        baseline=0.1,
        cam2img=np.eye(4, dtype=np.float32),
        lidar2cam=np.eye(4, dtype=np.float32),
        gt_masks=BitmapMasks(
            np.zeros((0, 10, 10), dtype=np.uint8), 10, 10),
    )

    output = transform(data)

    assert output['img'].shape[:2] == (5, 5)
    assert output['gt_masks'].masks.shape == (0, 5, 5)
    assert output['gt_masks'].height == 5
    assert output['gt_masks'].width == 5


def test_rangeview_focus_weight_is_bounded():
    r4det_module = importlib.import_module('mmdet3d.models.detectors.R4Det')

    weight = r4det_module._depth_focus_weight(
        torch.tensor([[-1.0, 5.0, 20.0]]), max_depth=10.0)

    assert torch.equal(weight, torch.tensor([[0.0, 0.5, 1.0]]))



def test_tj4d_evaluate_forwards_submission_prefix(monkeypatch):
    from mmdet3d.datasets.TJ4D_dataset import TJ4DDataset

    dataset = TJ4DDataset.__new__(TJ4DDataset)
    dataset.data_infos = []
    captured = {}

    def fake_format_results(results, pklfile_prefix=None,
                            submission_prefix=None):
        captured.update(
            results=results,
            pklfile_prefix=pklfile_prefix,
            submission_prefix=submission_prefix)
        return {}, SimpleNamespace(cleanup=lambda: None)

    monkeypatch.setattr(dataset, 'format_results', fake_format_results)

    outputs = [{'pts_bbox': {}}]
    assert dataset.evaluate(
        outputs,
        pklfile_prefix='/tmp/eval/result',
        submission_prefix='/tmp/eval/submission') == {}
    assert captured == {
        'results': outputs,
        'pklfile_prefix': '/tmp/eval/result',
        'submission_prefix': '/tmp/eval/submission',
    }


@pytest.mark.parametrize('method_name,outputs', [
    ('bbox2result_kitti', [{}]),
    ('bbox2result_kitti2d', [[]]),
])
def test_tj4d_submission_preserves_six_digit_sample_ids(
        method_name, outputs, monkeypatch, tmp_path):
    from mmdet3d.datasets.TJ4D_dataset import TJ4DDataset

    dataset = TJ4DDataset.__new__(TJ4DDataset)
    dataset.data_infos = [{
        'image': {'image_idx': 20000, 'image_shape': (10, 20, 3)}
    }]
    if method_name == 'bbox2result_kitti':
        dataset.convert_valid_bboxes = (
            lambda pred_dicts, info: {'bbox': []})

    submission_dir = tmp_path / 'submission'
    getattr(dataset, method_name)(
        outputs, ['Car'], submission_prefix=str(submission_dir))

    assert (submission_dir / '020000.txt').exists()
    assert not (submission_dir / '20000.txt').exists()


def test_aligned_anchor_config_matches_bev_cell_centres():
    from mmcv import Config
    from mmdet3d.core.anchor import build_prior_generator

    config_path = ROOT / (
        'configs/r4det/'
        'TJ4D-R4Det_fgfull_N4_2x4_12e_pretrained_v2_head_no2d_igdr_'
        'balanced_pred_v2_anchor_aligned.py')
    cfg = Config.fromfile(str(config_path))
    generator_cfg = cfg.model.pts_bbox_head.anchor_generator
    assert generator_cfg.type == 'AlignedAnchor3DRangeGenerator'
    # Anchor3DHead receives R4Det's [y, x] feature layout.  x_major=True keeps
    # the same element count but swaps the spatial meaning of both axes.
    assert generator_cfg.get('x_major', False) is False

    generator = build_prior_generator(generator_cfg)
    head_featmap_size = (cfg.model.bev_w_, cfg.model.bev_h_)
    anchors = generator.grid_anchors(
        [head_featmap_size], device='cpu')[0]
    assert tuple(anchors.shape[:3]) == (1, *head_featmap_size)
    anchors = anchors.reshape(-1, anchors.size(-1))
    expected_x = torch.linspace(0.16, 68.96, cfg.model.bev_h_)
    expected_y = torch.linspace(-39.52, 39.52, cfg.model.bev_w_)
    assert torch.allclose(torch.unique(anchors[:, 0]), expected_x, atol=1e-5)
    assert torch.allclose(torch.unique(anchors[:, 1]), expected_y, atol=1e-5)

    expected_limit = [0, -40, -3, 70.4, 40, 0]
    assert cfg.data.val.pcd_limit_range == expected_limit
    assert cfg.data.test.pcd_limit_range == expected_limit
    # Training does not consume this prediction filter; leave the base config
    # untouched so the anchor-grid experiment does not also change evaluation.
    assert cfg.data.train.dataset.get('pcd_limit_range') is None


def test_concat_conv_fusion_is_batch_and_order_equivariant():
    from mmdet3d.models.fusion_layers.concat_conv_fusion import (
        ConcatConvFusion)

    torch.manual_seed(11)
    fusion = ConcatConvFusion(
        img_channels=3, rad_channels=4, out_channels=5,
        norm_cfg=None, act_cfg=None)
    fusion.eval()
    img = torch.randn((2, 3, 6, 7))
    radar = torch.randn((2, 4, 6, 7))

    with torch.no_grad():
        together = fusion(img, radar)
        separate = torch.cat([
            fusion(img[i:i + 1], radar[i:i + 1]) for i in range(2)
        ], dim=0)
        order = torch.tensor([1, 0])
        permuted = fusion(img[order], radar[order])[order]

    assert torch.allclose(together, separate, atol=1e-6, rtol=1e-6)
    assert torch.allclose(together, permuted, atol=1e-6, rtol=1e-6)


def test_balanced_predictive_rssm_is_sample_independent_and_logs_truthfully():
    from mmdet3d.models.fusion_layers.rssm_fusion import (
        BalancedPredictiveRSSMFusion)

    torch.manual_seed(13)
    fusion = BalancedPredictiveRSSMFusion(
        in_channels=4,
        out_channels=4,
        kernel_size=3,
        latent_dim=4,
        hidden_dim=8,
        action_dim=0,
        kl_scale=0.7,
        min_std=0.1,
        init_std=0.2,
        beta_dyn=1.0,
        beta_rep=0.1,
        free_nats_per_cell=1.0,
        pred_weight=3.0,
        align_kernel_size=3,
        align_deform_groups=1,
        align_z_state=True,
        norm_cfg=dict(type='BN', requires_grad=True),
        act_cfg=dict(type='ReLU', inplace=True),
    )
    assert fusion.rssm_index2_loss_key == 'loss_rssm_latent'
    features = torch.randn((2, 4, 5, 7, 2))

    def run_sequence(values):
        fusion.eval()
        fusion.reset_state()
        outputs = []
        with torch.no_grad():
            for step in range(values.shape[-1]):
                output = fusion(
                    values[..., step], use_posterior=True,
                    deterministic=True, detach_state=True)
                outputs.append(output[0])
        return torch.stack(outputs, dim=-1)

    together = run_sequence(features)
    separate = torch.cat([
        run_sequence(features[i:i + 1]) for i in range(2)
    ], dim=0)
    order = torch.tensor([1, 0])
    permuted = run_sequence(features[order])[order]
    assert torch.allclose(together, separate, atol=1e-6, rtol=1e-6)
    assert torch.allclose(together, permuted, atol=1e-6, rtol=1e-6)

    # In training mode the second frame has a prediction target. The combined
    # index-2 objective must equal its two explicitly logged components.
    fusion.train()
    fusion.reset_state()
    fusion(features[:, :, :, :, 0], deterministic=True)
    outputs = fusion(
        features[:, :, :, :, 1], deterministic=True)
    _, _, combined, _, _, stats = outputs
    assert torch.allclose(
        combined,
        stats['stat_kl_scaled_mean']
        + stats['stat_pred_weighted_mean'],
        atol=1e-6, rtol=1e-6)


def test_reorganized_projection_maps_augmented_box_corners_end_to_end():
    from mmdet3d.models.detectors.R4Det import R4Det

    detector = R4Det.__new__(R4Det)
    boxes = LiDARInstance3DBoxes(torch.tensor([
        [10.0, 2.0, -1.0, 4.0, 2.0, 1.5, 0.35],
    ]), box_dim=7, origin=(0.5, 0.5, 0))
    corners = boxes.corners[0].numpy()
    homogeneous = np.concatenate(
        [corners, np.ones((corners.shape[0], 1))], axis=1)

    angle = 0.31
    lidar_aug = np.array([
        [1.04 * np.cos(angle), -1.04 * np.sin(angle), 0.0, 1.2],
        [1.04 * np.sin(angle), 1.04 * np.cos(angle), 0.0, -0.7],
        [0.0, 0.0, 1.04, 0.2],
        [0.0, 0.0, 0.0, 1.0],
    ])
    augmented = (lidar_aug @ homogeneous.T).T

    lidar2cam = np.array([
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, 1.5],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ])
    cam2img = np.array([
        [700.0, 0.0, 320.0, 0.0],
        [0.0, 700.0, 240.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ])
    post_rot2 = np.array([[0.0, -1.1], [1.2, 0.0]])
    post_trans2 = np.array([7.0, -3.0])
    post_rot = np.eye(3)
    post_rot[:2, :2] = post_rot2
    post_trans = np.zeros(3)
    post_trans[:2] = post_trans2

    original_camera = cam2img @ lidar2cam @ homogeneous.T
    original_uv = original_camera[:2] / original_camera[2:3]
    expected_uv = post_rot2 @ original_uv + post_trans2[:, None]

    img_meta = {
        'cam2img': cam2img,
        'lidar2cam': lidar2cam,
        'lidar2img': np.zeros((4, 4)),
        'lidar_aug_matrix': lidar_aug,
        'cam_aware': (
            np.eye(3), np.zeros(3), cam2img, post_rot, post_trans),
    }
    output_meta = detector.reorganize_lidar2img([img_meta])[0]
    projected = output_meta['final_lidar2img'] @ augmented.T
    actual_uv = projected[:2] / projected[2:3]

    assert np.all(projected[2] > 0)
    assert np.allclose(actual_uv, expected_uv, atol=1e-6)


def test_reorganized_projection_defaults_missing_lidar_aug_to_identity():
    from mmdet3d.models.detectors.R4Det import R4Det

    detector = R4Det.__new__(R4Det)
    lidar2cam = np.array([
        [0.0, -1.0, 0.0, 0.2],
        [0.0, 0.0, -1.0, 1.5],
        [1.0, 0.0, 0.0, -0.5],
        [0.0, 0.0, 0.0, 1.0],
    ])
    cam2img = np.array([
        [700.0, 0.0, 320.0, 0.0],
        [0.0, 700.0, 240.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ])
    img_meta = {
        'cam2img': cam2img,
        'lidar2cam': lidar2cam,
        'lidar2img': np.zeros((4, 4)),
        'cam_aware': (
            np.eye(3), np.zeros(3), cam2img, np.eye(3), np.zeros(3)),
    }

    output_meta = detector.reorganize_lidar2img([img_meta])[0]

    assert np.allclose(
        output_meta['final_lidar2img'], cam2img @ lidar2cam, atol=1e-6)


