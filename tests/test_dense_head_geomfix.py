"""Contracts for the 2026-10-20 dense-head geometry repair package G."""
from pathlib import Path
import math
import sys

import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import training_old_version
training_old_version.use_old_version()

from mmcv import Config
from mmcv import ConfigDict
import mmdet3d.models.losses.rotated_iou_loss as rotated_loss_module
from mmdet3d.core.anchor.anchor_3d_generator import (
    AlignedAnchor3DRangeGenerator)
from mmdet3d.models.dense_heads.anchor3d_head import Anchor3DHead
from mmdet3d.models.detectors.R4Det import R4Det
from mmdet3d.models.losses.rotated_iou_loss import RotatedIoU3DLoss

C0_CONFIG = ROOT / 'configs/r4det/TJ4D-R4Det_dense_head_c0_control_20261020.py'
LOWLR_C0_CONFIG = ROOT / (
    'configs/r4det/TJ4D-R4Det_dense_head_c0_lowlr_calibration_20261022.py')
G_CONFIG = ROOT / (
    'configs/r4det/TJ4D-R4Det_dense_head_g_legacy_geomfix_20261021.py')
LOWLR_G_CONFIG = ROOT / (
    'configs/r4det/TJ4D-R4Det_dense_head_g_legacy_geomfix_lowlr_matched_20261022.py')


def _box_bev_vertices(box):
    """MMCV clockwise-yaw rectangle vertices in float64."""
    x, y = float(box[0]), float(box[1])
    width, length = float(box[3]), float(box[4])
    angle = float(box[6])
    cos, sin = math.cos(angle), math.sin(angle)
    local = torch.tensor([
        [-width / 2.0, length / 2.0],
        [-width / 2.0, -length / 2.0],
        [width / 2.0, -length / 2.0],
        [width / 2.0, length / 2.0],
    ], dtype=torch.float64)
    rotation = torch.tensor(
        [[cos, -sin], [sin, cos]], dtype=torch.float64)
    return (local @ rotation.T +
            torch.tensor([x, y], dtype=torch.float64)).numpy()


def _clip_convex_polygon(subject, clipper):
    """Sutherland-Hodgman clipping for counter-clockwise polygons."""
    def cross(a, b):
        return a[0] * b[1] - a[1] * b[0]

    def line_intersection(p, r, q, s):
        t = cross(q - p, s) / cross(r, s)
        return p + t * r

    output = list(subject)
    for i, edge_start in enumerate(clipper):
        edge_end = clipper[(i + 1) % len(clipper)]
        edge = edge_end - edge_start
        inp, output = output, []
        if not inp:
            break
        previous = inp[-1]
        previous_inside = cross(edge, previous - edge_start) >= 0.0
        for current in inp:
            current_inside = cross(edge, current - edge_start) >= 0.0
            if current_inside:
                if not previous_inside:
                    output.append(line_intersection(
                        previous, current - previous, edge_start, edge))
                output.append(current)
            elif previous_inside:
                output.append(line_intersection(
                    previous, current - previous, edge_start, edge))
            previous, previous_inside = current, current_inside
    return output


def _polygon_area(polygon):
    if len(polygon) < 3:
        return 0.0
    twice_area = 0.0
    for i, point in enumerate(polygon):
        next_point = polygon[(i + 1) % len(polygon)]
        twice_area += point[0] * next_point[1] - next_point[0] * point[1]
    return abs(twice_area) * 0.5


def _reference_bottom_rotated_iou_3d(pred, target):
    """Independent float64 reference for bottom-origin 3D rotated IoU."""
    pred_vertices = _box_bev_vertices(pred)
    target_vertices = _box_bev_vertices(target)
    intersection_area = _polygon_area(
        _clip_convex_polygon(pred_vertices, target_vertices))
    intersection_height = max(
        0.0,
        min(float(pred[2] + pred[5]), float(target[2] + target[5])) -
        max(float(pred[2]), float(target[2])))
    intersection = intersection_area * intersection_height
    pred_volume = float(pred[3] * pred[4] * pred[5])
    target_volume = float(target[3] * target[4] * target[5])
    return intersection / (pred_volume + target_volume - intersection)


def test_g_config_keeps_legacy_local_xy_order_and_uses_real_head_grid():
    cfg = Config.fromfile(str(G_CONFIG))
    assert cfg.model.dense_head_only is True
    head_cfg = cfg.model.pts_bbox_head
    assert head_cfg.loss_bbox3d.type == 'RotatedIoU3DLoss'
    assert head_cfg.loss_bbox3d.box_origin == 'bottom'
    assert head_cfg.anchor_generator.type == 'AlignedAnchor3DRangeGenerator'
    assert head_cfg.anchor_generator.x_major is False
    assert head_cfg.anchor_generator.sizes == [
        [0.50, 0.60, 1.60],
        [0.60, 0.80, 1.69],
        [0.75, 0.90, 1.80],
        [0.78, 1.77, 1.60],
        [1.84, 4.56, 1.70],
        [2.66, 10.76, 3.47],
    ]

    generator_cfg = dict(head_cfg.anchor_generator)
    generator_cfg.pop('type')
    generator = AlignedAnchor3DRangeGenerator(**generator_cfg)
    anchors = generator.grid_anchors([(248, 216)], device='cpu')[0][0]
    assert tuple(anchors.shape) == (248, 216, 6, 2, 7)
    # [H=y, W=x], cell centres, no x_major transpose.
    assert anchors[..., 0].min().item() == pytest.approx(0.16)
    assert anchors[..., 0].max().item() == pytest.approx(68.96)
    assert anchors[..., 1].min().item() == pytest.approx(-39.52)
    assert anchors[..., 1].max().item() == pytest.approx(39.52)
    assert anchors[0, 0, 0, 0, 3:6].tolist() == pytest.approx([0.5, 0.6, 1.6])
    assert anchors[0, 0, 3, 0, 3:6].tolist() == pytest.approx([0.78, 1.77, 1.6])
    assert anchors[0, 0, 4, 0, 3:6].tolist() == pytest.approx([1.84, 4.56, 1.7])
    assert anchors[0, 0, 5, 0, 3:6].tolist() == pytest.approx([2.66, 10.76, 3.47])


def test_c0_keeps_source_parameterization_and_matches_g_budget():
    c0 = Config.fromfile(str(C0_CONFIG))
    g = Config.fromfile(str(G_CONFIG))
    assert c0.model.dense_head_only is True
    assert (c0.model.pts_bbox_head.anchor_generator.sizes[3:] ==
            g.model.pts_bbox_head.anchor_generator.sizes[3:] == [
                [0.78, 1.77, 1.6],
                [1.84, 4.56, 1.7],
                [2.66, 10.76, 3.47]])
    assert c0.runner.max_epochs == g.runner.max_epochs == 4
    assert c0.optimizer == g.optimizer
    assert c0.load_from == g.load_from


def test_lowlr_c0_changes_only_the_preregistered_schedule():
    c0 = Config.fromfile(str(C0_CONFIG))
    lowlr = Config.fromfile(str(LOWLR_C0_CONFIG))
    assert lowlr.model == c0.model
    assert lowlr.lr == pytest.approx(2e-5)
    assert lowlr.runner.max_epochs == 2
    assert lowlr.optimizer.lr == pytest.approx(2e-5)
    assert lowlr.optimizer_config.cumulative_iters == 6
    assert lowlr.lr_config.policy == c0.lr_config.policy
    assert lowlr.load_from == c0.load_from


def test_lowlr_g_matches_c0_budget_and_changes_only_the_g_package():
    c0 = Config.fromfile(str(LOWLR_C0_CONFIG))
    g = Config.fromfile(str(LOWLR_G_CONFIG))
    old_g = Config.fromfile(str(G_CONFIG))

    assert g.lr == c0.lr
    assert g.runner == c0.runner
    assert g.optimizer == c0.optimizer
    assert g.optimizer_config == c0.optimizer_config
    assert g.lr_config == c0.lr_config
    assert g.load_from == c0.load_from
    assert g.data.train == c0.data.train
    assert g.data.val == c0.data.val
    assert g.evaluation == c0.evaluation

    assert g.model.dense_head_only is True
    assert (g.model.pts_bbox_head.anchor_generator ==
            old_g.model.pts_bbox_head.anchor_generator)
    assert (g.model.pts_bbox_head.loss_bbox3d ==
            old_g.model.pts_bbox_head.loss_bbox3d)
    assert g.model.pts_bbox_head.anchor_generator.type == (
        'AlignedAnchor3DRangeGenerator')
    assert g.model.pts_bbox_head.anchor_generator.x_major is False
    assert g.model.pts_bbox_head.loss_bbox3d.type == (
        'RotatedIoU3DLoss')
    assert g.model.pts_bbox_head.loss_bbox3d.box_origin == 'bottom'


def test_bottom_origin_is_converted_without_detaching(monkeypatch):
    seen = {}

    def fake_diff_iou(pred, target):
        seen['pred'] = pred.detach().clone()
        seen['target'] = target.detach().clone()
        return pred[..., 2] - target[..., 2]

    monkeypatch.setattr(rotated_loss_module, 'diff_iou_rotated_3d',
                        fake_diff_iou)
    pred = torch.tensor([
        [0.0, 0.0, 0.25, 2.0, 4.0, 2.0, 0.0],
        [1.0, 2.0, 0.50, 3.0, 5.0, 4.0, 0.3],
    ], requires_grad=True)
    target = torch.tensor([
        [0.0, 0.0, 0.00, 2.0, 4.0, 2.0, 0.0],
        [1.0, 2.0, 0.25, 3.0, 5.0, 4.0, 0.3],
    ])
    loss = RotatedIoU3DLoss(
        box_origin='bottom', loss_weight=1.0)(
            pred, target, reduction_override='none')
    assert seen['pred'].reshape(-1, 7)[:, 2].tolist() == pytest.approx(
        [1.25, 2.5])
    assert seen['target'].reshape(-1, 7)[:, 2].tolist() == pytest.approx(
        [1.0, 2.25])
    loss.sum().backward()
    assert pred.grad is not None
    assert torch.count_nonzero(pred.grad).item() == 4


@pytest.mark.skipif(not torch.cuda.is_available(), reason='MMCV 3D IoU needs CUDA')
def test_bottom_iou_matches_center_contract_and_has_geometry_gradient():
    device = torch.device('cuda')
    pred_bottom = torch.tensor(
        [[0.0, 0.0, 0.5, 2.0, 4.0, 2.0, 0.0]],
        device=device, requires_grad=True)
    target_bottom = torch.tensor(
        [[0.0, 0.0, 0.0, 2.0, 4.0, 2.0, 0.0]], device=device)
    bottom_loss = RotatedIoU3DLoss(
        box_origin='bottom', loss_weight=1.0)(
            pred_bottom, target_bottom, reduction_override='none')
    assert bottom_loss.item() == pytest.approx(0.4, abs=2e-5)
    bottom_loss.sum().backward()
    # IoU=(2-s)/(2+s), so d(1-IoU)/ds = 4/(2+s)^2 = 0.64 at s=0.5.
    assert pred_bottom.grad[0, 2].item() == pytest.approx(0.64, abs=2e-4)

    pred_center = pred_bottom.detach().clone()
    target_center = target_bottom.clone()
    pred_center[:, 2] += pred_center[:, 5] / 2
    target_center[:, 2] += target_center[:, 5] / 2
    center_loss = RotatedIoU3DLoss(
        box_origin='center', loss_weight=1.0)(
            pred_center, target_center, reduction_override='none')
    assert center_loss.item() == pytest.approx(bottom_loss.item(), abs=2e-5)

    # Different heights make a missing conversion observable.
    pred_short = torch.tensor(
        [[0.0, 0.0, 0.2, 2.0, 4.0, 2.0, 0.1]], device=device)
    target_tall = torch.tensor(
        [[0.0, 0.0, 0.5, 2.0, 4.0, 3.0, 0.1]], device=device)
    left = RotatedIoU3DLoss(
        box_origin='bottom', loss_weight=1.0)(
            pred_short, target_tall, reduction_override='none')
    pred_short_center = pred_short.clone()
    target_tall_center = target_tall.clone()
    pred_short_center[:, 2] += pred_short_center[:, 5] / 2
    target_tall_center[:, 2] += target_tall_center[:, 5] / 2
    right = RotatedIoU3DLoss(
        box_origin='center', loss_weight=1.0)(
            pred_short_center, target_tall_center,
            reduction_override='none')
    assert left.item() == pytest.approx(right.item(), abs=2e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='MMCV 3D IoU needs CUDA')
def test_non_axis_aligned_iou_matches_independent_3d_geometry():
    pred_np = torch.tensor(
        [[2.0, -1.0, 0.4, 4.6, 2.1, 1.7, 0.37]],
        dtype=torch.float64)
    target_np = torch.tensor(
        [[3.1, 0.8, 0.0, 3.2, 5.4, 2.3, -0.56]],
        dtype=torch.float64)
    expected_iou = _reference_bottom_rotated_iou_3d(pred_np[0], target_np[0])

    device = torch.device('cuda')
    pred = pred_np.float().to(device).requires_grad_(True)
    target = target_np.float().to(device)
    loss = RotatedIoU3DLoss(
        box_origin='bottom', loss_weight=1.0)(
            pred, target, reduction_override='none')
    assert loss.item() == pytest.approx(1.0 - expected_iou, abs=2e-5)

    loss.sum().backward()
    assert pred.grad is not None
    assert torch.isfinite(pred.grad).all()
    assert pred.grad.norm().item() > 1e-6
    assert torch.count_nonzero(pred.grad).item() >= 4


def _make_geom_head():
    return Anchor3DHead(
        num_classes=1,
        in_channels=4,
        feat_channels=4,
        use_direction_classifier=False,
        anchor_generator=dict(
            type='Anchor3DRangeGenerator',
            ranges=[[0.0, 0.0, 0.0, 1.0, 1.0, 0.0]],
            sizes=[[2.0, 4.0, 2.0], [3.0, 5.0, 2.0]],
            rotations=[0.0, 1.57],
            reshape_out=False),
        train_cfg=ConfigDict(
            assigner=dict(
                type='MaxIoUAssigner',
                iou_calculator=dict(type='BboxOverlapsNearest3D'),
                pos_iou_thr=0.5, neg_iou_thr=0.3, min_pos_iou=0.3),
            pos_weight=-1),
        test_cfg=ConfigDict(
            nms_pre=10, score_thr=0.0, max_num=10,
            use_rotate_nms=True, nms_thr=0.1),
        loss_cls=dict(type='FocalLoss', use_sigmoid=True),
        loss_bbox3d=dict(
            type='RotatedIoU3DLoss', box_origin='bottom',
            loss_weight=1.0))


def test_head_loss_wires_decoded_iou_into_bbox_gradient(monkeypatch):
    seen = {}

    def fake_diff_iou(pred, target):
        seen['pred'] = pred.detach().clone()
        return (pred[..., 3] - target[..., 3]).abs() + pred[..., 3]

    monkeypatch.setattr(rotated_loss_module, 'diff_iou_rotated_3d',
                        fake_diff_iou)
    head = _make_geom_head()
    anchors = torch.tensor([
        [0.0, 0.0, 0.0, 2.0, 4.0, 2.0, 0.0],
        [0.0, 0.0, 0.0, 2.0, 4.0, 2.0, 1.57],
        [0.0, 0.0, 0.0, 3.0, 5.0, 2.0, 0.0],
        [0.0, 0.0, 0.0, 3.0, 5.0, 2.0, 1.57],
    ])
    bbox_pred = torch.zeros(1, 28, 1, 1, requires_grad=True)
    labels = torch.tensor([[0, 0, 1, 1]])
    bbox_weights = torch.zeros(1, 4, 7)
    bbox_weights[:, :2] = 1.0
    result = head.loss_single(
        cls_score=torch.zeros(1, 4, 1, 1, requires_grad=True),
        bbox_pred=bbox_pred,
        dir_cls_preds=None,
        labels=labels,
        label_weights=torch.ones(1, 4),
        bbox_targets=torch.zeros(1, 4, 7),
        bbox_weights=bbox_weights,
        dir_targets=torch.zeros(1, 4, dtype=torch.long),
        dir_weights=torch.zeros(1, 4),
        iou_pred=None,
        anchors=anchors,
        num_total_samples=4)
    assert result[4] is not None
    result[4].backward()
    assert bbox_pred.grad is not None
    assert torch.count_nonzero(bbox_pred.grad).item() > 0
    # Decoded anchor geometry is bottom-z; the loss receives centre-z.
    assert seen['pred'].reshape(-1, 7)[:, 2].tolist() == pytest.approx(
        [1.0, 1.0])


def test_dense_head_only_freezes_every_other_subtree_in_eval_mode():
    class Dummy(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = nn.Sequential(nn.Linear(2, 2), nn.BatchNorm1d(2))
            self.fusion = nn.Linear(2, 2)
            self.pts_bbox_head = nn.Sequential(nn.Linear(2, 2), nn.BatchNorm1d(2))

    dummy = Dummy()
    R4Det._freeze_for_dense_head_only(dummy)
    assert all(not p.requires_grad for p in dummy.backbone.parameters())
    assert all(not p.requires_grad for p in dummy.fusion.parameters())
    assert all(p.requires_grad for p in dummy.pts_bbox_head.parameters())
    assert dummy.backbone.training is False
    assert dummy.fusion.training is False
    assert dummy.pts_bbox_head.training is True


def test_quality_head_only_can_train_only_the_rssm_residual():
    class DummyHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv_iou = nn.Conv2d(2, 2, 1)
            self.rssm_quality_proj = nn.Sequential(
                nn.Conv2d(4, 3, 1, bias=False),
                nn.ReLU(),
                nn.Conv2d(3, 2, 1, bias=False))

    class Dummy(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = nn.Linear(2, 2)
            self.pts_bbox_head = DummyHead()
            self.quality_trainable_prefixes = (
                'pts_bbox_head.rssm_quality_proj', )

    dummy = Dummy()
    R4Det._freeze_for_quality_head_only(dummy)
    trainable = {name for name, param in dummy.named_parameters()
                 if param.requires_grad}
    assert trainable == {
        'pts_bbox_head.rssm_quality_proj.0.weight',
        'pts_bbox_head.rssm_quality_proj.2.weight',
    }
    assert dummy.backbone.training is False
    assert dummy.pts_bbox_head.conv_iou.training is False
    assert dummy.pts_bbox_head.rssm_quality_proj.training is True


def test_quality_head_only_rejects_unmatched_trainable_prefix():
    class Dummy(nn.Module):
        def __init__(self):
            super().__init__()
            self.pts_bbox_head = nn.Linear(2, 2)
            self.quality_trainable_prefixes = (
                'pts_bbox_head.missing', )
            self._quality_trainable_prefixes_explicit = True

    with pytest.raises(ValueError, match='matched no parameters'):
        R4Det._freeze_for_quality_head_only(Dummy())


def test_quality_head_only_freezes_every_parameter_but_conv_iou():
    class DummyHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv_cls = nn.Conv2d(2, 2, 1)
            self.conv_iou = nn.Conv2d(2, 2, 1)

    class Dummy(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = nn.Sequential(nn.Linear(2, 2), nn.BatchNorm1d(2))
            self.fusion = nn.Linear(2, 2)
            self.pts_bbox_head = DummyHead()

    dummy = Dummy()
    R4Det._freeze_for_quality_head_only(dummy)
    trainable = {name for name, param in dummy.named_parameters()
                 if param.requires_grad}
    assert trainable == {'pts_bbox_head.conv_iou.weight',
                         'pts_bbox_head.conv_iou.bias'}
    assert dummy.backbone.training is False
    assert dummy.fusion.training is False
    assert dummy.pts_bbox_head.training is True
    assert dummy.pts_bbox_head.conv_cls.training is False
    assert dummy.pts_bbox_head.conv_iou.training is True
