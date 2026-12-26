"""Contracts for the eval-only pre-RSSM regression counterfactual."""

from pathlib import Path
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import training_old_version
training_old_version.use_old_version()

from mmcv import Config, ConfigDict
from mmdet3d.models.dense_heads.anchor3d_head import Anchor3DHead


BASE_CONFIG = ROOT / (
    'configs/r4det/'
    'TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0.py')
COUNTERFACTUAL_CONFIG = ROOT / (
    'configs/r4det/'
    'TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0_'
    'regression_pre_rssm_counterfactual_20261103.py')
TRAIN_CONFIG = ROOT / (
    'configs/r4det/'
    'TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0_'
    'regression_pre_rssm_matched24e_gpu4_20261103.py')


def _make_head(allow_train_reg_feats=False):
    return Anchor3DHead(
        num_classes=2,
        in_channels=4,
        feat_channels=4,
        anchor_generator=dict(
            type='Anchor3DRangeGenerator',
            ranges=[[0., 0., 0., 1., 1., 0.]],
            sizes=[[2., 4., 2.]],
            rotations=[0., 1.57]),
        train_cfg=None,
        test_cfg=ConfigDict(
            nms_pre=4, score_thr=0., max_num=10,
            use_rotate_nms=True, nms_thr=.1),
        loss_cls=dict(type='FocalLoss', use_sigmoid=True),
        use_iou_branch=True,
        allow_train_reg_feats=allow_train_reg_feats,
    ).eval()


def test_default_head_path_remains_direct_feature_readout():
    torch.manual_seed(7)
    head = _make_head()
    feat = torch.randn(2, 4, 3, 5)

    with torch.no_grad():
        actual = head([feat])
        expected = (
            head.conv_cls(feat),
            head.conv_reg(feat),
            head.conv_dir_cls(feat),
        )

    for got, want in zip(actual, expected):
        assert torch.equal(got[0], want)


def test_counterfactual_mixes_fused_cls_with_pre_rssm_geometry():
    torch.manual_seed(11)
    head = _make_head()
    fused = torch.randn(2, 4, 3, 5)
    pre_rssm = torch.randn(2, 4, 3, 5)

    with torch.no_grad():
        fused_out = head([fused])
        pre_out = head([pre_rssm])
        mixed_out = head([fused], reg_feats=[pre_rssm])

    # Classification and its quality path are bit-identical to RSSM-fused.
    cls_quality = head._quality_score_logits(fused).sigmoid()
    assert torch.equal(head._iou_preds[0], cls_quality)
    assert torch.equal(mixed_out[0][0], fused_out[0][0])
    # Bbox and direction are bit-identical to the pre-RSSM-only readout.
    assert torch.equal(mixed_out[1][0], pre_out[1][0])
    assert torch.equal(mixed_out[2][0], pre_out[2][0])
    assert not torch.equal(mixed_out[1][0], fused_out[1][0])


def test_counterfactual_fails_closed_on_bad_shape_or_training_mode():
    head = _make_head()
    head.train()
    with pytest.raises(ValueError, match='allow_train_reg_feats'):
        head([torch.randn(1, 4, 3, 5)],
             reg_feats=[torch.randn(1, 4, 3, 5)])


def test_train_time_routing_is_explicit_and_keeps_cls_on_fused_feat():
    torch.manual_seed(19)
    head = _make_head(allow_train_reg_feats=True)
    head.train()
    fused = torch.randn(2, 4, 3, 5)
    pre_rssm = torch.randn(2, 4, 3, 5)

    with torch.no_grad():
        mixed = head([fused], reg_feats=[pre_rssm])
        fused_cls = head.conv_cls(fused)
        pre_bbox = head.conv_reg(pre_rssm)
        pre_dir = head.conv_dir_cls(pre_rssm)

    assert torch.equal(mixed[0][0], fused_cls)
    assert torch.equal(mixed[1][0], pre_bbox)
    assert torch.equal(mixed[2][0], pre_dir)
    assert not torch.equal(mixed[1][0], head.conv_reg(fused))

    head.eval()
    with pytest.raises(ValueError, match='shape mismatch'):
        head([torch.randn(1, 4, 3, 5)],
             reg_feats=[torch.randn(1, 4, 2, 5)])


def test_counterfactual_config_changes_only_the_eval_routing_flag():
    base = Config.fromfile(str(BASE_CONFIG))
    counterfactual = Config.fromfile(str(COUNTERFACTUAL_CONFIG))

    assert counterfactual.model.counterfactual_regression_from_pre_rssm is True
    assert base.model.get('counterfactual_regression_from_pre_rssm', False) is False
    assert counterfactual.data == base.data
    assert counterfactual.optimizer == base.optimizer
    assert counterfactual.runner == base.runner
    assert counterfactual.model.temporal_fusion == base.model.temporal_fusion
    assert counterfactual.model.pts_bbox_head == base.model.pts_bbox_head

    without_flag = Config.fromfile(str(COUNTERFACTUAL_CONFIG))
    without_flag.model.pop('counterfactual_regression_from_pre_rssm')
    assert without_flag.model == base.model


def test_train_config_changes_only_routing_and_single_gpu_accumulation():
    base = Config.fromfile(str(BASE_CONFIG))
    train = Config.fromfile(str(TRAIN_CONFIG))

    assert train.model.train_regression_from_pre_rssm is True
    assert train.model.pts_bbox_head.allow_train_reg_feats is True
    assert train.model.get('counterfactual_regression_from_pre_rssm', False) is False
    assert train.data == base.data
    assert train.runner == base.runner
    assert train.optimizer == base.optimizer
    assert train.lr_config == base.lr_config
    assert train.custom_hooks == base.custom_hooks
    assert train.model.temporal_fusion == base.model.temporal_fusion
    assert train.optimizer_config.cumulative_iters == 6
    assert base.optimizer_config.cumulative_iters == 2
    assert train.load_from.endswith('/checkpoints/pretrained_tj4d.pth')



def test_forward_pts_train_forwards_pre_rssm_reg_feats_to_head():
    from mmdet3d.models.detectors.R4Det import R4Det

    class FakeHead:

        def __init__(self):
            self.reg_feats = None

        def __call__(self, feats, cls_logit_residual=None, reg_feats=None):
            self.reg_feats = reg_feats
            return (
                torch.zeros(1, requires_grad=True),
                torch.zeros(1, requires_grad=True),
                None,
            )

        def loss(self, *args, **kwargs):
            return {'loss_fake': torch.zeros((), requires_grad=True)}

    class FakeDetector:
        pass

    detector = FakeDetector()
    detector.ped_center_head = None
    detector.pts_bbox_head = FakeHead()
    detector._rssm_cls_logit_residual = None
    fused = [torch.randn(1, 4, 3, 5)]
    pre_rssm = [torch.randn(1, 4, 3, 5)]

    losses, _ = R4Det.forward_pts_train(
        detector, fused, [None], [None], [None], reg_feats=pre_rssm)

    assert detector.pts_bbox_head.reg_feats is pre_rssm
    assert 'loss_fake' in losses

