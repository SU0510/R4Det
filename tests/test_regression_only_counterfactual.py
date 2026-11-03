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


def _make_head():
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
    with pytest.raises(ValueError, match='eval-only'):
        head([torch.randn(1, 4, 3, 5)],
             reg_feats=[torch.randn(1, 4, 3, 5)])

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
