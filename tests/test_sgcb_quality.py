import torch

import me_rssm.sgcb  # noqa: F401
from mmcv import Config
from mmdet3d.core import LiDARInstance3DBoxes
from mmdet3d.models.builder import build_head
from mmdet3d.models.dense_heads.anchor3d_head import Anchor3DHead
from me_rssm.sgcb.quality import (DenseQualityHead, metric_quality_targets,
                                  select_quality_candidates,
                                  soft_quality_focal_loss)
from test_sgcb_head import (B, CTX_CH, H, H_XY, SGCB_CFG, W, W_XY,
                            _base_head_cfg, _make_ctx, _make_feats,
                            _make_train_targets)


QUALITY_CFG = dict(
    enabled=True,
    hidden_dims=32,
    ctx_channels=2 * CTX_CH,
    radar_channels=1,
    class_thresholds=[0.25, 0.25, 0.5, 0.5],
    target_temperature=0.05,
    qfl_beta=2.0,
    loss_weight=0.25,
    pool_per_class=16,
    geometry_pool_size=32,
    iou_chunk_size=64)


def _build_quality_head():
    cfg = _base_head_cfg()
    cfg.update(type='SGCBAnchor3DHead', sgcb=dict(SGCB_CFG),
               quality=dict(QUALITY_CFG))
    head = build_head(cfg)
    base_cfg = _base_head_cfg()
    base_cfg['type'] = 'Anchor3DHead'
    base = build_head(base_cfg)
    head.init_weights()
    base.init_weights()
    head.load_state_dict(base.state_dict(), strict=False)
    return head


def test_quality_zero_init_preserves_class_logits():
    head = _build_quality_head()
    head.eval()
    head.set_sgcb_ctx(_make_ctx())
    with torch.no_grad():
        outputs = head(_make_feats())
    assert len(head._quality_deltas) == 1
    assert torch.count_nonzero(head._quality_deltas[0]) == 0
    assert head.quality.out.weight.count_nonzero() == 0
    assert head.quality.out.bias.count_nonzero() == 0


def test_quality_inputs_are_detached():
    head = DenseQualityHead(
        in_channels=8, num_classes=4, num_anchors=2, box_code_size=7,
        ctx_channels=12, radar_channels=1, hidden_dims=8)
    head.init_weights()
    x = torch.randn(1, 8, 5, 6, requires_grad=True)
    cls_score = torch.randn(1, 8, 5, 6, requires_grad=True)
    bbox_pred = torch.randn(1, 14, 5, 6, requires_grad=True)
    ctx = dict(
        h=torch.randn(1, 6, 6, 5, requires_grad=True),
        z=torch.randn(1, 6, 6, 5, requires_grad=True),
        radar_occ=torch.randn(1, 1, 5, 6, requires_grad=True))
    delta = head(x, cls_score, bbox_pred, ctx)
    delta.sum().backward()
    for tensor in (x, cls_score, bbox_pred, ctx['h'], ctx['z'],
                   ctx['radar_occ']):
        assert tensor.grad is None
    assert head.out.bias.grad is not None
    assert head.out.bias.grad.abs().sum() > 0


def test_metric_target_uses_class_threshold_and_full_3d_iou():
    candidate = torch.tensor([[0.85, 0.0, 0.0, 2.0, 4.0, 1.0, 0.0]])
    gt = LiDARInstance3DBoxes(
        torch.tensor([[0.0, 0.0, 0.0, 2.0, 4.0, 1.0, 0.0],
                      [0.0, 0.0, 0.0, 2.0, 4.0, 1.0, 0.0]]), box_dim=7)
    target = metric_quality_targets(
        candidate, gt, torch.tensor([0, 2]),
        torch.tensor([0.25, 0.25, 0.5, 0.5]), 0.05)
    assert 0.90 < target[0, 0] < 0.99
    assert 0.08 < target[0, 2] < 0.16
    assert target[0, 1] == 0
    assert target[0, 3] == 0


def test_quality_candidate_union_is_deterministic():
    labels = torch.tensor([-1, 2, -1, -1, -1, -1])
    scores = torch.tensor([
        [0.1, 0.2, 0.3, 0.4],
        [0.9, 0.1, 0.2, 0.1],
        [0.2, 0.8, 0.1, 0.1],
        [0.1, 0.2, 0.9, 0.1],
        [0.1, 0.2, 0.1, 0.8],
        [0.7, 0.1, 0.1, 0.1],
    ])
    first = select_quality_candidates(labels, scores, 2, 3)
    second = select_quality_candidates(labels, scores, 2, 3)
    assert torch.equal(first, second)
    assert 1 in first
    assert set([0, 2, 3, 4]).issubset(set(first.tolist()))


def test_quality_loss_backpropagates_only_to_quality_head():
    head = _build_quality_head()
    head.train()
    feats = [feat.requires_grad_() for feat in _make_feats()]
    head.set_sgcb_ctx(_make_ctx())
    outputs = head(feats)
    gt_bboxes, gt_labels = _make_train_targets(head)
    losses = head.loss(*outputs, gt_bboxes, gt_labels, [dict(), dict()])
    assert 'loss_sgcb_q' in losses
    assert torch.isfinite(losses['loss_sgcb_q'])
    losses['loss_sgcb_q'].backward()
    assert head.quality.out.bias.grad is not None
    assert head.quality.out.bias.grad.abs().sum() > 0
    assert head.quality.out.weight.grad is not None
    assert head.conv_cls.weight.grad is None
    assert head.conv_reg.weight.grad is None
    assert head.sgcb_refiner.delta_head.weight.grad is None
    assert feats[0].grad is None
    assert head._quality_deltas == []


def test_joint_score_is_applied_before_parent_topk(monkeypatch):
    head = _build_quality_head()
    head.eval()
    head.set_sgcb_ctx(_make_ctx())
    with torch.no_grad():
        cls_scores, bbox_preds, dir_preds = head(_make_feats())
    head._quality_deltas = [torch.full_like(cls_scores[0], 1.25)]
    captured = {}
    original = Anchor3DHead.get_bboxes

    def capture(self, fused_cls, *args, **kwargs):
        captured['cls'] = fused_cls
        return []

    monkeypatch.setattr(Anchor3DHead, 'get_bboxes', capture)
    head.get_bboxes(cls_scores, bbox_preds, dir_preds, [dict(), dict()])
    assert torch.equal(captured['cls'][0], cls_scores[0] + 1.25)
    monkeypatch.setattr(Anchor3DHead, 'get_bboxes', original)


def test_formal_config_keeps_v1_repro_protocol():
    cfg = Config.fromfile(
        'configs/r4det/'
        'TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_q_18e.py')
    assert cfg.model.pts_bbox_head.type == 'SGCBAnchor3DHead'
    assert cfg.model.pts_bbox_head.sgcb.keypoints == \
        'center_4corners_4mids'
    assert cfg.model.pts_bbox_head.quality.enabled
    assert 'existence' not in cfg.model.pts_bbox_head
    assert cfg.data.samples_per_gpu == 2
    assert cfg.optimizer_config.cumulative_iters == 6
    assert cfg.runner.max_epochs == 18
    assert cfg.checkpoint_config.interval == 2
    assert cfg.resume_from is None


def test_soft_qfl_is_finite_at_extreme_logits():
    logits = torch.tensor([[20.0, -20.0]], requires_grad=True)
    target = torch.tensor([[1.0, 0.0]])
    loss = soft_quality_focal_loss(logits, target)
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(logits.grad).all()
