from types import SimpleNamespace

import torch

import me_rssm.sgcb  # noqa: F401
from mmcv import Config
from mmdet3d.core import LiDARInstance3DBoxes
from mmdet3d.models.builder import build_head
from mmdet3d.models.dense_heads.train_mixins import apply_safe_band_weights
from me_rssm.sgcb.quality import (
    DenseQualityHead, boundary_ranking_loss, metric_quality_targets,
    select_basq_candidates, semantic_hierarchy_focal_loss,
    topk_membership_loss)
from test_sgcb_head import (B, CTX_CH, SGCB_CFG, _base_head_cfg, _make_ctx,
                            _make_feats, _make_train_targets)


BASQ_QUALITY_CFG = dict(
    enabled=True,
    hidden_dims=32,
    ctx_channels=2 * CTX_CH,
    radar_channels=1,
    class_thresholds=[0.25, 0.25, 0.5, 0.5],
    target_temperature=0.05,
    qfl_beta=2.0,
    loss_weight=0.25,
    candidate_mining='deployment',
    nms_pre=100,
    boundary_lower_ratio=0.8,
    boundary_upper_ratio=1.2,
    tail_classes=[0, 3],
    tail_per_class=8,
    use_sgcb_uncertainty=True,
    rank_weight=0.20,
    rank_margin=1.0,
    rank_negatives_per_class=8,
    topk_weight=0.05,
    topk_ring_only=True,
    iou_chunk_size=64)

BASQ_HIERARCHY_CFG = dict(
    enabled=True,
    groups=[[0, 1], [2, 3]],
    loss_weight=0.10,
    focal_alpha=0.25,
    focal_gamma=2.0)

BASQ_SAFE_BAND_CFG = dict(
    enabled=True,
    weight=0.10,
    class_ranges={
        0: [0.20, 0.25],
        1: [0.20, 0.25],
        2: [0.35, 0.50],
        3: [0.35, 0.50]},
    protect_best_match=True)


def _build_basq_head():
    cfg = _base_head_cfg()
    cfg.update(
        type='SGCBAnchor3DHead',
        sgcb=dict(SGCB_CFG),
        quality=dict(BASQ_QUALITY_CFG),
        hierarchy=dict(BASQ_HIERARCHY_CFG),
        safe_band=dict(BASQ_SAFE_BAND_CFG))
    head = build_head(cfg)
    base_cfg = _base_head_cfg()
    base_cfg['type'] = 'Anchor3DHead'
    base = build_head(base_cfg)
    head.init_weights()
    base.init_weights()
    head.load_state_dict(base.state_dict(), strict=False)
    return head, base


def test_basq_candidate_miner_matches_deployment_boundary():
    labels = torch.full((300,), 4, dtype=torch.long)
    labels[[5, 150]] = torch.tensor([0, 3])
    raw = torch.arange(300 * 4, dtype=torch.float32).reshape(300, 4)
    delta = torch.zeros_like(raw)
    first, first_rank = select_basq_candidates(
        labels, raw, delta, nms_pre=100, boundary_lower_ratio=0.8,
        boundary_upper_ratio=1.2, tail_classes=[0, 3], tail_per_class=4)
    second, second_rank = select_basq_candidates(
        labels, raw, delta, nms_pre=100, boundary_lower_ratio=0.8,
        boundary_upper_ratio=1.2, tail_classes=[0, 3], tail_per_class=4)
    assert torch.equal(first, second)
    assert torch.equal(first_rank, second_rank)
    selected = set(first.tolist())
    assert {5, 150}.issubset(selected)
    assert set(range(180, 300)).issubset(selected)
    expected_order = raw.max(dim=1).values.topk(
        120, largest=True, sorted=True).indices
    assert set(expected_order[100:120].tolist()).issubset(selected)
    for class_id in (0, 3):
        tail = raw[:, class_id].topk(4).indices.tolist()
        assert set(tail).issubset(selected)
    rank_by_index = dict(zip(first.tolist(), first_rank.tolist()))
    assert rank_by_index[int(expected_order[99])] == 99
    assert rank_by_index[int(expected_order[100])] == 100


def test_boundary_ranking_pushes_positive_above_hard_negative():
    joint = torch.tensor([[-2.0], [2.0]], requires_grad=True)
    raw = joint.detach().clone()
    labels = torch.tensor([0, 1])
    weights = torch.ones(2)
    selected = torch.arange(2)
    loss = boundary_ranking_loss(
        joint, raw, labels, weights, selected, num_classes=1,
        negatives_per_class=1, margin=1.0)
    loss.backward()
    assert joint.grad[0, 0] < 0
    assert joint.grad[1, 0] > 0


def test_topk_membership_separates_cutoff_sides():
    labels = torch.ones(12, dtype=torch.long)
    weights = torch.ones(12)
    selected = torch.arange(12)
    ranks = torch.arange(12)
    perfect = torch.tensor(
        [[-5.0], [-5.0], [-5.0], [-5.0],
         [5.0], [5.0], [-5.0], [-5.0],
         [-5.0], [-5.0], [-5.0], [-5.0]], requires_grad=True)
    inverted = -perfect.detach().clone().requires_grad_()
    perfect_loss = topk_membership_loss(
        perfect, labels, weights, selected, ranks, nms_pre=6,
        boundary_lower_rank=4, boundary_upper_rank=8, ring_only=True)
    inverted_loss = topk_membership_loss(
        inverted, labels, weights, selected, ranks, nms_pre=6,
        boundary_lower_rank=4, boundary_upper_rank=8, ring_only=True)
    assert perfect_loss < inverted_loss
    perfect_loss.backward()
    assert torch.isfinite(perfect.grad).all()


def test_hierarchy_focal_uses_semantic_groups():
    logits = torch.zeros(4, 2, requires_grad=True)
    labels = torch.tensor([0, 1, 2, 4])
    weights = torch.ones(4)
    selected = torch.arange(4)
    mapping = torch.tensor([0, 0, 1, 1])
    loss = semantic_hierarchy_focal_loss(
        logits, labels, weights, selected, mapping)
    loss.backward()
    assert logits.grad[0, 0] < 0
    assert logits.grad[0, 1] > 0
    assert logits.grad[2, 1] < 0
    assert (logits.grad[3] > 0).all()


def test_quality_uncertainty_inputs_are_detached():
    head = DenseQualityHead(
        in_channels=8, num_classes=4, num_anchors=2, box_code_size=7,
        ctx_channels=12, radar_channels=1, hidden_dims=8,
        uncertainty_channels=8)
    head.init_weights()
    x = torch.randn(1, 8, 5, 6, requires_grad=True)
    cls_score = torch.randn(1, 8, 5, 6, requires_grad=True)
    bbox_pred = torch.randn(1, 14, 5, 6, requires_grad=True)
    logvar = torch.randn(60, 7, requires_grad=True)
    gate = torch.randn(60, 1, requires_grad=True)
    ctx = dict(
        h=torch.randn(1, 6, 6, 5, requires_grad=True),
        z=torch.randn(1, 6, 6, 5, requires_grad=True),
        radar_occ=torch.rand(1, 1, 5, 6, requires_grad=True),
        sgcb_aux=dict(logvar=logvar, gate=gate))
    delta = head(x, cls_score, bbox_pred, ctx)
    delta.sum().backward()
    for tensor in (x, cls_score, bbox_pred, ctx['h'], ctx['z'],
                   ctx['radar_occ'], logvar, gate):
        assert tensor.grad is None
    assert head.out.bias.grad.abs().sum() > 0


def test_basq_zero_init_and_train_only_hierarchy():
    head, base = _build_basq_head()
    head.eval()
    base.eval()
    head.set_sgcb_ctx(_make_ctx())
    feats = _make_feats()
    with torch.no_grad():
        outputs = head(feats)
        base_outputs = base(feats)
    assert torch.count_nonzero(head._quality_deltas[0]) == 0
    assert head._hierarchy_logits == []
    assert torch.equal(outputs[0][0], base_outputs[0][0])
    assert torch.allclose(outputs[1][0], base_outputs[1][0], atol=1e-5)
    head.train()
    head(feats)
    assert len(head._hierarchy_logits) == 1


def test_basq_losses_and_gradient_routing():
    head, _ = _build_basq_head()
    head.train()
    feats = [feat.requires_grad_() for feat in _make_feats()]
    head.set_sgcb_ctx(_make_ctx())
    outputs = head(feats)
    gt_bboxes, gt_labels = _make_train_targets(head)
    losses = head.loss(*outputs, gt_bboxes, gt_labels, [dict(), dict()])
    assert 'loss_sgcb_q' in losses
    assert 'loss_basq_hier' in losses
    assert torch.isfinite(losses['loss_sgcb_q'])
    assert torch.isfinite(losses['loss_basq_hier'])
    losses['loss_sgcb_q'].backward()
    assert head.quality.out.weight.grad.abs().sum() > 0
    assert head.conv_cls.weight.grad is None
    assert head.conv_reg.weight.grad is None
    assert head.sgcb_refiner.delta_head.weight.grad is None
    assert feats[0].grad is None
    losses['loss_basq_hier'].backward()
    assert head.conv_hier.weight.grad.abs().sum() > 0
    assert feats[0].grad.abs().sum() > 0
    assert head.conv_cls.weight.grad is None
    assert head.conv_reg.weight.grad is None
    assert head._quality_deltas == []
    assert head._hierarchy_logits == []
    assert head._basq_last_metrics['candidates'] > 0


def test_safe_band_only_changes_ignored_background_weights():
    labels = torch.tensor([4, 4, 2, 4, 4])
    weights = torch.tensor([0.0, 1.0, 1.0, 0.0, 0.0])
    overlaps = torch.tensor([0.10, 0.22, 0.40, 0.24, 0.19])
    original_labels = labels.clone()
    cfg = dict(
        enabled=True, weight=0.1, class_ranges={2: [0.2, 0.5]},
        protect_best_match=True)
    assigner = SimpleNamespace(neg_iou_thr=0.2, pos_iou_thr=0.5)
    count = apply_safe_band_weights(
        labels, weights, overlaps, 4, 2, cfg, assigner)
    assert count == 1
    assert torch.equal(labels, original_labels)
    assert torch.allclose(weights, torch.tensor([0.0, 1.0, 1.0, 0.1, 0.0]))


def test_quality_real_iou_target_mode_matches_gfl_semantics():
    candidate = torch.tensor([[0.85, 0.0, 0.0, 2.0, 4.0, 1.0, 0.0]])
    gt = LiDARInstance3DBoxes(
        torch.tensor([[0.0, 0.0, 0.0, 2.0, 4.0, 1.0, 0.0],
                      [0.0, 0.0, 0.0, 2.0, 4.0, 1.0, 0.0]]), box_dim=7)
    soft = metric_quality_targets(
        candidate, gt, torch.tensor([0, 2]),
        torch.tensor([0.25, 0.25, 0.5, 0.5]), 0.05)
    real = metric_quality_targets(
        candidate, gt, torch.tensor([0, 2]),
        torch.tensor([0.25, 0.25, 0.5, 0.5]), 0.05, target_mode='real_iou')
    # real_iou exposes the raw rotated 3D IoU on ONE scale for positives and
    # negatives; threshold_soft squashes the same IoU per class threshold.
    assert 0.35 < real[0, 0] < 0.45
    assert torch.allclose(real[0, 0], real[0, 2])
    assert real[0, 1] == 0 and real[0, 3] == 0
    assert 0.90 < soft[0, 0] < 0.99
    assert torch.allclose(
        soft[0, 2], torch.sigmoid((real[0, 2] - 0.5) / 0.05), atol=1e-6)
    try:
        metric_quality_targets(
            candidate, gt, torch.tensor([0, 2]),
            torch.tensor([0.25, 0.25, 0.5, 0.5]), 0.05, target_mode='nope')
    except ValueError:
        pass
    else:
        raise AssertionError('unknown target_mode must be rejected')


def _build_masked_clamped_head():
    quality_cfg = dict(BASQ_QUALITY_CFG)
    quality_cfg.update(delta_clamp=2.0, class_mask=[False, True, True, True])
    cfg = _base_head_cfg()
    cfg.update(
        type='SGCBAnchor3DHead',
        sgcb=dict(SGCB_CFG),
        quality=dict(quality_cfg),
        hierarchy=dict(BASQ_HIERARCHY_CFG),
        safe_band=dict(BASQ_SAFE_BAND_CFG))
    head = build_head(cfg)
    head.init_weights()
    return head


def test_quality_class_mask_and_clamp_bound_deployment_delta():
    head = _build_masked_clamped_head()
    # Inflate the zero-init output layer so the unclamped delta exceeds the
    # bound and every enabled class has nonzero channels.
    torch.nn.init.normal_(head.quality.out.weight, std=2.0)
    torch.nn.init.normal_(head.quality.out.bias, std=2.0)
    head.eval()
    head.set_sgcb_ctx(_make_ctx())
    with torch.no_grad():
        head(_make_feats())
    delta = head._quality_deltas[0]
    b, c_out, h, w = delta.shape
    per_anchor_class = delta.reshape(b, head.num_anchors, head.num_classes,
                                     h, w)
    # Pedestrian is gated at the architecture level: its channels stay
    # exactly zero in training AND deployment (252.5: one trained config).
    assert torch.count_nonzero(per_anchor_class[:, :, 0]) == 0
    assert torch.count_nonzero(per_anchor_class[:, :, 1:]) > 0
    assert float(delta.abs().max()) <= 2.0 + 1e-6


def test_quality_class_mask_blocks_masked_class_gradient():
    head = _build_masked_clamped_head()
    head.train()
    feats = [feat.requires_grad_() for feat in _make_feats()]
    head.set_sgcb_ctx(_make_ctx())
    outputs = head(feats)
    gt_bboxes, gt_labels = _make_train_targets(head)
    losses = head.loss(*outputs, gt_bboxes, gt_labels, [dict(), dict()])
    assert torch.isfinite(losses['loss_sgcb_q'])
    losses['loss_sgcb_q'].backward()
    grad = head.quality.out.weight.grad.reshape(
        head.num_anchors, head.num_classes, -1)
    assert torch.count_nonzero(grad[:, 0]) == 0
    assert grad[:, 1:].abs().sum() > 0


def test_formal_basq_head_identity_at_init():
    """Formal-config head is a true no-op at init: given identical base
    weights its forward is bit-identical to the plain Anchor3DHead, the
    precondition for the single-variable BASQ-vs-SGCB-Q claim."""
    formal = Config.fromfile(
        'configs/r4det/'
        'TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_basq_18e.py')
    head_cfg = formal.model.pts_bbox_head
    cfg = _base_head_cfg()
    cfg.update(
        type='SGCBAnchor3DHead',
        sgcb=dict(head_cfg.sgcb),
        quality=dict(head_cfg.quality),
        hierarchy=dict(head_cfg.hierarchy),
        safe_band=dict(head_cfg.safe_band))
    head = build_head(cfg)
    base_cfg = _base_head_cfg()
    base_cfg['type'] = 'Anchor3DHead'
    base = build_head(base_cfg)
    head.init_weights()
    base.init_weights()
    head.load_state_dict(base.state_dict(), strict=False)
    # New-key plumbing survives the formal merge and the build.
    assert head._quality_target_mode == 'real_iou'
    assert head._quality_class_mask == [False, True, True, True]
    assert head.quality.delta_clamp == 2.0
    head.eval()
    base.eval()
    head.set_sgcb_ctx(_make_ctx())
    with torch.no_grad():
        outputs = head(_make_feats())
        base_outputs = base(_make_feats())
    assert torch.equal(outputs[0][0], base_outputs[0][0])
    assert torch.allclose(outputs[1][0], base_outputs[1][0], atol=1e-5)
    assert torch.count_nonzero(head._quality_deltas[0]) == 0


def test_formal_basq_config_keeps_repro_protocol():
    cfg = Config.fromfile(
        'configs/r4det/'
        'TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_basq_18e.py')
    head_cfg = cfg.model.pts_bbox_head
    assert head_cfg.type == 'SGCBAnchor3DHead'
    assert head_cfg.quality.candidate_mining == 'deployment'
    assert head_cfg.quality.use_sgcb_uncertainty
    assert head_cfg.quality.target_mode == 'real_iou'
    assert head_cfg.quality.delta_clamp == 2.0
    assert head_cfg.quality.class_mask == [False, True, True, True]
    assert head_cfg.hierarchy.enabled
    assert head_cfg.safe_band.enabled
    assert 'existence' not in head_cfg
    assert cfg.data.samples_per_gpu == 2
    assert cfg.optimizer_config.cumulative_iters == 6
    assert cfg.runner.max_epochs == 18
    assert cfg.checkpoint_config.interval == 2
    assert cfg.resume_from is None
