import inspect

import pytest
import torch
from torch import nn

import me_rssm.sgcb  # noqa: F401
from mmcv import Config
from mmdet3d.core import LiDARInstance3DBoxes
from mmdet3d.models.builder import build_head
from mmdet3d.models.dense_heads.anchor3d_head import Anchor3DHead
from me_rssm.sgcb.quality import (
    DenseQualityHead, StateQualityResidual, select_scqr_candidates,
    soft_quality_focal_loss)
from test_sgcb_head import _base_head_cfg


H, W = 5, 6
CTX_CH = 4


def _head_cfg(quality_mode='real'):
    cfg = _base_head_cfg()
    cfg.update(in_channels=8, feat_channels=8)
    cfg.update(
        type='SGCBAnchor3DHead',
        sgcb=dict(
            keypoints='center_4corners_4mids', hidden_dims=8,
            ctx_channels=CTX_CH, loss_nll_weight=0.05,
            loss_gate_weight=0.01, detach_ctx=True),
        quality=dict(
            enabled=True, state_free=True, hidden_dims=8,
            ctx_channels=2 * CTX_CH, radar_channels=1,
            class_thresholds=[0.25, 0.25, 0.5, 0.5],
            target_temperature=0.05, qfl_beta=2.0, loss_weight=0.25,
            candidate_mining='scqr_e', nms_pre=4,
            boundary_lower_ratio=0.5, boundary_upper_ratio=1.5,
            per_class_quota=2, iou_chunk_size=16,
            use_sgcb_uncertainty=False, rank_weight=0.0, topk_weight=0.0),
        state_quality=dict(
            enabled=True, ctx_channels=2 * CTX_CH, hidden_dims=8,
            loss_weight=0.25, train_rssm=False),
        hierarchy=dict(enabled=False),
        safe_band=dict(
            enabled=True, weight=0.1,
            class_ranges={0: [0.2, 0.25], 1: [0.2, 0.25],
                          2: [0.35, 0.5], 3: [0.35, 0.5]},
            protect_best_match=True),
        quality_mode=quality_mode)
    return cfg


def _build_head(quality_mode='real'):
    head = build_head(_head_cfg(quality_mode))
    base_cfg = _base_head_cfg()
    base_cfg.update(in_channels=8, feat_channels=8, type='Anchor3DHead')
    base = build_head(base_cfg)
    head.init_weights()
    base.init_weights()
    head.load_state_dict(base.state_dict(), strict=False)
    return head


def _make_ctx(requires_grad=False):
    torch.manual_seed(3)
    h = torch.randn(1, CTX_CH, W, H)
    z = torch.randn(1, CTX_CH, W, H)
    radar = torch.rand(1, 1, H, W)
    if requires_grad:
        h.requires_grad_()
        z.requires_grad_()
    return dict(h=h, z=z, h_cur=h, z_cur=z, radar_occ=radar)


def _make_feats():
    torch.manual_seed(4)
    return [torch.randn(1, 8, H, W)]


def _make_targets(head):
    anchors = head.anchor_generator.grid_anchors(
        [(H, W)], device='cpu')[0].reshape(-1, 7)
    for row, anchor in enumerate(anchors):
        if (torch.allclose(anchor[3:6], torch.tensor([1.84, 4.56, 1.70]),
                           atol=1e-4)
                and abs(float(anchor[6])) < 1e-3):
            box = anchor.clone()
            break
    else:
        raise AssertionError('no car anchor in test grid')
    gt_bboxes = [LiDARInstance3DBoxes(box.unsqueeze(0).clone(), box_dim=7)]
    return gt_bboxes, [torch.tensor([2], dtype=torch.long)]


def _set_nonzero_quality_weights(head):
    with torch.no_grad():
        nn.init.normal_(head.quality.out.weight, std=0.05)
        nn.init.constant_(head.quality.out.bias, 0.1)
        nn.init.normal_(head.state_quality.out.weight, std=0.1)


def test_state_free_base_quality_ignores_hz():
    quality = DenseQualityHead(
        in_channels=8, num_classes=4, num_anchors=2, box_code_size=7,
        ctx_channels=12, radar_channels=1, hidden_dims=8, state_free=True)
    quality.init_weights()
    with torch.no_grad():
        nn.init.normal_(quality.out.weight, std=0.1)
    torch.manual_seed(5)
    x = torch.randn(1, 8, H, W)
    cls_score = torch.randn(1, 8, H, W)
    bbox_pred = torch.randn(1, 14, H, W)
    radar = torch.rand(1, 1, H, W)
    ctx_a = dict(
        h=torch.randn(1, 6, W, H), z=torch.randn(1, 6, W, H),
        radar_occ=radar)
    ctx_b = dict(
        h=torch.randn(1, 6, W, H) * 100, z=torch.randn(1, 6, W, H) * -100,
        radar_occ=radar)
    output_a = quality(x, cls_score, bbox_pred, ctx_a)
    output_b = quality(x, cls_score, bbox_pred, ctx_b)
    output_no_state = quality(
        x, cls_score, bbox_pred, dict(radar_occ=radar))
    assert torch.equal(output_a, output_b)
    assert torch.equal(output_a, output_no_state)
    assert output_a.abs().sum() > 0


def test_state_residual_zero_init_zero_state_and_exact_alignment():
    residual = StateQualityResidual(
        ctx_channels=12, num_classes=4, num_anchors=2, hidden_dims=8)
    torch.manual_seed(6)
    h = torch.randn(1, 6, W, H)
    z = torch.randn(1, 6, W, H)
    output = residual(dict(h_cur=h, z_cur=z), (H, W))
    assert output.shape == (1, 8, H, W)
    assert torch.count_nonzero(output) == 0
    assert residual.net[-1].bias is None
    with torch.no_grad():
        nn.init.normal_(residual.net[-1].weight, std=0.2)
    zero = torch.zeros_like(h)
    assert torch.count_nonzero(
        residual(dict(h_cur=zero, z_cur=zero), (H, W))) == 0
    aligned = residual(dict(h_cur=h, z_cur=z), (H, W))
    already_aligned = residual(
        dict(h_cur=h.transpose(-1, -2), z_cur=z.transpose(-1, -2)), (H, W))
    assert torch.equal(aligned, already_aligned)
    with pytest.raises(ValueError, match='exactly match'):
        residual(dict(h_cur=h, z_cur=z), (H, W + 1))


def test_scqr_delta_clamp_bounds_outputs():
    quality = DenseQualityHead(
        in_channels=8, num_classes=4, num_anchors=2, box_code_size=7,
        ctx_channels=12, radar_channels=1, hidden_dims=8, state_free=True,
        delta_clamp=2.0)
    quality.init_weights()
    residual = StateQualityResidual(
        ctx_channels=12, num_classes=4, num_anchors=2, hidden_dims=8,
        delta_clamp=2.0)
    with torch.no_grad():
        nn.init.constant_(quality.out.weight, 100.0)
        nn.init.constant_(residual.out.weight, 100.0)
    x = torch.randn(1, 8, H, W)
    cls_score = torch.randn(1, 8, H, W)
    bbox_pred = torch.randn(1, 14, H, W)
    radar = torch.rand(1, 1, H, W)
    base_delta = quality(
        x, cls_score, bbox_pred, dict(radar_occ=radar))
    h = torch.randn(1, 6, W, H)
    z = torch.randn(1, 6, W, H)
    state_delta = residual(dict(h_cur=h, z_cur=z), (H, W))
    assert float(base_delta.abs().max()) <= 2.0
    assert float(state_delta.abs().max()) <= 2.0
    zero = torch.zeros_like(h)
    assert torch.count_nonzero(
        residual(dict(h_cur=zero, z_cur=zero), (H, W))) == 0


def test_scqr_candidates_are_fixed_and_include_safe_band():
    labels = torch.full((12,), 4, dtype=torch.long)
    labels[0] = 2
    label_weights = torch.ones(12)
    label_weights[11] = 0.1
    safe_band = torch.zeros(12, dtype=torch.bool)
    safe_band[11] = True
    base_logits = -torch.arange(12, dtype=torch.float32)[:, None].expand(-1, 4)
    base_logits = base_logits.clone()
    base_logits[6, 0] = 9.0
    base_logits[7, 1] = 9.0
    base_logits[8, 2] = 9.0
    base_logits[9, 3] = 9.0
    base_logits[11] = -100.0

    selected, weights, ranks = select_scqr_candidates(
        labels, base_logits, label_weights, safe_band, nms_pre=3,
        boundary_lower_ratio=0.5, boundary_upper_ratio=1.5,
        per_class_quota=1)
    repeated = select_scqr_candidates(
        labels, base_logits, label_weights, safe_band, nms_pre=3,
        boundary_lower_ratio=0.5, boundary_upper_ratio=1.5,
        per_class_quota=1)
    assert torch.equal(selected, repeated[0])
    assert torch.equal(weights, repeated[1])
    assert torch.equal(ranks, repeated[2])
    assert not any('delta' in name for name in inspect.signature(
        select_scqr_candidates).parameters)
    selected_set = set(selected.tolist())
    assert {0, 11}.issubset(selected_set)
    ordered = base_logits.max(dim=1).values.topk(
        5, largest=True, sorted=True).indices
    assert set(ordered.tolist()).issubset(selected_set)
    valid_negatives = (labels == 4) & (label_weights > 0)
    for class_id in range(4):
        indices = valid_negatives.nonzero(as_tuple=False).reshape(-1)
        hard = indices[base_logits[indices, class_id].topk(1).indices]
        assert int(hard) in selected_set
    weight_by_index = dict(zip(selected.tolist(), weights.tolist()))
    assert weight_by_index[11] == pytest.approx(0.1)
    assert all(weight_by_index[index] == 1.0
               for index in selected_set if index != 11)


def test_weighted_qfl_is_finite_with_finite_gradients():
    logits = torch.tensor(
        [[20.0, -20.0], [-20.0, 20.0], [0.0, 0.0]], requires_grad=True)
    target = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]])
    weights = torch.tensor([0.1, 1.0, 0.0])
    loss = soft_quality_focal_loss(logits, target, weights=weights)
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(logits.grad).all()
    zero_weight_loss = soft_quality_focal_loss(
        logits, target, weights=torch.zeros(3))
    assert torch.isfinite(zero_weight_loss)
    assert float(zero_weight_loss) == 0.0


def test_decoupled_loss_gradient_routing_and_metrics():
    head = _build_head(quality_mode='qoff')
    _set_nonzero_quality_weights(head)
    head.train()
    feats = [feat.requires_grad_() for feat in _make_feats()]
    ctx = _make_ctx(requires_grad=True)
    head.set_sgcb_ctx(ctx)
    outputs = head(feats)
    gt_bboxes, gt_labels = _make_targets(head)
    losses = head.loss(*outputs, gt_bboxes, gt_labels, [dict()])
    assert 'loss_sgcb_q_base' in losses
    assert 'loss_sgcb_q_state' in losses
    assert 'loss_sgcb_q' not in losses
    assert torch.isfinite(losses['loss_sgcb_q_base'])
    assert torch.isfinite(losses['loss_sgcb_q_state'])

    losses['loss_sgcb_q_base'].backward()
    assert head.quality.out.weight.grad.abs().sum() > 0
    assert head.state_quality.out.weight.grad is None
    base_grad = head.quality.out.weight.grad.clone()
    for parameter in (
            head.conv_cls.weight, head.conv_reg.weight,
            head.sgcb_refiner.delta_head.weight):
        assert parameter.grad is None
    assert feats[0].grad is None
    assert ctx['h_cur'].grad is None and ctx['z_cur'].grad is None

    losses['loss_sgcb_q_state'].backward()
    assert head.state_quality.out.weight.grad.abs().sum() > 0
    assert torch.equal(head.quality.out.weight.grad, base_grad)
    for parameter in (
            head.conv_cls.weight, head.conv_reg.weight,
            head.sgcb_refiner.delta_head.weight):
        assert parameter.grad is None
    assert feats[0].grad is None
    assert ctx['h_cur'].grad is None and ctx['z_cur'].grad is None

    metrics = head._basq_last_metrics
    assert metrics['candidates'] > 0
    assert 'safe_band_count' in metrics
    for class_id in range(4):
        assert f'target_positive_mass_{class_id}' in metrics
    assert metrics['target_positive_mass_2'] > 0
    for key in ('state_residual_mean', 'state_residual_std',
                'state_residual_pos_neg_gap', 'base_delta_absmax',
                'base_delta_rms', 'state_delta_absmax', 'state_delta_rms'):
        assert torch.isfinite(torch.tensor(metrics[key]))
    assert head._quality_deltas == []
    assert head._state_quality_deltas == []


def test_quality_modes_are_consumed_before_parent_topk(monkeypatch):
    head = _build_head()
    _set_nonzero_quality_weights(head)
    head.eval()
    ctx = _make_ctx()
    captured = {}

    def capture(self, cls_scores, *args, **kwargs):
        captured['cls'] = cls_scores
        return []

    monkeypatch.setattr(Anchor3DHead, 'get_bboxes', capture)
    outputs_by_mode = {}
    for mode in ('qoff', 'qonly', 'zero', 'shift', 'real'):
        head.quality_mode = mode
        head.set_sgcb_ctx(ctx)
        with torch.no_grad():
            outputs = head(_make_feats())
        head.get_bboxes(*outputs, [dict()])
        outputs_by_mode[mode] = captured['cls'][0].clone()
        raw = outputs[0][0]
        base = head._quality_deltas[0]
        if mode == 'qoff':
            assert torch.equal(outputs_by_mode[mode], raw)
        elif mode in ('qonly', 'zero'):
            assert torch.equal(outputs_by_mode[mode], raw + base)
        elif mode == 'real':
            assert torch.allclose(
                outputs_by_mode[mode], raw + base + head._state_quality_deltas[0],
                atol=1e-6)
        else:
            shifted_ctx = dict(ctx)
            for key in ('h_cur', 'z_cur'):
                shifted_ctx[key] = torch.roll(
                    ctx[key], shifts=(1, 1), dims=(-2, -1))
            shifted = head.state_quality(shifted_ctx, (H, W))
            assert torch.allclose(
                outputs_by_mode[mode], raw + base + shifted, atol=1e-6)

    assert not torch.allclose(outputs_by_mode['qoff'], outputs_by_mode['qonly'])
    assert not torch.allclose(outputs_by_mode['qonly'], outputs_by_mode['real'])
    assert not torch.allclose(outputs_by_mode['shift'], outputs_by_mode['real'])
    # qonly and zero are necessarily identical: zero-state is an exact
    # identity, so both evaluate to raw + base_delta.
    assert torch.equal(outputs_by_mode['qonly'], outputs_by_mode['zero'])


def test_scqr_e_formal_config_contract():
    cfg = Config.fromfile(
        'configs/r4det/'
        'TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_scqr_e_18e.py')
    head_cfg = cfg.model.pts_bbox_head
    assert 'existence' not in head_cfg
    assert head_cfg.state_quality.enabled
    assert not head_cfg.state_quality.train_rssm
    assert head_cfg.quality.enabled
    assert head_cfg.quality.state_free
    assert head_cfg.quality.candidate_mining == 'scqr_e'
    assert head_cfg.quality.delta_clamp == 4.0
    assert head_cfg.state_quality.delta_clamp == 4.0
    assert head_cfg.safe_band.enabled
    assert not head_cfg.hierarchy.enabled
    assert head_cfg.quality.rank_weight == 0.0
    assert head_cfg.quality.topk_weight == 0.0
    assert not head_cfg.quality.use_sgcb_uncertainty
    assert head_cfg.quality_mode == 'real'
    assert cfg.data.samples_per_gpu == 2
    assert cfg.optimizer_config.cumulative_iters == 6
    assert cfg.runner.max_epochs == 18
    assert cfg.resume_from is None
