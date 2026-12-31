"""Regression tests for configurable prior-logstd reliability range."""
import math

import pytest
import torch

from mmdet3d.models.fusion_layers.rssm_fusion import (
    MotionAlignedRSSMFusion, _StrictHistoryH1Checkpoint)


def _build(center=None, temperature=1.0, target_mean=None,
           prior_mu_align_weight=0.0):
    return MotionAlignedRSSMFusion(
        in_channels=4,
        out_channels=4,
        kernel_size=3,
        latent_dim=4,
        hidden_dim=4,
        action_dim=0,
        min_std=0.1,
        init_std=0.2,
        align_offset_mode='state_only',
        align_mode='deform',
        norm_cfg=dict(type='BN', requires_grad=True),
        act_cfg=dict(type='ReLU', inplace=True),
        forecast_occ=dict(
            enabled=True,
            loss_weight=1.2,
            fg_alpha=5.0,
            head_hidden_dim=4,
            strict_history_h1_weight=0.10,
            strict_history_h1_feature_weight=0.02,
            strict_history_h1_checkpoint=False,
        ),
        prior_occ=dict(
            enabled=True,
            loss_weight=0.35,
            fg_alpha=5.0,
            head_hidden_dim=4,
            use_logstd=True,
            use_prior_sample=True,
            separate_continuous_head=True,
            prior_mu_align_weight=prior_mu_align_weight,
        ),
        history_consumer=dict(
            enabled=True,
            norm='cell_rms',
            gate_activation='tanh',
            gate_scale=0.5,
            checkpoint=False,
            reliability_mode='prior_logstd',
            reliability_center_logstd=center,
            reliability_temperature=temperature,
            reliability_target_mean=target_mean,
        ),
        aligned_prior_consumer=dict(
            enabled=True,
            checkpoint=False,
            mode='sgcb_readout',
            norm='channel_rms',
            consistency_mode='none',
            gate_scale=0.5,
            reliability_center_logstd=center,
            reliability_temperature=temperature,
            reliability_target_mean=target_mean,
        ),
    )


def test_legacy_reliability_mapping_is_exact():
    fusion = _build()
    raw = torch.randn(2, 4, 3, 5) * 1.5
    constrained = fusion._constrained_logstd(raw)
    assert torch.allclose(
        fusion._prior_logstd_reliability(constrained),
        torch.sigmoid(-constrained))
    expected_cell = 1.0 / (
        1.0 + torch.exp(
            constrained.mean(dim=1, keepdim=True).clamp(min=-6.0, max=0.0)))
    assert torch.allclose(
        fusion._prior_logstd_reliability(
            constrained, reduce_channels=True),
        expected_cell)


def test_centered_reliability_mapping_and_validation():
    center = math.log(0.9)
    fusion = _build(center=center, temperature=0.25)
    raw = torch.randn(2, 4, 3, 5) * 1.5
    constrained = fusion._constrained_logstd(raw)
    got = fusion._prior_logstd_reliability(
        constrained, center_logstd=center, temperature=0.25)
    expected = torch.sigmoid((center - constrained) / 0.25)
    assert torch.allclose(got, expected)
    assert torch.isfinite(got).all()
    assert 0.0 <= got.min() and got.max() <= 1.0
    assert got.std() > torch.sigmoid(-constrained).std()

    for bad_temperature in (0.0, -0.25, float('nan')):
        with pytest.raises(ValueError, match='reliability_temperature'):
            _build(center=center, temperature=bad_temperature)
    with pytest.raises(ValueError, match='reliability_center_logstd'):
        _build(center=float('nan'), temperature=0.25)


def test_reliability_target_mean_preserves_range_and_sets_mean():
    center = math.log(0.9)
    fusion = _build(center=center, temperature=0.25, target_mean=0.5)
    raw = torch.randn(2, 4, 3, 5) * 1.5
    constrained = fusion._constrained_logstd(raw)
    got = fusion._prior_logstd_reliability(
        constrained, center_logstd=center, temperature=0.25,
        target_mean=0.5)
    assert torch.isfinite(got).all()
    assert torch.allclose(
        got.mean(dim=(1, 2, 3)), torch.full((2,), 0.5), atol=1e-5)
    base = torch.sigmoid((center - constrained) / 0.25)
    assert torch.allclose(
        got, base * (0.5 / base.mean(dim=(1, 2, 3), keepdim=True)))


def test_prior_mu_align_loss_detaches_teacher_and_normalizes():
    fusion = _build(prior_mu_align_weight=0.03)
    assert fusion.prior_mu_align_weight == pytest.approx(0.03)
    mu_p = torch.randn(2, 4, 3, 5, requires_grad=True)
    mu_q = torch.randn(2, 4, 3, 5, requires_grad=True)
    loss = fusion.prior_mu_align_loss(mu_q, mu_p)
    expected = ((mu_p - mu_q.detach()).square().mean()
                / mu_q.detach().square().mean().clamp_min(1e-6))
    assert torch.allclose(loss, expected)
    loss.backward()
    assert mu_p.grad is not None and torch.isfinite(mu_p.grad).all()
    assert mu_q.grad is None


def test_prior_mu_align_weight_rejects_negative():
    with pytest.raises(ValueError, match='prior_mu_align_weight'):
        _build(prior_mu_align_weight=-0.01)


def test_strict_history_h1_prior_head_detaches_weights_only():
    fusion = _build()
    fusion.strict_history_h1_detach_prior_heads = True
    head = torch.nn.Conv2d(4, 4, 3, padding=1)
    x = torch.randn(1, 4, 5, 7, requires_grad=True)
    y = fusion._h1_prior_head(head, x)
    y.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert head.weight.grad is None
    assert head.bias.grad is None
def test_strict_history_h1_prior_head_partial_grad_scale():
    fusion = _build()
    fusion.strict_history_h1_detach_prior_heads = True
    fusion.strict_history_h1_prior_head_grad_scale = 0.15
    head = torch.nn.Conv2d(4, 4, 3, padding=1)
    x = torch.randn(1, 4, 5, 7, requires_grad=True)
    y = fusion._h1_prior_head(head, x)
    y.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert head.weight.grad is not None and torch.isfinite(head.weight.grad).all()
    assert head.bias.grad is not None and torch.isfinite(head.bias.grad).all()


def test_strict_history_h1_checkpoint_isolates_rng():
    class _FakeFusion(torch.nn.Module):
        def _strict_history_h1_total_loss_impl(
                self, h_prev, z_prev, target_radar, z_post, raw_w, feat_w,
                prior_head_checkpoint=False):
            torch.rand(3)
            zero = h_prev.new_zeros(())
            return zero, zero

    h = torch.zeros(1, 4, 3, 3, requires_grad=True)
    z = torch.zeros(1, 4, 3, 3, requires_grad=True)
    torch.manual_seed(1234)
    before = torch.get_rng_state().clone()
    _StrictHistoryH1Checkpoint.apply(
        _FakeFusion(), h, z, None, None, 0.1, 0.1)
    assert torch.equal(torch.get_rng_state(), before)
