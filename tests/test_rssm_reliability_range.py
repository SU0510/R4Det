"""Regression tests for configurable prior-logstd reliability range."""
import math

import pytest
import torch

from mmdet3d.models.fusion_layers.rssm_fusion import MotionAlignedRSSMFusion


def _build(center=None, temperature=1.0):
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
