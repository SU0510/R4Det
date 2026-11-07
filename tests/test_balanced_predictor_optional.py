import pytest
import torch

from mmdet3d.models.fusion_layers.rssm_fusion import (
    BalancedPredictiveRSSMFusion)


def _build(**kwargs):
    return BalancedPredictiveRSSMFusion(
        in_channels=8,
        out_channels=8,
        kernel_size=3,
        latent_dim=4,
        hidden_dim=4,
        action_dim=0,
        pred_weight=kwargs.pop('pred_weight', 1.0),
        build_predictor=kwargs.pop('build_predictor', True),
        norm_cfg=dict(type='BN', requires_grad=True),
        act_cfg=dict(type='ReLU', inplace=True),
        **kwargs)


def test_predictor_can_be_fully_removed():
    model = _build(build_predictor=False, pred_weight=0.0)
    assert model.next_frame_predictor is None
    assert not any(k.startswith('next_frame_predictor.')
                   for k in model.state_dict())


def test_predictor_absent_forward_skips_prediction_graph():
    model = _build(build_predictor=False, pred_weight=0.0).eval()
    feat = torch.randn(2, 8, 4, 5)
    with torch.no_grad():
        output, _, latent_loss, _, _, stats = model(feat)
    assert output.shape == feat.shape
    assert torch.isfinite(latent_loss)
    assert float(stats['stat_pred_loss']) == 0.0
    assert model._pred_buffer is None


def test_predictor_default_is_preserved():
    model = _build()
    assert model.next_frame_predictor is not None
    assert any(k.startswith('next_frame_predictor.')
               for k in model.state_dict())
