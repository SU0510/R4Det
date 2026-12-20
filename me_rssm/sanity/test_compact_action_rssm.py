import torch

from me_rssm.compact_action_rssm import CompactActionConditionedRSSMFusion
from me_rssm.modality_bus import ModalityContext


def _build():
    return CompactActionConditionedRSSMFusion(
        in_channels=8,
        latent_dim=8,
        hidden_dim=12,
        latent_size=(4, 4),
        action_hidden_dim=4,
        action_scale=5.0,
        pc_range=[0.0, -4.0, -1.0, 8.0, 4.0, 2.0],
        min_static_cells=1,
    )


def test_detection_output_is_bitwise_input_and_action_is_lagged():
    ModalityContext.clear()
    module = _build()
    feat = torch.randn(2, 8, 8, 10)
    first = module(feat, velocity=torch.tensor([[5.0, 0.0], [0.0, 5.0]]))
    assert torch.equal(first[0], feat)
    assert torch.equal(
        module._previous_action,
        torch.tensor([[5.0, 0.0], [0.0, 5.0]]))

    second = module(feat, velocity=torch.tensor([[1.0, 0.0], [0.0, 1.0]]))
    assert torch.equal(second[0], feat)
    assert torch.equal(
        module._previous_action,
        torch.tensor([[1.0, 0.0], [0.0, 1.0]]))
    assert second[5]['stat_wm2_action_speed'] > 0


def test_pending_prediction_and_reset_contract():
    ModalityContext.clear()
    module = _build()
    feat = torch.randn(2, 8, 8, 10)
    module(feat, velocity=torch.zeros(2, 2))
    assert module._pending_prediction is not None
    assert module._pending_valid.tolist() == [True, True]
    module.reset_for_samples(torch.tensor([True, False]))
    assert module._pending_valid.tolist() == [False, True]
    assert module._previous_action[0].abs().sum() == 0


def test_world_loss_reaches_prior_and_action_encoder():
    ModalityContext.clear()
    module = _build()
    feat = torch.randn(2, 8, 8, 10)
    module(feat, velocity=torch.zeros(2, 2))
    module(feat, velocity=torch.ones(2, 2))
    out = module(feat, velocity=torch.ones(2, 2))
    out[2].backward()
    assert module.prior_mu.weight.grad is not None
    assert module.action_encoder[-1].weight.grad is not None
    assert module.prior_mu.weight.grad.abs().sum() > 0
    assert module.action_encoder[-1].weight.grad.abs().sum() > 0


def test_missing_canvas_degrades_to_zero_action():
    ModalityContext.clear()
    module = _build()
    feat = torch.randn(1, 8, 8, 10)
    out = module(feat)
    assert out[5]['stat_wm2_action_solved'] == 0
    assert torch.equal(module._previous_action, torch.zeros(1, 2))
