"""Sanity checks for Doppler-to-RSSM action injection.

Covers the integration contract that synthetic module tests alone miss:
  * raw scatter canvas (B, 7, 2*W, 2*H) -> feature grid (B, 7, H, W);
  * zero-init encoder gives an exact zero action at step 0;
  * gradients reach velocity_bev and all encoder layers after the final
    projection leaves zero;
  * missing/malformed bus input falls back to a finite zero action;
  * an action-free RSSM checkpoint expands into the new ConvGRU input span
    without losing its pretrained z/h kernels and is output-equivalent while
    the Doppler encoder remains zero-initialized.

Usage:
  CUDA_VISIBLE_DEVICES=6 python me_rssm/sanity/test_doppler_action_injection.py
"""

import os
import sys

import torch

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from mmdet3d.models.fusion_layers.rssm_fusion import (  # noqa: E402
    MotionAlignedRSSMFusion)
from me_rssm.modality_bus import ModalityContext  # noqa: E402

B, C, H, W = 2, 8, 6, 10
ACTION_DIM = 2
DOPPLER_CH = 7


def build(use_doppler, action_dim, seed=0):
    torch.manual_seed(seed)
    return MotionAlignedRSSMFusion(
        in_channels=C,
        out_channels=C,
        latent_dim=C,
        hidden_dim=8,
        action_dim=action_dim,
        use_doppler_action=use_doppler,
        doppler_channels=DOPPLER_CH,
        align_z_state=True,
    ).cuda()


def count_parameters(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def make_raw_canvas(requires_grad=False):
    return torch.randn(
        B, DOPPLER_CH, 2 * W, 2 * H,
        device='cuda', requires_grad=requires_grad)


def test_grid_mapping_and_zero_init():
    model = build(True, ACTION_DIM)
    model.eval()
    raw = torch.zeros(1, DOPPLER_CH, 2 * W, 2 * H, device='cuda')
    feat = torch.zeros(1, C, H, W, device='cuda')
    hi, wj = 3, 7
    # Raw rows are y, columns are x; feature rows are x, columns are y.
    raw[0, 0, 2 * wj:2 * wj + 2, 2 * hi:2 * hi + 2] = 5.0
    prepared = model._prepare_doppler_action(raw, feat)
    assert prepared.shape == (1, DOPPLER_CH, H, W), prepared.shape
    assert torch.allclose(
        prepared[0, 0, hi, wj], torch.tensor(5.0, device='cuda'))

    action = model.doppler_encoder(model._prepare_doppler_action(
        make_raw_canvas(), torch.zeros(B, C, H, W, device='cuda')))
    assert action.shape == (B, ACTION_DIM, H, W), action.shape
    assert action.abs().max().item() == 0.0, action.abs().max().item()
    final = model.doppler_encoder[-1]
    assert final.weight.abs().max().item() == 0.0
    assert final.bias.abs().max().item() == 0.0
    print('[PASS] canvas grid mapping + exact zero action at init')


def test_parameter_overhead():
    baseline = build(False, 0)
    model = build(True, ACTION_DIM)
    encoder_params = count_parameters(model.doppler_encoder)
    total_delta = count_parameters(model) - count_parameters(baseline)
    assert 0 < encoder_params < 5000, encoder_params
    assert total_delta >= encoder_params
    print(f'[PASS] Doppler encoder {encoder_params:,} params; '
          f'full model delta {total_delta:,}')


def test_gradient_flow_after_zero_init():
    model = build(True, ACTION_DIM)
    model.train()
    # Break the zero projection only for the gradient test: the first backward
    # through an exactly zero final conv would correctly have zero input grad.
    with torch.no_grad():
        model.doppler_encoder[-1].weight.normal_(0.0, 1e-3)
    feat = torch.randn(B, C, H, W, device='cuda', requires_grad=True)
    raw = make_raw_canvas(requires_grad=True)
    ModalityContext.set('velocity_bev', raw)
    try:
        out = model(feat, use_posterior=True, deterministic=False,
                    detach_state=True)
        loss = out[0].square().mean() + out[2]
        loss.backward()
    finally:
        ModalityContext.clear()

    assert raw.grad is not None
    assert raw.grad.abs().max().item() > 0.0
    first_conv = model.doppler_encoder[0]
    assert first_conv.weight.grad is not None
    assert first_conv.weight.grad.abs().max().item() > 0.0
    assert model.doppler_encoder[-1].weight.grad is not None
    assert model.doppler_encoder[-1].weight.grad.abs().max().item() > 0.0
    action_slice = slice(model.latent_dim,
                         model.latent_dim + model.action_dim)
    gru_action_grads = []
    for conv in (model.transition.reset_conv,
                 model.transition.update_conv,
                 model.transition.candidate_conv):
        grad = conv.weight.grad
        assert grad is not None
        gru_action_grads.append(grad[:, action_slice].abs().max().item())
    assert max(gru_action_grads) > 0.0, gru_action_grads
    print('[PASS] velocity -> encoder -> action -> ConvGRU gradient path')


def test_fallback_and_stats():
    model = build(True, ACTION_DIM)
    model.eval()
    feat = torch.randn(B, C, H, W, device='cuda')

    ModalityContext.clear()
    with torch.no_grad():
        out = model(feat, use_posterior=True, deterministic=True)
    assert torch.isfinite(out[0]).all()
    assert out[5]['stat_doppler_available'].item() == 0.0

    bad = torch.randn(B, DOPPLER_CH + 1, 2 * W, 2 * H, device='cuda')
    ModalityContext.set('velocity_bev', bad)
    model.reset_state()
    try:
        with torch.no_grad():
            out = model(feat, use_posterior=True, deterministic=True)
    finally:
        ModalityContext.clear()
    assert torch.isfinite(out[0]).all()
    assert out[5]['stat_doppler_available'].item() == 0.0

    ModalityContext.set('velocity_bev', make_raw_canvas())
    model.reset_state()
    try:
        with torch.no_grad():
            out = model(feat, use_posterior=True, deterministic=True)
    finally:
        ModalityContext.clear()
    stats = out[5]
    assert stats['stat_doppler_available'].item() == 1.0
    assert torch.isfinite(stats['stat_doppler_action_abs_mean'])
    assert torch.isfinite(stats['stat_doppler_measured_frac'])
    assert torch.isfinite(stats['stat_doppler_dynamic_frac'])
    print('[PASS] missing/malformed input fallback + diagnostic stats')


def test_action_free_checkpoint_expansion():
    baseline = build(False, 0, seed=7)
    model = build(True, ACTION_DIM, seed=7)
    missing, unexpected = model.load_state_dict(
        baseline.state_dict(), strict=False)
    assert not unexpected, unexpected
    assert all(k.startswith('doppler_encoder.') for k in missing), missing

    feat = torch.randn(B, C, H, W, device='cuda')
    ModalityContext.set('velocity_bev', make_raw_canvas())
    baseline.eval()
    model.eval()
    try:
        with torch.no_grad():
            base_out = baseline(feat, use_posterior=True, deterministic=True)
            model.reset_state()
            doppler_out = model(feat, use_posterior=True,
                                deterministic=True)
    finally:
        ModalityContext.clear()
    assert torch.allclose(base_out[0], doppler_out[0], atol=1e-5), (
        (base_out[0] - doppler_out[0]).abs().max().item())
    assert torch.allclose(base_out[2], doppler_out[2], atol=1e-5)

    key = 'transition.reset_conv.weight'
    base_w = baseline.state_dict()[key]
    new_w = model.state_dict()[key]
    assert torch.equal(new_w[:, :model.latent_dim], base_w[:, :model.latent_dim])
    assert torch.equal(
        new_w[:, model.latent_dim + model.action_dim:],
        base_w[:, model.latent_dim:])
    assert new_w[:, model.latent_dim:
                 model.latent_dim + model.action_dim].abs().max().item() == 0.0
    print('[PASS] action-free checkpoint expands to exact identity start')


def main():
    assert torch.cuda.is_available(), 'this sanity test requires CUDA'
    test_grid_mapping_and_zero_init()
    test_parameter_overhead()
    test_gradient_flow_after_zero_init()
    test_fallback_and_stats()
    test_action_free_checkpoint_expansion()
    print('\n[PASS] all Doppler action injection checks')


if __name__ == '__main__':
    main()
