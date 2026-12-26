import torch

import mmdet3d
import me_rssm.sgcb
from me_rssm.cbm.test_cbm import B, C_LVL, H, W, _build_head, _make_ctx
from mmdet3d.models.fusion_layers.rssm_fusion import MotionAlignedRSSMFusion


def test_compressed_rssm_keeps_external_bev_width():
    fusion = MotionAlignedRSSMFusion(
        in_channels=256, out_channels=256, latent_dim=64, h_dim=64,
        hidden_dim=32, action_dim=0, align_kernel_size=3,
        align_deform_groups=1, align_z_state=True,
        publish_aligned_states=True)
    feat = torch.randn(1, 256, 8, 10, requires_grad=True)
    for _ in range(3):
        output, reconstruction, latent_loss, h_t, z_t, _ = fusion(
            feat, deterministic=True, detach_state=True)
    assert output.shape == feat.shape
    assert reconstruction.shape == feat.shape
    assert h_t.shape == (1, 64, 8, 10)
    assert z_t.shape == (1, 64, 8, 10)
    assert fusion._sgcb_aligned[0].shape == h_t.shape
    assert fusion._sgcb_aligned[1].shape == z_t.shape
    (output.mean() + reconstruction.mean() + latent_loss.mean()).backward()
    assert torch.isfinite(feat.grad).all()


def _run_refiner(fused_sampling):
    torch.manual_seed(11)
    head = _build_head(sgcb_overrides={
        'hidden_dims': 32,
        'sample_chunk_anchors': 1024,
        'fused_sampling': fused_sampling,
    })
    torch.manual_seed(3)
    level_feat = torch.randn(B, C_LVL, H, W) * 0.1
    bbox_pred = torch.randn(B, 8 * 7, H, W) * 0.05
    level_feat.requires_grad_(True)
    bbox_pred.requires_grad_(True)
    head.sgcb_ctx, _ = _make_ctx(live=False)
    head.train()
    output = head.sgcb_refiner(head, level_feat, 0, bbox_pred)
    output.sum().backward()
    grads = {
        name: None if param.grad is None else param.grad.detach().clone()
        for name, param in head.sgcb_refiner.named_parameters()
    }
    return output.detach(), bbox_pred.grad.detach(), grads


def test_fused_sampling_matches_unfused():
    out_off, grad_off, params_off = _run_refiner(False)
    out_on, grad_on, params_on = _run_refiner(True)
    assert torch.equal(out_off, out_on)
    assert torch.equal(grad_off, grad_on)
    for name in params_off:
        if params_off[name] is None or params_on[name] is None:
            assert params_off[name] is None and params_on[name] is None
        else:
            torch.testing.assert_close(
                params_off[name], params_on[name], rtol=1e-5, atol=2e-6)
