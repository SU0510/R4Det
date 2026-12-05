"""Contracts for detached RSSM-context candidate quality readout."""
from pathlib import Path
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import training_old_version
training_old_version.use_old_version()
from mmcv import ConfigDict
from me_rssm.modality_bus import ModalityContext
from mmdet3d.models.dense_heads.anchor3d_head import Anchor3DHead


def make_head(**extra):
    kwargs = dict(
        num_classes=2,
        in_channels=4,
        feat_channels=4,
        anchor_generator=dict(
            type='Anchor3DRangeGenerator',
            ranges=[[0., 0., 0., 1., 1., 0.]],
            sizes=[[2., 4., 2.]],
            rotations=[0., 1.57]),
        train_cfg=ConfigDict(
            assigner=dict(
                type='MaxIoUAssigner',
                iou_calculator=dict(type='BboxOverlapsNearest3D'),
                pos_iou_thr=.5,
                neg_iou_thr=.3,
                min_pos_iou=.3),
            pos_weight=-1),
        test_cfg=ConfigDict(
            nms_pre=1, score_thr=0., max_num=10,
            use_rotate_nms=True, nms_thr=.1),
        loss_cls=dict(type='FocalLoss', use_sigmoid=True),
        use_iou_branch=True,
        iou_target_type='aligned_iou3d',
        iou_per_class=True,
        iou_score_fusion=True,
    )
    kwargs.update(extra)
    return Anchor3DHead(**kwargs)


def _context(h=2, w=3):
    return torch.randn(1, 6, h, w, requires_grad=True)


def test_zero_init_rssm_residual_preserves_qonly_function():
    ModalityContext.clear()
    base = make_head().eval()
    rssm = make_head(
        rssm_quality=True,
        rssm_quality_channels=6,
        rssm_quality_hidden_channels=8).eval()
    rssm.conv_iou.load_state_dict(base.conv_iou.state_dict())
    feat = torch.randn(1, 4, 2, 3)
    ModalityContext.set('rssm_quality_context', _context())
    base([feat])
    rssm([feat])
    assert torch.equal(base._iou_preds[0], rssm._iou_preds[0])


def test_bias_free_residual_makes_zero_context_exact_qonly():
    ModalityContext.clear()
    base = make_head().eval()
    head = make_head(
        rssm_quality=True,
        rssm_quality_channels=6,
        rssm_quality_hidden_channels=8,
        rssm_quality_context_mode='zero',
        rssm_quality_residual_bias=False).eval()
    head.conv_iou.load_state_dict(base.conv_iou.state_dict())
    assert head.rssm_quality_proj[-1].bias is None
    with torch.no_grad():
        torch.nn.init.normal_(head.rssm_quality_proj[-1].weight, std=0.1)
    feat = torch.randn(1, 4, 2, 3)
    ModalityContext.set('rssm_quality_context', _context())
    base([feat])
    head([feat])
    assert torch.equal(base._iou_preds[0], head._iou_preds[0])

    with pytest.raises(ValueError, match='residual_bias'):
        make_head(
            rssm_quality=True,
            rssm_quality_channels=6,
            rssm_quality_residual_bias='invalid')


def test_fusion_to_head_transpose_is_canonical_and_context_stays_detached():
    ModalityContext.clear()
    head = make_head(
        rssm_quality=True,
        rssm_quality_channels=6,
        rssm_quality_hidden_channels=8)
    ctx = _context(h=2, w=3)
    ModalityContext.set('rssm_quality_context', ctx)
    feat = torch.randn(1, 4, 3, 2)
    with torch.no_grad():
        torch.nn.init.normal_(head.rssm_quality_proj[-1].weight, std=0.1)
        torch.nn.init.normal_(head.rssm_quality_proj[-1].bias, std=0.1)
    logits = head._quality_score_logits(feat)
    expected = head.conv_iou(feat) + head.rssm_quality_proj(
        ctx.detach().transpose(-2, -1).contiguous())
    assert torch.allclose(logits, expected)
    logits.sum().backward()
    assert ctx.grad is None

    ModalityContext.set('rssm_quality_context', torch.randn(1, 6, 2, 4))
    with pytest.raises(ValueError, match='spatial mismatch'):
        head._quality_score_logits(feat)


def test_rssm_context_is_detached_but_projection_receives_gradient():
    ModalityContext.clear()
    head = make_head(
        rssm_quality=True,
        rssm_quality_channels=6,
        rssm_quality_hidden_channels=8)
    ctx = _context()
    ModalityContext.set('rssm_quality_context', ctx)
    feat = torch.randn(1, 4, 2, 3)
    with torch.no_grad():
        torch.nn.init.normal_(head.rssm_quality_proj[-1].weight, std=0.1)
        torch.nn.init.normal_(head.rssm_quality_proj[-1].bias, std=0.1)
    head([feat])
    head._iou_preds[0].sum().backward()
    assert ctx.grad is None
    assert head.rssm_quality_proj[-1].weight.grad is not None
    assert head.rssm_quality_proj[-1].bias.grad is not None


def test_context_modes_are_explicit_and_missing_context_fails_closed():
    ModalityContext.clear()
    head = make_head(
        rssm_quality=True,
        rssm_quality_channels=6,
        rssm_quality_hidden_channels=8,
        rssm_quality_context_mode='shift').eval()
    feat = torch.randn(1, 4, 2, 3)
    with pytest.raises(RuntimeError, match='rssm_quality_context'):
        head([feat])

    ctx = _context()
    ModalityContext.set('rssm_quality_context', ctx)
    logits = head._quality_score_logits(feat)
    shifted = torch.roll(ctx.detach(), shifts=(1, 1), dims=(-2, -1))
    expected = head.conv_iou(feat) + head.rssm_quality_proj(shifted)
    assert torch.allclose(logits, expected)

    ModalityContext.clear()
    zero = make_head(
        rssm_quality=True,
        rssm_quality_channels=6,
        rssm_quality_hidden_channels=8,
        rssm_quality_context_mode='zero').eval()
    ModalityContext.set('rssm_quality_context', ctx)
    logits = zero._quality_score_logits(feat)
    expected = zero.conv_iou(feat) + zero.rssm_quality_proj(
        torch.zeros_like(ctx.detach()))
    assert torch.allclose(logits, expected)

    with pytest.raises(ValueError, match='context_mode'):
        make_head(
            rssm_quality=True,
            rssm_quality_channels=6,
            rssm_quality_context_mode='invalid')


@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA deform conv')
def test_candidate_local_context_concatenates_detached_detector_feature():
    ModalityContext.clear()
    head = make_head(
        rssm_quality=True,
        rssm_quality_channels=6,
        rssm_quality_hidden_channels=8,
        rssm_quality_use_local_context=True).eval()
    ctx = _context()
    ModalityContext.set('rssm_quality_context', ctx)
    feat = torch.randn(1, 4, 2, 3, requires_grad=True)
    with torch.no_grad():
        head.conv_iou.weight.zero_()
        head.conv_iou.bias.zero_()
        torch.nn.init.normal_(head.rssm_quality_proj[-1].weight, std=0.1)
    logits = head._quality_score_logits(feat)
    expected = head.conv_iou(feat) + head.rssm_quality_proj(
        torch.cat((feat.detach(), ctx.detach()), dim=1))
    assert torch.allclose(logits, expected)
    logits.sum().backward()
    assert feat.grad is None or torch.count_nonzero(feat.grad) == 0
    assert ctx.grad is None
    assert head.rssm_quality_proj[-1].weight.grad is not None


def test_local_context_zero_mode_keeps_only_detector_feature_path():
    ModalityContext.clear()
    head = make_head(
        rssm_quality=True,
        rssm_quality_channels=6,
        rssm_quality_hidden_channels=8,
        rssm_quality_context_mode='zero',
        rssm_quality_use_local_context=True).eval()
    ctx = _context()
    ModalityContext.set('rssm_quality_context', ctx)
    feat = torch.randn(1, 4, 2, 3)
    with torch.no_grad():
        torch.nn.init.normal_(head.rssm_quality_proj[-1].weight, std=0.1)
    logits = head._quality_score_logits(feat)
    expected = head.conv_iou(feat) + head.rssm_quality_proj(
        torch.cat((feat.detach(), torch.zeros_like(ctx.detach())), dim=1))
    assert torch.allclose(logits, expected)

    with pytest.raises(ValueError, match='requires rssm_quality'):
        make_head(rssm_quality_use_local_context=True)



def test_motion_aligned_publishes_detached_h_z_context():
    from mmdet3d.models.fusion_layers.rssm_fusion import MotionAlignedRSSMFusion

    ModalityContext.clear()
    module = MotionAlignedRSSMFusion(
        in_channels=8,
        out_channels=8,
        kernel_size=3,
        latent_dim=8,
        hidden_dim=4,
        action_dim=0,
        kl_scale=1.0,
        free_nats=0.0,
        min_std=0.1,
        init_std=0.2,
        align_kernel_size=3,
        align_deform_groups=1,
        align_z_state=True,
        publish_quality_context=True).cuda().eval()
    feat = torch.randn(2, 8, 4, 5, device='cuda')
    out = module(feat, use_posterior=True, deterministic=True,
                 detach_state=True)
    ctx = ModalityContext.get('rssm_quality_context')
    assert ctx is not None
    assert tuple(ctx.shape) == (2, 16, 4, 5)
    assert not ctx.requires_grad
    assert torch.equal(ctx[:, :8], out[3].detach())
    assert torch.equal(ctx[:, 8:], out[4].detach())
