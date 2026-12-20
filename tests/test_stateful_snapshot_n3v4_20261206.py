"""Unit tests for the n3v4 BN-closure stateful swap/restore fix
(2026-12-06, prereg docs/n3v4_bnclosure_prereg_20261206.md section 4 item 1).

Scope: the write branch's computation must leave ZERO drift on every
stateful buffer -- content AND version counter AND object identity.
These tests verify:
  1. `_swap_stateful_to_clones` / `_swap_stateful_restore_objects` swap
     EVERY running_*/num_batches_tracked field (full-field coverage incl.
     num_batches_tracked, non-BN stateful buffers included) and restore
     the ORIGINAL objects bit-exactly with untouched _version;
  2. a real train-mode BN2d forward between the entry swap and the exit
     restore is fully undone (content, version, identity);
  3. end-to-end: `MotionAlignedRSSMFusion._forward_future_write` (the
     state-neutral wrapper) leaves zero drift on ALL stateful buffers of
     the fusion while still updating h/z state and producing the write
     loss.

Run (needs CUDA visible on this box; mmdet3d import chain):
  CUDA_VISIBLE_DEVICES=<gpu6 uuid> \
  python tests/test_stateful_snapshot_n3v4_20261206.py
"""
import os
import sys

import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mmdet3d.models.fusion_layers.rssm_fusion import (  # noqa: E402
    MotionAlignedRSSMFusion,
    _is_stateful_buffer_name,
    _swap_stateful_restore_objects,
    _swap_stateful_to_clones,
)

PCR = (0.0, -40.0, -3.0, 70.4, 40.0, 2.0)


class _BoxWrapper:
    def __init__(self, tensor):
        self.tensor = tensor


def _box_list(xy):
    xy = torch.as_tensor(xy, dtype=torch.float32)
    if xy.numel() == 0:
        return _BoxWrapper(torch.zeros((0, 7)))
    n = xy.shape[0]
    boxes = torch.zeros((n, 7))
    boxes[:, :2] = xy
    boxes[:, 2] = -1.0
    boxes[:, 3:6] = 2.0
    return _BoxWrapper(boxes)


class _CustomStateful(nn.Module):
    """A NON-BatchNorm module carrying running_* buffers: the audit census
    is a superset of _BatchNorm, so the fix must capture these too."""

    def __init__(self, c):
        super().__init__()
        self.register_buffer('running_scale', torch.ones(c))
        self.register_buffer('running_shift', torch.zeros(c))
        self.register_buffer('num_batches_tracked',
                             torch.zeros((), dtype=torch.long))


def test_is_stateful_buffer_name():
    assert _is_stateful_buffer_name('running_mean')
    assert _is_stateful_buffer_name('running_var')
    assert _is_stateful_buffer_name('running_scale')
    assert _is_stateful_buffer_name('num_batches_tracked')
    # superset intent: ANY running* prefix is captured
    assert _is_stateful_buffer_name('running_orders')
    assert not _is_stateful_buffer_name('weight')
    assert not _is_stateful_buffer_name('bias')


def test_swap_restore_full_fields_version_identity():
    m = nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1),
        nn.BatchNorm2d(8),
        nn.ReLU(inplace=True),
        nn.BatchNorm1d(4),
        _CustomStateful(8),
    )
    m.train()
    # drive real statistics in
    m[:2](torch.randn(4, 3, 16, 16))
    m[3](torch.randn(4, 4, 2))
    m[4].running_scale += 0.5
    m[4].num_batches_tracked += 3

    stateful = {n: b for n, b in m.named_buffers()
                if _is_stateful_buffer_name(n.rsplit('.', 1)[-1])}
    assert len(stateful) == 9, sorted(stateful)  # BN2d 3 + BN1d 3 + custom 3
    before_content = {n: b.detach().clone() for n, b in stateful.items()}
    before_version = {n: int(b._version) for n, b in stateful.items()}
    before_ids = {n: id(b) for n, b in stateful.items()}

    pairs = _swap_stateful_to_clones(m)
    # the live attributes are now DIFFERENT objects (the clones)
    mid = {n: b for n, b in m.named_buffers()
           if _is_stateful_buffer_name(n.rsplit('.', 1)[-1])}
    for n in stateful:
        assert id(mid[n]) != before_ids[n], f'{n} was not swapped to a clone'
    # mutate every swapped-in buffer the way a train forward would
    with torch.no_grad():
        for n, b in mid.items():
            if b.dtype == torch.long:
                b.add_(1)
            else:
                b.add_(0.25)
    _swap_stateful_restore_objects(pairs)

    after = {n: b for n, b in m.named_buffers()
             if _is_stateful_buffer_name(n.rsplit('.', 1)[-1])}
    for n in stateful:
        assert torch.equal(after[n], before_content[n]), \
            f'{n} content not restored bit-exactly'
        assert int(after[n]._version) == before_version[n], \
            f'{n} version counter changed'
        assert id(after[n]) == before_ids[n], \
            f'{n} object identity not restored'
    assert after['1.num_batches_tracked'].dtype == torch.long
    assert after['3.num_batches_tracked'].dtype == torch.long
    assert after['4.num_batches_tracked'].dtype == torch.long


def test_bn_train_forward_inside_swap_is_fully_undone():
    bn = nn.BatchNorm2d(8)
    bn.train()
    orig_mean = bn.running_mean          # keep the OBJECT itself
    orig_var = bn.running_var
    orig_nbt = bn.num_batches_tracked
    ref = (orig_mean.clone(), orig_var.clone(), int(orig_nbt),
           int(orig_mean._version))
    pairs = _swap_stateful_to_clones(bn)
    # a real train-mode forward mutates the SWAPPED-IN clones
    bn(torch.randn(4, 8, 8, 8))
    _swap_stateful_restore_objects(pairs)
    assert torch.equal(bn.running_mean, ref[0])
    assert torch.equal(bn.running_var, ref[1])
    assert int(bn.num_batches_tracked) == ref[2]
    assert int(bn.running_mean._version) == ref[3], 'version counter bumped'
    # object identity: the exact original tensors are back in place
    assert bn.running_mean is orig_mean
    assert bn.running_var is orig_var
    assert bn.num_batches_tracked is orig_nbt


def _build_fusion():
    torch.manual_seed(0)
    return MotionAlignedRSSMFusion(
        in_channels=16, out_channels=16, kernel_size=3,
        latent_dim=16, hidden_dim=8, action_dim=0,
        kl_scale=1.0, free_nats=1.0, min_std=0.1, init_std=0.2,
        norm_cfg=dict(type='BN', requires_grad=True),
        act_cfg=dict(type='ReLU', inplace=True),
        align_kernel_size=3, align_deform_groups=1, align_z_state=True,
        future_write=dict(
            head_hidden_dim=32,
            loss_weight=0.1,
            match_dist=2.0,
            radar_zero_only=False,
            context_radius=1,
            z_tolerance=0.3,
            neg_filter=False,
            boundary_margin=3.0,
        ),
    )


def _make_target(b=2, h=8, w=8):
    from me_rssm.future_write import build_batch_future_write_target
    target = build_batch_future_write_target(
        [_box_list([(10.0, 0.0), (30.0, 5.0)])] * b,
        [torch.tensor([2, 2])] * b,
        [_box_list([(10.5, 0.0), (30.5, 5.0)])] * b,
        [torch.tensor([2, 2])] * b,
        [None] * b,
        torch.ones(b, dtype=torch.bool), PCR, device=None,
        radar_zero_only=False)
    target = dict(target)
    target['edge_name'] = 'recent'
    target['edge_weight'] = 2.0
    target['source_index'] = 1
    return target


def test_forward_future_write_is_state_neutral_end_to_end():
    """The n3v4 fix contract: one `_forward_future_write` call (train mode)
    leaves ZERO drift on EVERY stateful buffer of the fusion -- content,
    version and object identity -- while h/z state still advances and the
    write loss is produced."""
    fusion = _build_fusion()
    fusion.train()
    B, C, H, W = 2, 16, 8, 8
    feat = torch.randn(B, C, H, W)
    # seed a non-trivial recurrent state
    fusion.h_state = torch.randn(B, fusion.h_dim, H, W)
    fusion.z_state = torch.randn(B, fusion.latent_dim, H, W)

    stateful = [(n, b) for n, b in fusion.named_buffers()
                if _is_stateful_buffer_name(n.rsplit('.', 1)[-1])]
    assert len(stateful) == 12, len(stateful)  # 4 BN2d x 3 fields
    before = {n: b.detach().clone() for n, b in stateful}
    before_version = {n: int(b._version) for n, b in stateful}
    before_ids = {n: id(b) for n, b in stateful}
    h_before = fusion.h_state.clone()

    out = fusion._forward_future_write(
        feat, None, True, True, True, _make_target())
    assert out[0] is not None
    assert fusion.pending_future_write_loss is not None

    # state neutrality: content, version and identity all preserved
    for n, b in stateful:
        assert torch.equal(b, before[n]), \
            f'{n} drifted across the write branch'
        assert int(b._version) == before_version[n], f'{n} version bumped'
        assert id(b) == before_ids[n], f'{n} object replaced'
    # the recurrent state itself MUST advance (not a buffer)
    assert not torch.equal(fusion.h_state, h_before)
    assert not torch.equal(fusion.h_state, torch.zeros_like(h_before))


def test_forward_future_write_neutral_in_eval_mode():
    """eval-mode BN (mixed-validity batch context) must also stay neutral --
    trivially true, but pinned so a future refactor cannot silently change
    the contract."""
    fusion = _build_fusion()
    fusion.train()
    B, C, H, W = 2, 16, 8, 8
    for m in fusion.modules():
        if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
            m.eval()
    feat = torch.randn(B, C, H, W)
    fusion.h_state = torch.randn(B, fusion.h_dim, H, W)
    fusion.z_state = torch.randn(B, fusion.latent_dim, H, W)
    stateful = [(n, b) for n, b in fusion.named_buffers()
                if _is_stateful_buffer_name(n.rsplit('.', 1)[-1])]
    before = {n: b.detach().clone() for n, b in stateful}
    before_version = {n: int(b._version) for n, b in stateful}
    fusion._forward_future_write(feat, None, True, True, True,
                                 _make_target())
    for n, b in stateful:
        assert torch.equal(b, before[n]), f'{n} drifted (eval-mode path)'
        assert int(b._version) == before_version[n]


if __name__ == '__main__':
    test_is_stateful_buffer_name()
    test_swap_restore_full_fields_version_identity()
    test_bn_train_forward_inside_swap_is_fully_undone()
    test_forward_future_write_is_state_neutral_end_to_end()
    test_forward_future_write_neutral_in_eval_mode()
    print('all stateful swap/restore tests passed')
