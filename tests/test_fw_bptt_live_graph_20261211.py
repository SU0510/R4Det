"""Unit tests for the BPTT folded-window future-write branch
(2026-12-11, BPTT k=2 arm prereg -- engineering gate).

Scope: the write path must honour ``detach_state=False`` (R4Det.py folded
loop, bptt_steps >= history_steps so burn_in == 0) while staying inside
the fw-family gradient discipline (feat gradient-free -- the write graph
is {align->transition->encoder->posterior}; the backbone never receives
write/state gradients):
  1. the returned h_t/z_t and the stored state stay in-graph (the next
     frame's transition consumes them) and the write loss carries grad;
  2. k=2 depth: with frame 0's own edge dropped (weight 0), frame 0's
     write-graph parameters can receive gradient ONLY through the live
     state chain -- frame 1's loss -> checkpoint backward -> state grad
     -> frame 0's checkpoint backward;
  3. the burn-in contract (detach_state=True) is unchanged: checkpoint-
     built loss, detached state, no gradient on the caller's tensors;
  4. state neutrality (n3v4 BN closure) holds on the folded branch too.

Run:  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 CUDA_VISIBLE_DEVICES=0 \
        python -m pytest tests/test_fw_bptt_live_graph_20261211.py -q
  or: CUDA_VISIBLE_DEVICES=0 python tests/test_fw_bptt_live_graph_20261211.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mmdet3d.models.fusion_layers.rssm_fusion import (  # noqa: E402
    MotionAlignedRSSMFusion,
    _is_stateful_buffer_name,
)
from me_rssm.future_write import build_batch_future_write_target  # noqa: E402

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


def _build_fusion():
    torch.manual_seed(0)
    fusion = MotionAlignedRSSMFusion(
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
    fusion.train()
    return fusion


def _make_mixed_target(b=2, edge_name='recent', edge_weight=2.0):
    """One matched positive + one unmatched negative per sample, so the
    edge is available (all-positive batches contribute a zero loss)."""
    target = build_batch_future_write_target(
        [_box_list([(10.0, 0.0), (30.0, 5.0)])] * b,
        [torch.tensor([2, 2])] * b,
        [_box_list([(10.5, 0.0)])] * b,
        [torch.tensor([2])] * b,
        [None] * b,
        torch.ones(b, dtype=torch.bool), PCR, device=None,
        radar_zero_only=False)
    target = dict(target)
    target['edge_name'] = edge_name
    target['edge_weight'] = edge_weight
    target['source_index'] = 1
    return target


_WRITE_GRAPH_PARAMS = ('transition', 'encoder', 'posterior_mu',
                       'future_write_head')


def test_folded_write_branch_stays_on_graph():
    """detach_state=False: returned state and pending loss carry grad;
    the stored h_state is the LIVE tensor (next frame consumes it).
    feat stays gradient-free (fw-family backbone discipline)."""
    fusion = _build_fusion()
    B, C, H, W = 2, 16, 8, 8
    feat = torch.randn(B, C, H, W, requires_grad=True)
    fusion.h_state = torch.randn(B, fusion.h_dim, H, W)
    fusion.z_state = torch.randn(B, fusion.latent_dim, H, W)
    target = _make_mixed_target()

    out = fusion(feat, detach_state=False, future_write_target=target)
    _, recon, kl, h_t, z_t, stats = out
    assert recon is None and kl is None
    assert h_t.requires_grad, 'folded branch returned a detached state'
    assert z_t.requires_grad
    assert fusion.h_state.requires_grad, 'stored state was detached'
    assert fusion.h_state is h_t, 'stored state is not the live tensor'

    loss, fw_stats = fusion.pop_pending_future_write()
    assert loss is not None and loss.requires_grad
    loss.backward()
    assert feat.grad is None, \
        'backbone discipline broken: feat received a gradient'
    # write-graph parameters receive gradients.  posterior_logstd is
    # legitimately graph-free here: deterministic=True makes z_t = mu_q
    # and the write path computes no KL, so logstd_q is never consumed.
    for name, p in fusion.named_parameters():
        if any(key in name for key in _WRITE_GRAPH_PARAMS):
            assert p.grad is not None, f'{name} got no gradient'
            assert torch.isfinite(p.grad).all()


def test_folded_write_k2_depth_through_frames():
    """The core k=2 contract: frame 0's own edge is dropped (weight 0),
    so frame 0's write-graph parameters can receive gradient ONLY through
    the live state chain: frame 1's loss -> frame 1's checkpoint backward
    -> h_state gradient -> frame 0's checkpoint backward -> its params."""
    fusion = _build_fusion()
    B, C, H, W = 2, 16, 8, 8
    feat0 = torch.randn(B, C, H, W)
    feat1 = torch.randn(B, C, H, W)

    # frame 0: first write call (h_state None -> zeros init); edge
    # weight 0 -> its own loss is dropped by the combine step
    out0 = fusion(feat0, detach_state=False,
                  future_write_target=_make_mixed_target(edge_name='e2',
                                                         edge_weight=0.0))
    assert out0[3].requires_grad
    # frame 1: consumes frame 0's live state
    out1 = fusion(feat1, detach_state=False,
                  future_write_target=_make_mixed_target(edge_name='e1',
                                                         edge_weight=2.0))
    loss, _ = fusion.pop_pending_future_write()
    assert loss.requires_grad
    loss.backward()
    assert feat0.grad is None and feat1.grad is None
    for name, p in fusion.named_parameters():
        if 'transition' in name or 'encoder' in name or \
                'posterior_mu' in name:
            assert p.grad is not None, \
                f'k=2 chain broken: {name} got no gradient'
            assert float(p.grad.abs().sum()) > 0, \
                f'k=2 chain broken: {name} gradient is zero'


def test_burnin_contract_unchanged():
    """detach_state=True (external no_grad): checkpoint-built loss,
    detached state and outputs, no gradient on the caller's tensors --
    the pre-change burn-in behavior."""
    fusion = _build_fusion()
    B, C, H, W = 2, 16, 8, 8
    feat = torch.randn(B, C, H, W, requires_grad=True)
    h_before = torch.randn(B, fusion.h_dim, H, W)
    fusion.h_state = h_before
    fusion.z_state = torch.randn(B, fusion.latent_dim, H, W)
    target = _make_mixed_target()

    with torch.no_grad():
        out = fusion(feat, detach_state=True, future_write_target=target)
    _, recon, kl, h_t, z_t, stats = out
    assert not h_t.requires_grad and not z_t.requires_grad
    assert not fusion.h_state.requires_grad
    assert fusion.h_state is not h_t

    loss, _ = fusion.pop_pending_future_write()
    assert loss is not None and loss.requires_grad
    loss.backward()
    assert feat.grad is None, \
        'burn-in checkpoint must not deliver input gradients'
    # the checkpoint's recompute still reaches the write head params
    head_grads = [p.grad for n, p in fusion.named_parameters()
                  if 'future_write_head' in n]
    assert any(g is not None for g in head_grads)


def test_folded_branch_state_neutrality():
    """n3v4 BN closure holds on the folded branch: zero drift (content,
    version, identity) on every stateful buffer."""
    fusion = _build_fusion()
    B, C, H, W = 2, 16, 8, 8
    feat = torch.randn(B, C, H, W, requires_grad=True)
    fusion.h_state = torch.randn(B, fusion.h_dim, H, W)
    fusion.z_state = torch.randn(B, fusion.latent_dim, H, W)

    stateful = [(n, b) for n, b in fusion.named_buffers()
                if _is_stateful_buffer_name(n.rsplit('.', 1)[-1])]
    assert len(stateful) == 12, len(stateful)  # 4 BN2d x 3 fields
    before = {n: b.detach().clone() for n, b in stateful}
    before_version = {n: int(b._version) for n, b in stateful}
    before_ids = {n: id(b) for n, b in stateful}

    out = fusion(feat, detach_state=False,
                 future_write_target=_make_mixed_target())
    assert out[3].requires_grad
    for n, b in stateful:
        assert torch.equal(b, before[n]), \
            f'{n} drifted across the folded write branch'
        assert int(b._version) == before_version[n], f'{n} version bumped'
        assert id(b) == before_ids[n], f'{n} object replaced'


if __name__ == '__main__':
    test_folded_write_branch_stays_on_graph()
    test_folded_write_k2_depth_through_frames()
    test_burnin_contract_unchanged()
    test_folded_branch_state_neutrality()
    print('all fw-bptt folded-window tests passed')
