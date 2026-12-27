"""C3 unit tests: zero-init identity / switch-off equivalence / shapes /
gradient reachability / param budget / grid geometry.

Run: pytest tests/test_radar_local_region.py -q  (CPU only)
"""

import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from me_rssm.radar_local_region import (  # noqa: E402
    RadarLocalRegionEncoder, RadarPillarWithLocalRegion)
from mmdet3d.models.voxel_encoders.pillar_encoder import (  # noqa: E402
    RadarPillarFeatureNet)

POINT_CLOUD_RANGE = (0, -39.68, -4, 69.12, 39.68, 2)
VOXEL_SIZE = (0.16, 0.16)

BASE_KWARGS = dict(
    in_channels=6,
    feat_channels=[64],
    with_distance=False,
    voxel_size=(0.16, 0.16, 6.0),
    point_cloud_range=POINT_CLOUD_RANGE,
    legacy=False,
    with_velocity_snr_center=True,
)

LR_KWARGS = dict(
    point_cloud_range=POINT_CLOUD_RANGE,
    voxel_size=VOXEL_SIZE,
    out_channels=64,
    hidden_channels=64,
    dilations=[1, 4, 8],
    num_interaction_blocks=2,
    use_checkpoint=False,
)


def _make_inputs(M=400, B=2, seed=0, C=5):
    g = torch.Generator().manual_seed(seed)
    num_points = torch.randint(1, 11, (M,), generator=g)
    voxels = torch.randn(M, 10, C, generator=g) * 0.5
    # real-ish coordinates inside the range
    voxels[:, :, 0] = torch.rand(M, 10, generator=g) * 69.12
    voxels[:, :, 1] = torch.rand(M, 10, generator=g) * 79.36 - 39.68
    # pad slots (>= num_points) must be zeros, as VoxelGenerator pads
    slot_idx = torch.arange(10).view(1, 10)
    pad = slot_idx >= num_points.view(M, 1)
    voxels[pad] = 0.0
    coors = torch.zeros(M, 4, dtype=torch.long)
    coors[:, 0] = torch.randint(0, B, (M,), generator=g)
    coors[:, 3] = torch.randint(0, 432, (M,), generator=g)  # x cell
    coors[:, 2] = torch.randint(0, 496, (M,), generator=g)  # y cell
    return voxels, num_points, coors


def _copy_weights(src, dst):
    sd = {k: v.clone() for k, v in src.state_dict().items()}
    dst.load_state_dict(sd, strict=False)
    return dst


def test_param_budget_and_geometry():
    lr = RadarLocalRegionEncoder(**LR_KWARGS)
    n = lr.num_parameters
    assert n <= 3_000_000, f'C3 param budget exceeded: {n}'
    assert lr.nx == 432 and lr.ny == 496, (lr.nx, lr.ny)


def test_zero_init_identity():
    """init forward of the wrapper is bit-identical to the base encoder."""
    torch.manual_seed(0)
    base = RadarPillarFeatureNet(**BASE_KWARGS).eval()
    wrapper = _copy_weights(
        base, RadarPillarWithLocalRegion(
            **BASE_KWARGS, local_region=dict(LR_KWARGS)).eval())
    voxels, num_points, coors = _make_inputs()
    with torch.no_grad():
        out_base = base(voxels, num_points, coors)
        out_wrap = wrapper(voxels, num_points, coors)
    assert out_base.shape == out_wrap.shape
    if not torch.equal(out_base, out_wrap):
        # house convention (sgcb precedent): sign-of-zero differences from
        # the mask multiply are accepted at eps level with max|diff| == 0
        assert (out_base - out_wrap).abs().max().item() == 0.0
        neq = (out_base != out_wrap)
        assert bool(((out_base[neq] == 0) & (out_wrap[neq] == 0)).all()), \
            'non-sign-of-zero mismatch in zero-init forward'
    # and the delta is exactly zero
    with torch.no_grad():
        delta = wrapper.local_region(voxels[:, :, :5], num_points, coors)
    assert delta.shape == (voxels.shape[0], 64)
    assert (delta == 0).all(), 'zero-init head must emit exact zeros'


def test_switch_off_identity():
    """local_region=None wrapper == base encoder bit-for-bit."""
    torch.manual_seed(1)
    base = RadarPillarFeatureNet(**BASE_KWARGS).eval()
    wrapper = _copy_weights(
        base, RadarPillarWithLocalRegion(**BASE_KWARGS, local_region=None).eval())
    voxels, num_points, coors = _make_inputs(seed=2)
    with torch.no_grad():
        assert torch.equal(base(voxels, num_points, coors),
                           wrapper(voxels, num_points, coors))


def test_nonzero_forward_and_gradient_reachability():
    """With a non-zero head the forward is finite and grads reach the head
    (dL/dW_head = dL/delta * ctx) and the interaction trunk."""
    torch.manual_seed(3)
    wrapper = RadarPillarWithLocalRegion(
        **BASE_KWARGS, local_region=dict(LR_KWARGS)).train()
    with torch.no_grad():  # un-zero the head to emulate a trained state
        torch.nn.init.normal_(wrapper.local_region.head.weight, std=0.02)
    voxels, num_points, coors = _make_inputs(seed=4)
    out = wrapper(voxels, num_points, coors)
    assert out.shape == (voxels.shape[0], 64)
    assert torch.isfinite(out).all()
    out.sum().backward()
    assert wrapper.local_region.head.weight.grad is not None
    assert wrapper.local_region.head.weight.grad.abs().sum() > 0
    assert wrapper.local_region.interaction[0].weight.grad is not None
    assert wrapper.local_region.interaction[0].weight.grad.abs().sum() > 0
    assert wrapper.local_region.scale_lifts[0].weight.grad is not None
    assert wrapper.local_region.scale_lifts[0].weight.grad.abs().sum() > 0


def test_region_context_differentiates_neighbourhoods():
    """Two pillars with identical own content but different neighbourhoods
    must receive different deltas once the head is trained (mechanism sanity:
    the context comes from the region, not from the pillar itself)."""
    torch.manual_seed(5)
    wrapper = RadarPillarWithLocalRegion(
        **BASE_KWARGS, local_region=dict(LR_KWARGS)).eval()
    with torch.no_grad():
        torch.nn.init.normal_(wrapper.local_region.head.weight, std=0.05)
        torch.nn.init.normal_(wrapper.local_region.head.bias, std=0.05)
    M, B = 300, 1
    num_points = torch.full((M,), 3, dtype=torch.long)
    voxels = torch.zeros(M, 10, 5)
    voxels[:, :, 0] = torch.rand(M, 10, generator=torch.Generator().manual_seed(6)) * 69.12
    voxels[:, :, 1] = torch.rand(M, 10, generator=torch.Generator().manual_seed(7)) * 79.36 - 39.68
    voxels[:, :, 3] = 1.0   # constant vr
    voxels[:, :, 4] = 2.0   # constant snr
    voxels[:, 3:, :] = 0.0
    coors = torch.zeros(M, 4, dtype=torch.long)
    coors[:, 3] = torch.randint(0, 432, (M,))
    coors[:, 2] = torch.randint(0, 496, (M,))
    # make a dense cluster: move 50 pillars into one 3x3-cell neighbourhood
    coors[:50, 3] = 200 + (torch.arange(50) % 3)
    coors[:50, 2] = 240 + (torch.arange(50) // 3) % 3
    with torch.no_grad():
        delta = wrapper.local_region(voxels, num_points, coors)
    assert torch.isfinite(delta).all()
    if (delta[:50] != delta[50:100]).any():
        return  # expected: cluster context differs
    raise AssertionError('cluster pillars received identical deltas to '
                         'isolated pillars: region context is inert')


def test_empty_and_degenerate_inputs():
    """M=0 and out-of-range/dummy points must not blow up."""
    lr = RadarLocalRegionEncoder(**LR_KWARGS).eval()
    raw = torch.zeros(0, 10, 5)
    num_points = torch.zeros(0, dtype=torch.long)
    coors = torch.zeros(0, 4, dtype=torch.long)
    with torch.no_grad():
        delta = lr(raw, num_points, coors)
    assert delta.shape == (0, 64)
    # single dummy point at (-1000, -1000) (voxelize empty-sample guard)
    raw1 = torch.zeros(1, 10, 5)
    raw1[0, 0, 0] = -1000.0
    raw1[0, 0, 1] = -1000.0
    np1 = torch.ones(1, dtype=torch.long)
    co1 = torch.zeros(1, 4, dtype=torch.long)
    with torch.no_grad():
        delta1 = lr(raw1, num_points=None and None or np1, coors=co1)
    assert torch.isfinite(delta1).all()
    assert delta1.shape == (1, 64)
