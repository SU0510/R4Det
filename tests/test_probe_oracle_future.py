"""Pure-data contracts for the A-4 oracle-future probe."""

import pytest
import torch

from me_rssm.sanity.probe_oracle_future import (
    OracleState,
    interpolate_future_z,
    is_consecutive_pair,
)


def _info(image_idx):
    return {'image': {'image_idx': image_idx}}


def test_consecutive_pair_uses_next_captured_frame_only():
    infos = [_info(0), _info(1), _info(3), _info(4)]
    assert is_consecutive_pair(infos, 0)
    assert not is_consecutive_pair(infos, 1)
    assert is_consecutive_pair(infos, 2)
    assert not is_consecutive_pair(infos, 3)
    assert not is_consecutive_pair(infos, -1)


def test_interpolate_future_z_is_exact_convex_blend():
    current = torch.tensor([[[[0.0]]], [[[4.0]]]])
    future = torch.tensor([[[[8.0]]], [[[4.0]]]])
    blended = interpolate_future_z(current, future, 0.25)
    assert torch.equal(blended, torch.tensor([[[[2.0]]], [[[4.0]]]]))


def test_interpolate_future_z_rejects_bad_alpha_and_shape():
    current = torch.zeros(1, 2, 3, 4)
    with pytest.raises(ValueError, match='alpha'):
        interpolate_future_z(current, current, -0.1)
    with pytest.raises(ValueError, match='shape mismatch'):
        interpolate_future_z(current, torch.zeros(1, 2, 3, 5), 0.25)


def test_boundary_never_uses_an_unpaired_future():
    infos = [_info(0), _info(1), _info(3)]
    state = OracleState(
        mode='future', infos=infos, indices=[0, 1, 2], alpha=0.25)
    feat = torch.zeros(1, 1, 1, 1)
    out = (feat.clone(), None, None, None, torch.ones(1, 2, 1, 1))

    # Pair exists, but there is no cached future on the first sample.
    state.begin_sample()
    returned = state.finish_current(feat, out)
    assert returned is out

    # A cached future exists, but image_idx 1 -> 3 is not consecutive.
    state.batch_offset = 1
    state.begin_sample()
    returned = state.finish_current(feat, out)
    assert returned is out
    assert state.used_future == [False, False]
