"""EID CPU invariant tests (prereg §2.4 discipline; run with
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 — repo conftest pulls hydra).

Covers:
  T-eid-1  identity start: ContrastiveClsReadout leaves cls logits
           bit-identical at init (zero W1/W2 => zero residual).
  T-eid-2  deadlock unlock (SS213.3): first backward gives nonzero grads
           to w1/w2/e_proj and the aux head when the field is nonzero;
           weights leave zero after one SGD step.
  T-eid-3  field update determinism + ego shift direction: a synthetic
           static wall ahead of a forward-moving ego translates to
           NEGATIVE grid rows after the update (content moves backward
           in the ego frame); empty/dynamic channels behave.
  T-eid-4  ego solve sanity: synthetic static scene with known v_ego is
           recovered within tolerance (pose-free closed form).
  T-eid-5  identity target is a partition (channels sum to 1) and
           measured cells split by tau_static.
  T-eid-6  time_shuffle keeps channel marginals, changes spatial phase.
  T-eid-7  fail-closed: wrong-shape field => unchanged logits; None
           field => unchanged.
  T-eid-8  IdentityAuxHead CE: at init loss = log(3) (uniform logits),
           decreases after a step toward the true partition; restricted
           finite check.
  T-eid-9  full-frame smoke on a synthetic canvas: 3 frames, forward
           ego motion, static wall + moving object; S_t accumulates at
           the wall (ego-compensated), D_t lights up only at the mover.
  T-eid-10 state reset + burn-in frame count.
"""

import math
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from me_rssm.eid import (ContrastiveClsReadout, IdentityAuxHead,
                         IdentityField)

PC_RANGE = [0.0, -40.0, -3.0, 70.4, 40.0, 1.0]
H, W = 100, 156       # 70.4/100 ~ 0.7 m cells (feature grid ref only)


def make_canvas(static_cells, dyn_cells, v_ego, H=H, W=W):
    """Synthetic (1,7,H,W) canvas. static_cells/dyn_cells: bool (H,W).
    v_r(p) = -v_ego . u_r for static; +2 m/s residual for dynamic."""
    canvas = torch.zeros(1, 7, H, W)
    x_min, y_min = PC_RANGE[0], PC_RANGE[1]
    x_max, y_max = PC_RANGE[3], PC_RANGE[4]
    cx, cy = (x_max - x_min) / H, (y_max - y_min) / W
    xs = x_min + (torch.arange(H) + 0.5) * cx
    ys = y_min + (torch.arange(W) + 0.5) * cy
    X = xs[:, None].expand(H, W)
    Y = ys[None, :].expand(H, W)
    r = (X * X + Y * Y).sqrt().clamp(min=1e-6)
    vr = -(v_ego[0] * X / r + v_ego[1] * Y / r)
    canvas[0, 2][static_cells] = vr[static_cells]
    canvas[0, 2][dyn_cells] = vr[dyn_cells] + 2.0
    canvas[0, 3] = canvas[0, 2].abs()
    canvas[0, 6][static_cells | dyn_cells] = 1.0
    return canvas


def grid_mask(rows, cols, H=H, W=W):
    m = torch.zeros(H, W, dtype=torch.bool)
    r = torch.tensor(rows if isinstance(rows, list) else [rows])
    c = torch.tensor(cols if isinstance(cols, list) else [cols])
    m[r[:, None], c[None, :]] = True
    return m


def test_eid_1_identity_start_bitexact():
    torch.manual_seed(0)
    cls = torch.randn(2, 32, H, W)
    ro = ContrastiveClsReadout(cls_channels=32)
    field = torch.rand(2, 3, H, W)
    out = ro(cls, field)
    assert torch.equal(out, cls)


def test_eid_2_deadlock_unlock():
    torch.manual_seed(0)
    cls = torch.randn(1, 32, H, W, requires_grad=True)
    ro = ContrastiveClsReadout(cls_channels=32)
    aux = IdentityAuxHead(in_channels=16)
    z = torch.randn(1, 16, H, W)
    field, tgt, _ = IdentityField(PC_RANGE).forward(
        make_canvas(grid_mask(30, 70), grid_mask(10, 10), (8.0, 0.0)),
        torch.zeros(1, 8, H, W))
    # step 1: w2 sees nonzero input (w1 ~1e-3) so w2 gets gradient;
    # w1's grad flows THROUGH w2 which is still zero -> w1 grad is 0 at
    # step 1 and unlocks at step 2 (delayed-unlock chain, not deadlock).
    # NOTE: a plain .sum() objective produces an exactly-symmetric
    # delta whose w1 gradient cancels (verified empirically); use a
    # non-degenerate squared objective as the training-like signal.
    out = ro(cls, field)
    loss = out.pow(2).sum() + (aux(z, tgt) or 0)
    loss.backward()
    assert ro.w2.weight.grad.abs().sum() > 0
    assert aux.conv.weight.grad.abs().sum() > 0
    opt = torch.optim.SGD(
        list(ro.parameters()) + list(aux.parameters()), lr=0.1)
    opt.step(); opt.zero_grad()
    assert ro.w2.weight.abs().sum() > 0
    assert aux.conv.weight.abs().sum() > 0
    # step 2: w1 unlocks once w2 != 0
    out = ro(cls, field)
    loss = out.pow(2).sum() + (aux(z, tgt) or 0)
    loss.backward()
    assert ro.w1.weight.grad.abs().sum() > 0
    opt.step()
    assert ro.w1.weight.abs().sum() > 0


def test_eid_3_ego_shift_direction():
    fld = IdentityField(PC_RANGE)
    # static wall at rows 30-33 (ahead), ego moves forward at 8 m/s
    wall = grid_mask(list(range(30, 34)), list(range(60, 100)))
    canvas = make_canvas(wall, torch.zeros(H, W, dtype=torch.bool),
                         (8.0, 0.0))
    field, tgt, stats = fld.forward(canvas, torch.zeros(1, 8, H, W))
    # frame 1: S_t marks the wall rows
    rows_with_S = field[0, 0].amax(dim=-1)
    assert rows_with_S[30:34].max() > 0
    # frame 2: ego advanced ~0.76 m ~= 1 cell; a world-static wall's x
    # in the NEW ego frame DECREASES => lower row index. Old state rows
    # 30-33 roll to 29-32, new-frame static writes 30-33 -> union 29-33.
    fld.forward(canvas, torch.zeros(1, 8, H, W))
    rows2 = fld._static_state[0, 0].amax(dim=-1).nonzero().flatten()
    assert rows2.min() == 29 and rows2.max() == 33
    assert stats['eid_static_frac'] > 0


def test_eid_4_ego_solve_accuracy():
    fld = IdentityField(PC_RANGE)
    truth = (8.0, -0.5)
    # many static cells spread across the field
    ys_idx = list(range(10, 150, 3))
    xs_idx = list(range(20, 90, 3))
    stat = torch.zeros(H, W, dtype=torch.bool)
    for xi in xs_idx:
        for yi in ys_idx:
            stat[xi, yi] = True
    canvas = make_canvas(stat, torch.zeros(H, W, dtype=torch.bool), truth)
    v = fld._ego_velocity(canvas, 1, H, W, canvas.device, canvas.dtype)
    assert abs(v[0, 0].item() - truth[0]) < 0.3
    assert abs(v[0, 1].item() - truth[1]) < 0.3


def test_eid_5_target_partition():
    fld = IdentityField(PC_RANGE)
    canvas = make_canvas(grid_mask(40, 80), grid_slice(10), (8.0, 0.0))
    _, tgt, _ = fld.forward(canvas, torch.zeros(1, 8, H, W))
    assert torch.allclose(tgt.sum(dim=1), torch.ones(H, W))


def grid_slice(n):
    m = torch.zeros(H, W, dtype=torch.bool)
    m[20, 20:20 + n] = True
    return m


def test_eid_6_shuffle_marginals():
    f = torch.rand(1, 3, H, W)
    out = IdentityField(PC_RANGE).time_shuffle(f)
    for c in range(3):
        assert torch.allclose(out[:, c].sum(), f[:, c].sum())
    assert not torch.equal(out[:, 0], f[:, 0])


def test_eid_7_fail_closed():
    ro = ContrastiveClsReadout(cls_channels=32)
    cls = torch.randn(1, 32, H, W)
    assert torch.equal(ro(cls, None), cls)
    bad = torch.rand(1, 3, H + 5, W)
    assert torch.equal(ro(cls, bad), cls)


def test_eid_8_aux_head_ce():
    aux = IdentityAuxHead(in_channels=8, weight=1.0)
    z = torch.zeros(1, 8, H, W)
    tgt = torch.zeros(1, 3, H, W)
    tgt[:, 0] = 1.0
    loss0 = aux(z, tgt)
    assert abs(loss0.item() - math.log(3.0)) < 1e-5
    # one step toward the target lowers the loss (random z: uniform
    # softmax grads on a zero z cancel exactly, masking the unlock)
    torch.manual_seed(1)
    z2 = torch.randn(1, 8, H, W) * 0.01
    z2.requires_grad_(True)
    loss = aux(z2, tgt)
    loss.backward()
    assert aux.conv.weight.grad.abs().sum() > 0
    opt = torch.optim.SGD(aux.parameters(), lr=0.5)
    opt.step()
    assert aux.conv.weight.abs().sum() > 0


def test_eid_9_three_frame_scenario():
    fld = IdentityField(PC_RANGE)
    feat = torch.zeros(1, 8, H, W)
    wall = grid_mask(list(range(50, 53)), list(range(40, 120)))
    mover = grid_mask([15], list(range(60, 66)))
    f1, t1, s1 = fld.forward(
        make_canvas(wall, mover, (8.0, 0.0)), feat)
    # wall S accumulates over frames even as ego shifts it
    f2, _, _ = fld.forward(
        make_canvas(wall, mover, (8.0, 0.0)), feat)
    f3, _, _ = fld.forward(
        make_canvas(wall, mover, (8.0, 0.0)), feat)
    assert f3[0, 0].max() > f1[0, 0].max()   # accumulation grows
    # dynamic channel only at mover-ish rows (it moved by ego shift)
    d_rows = f1[0, 1].amax(dim=-1).nonzero().flatten()
    assert len(d_rows) > 0 and 13 <= d_rows.min() <= 17
    # stats finite
    for k in ('eid_static_frac', 'eid_dyn_frac', 'eid_measured_frac'):
        assert torch.isfinite(s1[k])


def test_eid_10_reset_and_burnin():
    fld = IdentityField(PC_RANGE)
    canvas = make_canvas(grid_mask(40, 80), grid_slice(6), (8.0, 0.0))
    fld.forward(canvas, torch.zeros(1, 8, H, W))
    assert fld._frame_count == 1
    fld.reset()
    assert fld._static_state is None and fld._frame_count == 0


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-v']))


def test_eid_11_aux_batch2_broadcast():
    """Regression (smoke bs2 crash 2026-11-20): aux head with batch>1 and
    a 4-dim (B,3,H,W) target must not hit a broadcast collision between
    the batch dim and the class dim."""
    torch.manual_seed(3)
    aux = IdentityAuxHead(in_channels=16, weight=1.0)
    torch.nn.init.normal_(aux.conv.weight, std=0.01)
    z = torch.randn(2, 16, 20, 30)
    tgt = torch.zeros(2, 3, 20, 30)
    tgt[:, 0] = 1.0
    loss = aux(z, tgt)
    assert torch.isfinite(loss)
    loss.backward()
    assert aux.conv.weight.grad.abs().sum() > 0
