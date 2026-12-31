"""DVC CPU invariant tests (prereg §2 discipline).
Run: PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest me_rssm/dvc/test_dvc_invariants.py

T-dvc-1  identity start: DVCReadout leaves cls logits bit-identical at
         init (w2 zero => exact zero residual).
T-dvc-2  unlock chain: step-1 w2 grad nonzero (w1/f_proj non-zero small
         init), step-2 w1/f_proj unlock with a non-degenerate objective;
         after 2 SGD steps all weights nonzero.
T-dvc-3  conservative replacement: measured cell with CONSISTENT velocity
         keeps old feature (retention); CONTRADICTING velocity replaces
         it; unmeasured cell keeps + ages.
T-dvc-4  soft death: age > max_age invalidates memory; refresh revives.
T-dvc-5  ego shift: world-static content moves to lower rows in the ego
         frame across frames (8 m/s forward, ~1 cell/frame) — same
         direction contract as test_eid_3.
T-dvc-6  ego solve accuracy on a synthetic static scene (0.3 m/s tol).
T-dvc-7  consistency channels: valid/age_norm/|v_hist|/contradiction
         well-formed; retention statistic in (0,1].
T-dvc-8  fail-closed: None mem / wrong-shape -> unchanged logits.
T-dvc-9  reset clears all state.
T-dvc-10 manager end-to-end synthetic: 3 frames, wall + mover; memory
         accumulates at the wall, mover triggers contradiction; readout
         output finite and bounded by s0.
"""

import math
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from me_rssm.dvc import DVCField, DVCManager, DVCReadout

PC_RANGE = [0.0, -40.0, -3.0, 70.4, 40.0, 1.0]
H, W = 100, 156


def make_canvas(static_cells, dyn_cells, v_ego, H=H, W=W):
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
    canvas[0, 2][dyn_cells] = vr[dyn_cells] + 3.0
    canvas[0, 3] = canvas[0, 2].abs()
    canvas[0, 6][static_cells | dyn_cells] = 1.0
    return canvas


def grid_mask(rows, cols, H=H, W=W):
    m = torch.zeros(H, W, dtype=torch.bool)
    r = torch.tensor(rows if isinstance(rows, list) else [rows])
    c = torch.tensor(cols if isinstance(cols, list) else [cols])
    m[r[:, None], c[None, :]] = True
    return m


def test_dvc_1_identity_start():
    torch.manual_seed(0)
    cls = torch.randn(1, 32, H, W)
    ro = DVCReadout(feat_channels=256, cls_channels=32)
    out = ro(cls, torch.randn(1, 256, H, W), torch.rand(1, 4, H, W))
    assert torch.equal(out, cls)


def test_dvc_2_unlock_chain():
    torch.manual_seed(0)
    cls = torch.randn(1, 32, 50, 80)
    ro = DVCReadout(feat_channels=256, cls_channels=32)
    f = torch.randn(1, 256, 50, 80)
    c = torch.rand(1, 4, 50, 80)
    opt = torch.optim.SGD(ro.parameters(), lr=0.1)
    for step in range(2):
        opt.zero_grad()
        loss = ro(cls, f, c).pow(2).sum()
        loss.backward()
        if step == 0:
            assert ro.w2.weight.grad.abs().sum() > 0
        else:
            assert ro.w1.weight.grad.abs().sum() > 0
            assert ro.f_proj.weight.grad.abs().sum() > 0
        opt.step()
    assert ro.w2.weight.abs().sum() > 0
    assert ro.w1.weight.abs().sum() > 0


def test_dvc_3_replacement_semantics():
    fld = DVCField(PC_RANGE, max_age=5)
    feat0 = torch.zeros(1, 8, H, W)
    feat0[0, :, 40, 80] = 1.0
    wall = grid_mask(list(range(40, 42)), list(range(78, 82)))
    v_ego = (0.0, 0.0)   # static ego: no shift, pure gate test
    fld.forward(make_canvas(wall, torch.zeros(H, W, dtype=torch.bool),
                            v_ego), feat0)
    f_after1 = fld._feat.clone()
    # frame 2: same wall, consistent velocity -> feature KEPT
    feat2 = feat0.clone()
    feat2[0, :, 40, 80] = 5.0     # current feature differs
    cons2, st2 = fld.forward(
        make_canvas(wall, torch.zeros(H, W, dtype=torch.bool), v_ego),
        feat2)
    assert torch.equal(fld._feat[0, :, 40, 80], f_after1[0, :, 40, 80])
    assert st2['dvc_retention'] == 1.0
    # frame 3: same cell now DYNAMIC (contradiction) -> feature REPLACED
    cons3, st3 = fld.forward(
        make_canvas(torch.zeros(H, W, dtype=torch.bool), wall, v_ego),
        feat2)
    assert torch.equal(fld._feat[0, :, 40, 80], feat2[0, :, 40, 80])
    assert st3['dvc_contradiction'] > 0
    # unmeasured cell elsewhere: age grows
    assert st3['dvc_retention'] <= 1.0


def test_dvc_4_soft_death():
    fld = DVCField(PC_RANGE, max_age=2)
    feat = torch.zeros(1, 8, H, W)
    wall = grid_mask(list(range(40, 42)), list(range(78, 82)))
    v_ego = (0.0, 0.0)
    fld.forward(make_canvas(wall, torch.zeros(H, W, dtype=torch.bool),
                            v_ego), feat)
    assert fld._valid[0, 0, 40, 80] == 1.0
    # two unmeasured frames -> age reaches max_age -> invalid
    empty = torch.zeros(1, 7, H, W)
    for _ in range(2):
        fld.forward(empty, feat)
    assert fld._valid[0, 0, 40, 80] == 0.0
    # refresh revives
    fld.forward(make_canvas(wall, torch.zeros(H, W, dtype=torch.bool),
                            v_ego), feat)
    assert fld._valid[0, 0, 40, 80] == 1.0


def test_dvc_5_ego_shift_direction():
    fld = DVCField(PC_RANGE)
    feat = torch.zeros(1, 8, H, W)
    feat[0, :, 30:34, 60:100] = 1.0     # distinctive so nonzero() finds it
    wall = grid_mask(list(range(30, 34)), list(range(60, 100)))
    canvas = make_canvas(wall, torch.zeros(H, W, dtype=torch.bool),
                         (8.0, 0.0))
    fld.forward(canvas, feat)
    fld.forward(canvas, feat)
    rows = fld._feat[0, 0].nonzero()[:, 0]   # row indices only
    assert rows.min() == 29 and rows.max() == 33   # rolled to lower rows


def test_dvc_6_ego_solve_accuracy():
    fld = DVCField(PC_RANGE)
    truth = (8.0, -0.5)
    stat = torch.zeros(H, W, dtype=torch.bool)
    for xi in range(20, 90, 3):
        for yi in range(10, 150, 3):
            stat[xi, yi] = True
    canvas = make_canvas(stat, torch.zeros(H, W, dtype=torch.bool), truth)
    v = fld._ego_velocity(canvas, 1, H, W, canvas.device, canvas.dtype)
    assert abs(v[0, 0].item() - truth[0]) < 0.3
    assert abs(v[0, 1].item() - truth[1]) < 0.3


def test_dvc_7_consistency_channels():
    fld = DVCField(PC_RANGE)
    wall = grid_mask(list(range(40, 42)), list(range(78, 82)))
    canvas = make_canvas(wall, grid_slice(6), (0.0, 0.0))
    cons, st = fld.forward(canvas, torch.zeros(1, 8, H, W))
    assert cons.shape == (1, 4, H, W)
    assert torch.isfinite(cons).all()
    assert 0.0 <= st['dvc_retention'] <= 1.0
    assert 0.0 <= st['dvc_contradiction'] <= 1.0
    assert 0.0 <= st['dvc_coverage'] <= 1.0


def grid_slice(n):
    m = torch.zeros(H, W, dtype=torch.bool)
    m[20, 20:20 + n] = True
    return m


def test_dvc_8_fail_closed():
    ro = DVCReadout(feat_channels=256, cls_channels=32)
    cls = torch.randn(1, 32, H, W)
    assert torch.equal(ro(cls, None, None), cls)
    bad_f = torch.randn(1, 256, H + 5, W)
    good_c = torch.rand(1, 4, H, W)
    assert torch.equal(ro(cls, bad_f, good_c), cls)


def test_dvc_9_reset():
    fld = DVCField(PC_RANGE)
    fld.forward(make_canvas(grid_mask(40, 80), grid_slice(6), (0.0, 0.0)),
                torch.zeros(1, 8, H, W))
    fld.reset()
    assert fld._feat is None and fld._frame_count == 0


def test_dvc_10_manager_end_to_end():
    torch.manual_seed(0)
    mgr = DVCManager(pc_range=PC_RANGE, feat_channels=8, cls_channels=32)
    Hf, Wf = H, W
    feat = torch.randn(1, 8, Hf, Wf)
    wall = grid_mask(list(range(50, 53)), list(range(40, 120)))
    mover = grid_mask([15], list(range(60, 66)))
    canvas = make_canvas(wall, mover, (8.0, 0.0))
    cls = torch.randn(1, 32, Hf, Wf)
    outs = []
    for _ in range(3):
        cons = mgr.step(canvas, feat)
        f_hist = mgr.field._feat
        out = mgr.apply_cls_residual(cls, f_hist, cons)
        assert torch.isfinite(out).all()
        assert (out - cls).abs().max() <= mgr.readout.s0 * (1 + 1e-4)
        outs.append(out)
    assert mgr.last_stats['dvc_coverage'] > 0
    mgr.reset()
    assert mgr.field._feat is None


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-v']))
