"""Unit tests for A1 BG-Drop (BackgroundDrop), aug prereg R2 2026-12-14.

Preregistered smoke gate §3① (CPU unit tests):
  - box centers land on the grid (mapping convention check);
  - per-box foreground cell count is self-consistent with box area;
  - foreground fraction of a typical frame ~ 1.75% (§315 calibration).
Run with PYTEST_DISABLE_PLUGIN_AUTOLOAD=1.
"""

import math
import sys
import os

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mmdet3d.models.utils.bg_drop import BackgroundDrop  # noqa: E402

# --- synthetic grid matching the real head geometry (248x216, §315) -------
H, W = 248, 216
X_RANGE = (0.0, 70.4)
Y_RANGE = (-40.0, 40.0)
XS = np.linspace(X_RANGE[0] + (X_RANGE[1] - X_RANGE[0]) / (2 * W),
                 X_RANGE[1] - (X_RANGE[1] - X_RANGE[0]) / (2 * W), W)
YS = np.linspace(Y_RANGE[0] + (Y_RANGE[1] - Y_RANGE[0]) / (2 * H),
                 Y_RANGE[1] - (Y_RANGE[1] - Y_RANGE[0]) / (2 * H), H)
CELL_AREA = ((X_RANGE[1] - X_RANGE[0]) / W) * ((Y_RANGE[1] - Y_RANGE[0]) / H)


class FakeAnchorGenerator(object):
    """Mimics grid_anchors: [1, H*W*A, dim], x varies along W, y along H."""

    def __init__(self, n_anchor=2):
        self.n_anchor = n_anchor

    def grid_anchors(self, featmap_sizes, device='cpu'):
        (h, w), = featmap_sizes
        assert (h, w) == (H, W)
        cx = torch.tensor(XS, dtype=torch.float32).repeat(h, 1)   # [H, W]
        cy = torch.tensor(YS, dtype=torch.float32).repeat(w, 1).t()
        a = torch.zeros(h, w, 7)
        a[..., 0], a[..., 1] = cx, cy
        a = a.unsqueeze(2).repeat(1, 1, self.n_anchor, 1)
        return [a.reshape(1, h * w * self.n_anchor, 7)]


class FakeHead(object):
    def __init__(self):
        self.anchor_generator = FakeAnchorGenerator()


class BoxStub(object):
    """BEVBox3D-like stub: .corners [n,8,3], .tensor [n,7], len() = n."""

    def __init__(self, corners, tensor):
        self.corners = corners
        self.tensor = tensor

    def __len__(self):
        return self.corners.shape[0]


def make_box(cx, cy, wl, wh, yaw=0.0):
    c, s = math.cos(yaw), math.sin(yaw)
    dx = torch.tensor([-wl / 2, wl / 2, wl / 2, -wl / 2] * 2)
    dy = torch.tensor([-wh / 2, -wh / 2, wh / 2, wh / 2] * 2)
    px = cx + dx * c - dy * s
    py = cy + dx * s + dy * c
    pz = torch.tensor([-1.0] * 8)
    corners = torch.stack([px, py, pz], dim=-1).unsqueeze(0)  # [1, 8, 3]
    tensor = torch.tensor([[cx, cy, 0.0, wl, 0.0, wh, yaw]]).float()
    return BoxStub(corners, tensor)


class GtList(list):
    """gt_bboxes_3d entries are box stubs; len() = number of boxes."""

    def __init__(self, boxes):
        super().__init__(boxes)
        self.boxes = boxes


def run_drop(bd, feats, gts):
    return bd(feats, gts, FakeHead())


def test_cell_centers_convention():
    bd = BackgroundDrop(prob=0.5)
    head = FakeHead()
    X, Y = bd._cell_centers(head, H, W, torch.device('cpu'))
    assert X.shape == (H, W)
    # x constant along H, y constant along W (probe convention)
    assert torch.allclose(X[0], X[-1])
    assert torch.allclose(Y[:, 0], Y[:, -1])
    assert (X[0, 0] < X[0, -1]) and (Y[0, 0] < Y[-1, 0])
    # center of the map lands near the middle of the ranges
    assert abs(float(X[H // 2, W // 2]) - 35.2) < 1.0
    assert abs(float(Y[H // 2, W // 2])) < 1.0


def test_box_center_lands_in_grid():
    bd = BackgroundDrop(prob=0.5)
    X, Y = bd._cell_centers(FakeHead(), H, W, torch.device('cpu'))
    box = make_box(35.2, 0.0, 3.9, 1.6)
    fg = bd._foreground_mask(box, X, Y)
    i = int(torch.argmin(torch.abs(Y[:, 0] - 0.0)))
    j = int(torch.argmin(torch.abs(X[0] - 35.2)))
    assert bool(fg[i, j])


def test_fg_area_self_consistent():
    # 4 m x 2 m box + 1.0 m margin on all sides -> 6 m x 4 m = 24 m^2
    bd = BackgroundDrop(prob=0.5, margin=1.0)
    X, Y = bd._cell_centers(FakeHead(), H, W, torch.device('cpu'))
    box = make_box(35.2, 0.0, 4.0, 2.0)
    fg = bd._foreground_mask(box, X, Y)
    n_cells = int(fg.sum())
    assert abs(n_cells * CELL_AREA - 24.0) / 24.0 < 0.10


def test_fg_fraction_typical_frame_small():
    # 4 typical vehicles on the 248x216 grid -> fg fraction ~ 1-2%
    bd = BackgroundDrop(prob=0.5)
    X, Y = bd._cell_centers(FakeHead(), H, W, torch.device('cpu'))
    fg = torch.zeros(H, W, dtype=torch.bool)
    for (cx, cy) in [(35.2, 0.0), (20.0, -8.0), (50.0, 5.0), (10.0, 12.0)]:
        fg |= bd._foreground_mask(make_box(cx, cy, 3.9, 1.6), X, Y)
    frac = float(fg.float().mean())
    assert 0.002 < frac < 0.05, frac


def test_zeroing_semantics():
    torch.manual_seed(0)
    bd = BackgroundDrop(prob=1.0, seed=0)
    feat = torch.randn(2, 8, H, W)
    gt_list = GtList([make_box(35.2, 0.0, 3.9, 1.6), None])
    out, drop = run_drop(bd, [feat], gt_list)
    assert drop is not None and bool(drop.all())
    assert out[0] is not feat  # cloned, original untouched
    # empty-GT sample: everything zeroed
    assert float(out[0][1].abs().sum()) == 0.0
    # GT sample: fg cells preserved, bg cells zeroed
    X, Y = bd._cell_centers(FakeHead(), H, W, torch.device('cpu'))
    fg = bd._foreground_mask(gt_list.boxes[0], X, Y)
    assert torch.equal(out[0][0][:, fg], feat[0][:, fg])
    assert float(out[0][0][:, ~fg].abs().sum()) == 0.0
    assert bd.stats['empty_gt'] == 1


def test_drop_rate_matches_prob_and_nondropped_untouched():
    bd = BackgroundDrop(prob=0.5, seed=0)
    feat = torch.randn(200, 4, H, W)
    gts = GtList([make_box(35.2, 0.0, 3.9, 1.6)] * 200)
    out, drop = run_drop(bd, [feat], gts)
    rate = float(drop.float().mean())
    assert abs(rate - 0.5) < 0.05, rate
    kept = (~drop).nonzero(as_tuple=True)[0]
    changed = (out[0][kept] - feat[kept]).abs().max()
    assert float(changed) == 0.0
    stats = bd.pop_stats()
    assert stats['n_seen'] == 200 and stats['n_dropped'] == int(drop.sum())
    assert abs(stats['drop_rate'] - rate) < 1e-6


def test_gradient_flows_only_through_fg_of_dropped():
    bd = BackgroundDrop(prob=1.0, seed=0)
    feat = torch.randn(1, 4, H, W, requires_grad=True)
    gts = GtList([make_box(35.2, 0.0, 3.9, 1.6)])
    out, _ = run_drop(bd, [feat], gts)
    out[0].sum().backward()
    X, Y = bd._cell_centers(FakeHead(), H, W, torch.device('cpu'))
    fg = bd._foreground_mask(gts.boxes[0], X, Y)
    assert float(feat.grad[0][:, fg].abs().sum()) > 0
    assert float(feat.grad[0][:, ~fg].abs().sum()) == 0.0


def test_disabled_is_noop():
    bd = BackgroundDrop(prob=1.0, seed=0)
    bd.enabled = False
    feat = torch.randn(1, 4, H, W)
    gts = GtList([make_box(35.2, 0.0, 3.9, 1.6)])
    out, drop = run_drop(bd, [feat], gts)
    assert drop is None
    assert out[0] is feat


def test_rotated_box_matches_probe_semantics():
    # §315 probe convention: (along-heading, across-heading) half-extents
    # (hu, hv) applied on the WORLD axes — area self-consistent with the box
    # (hu*hv == wl*wh) regardless of yaw; exact AABB only at yaw=0.
    bd = BackgroundDrop(prob=0.5, margin=0.0)
    X, Y = bd._cell_centers(FakeHead(), H, W, torch.device('cpu'))
    box = make_box(35.2, 0.0, 4.0, 2.0, yaw=math.pi / 4)
    fg = bd._foreground_mask(box, X, Y)
    n_cells = int(fg.sum())
    assert abs(n_cells * CELL_AREA - 8.0) / 8.0 < 0.15, n_cells * CELL_AREA
    i = int(torch.argmin(torch.abs(Y[:, 0])))
    # inside the wl-extent along world x -> fg; beyond hv along world y -> not
    j_in = int(torch.argmin(torch.abs(X[0] - (35.2 + 1.5))))
    assert bool(fg[i, j_in])
    # beyond hv along world y -> not foreground
    y_row = int(torch.argmin(torch.abs(torch.tensor(YS) - 1.5)))
    assert not bool(fg[y_row, int(torch.argmin(torch.abs(X[0] - 35.2)))])


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__, '-v']))
