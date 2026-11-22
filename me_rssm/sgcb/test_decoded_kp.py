"""T-DKP: ``keypoints='decoded_4corners_4mids'`` (§230 isolation arm).

The §230 arm ports exactly ONE v2 feature into the v1 LACA+SGCB snapshot
head: the 8 non-centre BEV keypoints come from the DECODED footprint
(clamped to anchor +-max_delta_size / +-max_delta_yaw) instead of the
anchor constant mode table. Everything else (cand channel, decoupled
residual, distill_init, gate_bias) stays v1.

Covers:

DKP1  decoded mode: with a crafted bbox_pred decoding to a KNOWN box
      (non-anchor-constant w/l/yaw, deviations inside the clamp bounds),
      the 9 sampled keypoint grid coordinates land exactly on the decoded
      box's BEV centre / 4 corners / 4 edge midpoints (decoded size x
      decoded yaw rotation).
DKP2  anchor mode (default config): the same crafted bbox_pred keeps the
      9 keypoints on the ANCHOR footprint (anchor size x anchor yaw) --
      "same-anchor points do not move".
DKP3  clamping: decoded size/yaw deviations beyond +-max_delta_size /
      +-max_delta_yaw are clamped to the anchor +- bound before placing
      the keypoints (decoded centre still used).
DKP4  regression contract: a head built WITHOUT the ``keypoints`` key
      (a) defaults to 'center_4corners_4mids', (b) is BIT-IDENTICAL
      (outputs AND every parameter gradient, training mode through the
      checkpoint path) to a head built with the explicit v1 value;
      (c) an unknown keypoints value still raises ValueError.
DKP5  alive check: with nonzero delta weights and an off-anchor decoded
      box, decoded-mode output differs from anchor-mode output (the new
      mode actually feeds different sampled context).
DKP6  consistency: when every decoded box equals its anchor (zero code),
      decoded mode reduces to anchor mode BIT-IDENTICALLY (same offsets,
      same cos/sin of the same anchor yaw).

Run from the worktree root:

    cd <worktree root>
    PYTHONPATH=$PWD python -m pytest me_rssm/sgcb/test_decoded_kp.py -v \
        -p no:hydra_pytest
"""

import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

SNAPSHOT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SNAPSHOT_ROOT))

import mmdet3d  # noqa: E402,F401

assert mmdet3d.__file__.startswith(str(SNAPSHOT_ROOT)), (
    'tests must import the worktree mmdet3d, got %s' % mmdet3d.__file__)

import me_rssm.sgcb  # noqa: E402,F401  (registers SGCBAnchor3DHead)
from me_rssm.cbm.test_cbm import (  # noqa: E402
    B, C_LVL, H, W, NC,
    _base_head_cfg, _build_head, _craft_bbox_pred, _craft_cls_score,
    _grid_anchors, _make_ctx, _patch_head_convs)
from me_rssm.sgcb.sgcb_head import _KEYPOINT_LOCAL_UNITS  # noqa: E402
from mmdet3d.models.builder import build_head  # noqa: E402

N_LOC = H * W * 8


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------
def _decoded_kp_head():
    return _build_head(
        sgcb_overrides={'keypoints': 'decoded_4corners_4mids'})


def _expected_world_kpts(center_x, center_y, half_w, half_l, yaw):
    """BEV keypoints in world metres: centre + rotated (unit x half)."""
    cos, sin = torch.cos(torch.tensor(float(yaw))), \
        torch.sin(torch.tensor(float(yaw)))
    pts = []
    for ux, uy in _KEYPOINT_LOCAL_UNITS:
        lx, ly = ux * half_w, uy * half_l
        wx = lx * cos - ly * sin
        wy = lx * sin + ly * cos
        pts.append((center_x + wx, center_y + wy))
    return torch.tensor(pts, dtype=torch.float64)


def _capture_first_grid(monkeypatch):
    """Monkeypatch F.grid_sample; return (captured_grid_fn, list)."""
    captured = []
    orig_gs = F.grid_sample

    def _spy(feat, grid, *args, **kwargs):
        if not captured:
            captured.append(grid.detach().clone())
        return orig_gs(feat, grid, *args, **kwargs)

    monkeypatch.setattr(F, 'grid_sample', _spy)
    return captured


def _run_eval_capture(head, bbox_pred_map, monkeypatch):
    """Eval-mode head forward with pinned convs; capture the first
    grid_sample grid (the level_feat keypoint grid) and return it."""
    head.eval()
    ctx, _ = _make_ctx()
    head.set_sgcb_ctx(ctx)
    torch.manual_seed(0)
    feats = [torch.randn(B, C_LVL, H, W)]
    captured = _capture_first_grid(monkeypatch)
    with torch.no_grad():
        head(feats, None)
    assert captured, 'grid_sample was never called (no keypoint sampling)'
    grid = captured[0].reshape(B, -1, 9, 2)
    assert grid.size(1) == N_LOC, \
        f'expected one chunk of {N_LOC} anchors, got {grid.size(1)}'
    return grid


def _world_from_grid(head, grid, row):
    """Normalised grid -> world BEV coords for anchor ``row`` (batch 0)."""
    pc = head.anchor_generator.ranges[0]
    ext_x, ext_y = pc[3] - pc[0], pc[4] - pc[1]
    g = grid[0, row].double()                       # (9, 2)
    u = (g[:, 0] + 1.0) / 2.0
    v = (g[:, 1] + 1.0) / 2.0
    return torch.stack([pc[0] + u * ext_x, pc[1] + v * ext_y], dim=-1)


# ----------------------------------------------------------------------
# DKP1 / DKP2 / DKP3: keypoint placement geometry
# ----------------------------------------------------------------------
_ROW = 20                     # (h=0, w=2, a=4): size [1.84, 4.56, 1.70] rot 0


@pytest.mark.parametrize('dev_w,dev_l,dev_yaw,expect_clamped', [
    (0.16, -0.56, 0.3, False),    # DKP1: inside the clamp bounds
    (2.5, -3.0, 1.0, True),       # DKP3: beyond max_delta_size / max_delta_yaw
])
def test_dkp1_dkp3_decoded_keypoints_on_decoded_box(monkeypatch,
                                                    dev_w, dev_l, dev_yaw,
                                                    expect_clamped):
    head = _decoded_kp_head()
    anchors = _grid_anchors(head)
    a = anchors[_ROW]
    ms, my = head.sgcb_refiner.max_delta_size, head.sgcb_refiner.max_delta_yaw
    target = [float(a[0]) + 1.0, float(a[1]) + 0.5, -1.163,
              float(a[3]) + dev_w, float(a[4]) + dev_l, 1.70,
              float(a[6]) + dev_yaw]
    bp = _craft_bbox_pred(head, {0: {_ROW: target}, 1: {}})
    _patch_head_convs(head, _craft_cls_score(head, {0: [_ROW], 1: []}), bp)
    grid = _run_eval_capture(head, bp, monkeypatch)
    kpts_world = _world_from_grid(head, grid, _ROW)          # (9, 2)

    # effective footprint after the (no-op or clamping) bound
    eff_w = min(max(target[3] - float(a[3]), -ms), ms) + float(a[3])
    eff_l = min(max(target[4] - float(a[4]), -ms), ms) + float(a[4])
    eff_yaw = min(max(target[6] - float(a[6]), -my), my) + float(a[6])
    expected = _expected_world_kpts(target[0], target[1],
                                    eff_w / 2.0, eff_l / 2.0, eff_yaw)
    max_abs = float((kpts_world - expected).abs().max())
    assert max_abs < 1e-3, (
        f'decoded-mode keypoints off the decoded box footprint '
        f'(clamped={expect_clamped}): max abs {max_abs:.3e} m')
    # the centre keypoint is the decoded centre exactly (never clamped)
    assert float((kpts_world[0] - torch.tensor([target[0], target[1]],
                                              dtype=torch.float64)).abs()
                 .max()) < 1e-3
    # the clamped case must actually differ from the unclamped footprint
    if expect_clamped:
        raw = _expected_world_kpts(target[0], target[1],
                                   target[3] / 2.0, target[4] / 2.0,
                                   target[6])
        assert float((raw - expected).abs().max()) > 1.0, (
            'clamp is a no-op: the case no longer exercises the bound')


def test_dkp2_anchor_mode_points_do_not_move(monkeypatch):
    """Default (v1) head: identical crafted bbox_pred. v1 contract:
    keypoint positions = DECODED centre + ANCHOR constant pattern offset.
    The 8 non-centre offsets stay on the anchor footprint (decoded
    size/yaw do not move them); only the centre follows the decoded box."""
    head = _build_head()                       # default keypoints (v1)
    anchors = _grid_anchors(head)
    a = anchors[_ROW]
    target = [float(a[0]) + 1.0, float(a[1]) + 0.5, -1.163,
              float(a[3]) + 0.16, float(a[4]) - 0.56, 1.70,
              float(a[6]) + 0.3]
    bp = _craft_bbox_pred(head, {0: {_ROW: target}, 1: {}})
    _patch_head_convs(head, _craft_cls_score(head, {0: [_ROW], 1: []}), bp)
    grid = _run_eval_capture(head, bp, monkeypatch)
    kpts_world = _world_from_grid(head, grid, _ROW)
    # decoded centre + anchor-size/rot offsets (the frozen v1 pattern)
    expected = _expected_world_kpts(target[0], target[1],
                                    float(a[3]) / 2.0, float(a[4]) / 2.0,
                                    float(a[6]))
    max_abs = float((kpts_world - expected).abs().max())
    assert max_abs < 1e-3, (
        f'anchor-mode keypoints off the decoded centre + anchor pattern: '
        f'{max_abs:.3e} m')


# ----------------------------------------------------------------------
# DKP4: default-config regression contract
# ----------------------------------------------------------------------
def _plain_head_cfg(sgcb_dict):
    cfg = dict(_base_head_cfg(), type='SGCBAnchor3DHead', sgcb=sgcb_dict)
    head = build_head(cfg)
    head.init_weights()
    return head


def test_dkp4_default_config_bit_identical():
    """A config WITHOUT the keypoints key must build and behave exactly
    like the explicit v1 value: bit-identical outputs and parameter
    gradients in training mode (checkpoint path included)."""
    sgcb_no_key = dict(
        hidden_dims=32, max_delta_trans=2.0, max_delta_size=1.0,
        max_delta_yaw=0.5, loss_nll_weight=0.05, loss_gate_weight=0.01,
        detach_ctx=True)
    sgcb_explicit = dict(sgcb_no_key,
                         keypoints='center_4corners_4mids')
    torch.manual_seed(11)
    head_def = _plain_head_cfg(sgcb_no_key)
    torch.manual_seed(11)
    head_expl = _plain_head_cfg(sgcb_explicit)
    assert head_def.sgcb_refiner.keypoints == 'center_4corners_4mids'
    assert tuple(head_def.sgcb_refiner._kpt_units.shape) == (9, 2)
    # unknown value still raises (guard preserved for both modes)
    with pytest.raises(ValueError):
        _plain_head_cfg(dict(sgcb_no_key, keypoints='decoded_only'))

    for head in (head_def, head_expl):
        # perturb the delta head so the output carries trunk information
        torch.manual_seed(5)
        head.sgcb_refiner.delta_head.weight.data.normal_(0, 0.01)
    level_feat = torch.randn(B, C_LVL, H, W) * 0.1
    ctx, _ = _make_ctx()
    bp = torch.randn(B, 8 * 7, H, W) * 0.05

    def _run(head):
        head.set_sgcb_ctx(dict(ctx))               # fresh published ctx
        head.train()
        lf = level_feat.clone().requires_grad_(True)
        b = bp.clone().requires_grad_(True)
        out = head.sgcb_refiner(head, lf, 0, b)
        out.sum().backward()
        params = {k: (None if p.grad is None else p.grad.detach().clone())
                  for k, p in head.sgcb_refiner.named_parameters()}
        return out.detach().clone(), b.grad.detach().clone(), params

    out_d, g_d, params_d = _run(head_def)
    out_e, g_e, params_e = _run(head_expl)
    assert torch.equal(out_d, out_e), 'default-vs-explicit output mismatch'
    assert torch.equal(g_d, g_e), 'default-vs-explicit bbox_grad mismatch'
    for k in params_d:
        assert (params_d[k] is None) == (params_e[k] is None), k
        if params_d[k] is not None:
            assert torch.equal(params_d[k], params_e[k]), (
                f'default-vs-explicit grad mismatch on {k}')


def test_dkp5_decoded_mode_is_alive():
    """With nonzero delta weights and an off-anchor decoded box, decoded
    mode samples DIFFERENT context than anchor mode -> different output."""
    torch.manual_seed(11)
    head_anc = _build_head()
    torch.manual_seed(11)
    head_dec = _decoded_kp_head()
    for head in (head_anc, head_dec):
        torch.manual_seed(5)
        head.sgcb_refiner.delta_head.weight.data.normal_(0, 0.01)
    anchors = _grid_anchors(head_anc)
    a = anchors[_ROW]
    target = [float(a[0]) + 1.0, float(a[1]) + 0.5, -1.163,
              float(a[3]) + 0.16, float(a[4]) - 0.56, 1.70,
              float(a[6]) + 0.3]
    bp = _craft_bbox_pred(head_anc, {0: {_ROW: target}, 1: {}})
    for head in (head_anc, head_dec):
        _patch_head_convs(head, _craft_cls_score(head, {0: [_ROW], 1: []}),
                          bp)
    ctx, _ = _make_ctx()
    torch.manual_seed(0)
    feats = [torch.randn(B, C_LVL, H, W)]

    outs = []
    for head in (head_anc, head_dec):
        head.eval()
        head.set_sgcb_ctx(dict(ctx))
        with torch.no_grad():
            _, bbox_out, _ = head(feats, None)
        outs.append(bbox_out[0])
        assert torch.isfinite(bbox_out[0]).all()
    assert not torch.equal(outs[0], outs[1]), (
        'decoded mode produced bit-identical output to anchor mode on an '
        'off-anchor box: the new mode is dead (sampling not changed)')


def test_dkp6_zero_code_reduces_to_anchor_mode_bit_identically():
    """When every decoded box equals its anchor (zero bbox code), the
    decoded footprint equals the anchor footprint: both modes must give
    BIT-IDENTICAL outputs."""
    torch.manual_seed(11)
    head_anc = _build_head()
    torch.manual_seed(11)
    head_dec = _decoded_kp_head()
    for head in (head_anc, head_dec):
        torch.manual_seed(5)
        head.sgcb_refiner.delta_head.weight.data.normal_(0, 0.01)
    bp = torch.zeros(B, 8 * 7, H, W)
    for head in (head_anc, head_dec):
        # pin the parent convs: the crafted ZERO bbox code must actually
        # reach the refiner (an unpinned random conv_reg would give a
        # slightly-off-anchor decoded box and break the exact reduction)
        _patch_head_convs(head, torch.full((B, 8 * NC, H, W), -8.0), bp)
    ctx, _ = _make_ctx()
    torch.manual_seed(0)
    feats = [torch.randn(B, C_LVL, H, W)]
    outs = []
    for head in (head_anc, head_dec):
        head.eval()
        head.set_sgcb_ctx(dict(ctx))
        with torch.no_grad():
            _, bbox_out, _ = head(feats, None)
        outs.append(bbox_out[0])
    assert torch.equal(outs[0], outs[1]), (
        'zero-code decoded mode is not bit-identical to anchor mode: '
        'the decoded footprint math drifted from the mode table')


# ----------------------------------------------------------------------
# config wiring contract (§230 arm, fresh 18e after the user rejected the
# 6e warm-start design): the 18e config must set exactly the one
# model-level variable on the verbatim v1 chain, plus the two disclosed
# zero-semantic infrastructure switches.
# ----------------------------------------------------------------------
def test_dkp7_18e_config_contract():
    cfg_path = (SNAPSHOT_ROOT / 'configs' / 'r4det' /
                'TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_'
                'decodedkp_18e.py')
    if not cfg_path.exists():
        pytest.skip('18e config not present yet')
    from mmcv import Config
    cfg = Config.fromfile(str(cfg_path))
    assert cfg.model.pts_bbox_head.type == 'SGCBAnchor3DHead'
    assert cfg.model.pts_bbox_head.sgcb.keypoints == 'decoded_4corners_4mids'
    # every other sgcb field inherited verbatim from the v1 base
    base = Config.fromfile(str(
        SNAPSHOT_ROOT / 'configs' / 'r4det' /
        'TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb.py'))
    for k, v in base.model.pts_bbox_head.sgcb.items():
        if k == 'keypoints':
            continue
        assert cfg.model.pts_bbox_head.sgcb[k] == v, (
            f'sgcb.{k} drifted from the v1 base')
    # fresh protocol: base pretrained init, NO epoch_16 warm start
    assert cfg.load_from == ('/home/lurui/workspace/R4Det/checkpoints/'
                             'pretrained_tj4d.pth')
    assert cfg.resume_from is None
    assert cfg.runner.max_epochs == 18
    # disclosed zero-semantic infrastructure
    assert cfg.optimizer_config.type == 'NaNGuardCumulativeOptimizerHook'
    assert cfg.optimizer_config.cumulative_iters == 6
    assert cfg.checkpoint_config.interval == 1
    assert 'me_rssm.nan_guard' in cfg.custom_imports.imports
    assert cfg.data.samples_per_gpu == 2
    assert cfg.data.workers_per_gpu == 4
