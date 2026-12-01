"""DPx CPU unit tests (prereg docs/evidence/r1_dpx_prereg_20261201.json).

Smoke gate (prereg ``falsification_gates.smoke``): head shapes / zero-init
identity / encode-decode roundtrip / target encoding / fusion reuse of
``fuse_iou3d_scores``. Run:

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest tests/test_dpx.py

CPU only; no GPU, no dataset, no training launch.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from me_rssm.dpx import (DEFAULT_CLAMP, DEFAULT_NEG_THRESHOLDS,
                         DEFAULT_POS_THRESHOLDS, DPxHeads, DPxModule, HeadG,
                         HeadQ, assert_no_gate, bin_soft_targets,
                         box_geom_feats, clamp_residual,
                         decode_canonical_residual,
                         encode_canonical_residual, match_positives,
                         sin_diff)
from mmdet3d.models.dense_heads.iou3d_quality import fuse_iou3d_scores

torch.manual_seed(0)

CAND = torch.tensor([
    [10.0, 5.0, -1.0, 1.8, 3.9, 1.5, 0.3],
    [20.0, -5.0, -1.0, 0.6, 1.7, 1.7, 2.0],
    [-3.0, 12.0, -1.2, 2.0, 4.5, 2.0, -0.4],
], dtype=torch.float64)
DELTA = torch.tensor([
    [0.30, -0.20, 0.05, 0.10, 0.20, 0.00, 0.05],
    [-0.20, 0.30, -0.10, 0.00, 0.10, 0.10, -0.05],
    [0.10, 0.10, 0.02, -0.05, 0.00, 0.05, 0.03],
], dtype=torch.float64)
GT = CAND + DELTA


# ---------------------------------------------------------------- heads ----
def test_headg_zero_init_identity_start():
    """Zero-initialized output layer => canonical residual exactly zero."""
    head = HeadG(in_dim=16, hidden=64)
    residual = head(torch.randn(3, 16))
    assert residual.shape == (3, 7)
    assert float(residual.abs().max()) == 0.0
    # And through the full decode: refined box == candidate exactly.
    refined = decode_canonical_residual(CAND, residual)
    assert torch.equal(refined, CAND)
    # A nonzero objective produces a nonzero gradient into the output layer
    # (the layer itself only moves after an optimizer step).
    out = head(torch.randn(4, 16)).sum()
    out.backward()
    assert float(head.out.weight.grad.abs().sum()) > 0


def test_headq_output_range():
    """HeadQ is a sigmoid: every output lies in [0, 1]."""
    head = HeadQ(in_dim=16, hidden=64)
    q = head(torch.randn(200, 16) * 10)
    assert q.shape == (200,)
    assert bool((q >= 0).all() and (q <= 1).all())


def test_heads_hidden_bound_and_no_gate():
    """hidden <= 128 enforced; no gate parameter/module in any head."""
    for module in (HeadQ(16, 128), HeadG(16, 128),
                   DPxHeads(16, hidden=128), DPxModule(16, hidden=128)):
        assert assert_no_gate(module)
        assert all('gate' not in name.lower()
                   for name, _ in module.named_parameters())
        assert all('gate' not in name.lower()
                   for name, _ in module.named_modules())
    with pytest.raises(ValueError):
        DPxHeads(16, hidden=129)


def test_dpx_module_refine_then_score_order():
    """DPxModule: refine (Head-G identity at init) -> Head-Q in [0,1]."""
    module = DPxModule(feat_dim=16, hidden=128)
    feat = torch.randn(3, 16)
    scores = torch.rand(3, 5)
    cand = CAND.float()
    fused, q, refined = module.refine_then_score(feat, cand, scores)
    assert q.shape == (3,) and bool((q >= 0).all() and (q <= 1).all())
    assert refined.shape == (3, 7)
    assert torch.equal(refined, cand)          # identity at init
    assert fused.shape == scores.shape


# -------------------------------------------------------------- targets ----
def test_canonical_roundtrip_small_residual():
    """encode -> decode roundtrip error < 1e-5 for small residuals."""
    residual = encode_canonical_residual(CAND, GT)
    refined = decode_canonical_residual(CAND, residual, clamp=None)
    assert residual.shape == (3, 7)
    assert float((refined - GT).abs().max()) < 1e-5


def test_sin_diff_convention_matches_sgcb_head():
    """Yaw residual uses sgcb_head's sin convention verbatim.

    sgcb_head._sgcb_aux_losses: ``cos(pr)*sin(gr) - sin(pr)*cos(gr)``.
    """
    pr = torch.tensor([0.3, -2.0, 1.1], dtype=torch.float64)
    gr = torch.tensor([0.35, -1.9, 1.2], dtype=torch.float64)
    expected = torch.cos(pr) * torch.sin(gr) - torch.sin(pr) * torch.cos(gr)
    assert torch.allclose(sin_diff(pr, gr), expected, atol=0, rtol=0)
    # And equals sin(gr - pr) in the small-residual regime.
    assert torch.allclose(sin_diff(pr, gr),
                          torch.sin(gr - pr), atol=1e-12)
    # Encoded yaw residual column equals the same quantity.
    residual = encode_canonical_residual(CAND, GT)
    manual = torch.cos(CAND[:, 6]) * torch.sin(GT[:, 6]) - \
        torch.sin(CAND[:, 6]) * torch.cos(GT[:, 6])
    assert torch.allclose(residual[:, 6], manual, atol=1e-12)


def test_zero_residual_decode_is_exact_identity():
    refined = decode_canonical_residual(CAND, torch.zeros(3, 7).double())
    assert torch.equal(refined, CAND)


def test_physical_clamp_is_far_fuse_only():
    """Clamp only bites beyond 1.0 m / 0.5 m / 0.3 rad; identity inside."""
    small = torch.tensor([[0.5, -0.5, 0.9, 0.4, -0.4, 0.49,
                           math.sin(0.29)]], dtype=torch.float64)
    clamped = clamp_residual(small)
    assert torch.equal(clamped, small)     # typical values untouched
    wild = torch.tensor([[5.0, -5.0, 3.0, 2.0, -2.0, 1.5, 1.0]],
                        dtype=torch.float64)
    clamped = clamp_residual(wild)
    assert float(clamped[0, 0]) == 1.0 and float(clamped[0, 1]) == -1.0
    assert float(clamped[0, 2]) == 1.0
    assert float(clamped[0, 3]) == 0.5 and float(clamped[0, 4]) == -0.5
    assert float(clamped[0, 5]) == 0.5
    assert abs(float(clamped[0, 6])) <= math.sin(0.3) + 1e-12
    assert DEFAULT_CLAMP['max_yaw_rad'] == pytest.approx(0.3)


def test_bin_soft_targets_thresholds():
    """Above-threshold=1 / below=0 / fuzzy band = iou*2-0.5 (PartA2)."""
    # Car (class 2, pos 0.5): above / fuzzy band / below neg threshold.
    iou = torch.tensor([0.6, 0.4, 0.2], dtype=torch.float32)
    labels = torch.tensor([2, 2, 2], dtype=torch.long)
    target, weight = bin_soft_targets(iou, labels)
    assert target.tolist() == pytest.approx([1.0, 0.3, 0.0])
    assert weight.tolist() == [1.0, 1.0, 1.0]
    # Ped (class 0, pos 0.25): above / below / exact threshold.
    iou = torch.tensor([0.3, 0.2, 0.25], dtype=torch.float32)
    labels = torch.tensor([0, 0, 0], dtype=torch.long)
    target, _ = bin_soft_targets(iou, labels)
    assert target.tolist() == pytest.approx([1.0, 0.0, 1.0])
    # Cyclist (class 1) uses the same 0.25 threshold.
    target, _ = bin_soft_targets(torch.tensor([0.24, 0.26]),
                                 torch.tensor([1, 1]))
    assert target.tolist() == pytest.approx([0.0, 1.0])
    # Truck (class 3, pos 0.5): band value is linear iou*2-0.5.
    target, _ = bin_soft_targets(torch.tensor([0.35, 0.55]),
                                 torch.tensor([3, 3]))
    assert target.tolist() == pytest.approx([0.2, 1.0])
    # Defaults: Ped/Cyc 0.25, Car/Truck 0.5.
    assert DEFAULT_POS_THRESHOLDS == (0.25, 0.25, 0.5, 0.5)
    assert DEFAULT_NEG_THRESHOLDS == (0.25, 0.25, 0.25, 0.25)


def test_match_positives_duplicates_serve_once():
    """Duplicate candidates of one GT: only the highest-IoU one serves."""
    gt = CAND[:1]
    gt_label = torch.tensor([2], dtype=torch.long)     # Car
    # Two near-duplicates of CAND[0]; the closer copy must win.
    dup = torch.cat([CAND[:1], CAND[:1] + torch.tensor(
        [[-0.15, 0.10, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float64)])
    labels = torch.full((2,), 2, dtype=torch.long)
    match = match_positives(dup, labels, gt, gt_label)
    assert float(match['reg_mask'].sum()) == 1.0
    winner = int(match['reg_mask'].argmax())
    assert winner == int(match['iou_matrix'][:, 0].argmax())
    assert int(match['gt_index'][winner]) == 0
    assert int(match['gt_index'][1 - winner]) == -1


def test_match_positives_distance_rule_and_class_gate():
    """Wide positive: IoU<0.1 but same-class centre within 2 m is positive;
    a different-class GT at the same place is not."""
    gt = CAND[:1]
    near = CAND[:1] + torch.tensor([[1.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
                                   dtype=torch.float64)   # centre dist 1.5
    labels = torch.full((1,), 2, dtype=torch.long)
    match = match_positives(near, labels, gt, torch.tensor([2]))
    assert float(match['reg_mask'][0]) == 1.0
    # Wrong class at the identical position: never positive.
    match = match_positives(near, labels, gt, torch.tensor([0]))
    assert float(match['reg_mask'][0]) == 0.0
    assert int(match['gt_index'][0]) == -1


def test_match_positives_unmatched_reg_weight_zero():
    """Unmatched boxes: reg_mask 0 (unmatched reg weight = 0, prereg)."""
    far = CAND[2:3]     # far from GT (CAND[0]) in every sense
    match = match_positives(far, torch.tensor([2]), CAND[:1],
                            torch.tensor([2]))
    assert float(match['reg_mask'][0]) == 0.0
    assert int(match['gt_index'][0]) == -1
    # Empty GT: everything unmatched, no crash.
    match = match_positives(CAND, torch.tensor([2, 2, 2]),
                            torch.zeros(0, 7).double(), torch.zeros(0).long())
    assert float(match['reg_mask'].sum()) == 0.0
    assert match['iou_matrix'].shape == (3, 0)


def test_box_geom_feats():
    feats = box_geom_feats(CAND)
    assert feats.shape == (3, 6)
    assert torch.allclose(feats[:, 4], torch.sin(CAND[:, 6]), atol=1e-12)
    assert torch.allclose(feats[:, 5], torch.cos(CAND[:, 6]), atol=1e-12)


# --------------------------------------------------------------- fusion ----
def test_fusion_reuses_fuse_iou3d_scores_signature():
    """DPxModule.fuse_scores must match fuse_iou3d_scores exactly."""
    module = DPxModule(feat_dim=16)
    scores = torch.rand(6, 5)          # 4 fg + background column
    quality = torch.rand(6)
    fused = module.fuse_scores(scores, quality)
    expected = fuse_iou3d_scores(scores, quality, 4, [0, 1, 2, 3])
    assert torch.equal(fused, expected)
    # sqrt(s*q) on selected columns, background column preserved.
    assert torch.allclose(fused[:, :4], (scores[:, :4] *
                                         quality[:, None]).sqrt())
    assert torch.equal(fused[:, 4], scores[:, 4])


def test_per_class_fusion_switch():
    """The per-class switch modifies only the enabled classes."""
    scores = torch.rand(6, 5)
    quality = torch.rand(6)
    fused = DPxModule(feat_dim=16, fused_classes=(0, 2)).fuse_scores(
        scores, quality)
    assert torch.allclose(fused[:, 0], (scores[:, 0] * quality).sqrt())
    assert torch.allclose(fused[:, 2], (scores[:, 2] * quality).sqrt())
    assert torch.equal(fused[:, 1], scores[:, 1])   # disabled classes
    assert torch.equal(fused[:, 3], scores[:, 3])   #   untouched
    assert torch.equal(fused[:, 4], scores[:, 4])
    with pytest.raises(ValueError):
        DPxModule(feat_dim=16, fused_classes=(0, 0))
    with pytest.raises(ValueError):
        DPxModule(feat_dim=16, fused_classes=(0, 4))


# ---------------------------------------------------------------- cache ----
def test_cache_roundtrip(tmp_path):
    """save/load frame npz roundtrip, byte-exact, no pickle."""
    tools_dir = str(ROOT / 'tools')
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import importlib
    dumper = importlib.import_module('dump_dpx_features_20261201')
    arrays = dict(
        box=CAND.numpy(),
        score=np.array([0.9, 0.5, 0.2]),
        label=np.array([2, 2, 3]),
        iou_s=np.array([0.7, 0.3, 0.0]),
        gt_box=GT.numpy(),
        gt_label=np.array([2, 2, 0]),
        feat_occ=np.random.rand(3, 1).astype(np.float32),
        feat_logvar=np.random.rand(3, 7).astype(np.float32),
        feat_h=np.random.rand(3, 4).astype(np.float32),
        feat_z=np.random.rand(3, 4).astype(np.float32))
    path = tmp_path / 'frame_test.npz'
    dumper.save_frame_npz(path, arrays, 'sample_000042')
    back = dumper.load_frame_npz(path)
    for key, value in arrays.items():
        assert back[key].shape == value.shape
        assert back[key].dtype == value.dtype
        assert np.array_equal(back[key], value)
    assert back['sample_idx'] == 'sample_000042'
    with pytest.raises(ValueError):
        dumper.save_frame_npz(path, {'box': arrays['box']}, 'x')


def test_dump_script_dry_run(tmp_path):
    """The dump script's CPU single-frame dry-run passes end to end."""
    tools_dir = str(ROOT / 'tools')
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import importlib
    dumper = importlib.import_module('dump_dpx_features_20261201')
    assert dumper.run_dry_run(str(tmp_path / 'dry')) == 0
    manifest = json.loads(
        (tmp_path / 'dry' / 'dryrun_manifest.json').read_text())
    assert manifest['status'] == 'dry_run_complete'
    assert manifest['shapes']['box'] == [3, 7]
    assert manifest['shapes']['feat_h'] == [3, 4]
    assert len(manifest['iou_s']) == 3
