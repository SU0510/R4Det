"""CPU unit tests for the SGCB box-refinement head and the RSSM publish hook.

Run from the snapshot root so the snapshot's mmdet3d/me_rssm are imported:

    cd <snapshot root>
    PYTHONPATH=$PWD python -m pytest tests/test_sgcb_head.py -v

Covers (design contract of the LACA+SGCB run):
1. zero-initialised identity: SGCBAnchor3DHead forward == Anchor3DHead;
2. decode -> add(0) -> encode round-trip identity;
3. bounded delta: tanh-saturated deltas respect max_delta_* bounds;
4. gradients: SGCB parameters receive grads, context tensors stay detached;
5. loss weights = 0 reproduces super().loss exactly; NLL/gate finite;
6. MotionAlignedRSSMFusion publish_aligned_states=False is bit-identical.
"""

import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import nn

SNAPSHOT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SNAPSHOT_ROOT))

import mmdet3d  # noqa: E402

assert mmdet3d.__file__.startswith(
    str(SNAPSHOT_ROOT)), (
    f'tests must import the snapshot mmdet3d, got {mmdet3d.__file__}')

import me_rssm.sgcb  # noqa: E402,F401  (registers SGCBAnchor3DHead)
from mmcv import Config  # noqa: E402
from mmdet3d.core import LiDARInstance3DBoxes  # noqa: E402
from mmdet3d.models.builder import build_head  # noqa: E402
from mmdet3d.models.fusion_layers.rssm_fusion import (  # noqa: E402
    MotionAlignedRSSMFusion)
from me_rssm.sgcb.sgcb_head import SGCBRefiner, _KEYPOINT_LOCAL_UNITS  # noqa: E402

B, C_LVL, H, W = 2, 32, 24, 28  # level feature is [C, y, x]
H_XY, W_XY = W, H               # published h/z are [C, x, y]
CTX_CH = 256
SGCB_CFG = dict(
    keypoints='center_4corners_4mids',
    hidden_dims=32,
    max_delta_trans=2.0,
    max_delta_size=1.0,
    max_delta_yaw=0.5,
    loss_nll_weight=0.05,
    loss_gate_weight=0.01,
    detach_ctx=True,
)


def _base_head_cfg():
    train_cfg = dict(
        pts=dict(
            assigner=[
                dict(type='MaxIoUAssigner',
                     iou_calculator=dict(type='BboxOverlapsNearest3D'),
                     pos_iou_thr=0.5, neg_iou_thr=0.35, min_pos_iou=0.35,
                     ignore_iof_thr=-1),
            ] * 4,
            allowed_border=0, pos_weight=-1, debug=False))
    test_cfg = dict(
        pts=dict(use_rotate_nms=True, nms_across_levels=False, nms_pre=100,
                 nms_post=100, max_num=100, score_thr=0.0, nms_thr=0.5,
                 min_bbox_size=0))
    # the head receives train_cfg.pts / test_cfg.pts (injected by
    # MVXFasterRCNN) and accesses them by attribute -> mmcv Config
    train_cfg = Config(train_cfg['pts'])
    test_cfg = Config(test_cfg['pts'])
    return dict(
        num_classes=4,
        in_channels=C_LVL,
        feat_channels=C_LVL,
        use_direction_classifier=True,
        dir_offset=0.0,
        dir_limit_offset=1.0,
        anchor_generator=dict(
            type='Anchor3DRangeGenerator',
            ranges=[[0, -40.0, -1.163, 70.4, 40.0, -1.163]] * 4,
            sizes=[[0.6, 0.8, 1.69], [0.78, 1.77, 1.60],
                   [1.84, 4.56, 1.70], [2.66, 10.76, 3.47]],
            rotations=[0, 1.57],
            reshape_out=False),
        assigner_per_size=True,
        diff_rad_by_sin=True,
        assign_per_class=True,
        bbox_coder=dict(type='DeltaXYZWLHRBBoxCoder'),
        loss_cls=dict(type='FocalLoss', use_sigmoid=True, gamma=2.0,
                      alpha=0.25, loss_weight=1.0),
        loss_bbox=dict(type='SmoothL1Loss', beta=1.0 / 9.0, loss_weight=2.0),
        loss_dir=dict(type='CrossEntropyLoss', use_sigmoid=False,
                      loss_weight=0.2),
        train_cfg=train_cfg,
        test_cfg=test_cfg,
    )


def _make_feats():
    torch.manual_seed(0)
    feat = torch.randn(B, C_LVL, H, W)
    return [feat]


def _make_ctx():
    torch.manual_seed(1)
    h = torch.randn(B, CTX_CH, H_XY, W_XY).detach()      # [C, x, y]
    z = torch.randn(B, CTX_CH, H_XY, W_XY).detach()      # [C, x, y]
    radar_occ = torch.rand(B, 1, H, W).detach()          # [C, y, x]
    return dict(h=h, z=z, radar_occ=radar_occ)


def _build_heads(sgcb_overrides=None):
    sgcb_cfg = dict(SGCB_CFG)
    if sgcb_overrides:
        sgcb_cfg.update(sgcb_overrides)
    sgcb_cfg_full = build_head(dict(_base_head_cfg(), type='SGCBAnchor3DHead',
                                    sgcb=sgcb_cfg))
    base_cfg = _base_head_cfg()
    base_cfg['type'] = 'Anchor3DHead'
    base_head = build_head(base_cfg)
    # mirror the real usage: model.init_weights() runs before training, which
    # applies the Normal(std=0.01) conv init; without it the PyTorch default
    # conv init can decode absurd sizes and trip the numerical size guard.
    sgcb_cfg_full.init_weights()
    base_head.init_weights()
    # identical shared weights: copy the base weights into the SGCB head
    state = base_head.state_dict()
    sgcb_cfg_full.load_state_dict(state, strict=False)
    return sgcb_cfg_full, base_head


def _car_anchor_row(head):
    """Row index of one Car-size rot-0 anchor and the anchor itself."""
    anchors = head.anchor_generator.grid_anchors(
        [(H, W)], device='cpu')[0].reshape(-1, 7)
    target = torch.tensor([1.84, 4.56, 1.70])
    for i in range(anchors.size(0)):
        if torch.allclose(anchors[i, 3:6], target, atol=1e-4) and \
                abs(float(anchors[i, 6])) < 1e-3:
            return i, anchors
    raise AssertionError('no car rot-0 anchor found')


def test_sgcb_registered():
    from mmdet3d.models.builder import MODELS
    assert 'SGCBAnchor3DHead' in MODELS.module_dict


def test_zero_init_identity():
    sgcb_head, base_head = _build_heads()
    sgcb_head.eval()
    base_head.eval()
    sgcb_head.set_sgcb_ctx(_make_ctx())
    feats = _make_feats()
    with torch.no_grad():
        cls_sgcb, bbox_sgcb, dir_sgcb = sgcb_head(feats, None)
        cls_base, bbox_base, dir_base = base_head(feats, None)
    # cls/dir are untouched by the refiner: bitwise identical
    assert torch.equal(cls_sgcb[0], cls_base[0])
    assert torch.equal(dir_sgcb[0], dir_base[0])
    # the refinement mechanism itself is exactly zero at init: the delta
    # head is zero-initialised, so refined == decoded bit-exactly and the
    # only deviation is the fp32 encode(decode(pred)) round-trip in the
    # refiner (~2e-6 at the [0, 70.4] m range) -- the design's "eps level"
    # identity. The smoke gate for the same check is 1e-4.
    refiner = sgcb_head.sgcb_refiner
    delta_w = refiner.delta_head.weight
    assert float(delta_w.abs().max()) == 0.0
    max_abs = float((bbox_sgcb[0] - bbox_base[0]).abs().max())
    assert max_abs < 1e-4, f'identity violated beyond fp32 round-trip: {max_abs}'
    assert max_abs < 1e-5, f'round-trip error unexpectedly large: {max_abs}'


def test_decode_encode_roundtrip():
    sgcb_head, _ = _build_heads()
    coder = sgcb_head.bbox_coder
    torch.manual_seed(2)
    _, anchors = _car_anchor_row(sgcb_head)
    anchors = anchors.reshape(-1, 7)
    pred = torch.randn(B, anchors.size(0), 7) * 0.1
    decoded = coder.decode(anchors, pred)
    # add(0): the exact identity path of the refiner at init
    refined = decoded + torch.zeros_like(decoded)
    encoded = coder.encode(anchors, refined)
    assert torch.allclose(encoded, pred, atol=1e-5), \
        f'round-trip mismatch: {(encoded - pred).abs().max()}'


def test_delta_bounds_respected():
    sgcb_head, base_head = _build_heads()
    sgcb_head.eval()
    base_head.eval()
    refiner = sgcb_head.sgcb_refiner
    with torch.no_grad():
        nn.init.constant_(refiner.delta_head.weight, 100.0)
        nn.init.constant_(refiner.delta_head.bias, 100.0)
        # saturate the gate as well so |refined - decoded| ~= |delta|
        nn.init.constant_(refiner.gate_head.weight, 0.0)
        nn.init.constant_(refiner.gate_head.bias, 20.0)
    sgcb_head.set_sgcb_ctx(_make_ctx())
    feats = _make_feats()
    with torch.no_grad():
        _, bbox_sgcb, _ = sgcb_head(feats, None)
        _, bbox_base, _ = base_head(feats, None)
    coder = sgcb_head.bbox_coder
    _, anchors = _car_anchor_row(sgcb_head)
    anchors = anchors.reshape(-1, 7)
    flat_base = bbox_base[0].permute(0, 2, 3, 1).reshape(
        B, -1, sgcb_head.box_code_size)
    flat_sgcb = bbox_sgcb[0].permute(0, 2, 3, 1).reshape(
        B, -1, sgcb_head.box_code_size)
    decoded = coder.decode(anchors, flat_base)
    refined = coder.decode(anchors, flat_sgcb)
    diff = (refined - decoded).abs()
    assert float(diff[..., 0:3].max()) <= sgcb_head.sgcb_refiner.max_delta_trans + 1e-4
    assert float(diff[..., 3:6].max()) <= sgcb_head.sgcb_refiner.max_delta_size + 1e-4
    assert float(diff[..., 6].max()) <= sgcb_head.sgcb_refiner.max_delta_yaw + 1e-4
    # saturated tanh must actually approach the bounds (sanity)
    assert float(diff[..., 0:3].max()) > sgcb_head.sgcb_refiner.max_delta_trans * 0.9


def _make_train_targets(head):
    """Per-image GT for a batch of two: image 0 carries an anchor-aligned
    Car box (guaranteed positive), image 1 an arbitrary Car box."""
    row, anchors = _car_anchor_row(head)
    box = anchors[row].clone()
    gt_tensor = torch.stack([box, box.new_tensor(
        [10.0, 0.0, -1.163, 1.84, 4.56, 1.70, 0.0])])
    gt_bboxes = [
        LiDARInstance3DBoxes(box.unsqueeze(0).clone(), box_dim=7),
        LiDARInstance3DBoxes(box.new_tensor(
            [[10.0, 0.0, -1.163, 1.84, 4.56, 1.70, 0.0]]), box_dim=7),
    ]
    gt_labels = [torch.tensor([2], dtype=torch.long),
                 torch.tensor([2], dtype=torch.long)]
    return gt_bboxes, gt_labels


def _flatten_losses(losses):
    values = []
    for value in losses.values():
        if isinstance(value, (list, tuple)):
            values.extend(value)
        else:
            values.append(value)
    return values


def test_backward_gradients_and_detach():
    sgcb_head, _ = _build_heads(sgcb_overrides=dict(
        loss_nll_weight=0.05, loss_gate_weight=0.01))
    sgcb_head.train()
    ctx = _make_ctx()
    # prove the published context carries no graph: requires_grad input,
    # then detached -> grad_fn is None by construction
    h_live = torch.randn(B, CTX_CH, H_XY, W_XY, requires_grad=True)
    ctx['h'] = h_live.detach()
    assert ctx['h'].grad_fn is None and ctx['h'].requires_grad is False
    sgcb_head.set_sgcb_ctx(ctx)
    feats = _make_feats()
    cls_scores, bbox_preds, dir_preds = sgcb_head(feats, None)
    gt_bboxes, gt_labels = _make_train_targets(sgcb_head)
    losses = sgcb_head.loss(cls_scores, bbox_preds, dir_preds, gt_bboxes,
                            gt_labels, [dict(), dict()])
    assert 'loss_sgcb_nll' in losses and 'loss_sgcb_gate' in losses
    values = _flatten_losses(losses)
    assert all(torch.isfinite(v).all() for v in values)
    total = sum(values)
    total.backward()
    refiner = sgcb_head.sgcb_refiner
    assert refiner.delta_head.weight.grad is not None
    assert float(refiner.delta_head.weight.grad.abs().sum()) > 0
    assert refiner.logvar_head.weight.grad is not None
    assert float(refiner.logvar_head.weight.grad.abs().sum()) > 0
    assert refiner.gate_head.weight.grad is not None
    # detach proof: no gradient can reach the context tensors
    assert ctx['h'].grad is None
    assert h_live.grad is None  # h_live was never part of the graph
    # trunk consumes the level feature: its grads flow, the ctx does not
    assert float(refiner.trunk[0].weight.grad.abs().sum()) > 0
    # aux cleared after loss
    assert sgcb_head._sgcb_aux == {}


def test_zero_weights_match_baseline_loss():
    sgcb_head, base_head = _build_heads(sgcb_overrides=dict(
        loss_nll_weight=0.0, loss_gate_weight=0.0))
    sgcb_head.train()
    base_head.train()
    sgcb_head.set_sgcb_ctx(_make_ctx())
    torch.manual_seed(3)
    gt_bboxes = [
        LiDARInstance3DBoxes(torch.tensor(
            [[10.0, 0.0, -1.163, 1.84, 4.56, 1.70, 0.0]]), box_dim=7),
        LiDARInstance3DBoxes(torch.tensor(
            [[30.0, 5.0, -1.163, 1.84, 4.56, 1.70, 0.3]]), box_dim=7),
    ]
    gt_labels = [torch.tensor([2], dtype=torch.long),
                 torch.tensor([2], dtype=torch.long)]
    feats = _make_feats()
    sgcb_out = sgcb_head(feats, None)
    base_out = base_head(feats, None)
    losses_sgcb = sgcb_head.loss(*sgcb_out, gt_bboxes, gt_labels, [dict(), dict()])
    losses_base = base_head.loss(*base_out, gt_bboxes, gt_labels, [dict(), dict()])
    assert set(losses_sgcb.keys()) == set(losses_base.keys())
    assert 'loss_sgcb_nll' not in losses_sgcb
    assert 'loss_sgcb_gate' not in losses_sgcb
    for key in losses_base:
        v_s = losses_sgcb[key]
        v_b = losses_base[key]
        if isinstance(v_b, (list, tuple)):
            for a, b in zip(v_s, v_b):
                assert torch.allclose(a, b, atol=1e-7)
        else:
            assert torch.allclose(v_s, v_b, atol=1e-7)


def test_aux_losses_finite_and_weighted():
    sgcb_head, _ = _build_heads()
    sgcb_head.train()
    sgcb_head.set_sgcb_ctx(_make_ctx())
    feats = _make_feats()
    cls_scores, bbox_preds, dir_preds = sgcb_head(feats, None)
    gt_bboxes, gt_labels = _make_train_targets(sgcb_head)
    losses = sgcb_head.loss(cls_scores, bbox_preds, dir_preds, gt_bboxes,
                            gt_labels, [dict(), dict()])
    nll = sum(losses['loss_sgcb_nll'])
    gate = losses['loss_sgcb_gate']
    assert torch.isfinite(nll) and torch.isfinite(gate)
    assert float(nll) > 0
    # gate is sigmoid-bounded, so the weighted term cannot exceed the weight
    assert float(gate) <= sgcb_head._sgcb_gate_weight * 1.0 + 1e-6


def test_per_anchor_mode_specificity():
    """Group-correctness: at one grid location the 8 (size, rot) anchors
    must receive DIFFERENT refinements (the pre-upgrade frame-level pooling
    broadcast one delta to all of them), and the same mode must refine
    differently at different locations."""
    sgcb_head, base_head = _build_heads()
    sgcb_head.eval()
    base_head.eval()
    refiner = sgcb_head.sgcb_refiner
    with torch.no_grad():
        # moderate scale: tanh responsive (NOT saturated -- saturation would
        # clip every anchor to +-bounds and hide the per-anchor differences)
        nn.init.normal_(refiner.delta_head.weight, std=0.3)
        nn.init.zeros_(refiner.delta_head.bias)
        nn.init.constant_(refiner.gate_head.weight, 0.0)
        nn.init.constant_(refiner.gate_head.bias, 20.0)  # gate ~= 1
    torch.manual_seed(7)
    FH, FW = 16, 20  # cells 5.0 x 3.5 m: mode footprints span 1-3 cells
    feat = torch.randn(1, C_LVL, FH, FW)
    sgcb_head.set_sgcb_ctx(dict(
        h=torch.randn(1, CTX_CH, FW, FH),
        z=torch.randn(1, CTX_CH, FW, FH),
        radar_occ=torch.rand(1, 1, FH, FW)))
    feats = [feat]
    with torch.no_grad():
        _, bbox_sgcb, _ = sgcb_head(feats, None)
        _, bbox_base, _ = base_head(feats, None)
    coder = sgcb_head.bbox_coder
    anchors = sgcb_head.anchor_generator.grid_anchors(
        [(FH, FW)], device='cpu')[0].reshape(-1, 7)
    flat_base = bbox_base[0].permute(0, 2, 3, 1).reshape(1, -1, 7)
    flat_sgcb = bbox_sgcb[0].permute(0, 2, 3, 1).reshape(1, -1, 7)
    disp = (coder.decode(anchors, flat_sgcb) -
            coder.decode(anchors, flat_base))[0]          # (N, 7)
    n_loc = FH * FW
    n_anchors_per_loc = anchors.size(0) // n_loc
    assert n_anchors_per_loc == 8
    disp_loc = disp.reshape(n_loc, 8, 7)
    # 8 modes at the same location: pairwise-distinct displacements
    for loc in range(n_loc):
        d = disp_loc[loc]
        pdist = (d.unsqueeze(0) - d.unsqueeze(1)).norm(dim=-1)
        pdist.fill_diagonal_(float('inf'))
        assert float(pdist.min()) > 1e-6, (
            f'location {loc}: two anchors share a refinement -> the '
            'refinement is not per-anchor')
    # same mode across locations: distinct refinements (context-dependent)
    disp_mode = disp.reshape(n_loc, 8, 7).permute(1, 0, 2)  # (8, n_loc, 7)
    for mode in range(8):
        d = disp_mode[mode]
        pdist = (d.unsqueeze(0) - d.unsqueeze(1)).norm(dim=-1)
        pdist.fill_diagonal_(float('inf'))
        assert float(pdist.min()) > 1e-6, (
            f'mode {mode}: identical refinement across locations')


def test_per_anchor_matches_bruteforce():
    """The chunked/mode-factored implementation must equal a naive
    anchor-by-anchor reference (its own 9 keypoints, one grid_sample per
    anchor, same trunk/heads weights) to 1e-5, in both the eval path and
    the checkpointed training path."""
    sgcb_head, base_head = _build_heads()
    refiner = sgcb_head.sgcb_refiner
    coder = sgcb_head.bbox_coder
    gen = sgcb_head.anchor_generator
    pc = gen.ranges[0]
    torch.manual_seed(11)
    feat = torch.randn(1, C_LVL, 3, 4)
    ctx = dict(h=torch.randn(1, CTX_CH, 4, 3),
               z=torch.randn(1, CTX_CH, 4, 3),
               radar_occ=torch.rand(1, 1, 3, 4))

    with torch.no_grad():
        _, bbox_base, _ = base_head([feat], None)
    flat_base = bbox_base[0].permute(0, 2, 3, 1).reshape(1, -1, 7)

    anchors, mode_ids, offsets_norm = refiner._anchor_context(
        sgcb_head, (3, 4), feat.device)
    n_anchors = anchors.size(0)                            # 12 locs x 8
    decoded = coder.decode(anchors, flat_base)             # (1, N, 7)

    # ---- naive per-anchor reference ------------------------------------
    def bruteforce():
        units = torch.tensor(_KEYPOINT_LOCAL_UNITS)
        outs_d, outs_lv, outs_g = [], [], []
        with torch.no_grad():
            for i in range(n_anchors):
                a = anchors[i]
                dg = coder.decode(a[None, :], flat_base[0, i:i + 1])
                cx, cy = dg[0, 0], dg[0, 1]
                hw, hl, rot = a[3] * 0.5, a[4] * 0.5, a[6]
                local = units * torch.tensor([hw, hl])
                cos, sin = torch.cos(rot), torch.sin(rot)
                wx = local[:, 0] * cos - local[:, 1] * sin
                wy = local[:, 0] * sin + local[:, 1] * cos
                u = (cx + wx - pc[0]) / (pc[3] - pc[0])
                v = (cy + wy - pc[1]) / (pc[4] - pc[1])
                kpt = torch.stack([u, v], dim=-1)          # (9, 2)
                grid_yx = torch.stack([2 * kpt[:, 0] - 1,
                                       2 * kpt[:, 1] - 1],
                                      dim=-1).reshape(1, 9, 1, 2)
                grid_xy = torch.stack([2 * kpt[:, 1] - 1,
                                       2 * kpt[:, 0] - 1],
                                      dim=-1).reshape(1, 9, 1, 2)

                def pool(m, g):
                    return F.grid_sample(
                        m, g, mode='bilinear', padding_mode='zeros',
                        align_corners=False).reshape(m.size(1), 9).mean(-1)

                x = torch.cat([pool(feat, grid_yx), pool(ctx['h'], grid_xy),
                               pool(ctx['z'], grid_xy),
                               F.grid_sample(ctx['radar_occ'],
                                             grid_yx[:, 0:1],
                                             mode='bilinear',
                                             padding_mode='zeros',
                                             align_corners=False
                                             ).reshape(1)],
                              dim=-1)
                hidden = refiner.trunk(x)
                bounds = hidden.new_tensor([
                    refiner.max_delta_trans, refiner.max_delta_trans,
                    refiner.max_delta_trans, refiner.max_delta_size,
                    refiner.max_delta_size, refiner.max_delta_size,
                    refiner.max_delta_yaw])
                outs_d.append(torch.tanh(refiner.delta_head(hidden)) * bounds)
                outs_lv.append(refiner.logvar_head(hidden).clamp(-6.0, 4.0))
                outs_g.append(torch.sigmoid(refiner.gate_head(hidden)))
        return (torch.stack(outs_d), torch.stack(outs_lv),
                torch.stack(outs_g))                       # (N, 7|7|1)

    with torch.no_grad():
        d_ref, lv_ref, g_ref = bruteforce()
        refined_ref = decoded + g_ref.unsqueeze(0) * d_ref.unsqueeze(0)
        flat_ref = coder.encode(anchors, refined_ref)

    for train_mode in (False, True):
        sgcb_head.train(train_mode)
        sgcb_head.set_sgcb_ctx({k: v.clone() for k, v in ctx.items()})
        if train_mode:
            # grad enabled -> the checkpointed per-chunk path runs
            _, bbox_sgcb, _ = sgcb_head([feat.clone()], None)
        else:
            with torch.no_grad():
                _, bbox_sgcb, _ = sgcb_head([feat.clone()], None)
        flat_sgcb = bbox_sgcb[0].detach().permute(0, 2, 3, 1).reshape(
            1, -1, 7)
        tag = 'train(checkpoint)' if train_mode else 'eval'
        err = float((flat_sgcb - flat_ref).abs().max())
        assert err < 1e-5, f'{tag}: per-anchor mismatch {err}'
        lv_impl = sgcb_head._sgcb_aux[0]['logvar']
        g_impl = sgcb_head._sgcb_aux[0]['gate']
        assert float((lv_impl - lv_ref.reshape(-1, 7)).abs().max()) < 1e-5
        assert float((g_impl - g_ref.reshape(-1, 1)).abs().max()) < 1e-5


def test_mode_table_eight_distinct_patterns():
    refiner = SGCBRefiner(in_channels_level=C_LVL, ctx_channels=CTX_CH,
                          hidden_dims=8)

    class _GenStub:
        sizes = [[0.6, 0.8, 1.69], [0.78, 1.77, 1.60],
                 [1.84, 4.56, 1.70], [2.66, 10.76, 3.47]]
        rotations = [0.0, 1.5707963]
        ranges = [[0, -40.0, -1.163, 70.4, 40.0, -1.163]]

    class _HeadStub:
        anchor_generator = _GenStub()

    offsets = refiner._mode_offsets_norm(_HeadStub(), torch.device('cpu'))
    assert offsets.shape == (8, 9, 2)
    flat = offsets.reshape(8, -1)
    pdist = (flat.unsqueeze(0) - flat.unsqueeze(1)).norm(dim=-1)
    pdist.fill_diagonal_(float('inf'))
    assert float(pdist.min()) > 1e-6, 'mode offset patterns are not distinct'
    # the truck footprint is an order of magnitude larger than the
    # pedestrian one
    ped = offsets[0].abs().max()
    truck = offsets[6].abs().max()
    assert truck > 5 * ped


def test_publish_flag_false_bit_identical():
    torch.manual_seed(4)
    cfg = dict(
        in_channels=8, out_channels=8, kernel_size=3, latent_dim=8,
        hidden_dim=8, action_dim=0, kl_scale=1.0, free_nats=1.0,
        min_std=0.1, init_std=0.2, align_kernel_size=3,
        align_deform_groups=1, align_z_state=True)
    fusion_a = MotionAlignedRSSMFusion(**cfg, publish_aligned_states=False)
    fusion_b = MotionAlignedRSSMFusion(**cfg)
    fusion_a.eval()
    fusion_b.eval()
    fusion_b.load_state_dict(fusion_a.state_dict())
    feat = torch.randn(B, 8, 14, 12)
    with torch.no_grad():
        out_a = fusion_a(feat, use_posterior=True, deterministic=True)
        out_b = fusion_b(feat, use_posterior=True, deterministic=True)
    for a, b in zip(out_a, out_b):
        if isinstance(a, torch.Tensor):
            assert torch.equal(a, b)
    assert getattr(fusion_a, '_sgcb_aligned', None) is None
    assert getattr(fusion_b, '_sgcb_aligned', None) is None


def test_publish_flag_true_publishes_detached_states():
    torch.manual_seed(5)
    cfg = dict(
        in_channels=8, out_channels=8, kernel_size=3, latent_dim=8,
        hidden_dim=8, action_dim=0, kl_scale=1.0, free_nats=1.0,
        min_std=0.1, init_std=0.2, align_kernel_size=3,
        align_deform_groups=1, align_z_state=True)
    fusion = MotionAlignedRSSMFusion(**cfg, publish_aligned_states=True)
    fusion.eval()
    feat = torch.randn(B, 8, 14, 12)
    out = fusion(feat, use_posterior=True, deterministic=True)
    h_aligned, z_aligned = fusion._sgcb_aligned
    assert h_aligned.shape == (B, 8, 14, 12)
    assert z_aligned.shape == (B, 8, 14, 12)
    assert not h_aligned.requires_grad and h_aligned.grad_fn is None
    assert not z_aligned.requires_grad and z_aligned.grad_fn is None
    # output itself must be unchanged by the side-channel publish
    fusion_ref = MotionAlignedRSSMFusion(**cfg)
    fusion_ref.eval()
    fusion_ref.load_state_dict(fusion.state_dict())
    with torch.no_grad():
        out_ref = fusion_ref(feat, use_posterior=True, deterministic=True)
    for a, b in zip(out, out_ref):
        if isinstance(a, torch.Tensor):
            assert torch.equal(a, b)


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-v']))
