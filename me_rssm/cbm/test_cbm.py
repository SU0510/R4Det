"""CPU unit tests for CandidateBeliefMemory (CBM) and its SGCB integration.

Run from the worktree root so the worktree's mmdet3d/me_rssm are imported:

    cd <worktree root>
    PYTHONPATH=$PWD python -m pytest me_rssm/cbm/test_cbm.py -v \
        -p no:hydra_pytest

Covers (me_rssm/cbm mechanism contract; prereg draft
docs/cbm_prereg_20261109_DRAFT.md):

T1  cbm-off head (cbm=None) keeps the v1 trunk shape exactly and is
    eps-identical to Anchor3DHead (zero-delta identity precedent).
T2  gradient discipline: memory state never requires grad; the published
    ctx maps and the level feature receive ZERO gradient from the CBM path;
    emb_proj / ctx_proj receive nonzero gradients; the trunk stays live.
T3  predict/correct math: hand-checked 2-frame case (sigma growth,
    precision-weighted blend, velocity EMA, sigma shrink, conf bump,
    residual) plus an unmatched-frame sigma-growth assertion.
T4  soft death / eviction / newborn: conf-decay eviction, age eviction,
    newborn median rule, newborn decay exemption.
T5  sample reset: reset() clears everything; reset_samples clears only the
    masked samples.
T6  all-invalid batch: the memory stays empty, outputs are finite and the
    head is identity vs the v1 head (zero cards -> exactly-zero columns).
T7  DDP friendliness: exactly two trainable CBM modules; BOTH receive
    .grad in every training forward -- nonzero with matches, zero-valued
    but present with an empty memory -> find_unused_parameters=False is
    feasible for the CBM additions.
T8  parameter budget: memory params 82,944; total new vs the v1 head
    (including the trunk widening) 115,712 < 1M.
T9  identity at init: the CBM-enabled head with a LIVE slot (nonzero
    cards) is bit-identical to the cbm-off v1 head (zero-init projections
    -> exactly-zero trunk columns).
T10 detector frame sequence: the real
    ``R4Det._cbm_observe_history_frame`` probe schedule ('last') populates
    the memory from frame N-2, the scoring frame sees non-empty memory and
    non-empty cards, and with simulated trained weights cbm-on output
    differs from cbm-off (set_cbm_active(False)) -- the module is alive
    end-to-end; plus the R4Det hook source-wiring contract.
"""

import importlib
import inspect
import sys
from pathlib import Path

import pytest
import torch

SNAPSHOT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SNAPSHOT_ROOT))

import mmdet3d  # noqa: E402

assert mmdet3d.__file__.startswith(str(SNAPSHOT_ROOT)), (
    'tests must import the worktree mmdet3d, got %s' % mmdet3d.__file__)

import me_rssm.cbm  # noqa: E402,F401
import me_rssm.sgcb  # noqa: E402,F401  (registers SGCBAnchor3DHead)
from mmdet3d.models.builder import build_head  # noqa: E402
from me_rssm.cbm.cbm_memory import CandidateBeliefMemory  # noqa: E402
from mmcv import Config  # noqa: E402

B, C_LVL, H, W = 2, 32, 24, 28  # level feature is [C, y, x]
H_XY, W_XY = W, H               # published h/z are [C, x, y]
CTX_CH = 256
N_LOC = H * W * 8
NC = 4                          # num_classes of the test head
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
CBM_CFG = dict(k_slots=256, emb_dim=128, score_tau=0.3, match_dist=1.5,
               sigma_obs=0.3)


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
        num_classes=NC,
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


def _build_head(cbm=None, sgcb_overrides=None):
    sgcb_cfg = dict(SGCB_CFG)
    if sgcb_overrides:
        sgcb_cfg.update(sgcb_overrides)
    cfg = dict(_base_head_cfg(), type='SGCBAnchor3DHead', sgcb=sgcb_cfg)
    if cbm is not None:
        cfg['cbm'] = dict(cbm)
    head = build_head(cfg)
    # mirror the real usage: model.init_weights() runs before training
    head.init_weights()
    return head


class _ConstFeat(torch.nn.Module):
    """Test-only conv replacement returning a fixed tensor."""

    def __init__(self, out):
        super().__init__()
        self.out = out

    def forward(self, x):
        return self.out


def _patch_head_convs(head, cls_score, bbox_pred):
    """Pin conv_cls/conv_reg outputs (same tensors for every forward)."""
    head.conv_cls = _ConstFeat(cls_score)
    head.conv_reg = _ConstFeat(bbox_pred)


def _copy_common_weights(src, dst):
    """Copy every matching-shape tensor; the CBM head's trunk[0] is wider,
    so its first ``src`` columns are copied and the CBM tail columns keep
    their (irrelevant: exactly-zero-input) init."""
    sd = dst.state_dict()
    for key, val in src.state_dict().items():
        if key in sd and sd[key].shape == val.shape:
            sd[key] = val.clone()
    dst.load_state_dict(sd, strict=True)
    # trunk[0] common columns (the CBM tail contributes exactly zero
    # through the zero-init projection, so tail init is irrelevant)
    if hasattr(dst, 'cbm_memory') and dst.cbm_memory is not None:
        w_src = src.sgcb_refiner.trunk[0].weight.data
        dst.sgcb_refiner.trunk[0].weight.data[:, :w_src.size(1)] = w_src
        dst.sgcb_refiner.trunk[0].bias.data = \
            src.sgcb_refiner.trunk[0].bias.data.clone()


# ----------------------------------------------------------------------
# candidate crafting helpers
# ----------------------------------------------------------------------
def _grid_anchors(head):
    return head.anchor_generator.grid_anchors([(H, W)], device='cpu')[0] \
        .reshape(-1, 7)


def _row_to_hwa(row):
    h = row // (W * 8)
    rem = row % (W * 8)
    return h, rem // 8, rem % 8


def _craft_cls_score(head, rows_by_b, logit=8.0):
    """(B, 8*nc, H, W) cls tensor: only ``rows`` get a high logit."""
    cls = torch.full((B, 8 * NC, H, W), -8.0)
    for b, rows in rows_by_b.items():
        for row in rows:
            h, w, a = _row_to_hwa(row)
            cls[b, a * NC + 0, h, w] = logit
    return cls


def _craft_bbox_pred(head, boxes_by_b):
    """(B, 8*7, H, W) reg tensor whose decode gives ``boxes`` at ``rows``."""
    anchors = _grid_anchors(head)
    bp = torch.zeros(B, 8 * 7, H, W)
    for b, mapping in boxes_by_b.items():
        for row, box in mapping.items():
            code = head.bbox_coder.encode(
                anchors[row:row + 1],
                torch.tensor(box, dtype=torch.float32).unsqueeze(0))
            h, w, a = _row_to_hwa(row)
            for d in range(7):
                bp[b, a * 7 + d, h, w] = code[0, d]
    return bp


def _make_ctx(live=False):
    torch.manual_seed(1)
    if live:
        h = torch.randn(B, CTX_CH, H_XY, W_XY, requires_grad=True)
        z = torch.randn(B, CTX_CH, H_XY, W_XY, requires_grad=True)
        occ = torch.rand(B, 1, H, W, requires_grad=True)
        published = dict(h=h.detach(), z=z.detach(), radar_occ=occ.detach())
        return published, (h, z, occ)
    published = dict(
        h=torch.randn(B, CTX_CH, H_XY, W_XY).detach(),
        z=torch.randn(B, CTX_CH, H_XY, W_XY).detach(),
        radar_occ=torch.rand(B, 1, H, W).detach())
    return published, None


def _seed_slot(memory, b, box, conf=0.5, sigma=None, age=0.0, vel=(0.0, 0.0),
               feat_seed=0, batch_size=None):
    """Directly write one live slot (test fixture; prod writes happen in
    _update_sample). Allocates state ONCE for the target batch (a batch-
    size change re-allocates state, the fusion convention -- so seed
    multi-sample fixtures with ``batch_size=B``). Returns the slot index."""
    need = batch_size if batch_size is not None else b + 1
    if memory._slot_live is None or int(memory._slot_live.size(0)) < need:
        memory._ensure_state(torch.zeros(need, 1, 7))
    live = memory._slot_live[b]
    j = int((~live).nonzero(as_tuple=False).reshape(-1)[0])
    torch.manual_seed(feat_seed)
    memory._slot_anchor[b, j] = torch.tensor(box, dtype=torch.float32)
    memory._slot_vel[b, j] = torch.tensor(vel)
    memory._slot_feat[b, j] = torch.randn(memory.ctx_feat_dim) * 0.1
    memory._slot_sigma[b, j] = sigma if sigma is not None else memory.sigma_obs
    memory._slot_conf[b, j] = conf
    memory._slot_age[b, j] = age
    memory._slot_res[b, j] = 0.0
    memory._slot_live[b, j] = True
    return j


# ----------------------------------------------------------------------
# T1
# ----------------------------------------------------------------------
def test_t1_cbm_off_is_v1():
    head = _build_head(cbm=None)
    # cbm=None keeps the trunk input EXACTLY the v1 width (545 here):
    # 32 level + 2*256 ctx + 1 occ, no canvas, no cbm.
    assert head.sgcb_refiner.cbm_ctx_channels == 0
    assert head.cbm_memory is None
    assert head.sgcb_refiner.trunk[0].in_features == C_LVL + 2 * CTX_CH + 1
    base = build_head(dict(_base_head_cfg(), type='Anchor3DHead'))
    base.init_weights()
    _copy_common_weights(base, head)
    head.eval()
    base.eval()
    ctx, _ = _make_ctx()
    head.set_sgcb_ctx(ctx)
    torch.manual_seed(0)
    feats = [torch.randn(B, C_LVL, H, W)]
    with torch.no_grad():
        cls_s, bbox_s, dir_s = head(feats, None)
        cls_b, bbox_b, dir_b = base(feats, None)
    # cls/dir untouched: bitwise identical
    assert torch.equal(cls_s[0], cls_b[0])
    assert torch.equal(dir_s[0], dir_b[0])
    # zero-delta identity: only the fp32 encode(decode) round-trip remains
    max_abs = float((bbox_s[0] - bbox_b[0]).abs().max())
    assert max_abs < 1e-4, f'identity violated: {max_abs}'


# ----------------------------------------------------------------------
# T2
# ----------------------------------------------------------------------
def test_t2_gradient_discipline():
    head = _build_head(cbm=dict(CBM_CFG))
    head.train()
    memory = head.cbm_memory
    # live slot exactly ON the crafted candidate box (row 17 decodes to
    # ``box`` through the encode round-trip, dist ~1e-5 << 1.5 m gate) so
    # the card path runs with nonzero content
    row = 17
    box = [12.0, 4.0, -1.163, 1.84, 4.56, 1.70, 0.0]
    _seed_slot(memory, 0, box, conf=0.5, feat_seed=3, batch_size=B)
    _seed_slot(memory, 1, box, conf=0.5, feat_seed=4, batch_size=B)
    # perturb the delta head so sum(refined) carries gradient to the trunk
    # (zero-init delta would mask the whole upstream chain)
    torch.manual_seed(5)
    head.sgcb_refiner.delta_head.weight.data.normal_(0, 0.01)

    ctx, (h_live, z_live, occ_live) = _make_ctx(live=True)
    head.set_sgcb_ctx(ctx)
    level_feat = torch.randn(B, C_LVL, H, W, requires_grad=True)
    cls_score = _craft_cls_score(head, {0: [row], 1: [row]})
    bp = _craft_bbox_pred(head, {0: {row: box}, 1: {row: box}})
    bp = bp.requires_grad_()

    cbm = head._cbm_level(level_feat, cls_score, bp, 0)
    assert cbm is not None and cbm[0].numel() == B
    refined = head.sgcb_refiner(head, level_feat, 0, bp, cbm=cbm)
    refined.sum().backward()

    # CBM path gives the encoder-side tensors EXACTLY zero gradient
    assert h_live.grad is None
    assert z_live.grad is None
    assert occ_live.grad is None
    assert level_feat.grad is None
    # the published ctx is detached by construction
    assert ctx['h'].requires_grad is False
    # memory state is never a graph node
    for name, buf in vars(memory).items():
        if name.startswith('_slot_') and isinstance(buf, torch.Tensor):
            assert buf.requires_grad is False, name
    # the projections ARE trainable and receive gradients. The 2026-11-10
    # deadlock fix (T12) puts a tiny nonzero init on the ctx_proj emb
    # columns, so the emb_proj gradient is NONZERO already on the first
    # backward. Before that fix both projections were zero-init and each
    # was the other's only gradient source -> the emb chain never opened
    # (verified dead at ep2/ep4/ep6 on the 2026-11-09 run).
    assert memory.emb_proj.weight.grad is not None
    assert float(memory.emb_proj.weight.grad.abs().sum()) > 0.0, (
        'deadlock regression: the emb_proj gradient must be nonzero at the '
        'zero-init emb_proj / nonzero ctx_proj emb-column init')
    assert memory.ctx_proj.weight.grad is not None
    assert float(memory.ctx_proj.weight.grad.abs().sum()) > 0
    assert memory.ctx_proj.bias.grad is not None
    # ctx_proj's emb columns still get EXACTLY zero gradient at this step
    # (their input emb_all is exactly zero); they unblock from the step
    # after emb_all becomes nonzero -- T12 proves that second hop.
    assert float(
        memory.ctx_proj.weight.grad[:, :memory.emb_dim].abs().sum()) == 0.0
    # the SGCB trunk stays live through the cbm columns
    assert float(head.sgcb_refiner.trunk[0].weight.grad.abs().sum()) > 0
    assert float(head.sgcb_refiner.delta_head.weight.grad.abs().sum()) > 0
    # the parent regression path is untouched by CBM (own graph)
    assert float(bp.grad.abs().sum()) > 0

    # ---- phase 2: simulated iter-2 state (nonzero ctx_proj) -----------
    memory.ctx_proj.weight.data.normal_(0, 0.01)
    memory.ctx_proj.bias.data.normal_(0, 0.01)
    for p in list(memory.parameters()):
        p.grad = None
    bp2 = _craft_bbox_pred(head, {0: {row: box}, 1: {row: box}}) \
        .requires_grad_()
    cbm2 = head._cbm_level(level_feat, cls_score, bp2, 0)
    refined2 = head.sgcb_refiner(head, level_feat, 0, bp2, cbm=cbm2)
    refined2.sum().backward()
    assert float(memory.emb_proj.weight.grad.abs().sum()) > 0, (
        'the emb chain must unblock once ctx_proj is nonzero (iter 2+)')


# ----------------------------------------------------------------------
# T3
# ----------------------------------------------------------------------
def test_t3_predict_correct_math():
    mem = CandidateBeliefMemory(k_slots=256, ctx_channels=CTX_CH,
                                emb_dim=128, pc_range=None)
    # frame 1 (burn-in observe): one strong candidate at (5, 3)
    decoded = torch.zeros(1, 4, 7)
    decoded[0, 0] = torch.tensor([5.0, 3.0, -1.0, 1.84, 4.56, 1.70, 0.0])
    scores = torch.tensor([[0.9, 0.1, 0.1, 0.1]])
    mem.observe(decoded, scores, ctx=None)
    assert int(mem._slot_live.sum()) == 1
    j = int(mem._slot_live[0].nonzero()[0])
    assert torch.allclose(mem._slot_anchor[0, j, :2],
                          torch.tensor([5.0, 3.0]), atol=1e-6)
    assert float(mem._slot_vel[0, j].abs().sum()) == 0.0
    assert float(mem._slot_sigma[0, j, 0]) == pytest.approx(0.3)
    assert float(mem._slot_conf[0, j]) == pytest.approx(0.5)
    assert float(mem._slot_age[0, j]) == pytest.approx(0.0)

    # frame 2 (scoring step): candidate at (5.3, 3.1) -> matched
    decoded2 = torch.zeros(1, 4, 7)
    decoded2[0, 0] = torch.tensor([5.3, 3.1, -1.0, 1.84, 4.56, 1.70, 0.1])
    scores2 = torch.tensor([[0.9, 0.1, 0.1, 0.1]])
    flat, cards = mem.step_and_gather(decoded2, scores2, ctx=None)
    # PREDICT applied first: sigma 0.3 -> 0.4, then CORRECT shrinks x0.8
    sigma_expect = 0.8 * (0.3 + 0.1)
    w_b = 1.0 / (0.4 ** 2)
    w_o = 1.0 / (0.3 ** 2)
    post_x = (w_b * 5.0 + w_o * 5.3) / (w_b + w_o)
    post_y = (w_b * 3.0 + w_o * 3.1) / (w_b + w_o)
    assert torch.allclose(mem._slot_anchor[0, j, :2],
                          torch.tensor([post_x, post_y]), rtol=1e-5)
    # velocity EMA 0.7/0.3 on the raw displacement (obs - prev_anchor)
    assert torch.allclose(mem._slot_vel[0, j],
                          torch.tensor([0.09, 0.03]), rtol=1e-5)
    assert float(mem._slot_sigma[0, j, 0]) == pytest.approx(sigma_expect)
    assert float(mem._slot_conf[0, j]) == pytest.approx(0.7)
    assert float(mem._slot_age[0, j]) == pytest.approx(1.0)
    assert float(mem._slot_res[0, j]) == pytest.approx(0.31622776601683794,
                                                       rel=1e-5)
    # z/wlh/yaw take the observation directly (frozen xy-only model)
    assert float(mem._slot_anchor[0, j, 6]) == pytest.approx(0.1)
    # consumption card: flat index maps to the candidate anchor; scalars
    # [sigma_x, sigma_y, conf, age/5, residual]; emb columns are exactly
    # zero (zero-init emb_proj)
    assert flat.tolist() == [0]
    assert tuple(cards.shape) == (1, 133)
    assert torch.equal(cards[0, :128],
                       torch.zeros(128))
    assert torch.allclose(
        cards[0, 128:],
        torch.tensor([sigma_expect, sigma_expect, 0.7, 0.2,
                      0.31622776601683794]), rtol=1e-5)

    # frame 3 (unmatched): sigma GROWS by the per-frame constant
    decoded3 = torch.zeros(1, 4, 7)
    decoded3[0, 0] = torch.tensor([40.0, 30.0, -1.0, 1.84, 4.56, 1.70, 0.0])
    scores3 = torch.tensor([[0.5, 0.1, 0.1, 0.1]])  # below median conf 0.7
    mem.observe(decoded3, scores3, ctx=None)
    assert int(mem._slot_live.sum()) == 1  # no newborn, no death
    assert float(mem._slot_sigma[0, j, 0]) == pytest.approx(
        sigma_expect + 0.1)
    assert float(mem._slot_conf[0, j]) == pytest.approx(0.7 * 0.95)
    # PREDICT moved the anchor by vel (dt=1)
    assert torch.allclose(
        mem._slot_anchor[0, j, :2],
        torch.tensor([post_x + 0.09, post_y + 0.03]), rtol=1e-5)


# ----------------------------------------------------------------------
# T4
# ----------------------------------------------------------------------
def test_t4_death_and_newborn_paths():
    # ---- soft death: conf decay below 0.3 and age eviction ------------
    mem = CandidateBeliefMemory(k_slots=256, ctx_channels=CTX_CH,
                                emb_dim=128, pc_range=None)
    j0 = _seed_slot(mem, 0, [5.0, 3.0, -1.0, 1.84, 4.56, 1.70, 0.0],
                    conf=0.31, age=0.0, feat_seed=1)
    j1 = _seed_slot(mem, 0, [10.0, 10.0, -1.0, 1.84, 4.56, 1.70, 0.0],
                    conf=0.9, age=5.0, feat_seed=2)
    decoded = torch.zeros(1, 2, 7)   # no candidate above tau
    scores = torch.tensor([[0.1, 0.1]])
    mem.step_and_gather(decoded, scores, ctx=None)
    # slot0: conf 0.31 -> 0.2945 < 0.3 -> evicted
    assert not bool(mem._slot_live[0, j0])
    # slot1: age 5 -> 6 > 5 -> evicted (conf 0.9 still above the floor)
    assert not bool(mem._slot_live[0, j1])
    assert mem.last_step_stats['n_evicted'] == 2
    assert mem.last_step_stats['n_slots'] == 0

    # ---- newborn median rule + decay exemption -------------------------
    mem2 = CandidateBeliefMemory(k_slots=256, ctx_channels=CTX_CH,
                                 emb_dim=128, pc_range=None)
    _seed_slot(mem2, 0, [5.0, 3.0, -1.0, 1.84, 4.56, 1.70, 0.0],
               conf=0.8, age=0.0, feat_seed=3)
    _seed_slot(mem2, 0, [10.0, 10.0, -1.0, 1.84, 4.56, 1.70, 0.0],
               conf=0.6, age=0.0, feat_seed=4)
    decoded2 = torch.zeros(1, 4, 7)
    # both far from the seeded slots (no association), scores 0.75 and 0.65
    decoded2[0, 0] = torch.tensor([50.0, 35.0, -1.0, 1.84, 4.56, 1.70, 0.0])
    decoded2[0, 1] = torch.tensor([55.0, 38.0, -1.0, 1.84, 4.56, 1.70, 0.0])
    scores2 = torch.tensor([[0.75, 0.65, 0.1, 0.1]])
    mem2.step_and_gather(decoded2, scores2, ctx=None)
    # median incumbent conf = 0.7 -> only the 0.75 candidate is born
    assert mem2.last_step_stats['n_candidates'] == 2
    assert mem2.last_step_stats['n_matched'] == 0
    assert mem2.last_step_stats['n_newborn'] == 1
    assert int(mem2._slot_live.sum()) == 3
    new_j = int(mem2._slot_live[0].nonzero().reshape(-1)[2])
    assert torch.allclose(mem2._slot_anchor[0, new_j, :2],
                          torch.tensor([50.0, 35.0]), atol=1e-6)
    # newborn conf = 0.5, vel = 0, sigma = sigma_obs, age = 0 and the
    # newborn is EXEMPT from this frame's 0.95 decay
    assert float(mem2._slot_conf[0, new_j]) == pytest.approx(0.5)
    assert float(mem2._slot_vel[0, new_j].abs().sum()) == 0.0
    assert float(mem2._slot_sigma[0, new_j, 0]) == pytest.approx(0.3)
    assert float(mem2._slot_age[0, new_j]) == pytest.approx(0.0)


# ----------------------------------------------------------------------
# T5
# ----------------------------------------------------------------------
def test_t5_sample_reset():
    mem = CandidateBeliefMemory(k_slots=256, ctx_channels=CTX_CH,
                                emb_dim=128, pc_range=None)
    decoded = torch.zeros(B, 4, 7)
    decoded[:, 0] = torch.tensor([5.0, 3.0, -1.0, 1.84, 4.56, 1.70, 0.0])
    scores = torch.zeros(B, 4)
    scores[:, 0] = 0.9
    mem.observe(decoded, scores, ctx=None)
    assert int(mem._slot_live.sum()) == 2          # one slot per sample

    # full sample-boundary reset (next to temporal_fusion.reset_state)
    mem.reset()
    assert mem._slot_live is None
    flat, cards = mem.step_and_gather(decoded, scores, ctx=None)
    assert flat.numel() == 0 and tuple(cards.shape) == (0, 133)

    # per-sample reset mirrors reset_for_samples: only masked samples die
    mem.observe(decoded, scores, ctx=None)
    assert int(mem._slot_live.sum()) == 2
    mem.reset_samples(torch.tensor([True, False]))
    assert int(mem._slot_live[0].sum()) == 0
    assert int(mem._slot_live[1].sum()) == 1
    flat, cards = mem.step_and_gather(decoded, scores, ctx=None)
    assert flat.numel() == 1
    assert int(flat[0]) >= 4                       # sample 1's index range


# ----------------------------------------------------------------------
# T6
# ----------------------------------------------------------------------
def test_t6_all_invalid_batch_identity():
    mem = CandidateBeliefMemory(k_slots=256, ctx_channels=CTX_CH,
                                emb_dim=128, pc_range=None)
    decoded = torch.randn(B, 16, 7).abs() * 5
    decoded[..., 3:6] = torch.tensor([1.84, 4.56, 1.70])
    scores = torch.rand(B, 16)
    valid = torch.zeros(B, dtype=torch.bool)       # ALL invalid
    mem.observe(decoded, scores, ctx=None, sample_valid=valid)
    assert mem._slot_live is not None
    assert int(mem._slot_live.sum()) == 0
    flat, cards = mem.step_and_gather(decoded, scores, ctx=None)
    assert flat.numel() == 0 and tuple(cards.shape) == (0, 133)
    assert torch.isfinite(cards).all()

    # head-level: an empty memory keeps the head identity and finite
    head_on = _build_head(cbm=dict(CBM_CFG))
    head_off = _build_head(cbm=None)
    _copy_common_weights(head_off, head_on)
    head_on.eval()
    head_off.eval()
    ctx, _ = _make_ctx()
    head_on.set_sgcb_ctx(ctx)
    head_off.set_sgcb_ctx(ctx)
    torch.manual_seed(0)
    feats = [torch.randn(B, C_LVL, H, W)]
    with torch.no_grad():
        cls_on, bbox_on, dir_on = head_on(feats, None)
        cls_off, bbox_off, dir_off = head_off(feats, None)
    assert torch.isfinite(bbox_on[0]).all()
    assert torch.isfinite(cls_on[0]).all()
    # zero cards -> ctx_proj(0) = 0 (zero-init) -> exactly-zero columns ->
    # delta = 0 (zero-init) -> bit-identical bbox; cls/dir untouched
    assert torch.equal(bbox_on[0], bbox_off[0])
    assert torch.equal(cls_on[0], cls_off[0])
    assert torch.equal(dir_on[0], dir_off[0])


# ----------------------------------------------------------------------
# T7
# ----------------------------------------------------------------------
def test_t7_ddp_friendly_params():
    head = _build_head(cbm=dict(CBM_CFG))
    names = {n for n, _ in head.named_parameters() if 'cbm' in n}
    assert names == {
        'cbm_memory.emb_proj.weight', 'cbm_memory.emb_proj.bias',
        'cbm_memory.ctx_proj.weight', 'cbm_memory.ctx_proj.bias'}
    memory = head.cbm_memory
    head.train()
    # perturb the delta head: with the zero-init delta, sum(refined) is a
    # fully masked path at init (d(refined)/d(hidden) = gate * d(delta) =
    # gate * tanh'(0) * 0 = 0); real training reaches the projections
    # through the NLL/gate losses instead -- this perturbation simulates
    # the trained state so the synthetic loss carries gradient.
    torch.manual_seed(5)
    head.sgcb_refiner.delta_head.weight.data.normal_(0, 0.01)
    ctx, _ = _make_ctx()
    head.set_sgcb_ctx(ctx)

    # EMPTY memory: both projections still participate in the forward
    # (emb_proj runs on the whole slot table inside step_and_gather,
    # ctx_proj runs on every chunk's zero rows) and receive zero-valued
    # but PRESENT gradients -> DDP never sees an unused CBM parameter.
    level_feat = torch.randn(B, C_LVL, H, W, requires_grad=True)
    bp = torch.randn(B, 8 * 7, H, W).requires_grad_()
    cbm = head._cbm_level(level_feat, torch.full((B, 8 * NC, H, W), -8.0),
                          bp, 0)
    assert cbm[0].numel() == 0
    refined = head.sgcb_refiner(head, level_feat, 0, bp, cbm=cbm)
    refined.sum().backward()
    assert memory.emb_proj.weight.grad is not None
    assert memory.emb_proj.bias.grad is not None
    assert memory.ctx_proj.weight.grad is not None
    assert memory.ctx_proj.bias.grad is not None
    # CONCLUSION (prereg T7): every CBM parameter participates in every
    # training forward -> find_unused_parameters=False is FEASIBLE for the
    # CBM additions (nonzero-grad coverage with matches is asserted in T2;
    # the run keeps the base config's historical find_unused_parameters=True
    # for pre-existing reasons, so CBM adds no DDP tax either way).


# ----------------------------------------------------------------------
# T8
# ----------------------------------------------------------------------
def test_t8_param_budget():
    mem = CandidateBeliefMemory(k_slots=256, ctx_channels=256, emb_dim=128)
    n_mem = sum(p.numel() for p in mem.parameters())
    expected_mem = (2 * 256 + 1) * 128 + 128 + (128 + 5) * 128 + 128
    assert n_mem == expected_mem == 82944

    head_on = _build_head(cbm=dict(k_slots=256, emb_dim=128))
    head_off = _build_head(cbm=None)
    n_on = sum(p.numel() for p in head_on.parameters())
    n_off = sum(p.numel() for p in head_off.parameters())
    # the only other delta is the trunk[0] widening: hidden x 128
    hidden = head_on.sgcb_refiner.trunk[0].out_features
    trunk_widen = head_on.sgcb_refiner.trunk[0].in_features - \
        head_off.sgcb_refiner.trunk[0].in_features
    assert trunk_widen == 128
    total_new = n_on - n_off
    # test head hidden=32 -> 87040; the prod config (hidden 256) adds
    # 82944 + 256*128 = 115,712 -- both far below the 1M budget
    assert total_new == 82944 + hidden * 128 == 87040
    assert 82944 + 256 * 128 == 115712
    assert total_new < 1_000_000 and 82944 + 256 * 128 < 1_000_000


# ----------------------------------------------------------------------
# T9
# ----------------------------------------------------------------------
def test_t9_identity_at_init_with_live_slot():
    head_on = _build_head(cbm=dict(CBM_CFG))
    head_off = _build_head(cbm=None)
    _copy_common_weights(head_off, head_on)
    # zero-init projections: the whole CBM contribution is exactly zero.
    # ctx_proj carries the tiny deadlock-break init on its emb columns
    # (2026-11-10, T12): nonzero weights, but their input block (the card
    # emb, sourced from the zero-init emb_proj) is exactly zero, so the
    # columns contribute exactly nothing and the identity holds.
    assert float(head_on.cbm_memory.emb_proj.weight.abs().sum()) == 0.0
    _w = head_on.cbm_memory.ctx_proj.weight
    _e = head_on.cbm_memory.emb_dim
    assert float(_w[:, _e:].abs().sum()) == 0.0
    assert float(_w[:, :_e].abs().max()) > 0.0
    head_on.eval()
    head_off.eval()
    ctx, _ = _make_ctx()
    head_on.set_sgcb_ctx(ctx)
    head_off.set_sgcb_ctx(ctx)
    # pin the parent conv outputs (identical for both heads) and place a
    # candidate that EXACTLY matches a live slot -> nonzero cards flow
    # through the (zero-init) projections
    torch.manual_seed(0)
    feats = [torch.randn(B, C_LVL, H, W)]
    row = 17
    box = [12.0, 4.0, -1.163, 1.84, 4.56, 1.70, 0.0]
    # live slot exactly ON the crafted candidate box (dist ~1e-5)
    _seed_slot(head_on.cbm_memory, 0, box, feat_seed=3, batch_size=B)
    _seed_slot(head_on.cbm_memory, 1, box, feat_seed=4, batch_size=B)
    _patch_head_convs(head_on, _craft_cls_score(head_on, {0: [row], 1: [row]}),
                      _craft_bbox_pred(head_on, {0: {row: box},
                                                 1: {row: box}}))
    _patch_head_convs(head_off, _craft_cls_score(head_off, {0: [row], 1: [row]}),
                      _craft_bbox_pred(head_off, {0: {row: box},
                                                  1: {row: box}}))
    with torch.no_grad():
        cls_on, bbox_on, dir_on = head_on(feats, None)
        cls_off, bbox_off, dir_off = head_off(feats, None)
    assert head_on._cbm_sparse is not None
    assert head_on._cbm_sparse[0].numel() == B   # nonzero cards existed
    assert torch.equal(cls_on[0], cls_off[0])
    assert torch.equal(bbox_on[0], bbox_off[0])
    assert torch.equal(dir_on[0], dir_off[0])


# ----------------------------------------------------------------------
# T10
# ----------------------------------------------------------------------
def test_t10_detector_frame_sequence():
    r4det_module = importlib.import_module('mmdet3d.models.detectors.R4Det')
    from mmdet3d.models.fusion_layers.rssm_fusion import \
        MotionAlignedRSSMFusion

    # the head runs with ctx_channels=8 to match the tiny REAL fusion
    # below (the card dim stays emb(128) + 5 = 133; only the pooled ctx
    # source narrows)
    head = _build_head(cbm=dict(CBM_CFG), sgcb_overrides=dict(ctx_channels=8))
    head.train()
    memory = head.cbm_memory
    assert memory.ctx_channels == 8 and memory.card_dim == 133
    # simulated trained weights: nonzero ctx projection + nonzero delta
    # head (after a few real training iters these are nonzero; the smoke
    # gate re-checks this on GPU with the actual optimiser)
    torch.manual_seed(7)
    memory.ctx_proj.weight.data.normal_(0, 0.01)
    memory.ctx_proj.bias.data.normal_(0, 0.01)
    head.sgcb_refiner.delta_head.weight.data.normal_(0, 0.01)

    # a REAL fusion publishes the aligned states (real ctx source);
    # latent_dim must equal the published z width (the real config runs
    # latent_dim == out_channels == ctx_channels)
    fusion = MotionAlignedRSSMFusion(
        in_channels=8, out_channels=8, kernel_size=3, latent_dim=8,
        hidden_dim=8, action_dim=0, kl_scale=1.0, free_nats=1.0,
        min_std=0.1, init_std=0.2,
        norm_cfg=dict(type='BN', requires_grad=True),
        act_cfg=dict(type='ReLU', inplace=True),
        align_kernel_size=3, align_deform_groups=1, align_z_state=True,
        publish_aligned_states=True)
    fusion.train()
    fusion(torch.randn(B, 8, H_XY, W_XY), use_posterior=True,
           deterministic=True, detach_state=True)
    assert fusion._sgcb_aligned is not None

    # bare detector (test_dataflow_contracts pattern): only the attributes
    # the hook path reads; nn.Module.__init__ bootstraps the module dicts
    # that __setattr__ needs (R4Det.__init__ itself is skipped)
    model = r4det_module.R4Det.__new__(r4det_module.R4Det)
    torch.nn.Module.__init__(model)
    model.pts_bbox_head = head
    model.seq_len = 3
    model.temporal_fusion = fusion

    row = 17
    box = [12.0, 4.0, -1.163, 1.84, 4.56, 1.70, 0.0]
    anchors = _grid_anchors(head)
    decoded_box = head.bbox_coder.decode(anchors[row:row + 1],
                                         torch.zeros(1, 7))[0]
    _patch_head_convs(head, _craft_cls_score(head, {0: [row], 1: [row]}),
                      _craft_bbox_pred(head, {0: {row: box},
                                              1: {row: box}}))

    def _stash():
        """What extract_feat(feat_or_dict=0) stashes (mirrored layout)."""
        model._cbm_frame_bev = torch.randn(B, C_LVL, H, W)
        model._cbm_frame_ctx = dict(
            h=fusion._sgcb_aligned[0].detach(),
            z=fusion._sgcb_aligned[1].detach(),
            radar_occ=torch.rand(B, 1, H, W))

    valid = torch.ones(B, dtype=torch.bool)
    # sample-boundary reset (forward_train calls it next to reset_state)
    memory.reset()
    # frame 0 with probe_frames='last': skipped AND its stash cleared
    _stash()
    model._cbm_observe_history_frame(0, valid)
    assert model._cbm_frame_bev is None
    assert memory._slot_live is None or int(memory._slot_live.sum()) == 0
    # frame 1 (= N-2, the last history frame): the probe RUNS and the
    # memory is populated (this is the dead-code guard)
    _stash()
    model._cbm_observe_history_frame(1, valid)
    assert memory._slot_live is not None
    assert int(memory._slot_live.sum()) >= 1

    # scoring frame: the head forward runs the real _cbm_level -> cards
    ctx = dict(h=fusion._sgcb_aligned[0].detach(),
               z=fusion._sgcb_aligned[1].detach(),
               radar_occ=torch.rand(B, 1, H, W))
    head.set_sgcb_ctx(ctx)
    feats = [torch.randn(B, C_LVL, H, W)]
    with torch.no_grad():
        cls_on, bbox_on, dir_on = head(feats, None)
    assert head._cbm_sparse is not None
    flat, cards = head._cbm_sparse
    assert flat.numel() >= 1                      # matched cards exist
    assert tuple(cards.shape)[1] == 133
    assert torch.isfinite(bbox_on[0]).all()

    # cbm-off eval instrument: the SAME head with set_cbm_active(False)
    # reproduces the v1 behaviour (memory untouched) and the cbm-on output
    # DIFFERS (simulated trained weights -> the module is alive)
    head.set_cbm_active(False)
    with torch.no_grad():
        cls_off, bbox_off, dir_off = head(feats, None)
    head.set_cbm_active(True)
    assert not torch.allclose(bbox_on[0], bbox_off[0]), (
        'cbm-on and cbm-off outputs are identical with trained weights: '
        'the projection is dead or the switch leaked (SS181.6 trap)')

    # ---- R4Det hook source-wiring contract -----------------------------
    src = inspect.getsource(r4det_module)
    assert src.count('_cbm_observe_history_frame(t, valid_t)') == 3, (
        'the history-frame probe must be called once per history loop '
        '(forward_train burn-in, forward_train folded, simple_test)')
    assert src.count('self.pts_bbox_head.cbm_memory.reset()') == 2, (
        'the memory must reset at the sample boundary in forward_train '
        'AND simple_test')
    n_for_samples = src.count('temporal_fusion.reset_for_samples(')
    n_cbm_reset_samples = src.count('cbm_memory.reset_samples(')
    assert n_for_samples == 3 and n_cbm_reset_samples == n_for_samples, (
        'every reset_for_samples site must pair with a CBM reset_samples')
    # the probe data stash lives INSIDE the feat_or_dict==0 branch
    extract_src = inspect.getsource(r4det_module.R4Det.extract_feat)
    branch = extract_src.split('if feat_or_dict == 0:', 1)[1]
    branch = branch.split('return bev_feats', 1)[0]
    assert 'self._cbm_frame_bev = bev_feats.permute(0, 1, 3, 2)' in branch
    assert 'radar_occ=pts_bev_feats.detach().abs().mean(' in branch
    assert "'_sgcb_aligned'" in branch


# ----------------------------------------------------------------------
# T12 (2026-11-10): deadlock-break regression -- the emb chain must OPEN
# ----------------------------------------------------------------------
def test_t12_deadlock_break_emb_chain():
    """The emb_proj <-> ctx_proj mutual zero-init lock must not survive.

    History: the 2026-11-09 run's checkpoints had ``emb_proj`` AND the 128
    ``ctx_proj`` emb columns EXACTLY zero at ep2/ep4/ep6 while the 5
    scalar columns trained -- the module ran as a 5-scalar context in
    disguise (cbm-on vs cbm-off pairing: delta = +0.05, noise). Cause:
    both projections were zero-initialised and each was the other's only
    gradient source. This test walks the unlock sequence:
      (1) emb_proj is still zero-init at start (init function unchanged),
      (2) the ctx_proj emb columns carry the tiny nonzero break init,
          while its scalar columns stay exactly zero (identity contract),
      (3) the FIRST backward already gives emb_proj a nonzero gradient,
      (4) after a few SGD steps emb_proj leaves exactly zero and the
          ctx_proj emb columns receive gradient as well.
    """
    head = _build_head(cbm=dict(CBM_CFG))
    head.train()
    memory = head.cbm_memory
    emb_dim = memory.emb_dim
    assert float(memory.emb_proj.weight.abs().sum()) == 0.0
    assert float(memory.ctx_proj.weight[:, :emb_dim].abs().max()) > 0.0
    assert float(memory.ctx_proj.weight[:, emb_dim:].abs().sum()) == 0.0

    row = 17
    box = [12.0, 4.0, -1.163, 1.84, 4.56, 1.70, 0.0]
    _seed_slot(memory, 0, box, conf=0.5, feat_seed=3, batch_size=B)
    _seed_slot(memory, 1, box, conf=0.5, feat_seed=4, batch_size=B)
    torch.manual_seed(5)
    head.sgcb_refiner.delta_head.weight.data.normal_(0, 0.01)
    ctx, _ = _make_ctx(live=True)
    head.set_sgcb_ctx(ctx)
    level_feat = torch.randn(B, C_LVL, H, W)
    cls_score = _craft_cls_score(head, {0: [row], 1: [row]})
    optim = torch.optim.SGD(memory.parameters(), lr=0.5)

    for step in range(3):
        optim.zero_grad()
        bp = _craft_bbox_pred(head, {0: {row: box}, 1: {row: box}})
        cbm = head._cbm_level(level_feat, cls_score, bp, 0)
        assert cbm is not None and cbm[0].numel() == B
        head.sgcb_refiner(head, level_feat, 0, bp, cbm=cbm) \
            .sum().backward()
        emb_grad = float(memory.emb_proj.weight.grad.abs().sum())
        if step == 0:
            assert float(memory.emb_proj.weight.abs().sum()) == 0.0
            assert emb_grad > 0.0, (
                'deadlock regression: emb_proj gradient is exactly zero on '
                'the first backward -- the break init is missing/dead')
        optim.step()

    assert float(memory.emb_proj.weight.abs().sum()) > 0.0, (
        'emb_proj never left the zero init after SGD steps')
    assert float(
        memory.ctx_proj.weight.grad[:, :emb_dim].abs().sum()) > 0.0, (
        'ctx_proj emb columns never unblocked (emb_all stayed zero)')
