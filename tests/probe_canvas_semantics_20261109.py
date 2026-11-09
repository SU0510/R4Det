"""CanvasDynamics semantic probe (2026-11-09): prereg hard gates T1-T8.

Prereg: docs/canvas_dynamics_prereg_20261109.md section 7 (startup hard
gate). CPU-only, small tensors; freeze_bn/spy techniques follow
tests/probe_bufpred_semantics_20261108.py.

T1  test_predictor_blind_to_current_obs — the same-frame predictor (and
    the canvas h_c^pre / align offset field) is invariant to the scored
    frame's observation (<=1e-6, BN frozen, eval-BN determinism).
T2  test_zero_gate_identity — canvas enabled with g=0 is bit-identical to
    the canvas-disabled branch AND to MotionAlignedRSSMFusion.
T3  test_writeback_bandlimit — the lowpass-then-upsample write-back field
    carries far less high-frequency energy than the direct bilinear
    upsample control (fixed threshold, rationale inline).
T4  test_gradient_scope — joint write-back + pred + KL backward reaches
    g / z_c^post / canvas posterior / prior / cells / align / obs_summary
    and gives the encoder EXACTLY zero (kl_scale=0 pins the canvas-side
    contract; structural zeros documented inline).
T5  test_all_invalid_sequence_identity — an all-invalid sequence skips the
    write-back: output bit-identical to the canvas-off parent, finite,
    canvas state untouched.
T6  test_canvas_kl_mainline_form — the canvas KL equals the manual
    mainline per-element formula evaluated on the canvas dims,
    bit-for-bit.
T7  test_eval_mode_finite_no_sampling — eval forward is finite and
    consumes no RNG (posterior sampling correctly off); predictor idle.
T8  test_canvas_ctx_absent_bitwise — SGCB head with canvas_ctx_channels>0
    but the canvas_ctx key absent is bit-identical to the v1 head
    (matched weights); the canvas pathway itself is live (gate check).

Run:
    cd <worktree root>
    python -m pytest tests/probe_canvas_semantics_20261109.py -v \
        -p no:hydra_pytest
"""

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

SNAPSHOT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SNAPSHOT_ROOT))

import mmdet3d  # noqa: E402,F401

assert mmdet3d.__file__.startswith(str(SNAPSHOT_ROOT)), (
    'tests must import the worktree mmdet3d, '
    f'got {mmdet3d.__file__}')

from mmdet3d.models.fusion_layers.rssm_fusion import (  # noqa: E402
    CanvasDynamicsRSSMFusion,
    MotionAlignedRSSMFusion,
)

B, C, H, W = 2, 8, 6, 8
CANVAS_CH = 4

FUSION_CFG = dict(
    in_channels=C, out_channels=C, kernel_size=3,
    latent_dim=16, hidden_dim=8, action_dim=0,
    kl_scale=1.0, free_nats=1.0, min_std=0.1, init_std=0.2,
    canvas_channels=CANVAS_CH, canvas_stride=2,
    pred_weight=1.0, lowpass_kernel=9, publish_canvas_ctx=True,
    norm_cfg=dict(type='BN', requires_grad=True),
    act_cfg=dict(type='ReLU', inplace=True),
    align_kernel_size=3, align_deform_groups=1, align_z_state=True,
    publish_aligned_states=True,
)


def feats(seed):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(B, C, H, W, generator=g),
            torch.randn(B, C, H, W, generator=g),
            torch.randn(B, C, H, W, generator=g))


def freeze_bn(m):
    for mod in m.modules():
        if isinstance(mod, torch.nn.BatchNorm2d):
            mod.eval()


def build_canvas_fusion(**overrides):
    torch.manual_seed(0)
    m = CanvasDynamicsRSSMFusion(**{**FUSION_CFG, **overrides})
    return m


def build_parent_fusion():
    """Same-seed MotionAligned (dense path must match the canvas-on dense)."""
    torch.manual_seed(0)
    cfg = {k: v for k, v in FUSION_CFG.items() if k not in (
        'canvas_channels', 'canvas_stride', 'pred_weight',
        'lowpass_kernel', 'publish_canvas_ctx')}
    return MotionAlignedRSSMFusion(**cfg)


def build_canvas_off_fusion():
    """The canvas-disabled branch of the SAME class (parent delegation)."""
    torch.manual_seed(0)
    return CanvasDynamicsRSSMFusion(
        **{**FUSION_CFG, 'canvas_channels': 0})


class HookRecorder:
    """Forward-hook recorder for selected submodules."""

    def __init__(self, module, names):
        self.records = {}
        self.handles = []
        for name in names:
            sub = getattr(module, name)

            def make_hook(key):
                def hook(_mod, _inp, out):
                    self.records.setdefault(key, []).append(out)
                return hook

            self.handles.append(sub.register_forward_hook(make_hook(name)))

    def clear(self):
        self.records = {}

    def last(self, key):
        return self.records[key][-1]

    def remove(self):
        for h in self.handles:
            h.remove()


# ---------------------------------------------------------------------------
# T1
# ---------------------------------------------------------------------------
def test_predictor_blind_to_current_obs():
    m = build_canvas_fusion()
    m.train()
    freeze_bn(m)  # BN determinism for the value identity; grads unaffected
    valid = torch.ones(B, dtype=torch.bool)
    f0, f1, _ = feats(11)

    rec = HookRecorder(m, ['canvas_predictor', 'canvas_cell_history',
                           'canvas_align_offset_mask'])
    try:
        with torch.no_grad():
            m.reset_state()
            m(f0, detach_state=True, sample_valid=valid)
            rec.clear()
            m(f1, detach_state=True, sample_valid=valid)
            pred_ref = rec.last('canvas_predictor')
            hpre_ref = rec.last('canvas_cell_history')
            off_ref = rec.last('canvas_align_offset_mask')

            # Same step, current observation zeroed: obs_summary / posterior
            # / write-back legitimately change; the predictor input
            # (cat[h_c^pre, mu_p(h_c^pre)]) must not.
            m.reset_state()
            m(f0, detach_state=True, sample_valid=valid)
            rec.clear()
            m(torch.zeros_like(f1), detach_state=True, sample_valid=valid)
            pred_pert = rec.last('canvas_predictor')
            hpre_pert = rec.last('canvas_cell_history')
            off_pert = rec.last('canvas_align_offset_mask')
    finally:
        rec.remove()

    d_pred = (pred_ref - pred_pert).abs().max().item()
    d_hpre = (hpre_ref - hpre_pert).abs().max().item()
    d_off = (off_ref - off_pert).abs().max().item()
    print(f'T1 predictor max|diff|={d_pred:.3e} '
          f'h_c^pre max|diff|={d_hpre:.3e} offset max|diff|={d_off:.3e}')
    assert d_pred <= 1e-6, 'predictor saw the scored frame observation'
    assert d_hpre <= 1e-6, 'h_c^pre depended on the current feat'
    assert d_off <= 1e-6, 'canvas align offset field depended on feat_t'


# ---------------------------------------------------------------------------
# T2
# ---------------------------------------------------------------------------
def test_zero_gate_identity():
    m_on = build_canvas_fusion()
    m_off = build_canvas_off_fusion()
    m_par = build_parent_fusion()
    assert float(m_on.canvas_gate.abs().max()) == 0.0, 'g must be zero-init'

    # Same-seed construction: canvas modules are built AFTER the dense path,
    # so the dense weights of the three models are identical.
    for m in (m_on, m_off, m_par):
        m.eval()
    valid = torch.ones(B, dtype=torch.bool)
    f0, f1, _ = feats(21)
    with torch.no_grad():
        outs_on, outs_off, outs_par = [], [], []
        # canvas-off / parent keep the exact parent signature: no
        # sample_valid kwarg (the detector's accepts_* markers are False).
        m_on.reset_state()
        outs_on.append(m_on(f0, detach_state=True, sample_valid=valid)[0])
        outs_on.append(m_on(f1, detach_state=True, sample_valid=valid)[0])
        for m, acc in ((m_off, outs_off), (m_par, outs_par)):
            m.reset_state()
            acc.append(m(f0, detach_state=True)[0])
            acc.append(m(f1, detach_state=True)[0])
    for step, (a, b, c) in enumerate(zip(outs_on, outs_off, outs_par)):
        assert torch.equal(a, b), f'canvas-on(g=0) != canvas-off at step {step}'
        assert torch.equal(a, c), (
            f'canvas-on(g=0) != MotionAligned parent at step {step}')
    print('T2 zero-g identity: bit-identical to canvas-off branch and '
          'parent over 2 frames')


# ---------------------------------------------------------------------------
# T3
# ---------------------------------------------------------------------------
def _hf_energy(x):
    """High-frequency residual energy vs a 3x3 box blur (test metric)."""
    blur = F.avg_pool2d(x, kernel_size=3, stride=1, padding=1,
                        count_include_pad=False)
    return float((x - blur).square().mean())


def test_writeback_bandlimit():
    m = build_canvas_fusion()
    g = torch.Generator().manual_seed(31)
    z_c = torch.randn(2, CANVAS_CH, 6, 8, generator=g)  # full-band source
    kernel = m.canvas_lowpass_kernel
    lp = F.conv2d(z_c, kernel, padding=m.lowpass_kernel // 2,
                  groups=CANVAS_CH)
    up_lp = F.interpolate(lp, size=(12, 16), mode='bilinear',
                          align_corners=False)
    up_direct = F.interpolate(z_c, size=(12, 16), mode='bilinear',
                              align_corners=False)
    e_lp, e_direct = _hf_energy(up_lp), _hf_energy(up_direct)
    ratio = e_lp / e_direct
    # Rationale for the fixed threshold: the depthwise Gaussian has
    # sigma = 9/3.6 = 2.5 on the stride-2 grid, so its response at the
    # source Nyquist (0.25 cycles/source-px) is exp(-2*pi^2*sigma^2*0.25)
    # ~ 4e-14 — the source Nyquist band is annihilated before the x2
    # bilinear upsample, and bilinear interpolation cannot recreate
    # content above the source band from what survives. The residual HF
    # energy of the low-passed field is therefore orders of magnitude
    # below the direct-upsample control; 0.1 is a generous fixed bound.
    print(f'T3 HF energy: lowpassed={e_lp:.3e} direct={e_direct:.3e} '
          f'ratio={ratio:.3e}')
    assert e_lp > 0 and e_direct > 0
    assert ratio < 0.1, 'write-back field is not band-limited vs control'


# ---------------------------------------------------------------------------
# T4
# ---------------------------------------------------------------------------
def test_gradient_scope():
    # kl_scale=0 pins the canvas-side contract (prereg sec 3.1: the
    # encoder receives EXACTLY zero gradient from the canvas; the dense
    # path's own encoder gradients are mainline behaviour out of scope).
    # The KL term still participates in the joint objective, scaled to an
    # exact zero (gradient exactly zero through the scalar multiply).
    m = build_canvas_fusion(kl_scale=0.0)
    m.train()
    freeze_bn(m)
    # g ships zero-initialised; the ISOLATED write-back loss |g*field| has
    # zero subgradient at g=0 (sign(0)*field = 0), whereas the real
    # detection loss is linear in the fused output and its d/dg = field is
    # live from step 1. Fill g with a nonzero value to expose the exact
    # same computational paths (g -> mul -> up_bilinear <- conv(lowpass) <-
    # h_c^post <- cell_assim <- [obs_summary, h_c^pre]) for the
    # gradient-scope check. Addendum 1: the write-back source is h_c^post
    # (M3 consumer statement); z_c^post keeps the KL branch only, so its
    # gradient is exactly 0 under kl_scale=0.
    with torch.no_grad():
        m.canvas_gate.fill_(0.5)
    valid = torch.ones(B, dtype=torch.bool)
    f0, f1, f2 = feats(41)

    z_cap = {}
    handle = m.canvas_posterior_mu.register_forward_hook(
        lambda _m, _i, out: z_cap.update(z=out))
    h_cap = {}
    handle_h = m.canvas_cell_assim.register_forward_hook(
        lambda _m, _i, out: h_cap.update(h=out))
    try:
        with torch.no_grad():
            m.reset_state()
            m(f0, detach_state=True, sample_valid=valid)
            out_kpg = m(f1, detach_state=True, sample_valid=valid,
                        keep_pred_grad=True)
        out_cur = m(f2, detach_state=True, sample_valid=valid)
    finally:
        handle.remove()
        handle_h.remove()
    # mu_q_c / h_c^post are intermediates (non-leaf): retain their grads so
    # the scope checks below can read them after the backward pass.
    z_cap['z'].retain_grad()
    h_cap['h'].retain_grad()
    latent_kpg = out_kpg[2]
    latent_cur, output_cur = out_cur[2], out_cur[0]
    assert latent_kpg.requires_grad, (
        'keep_pred_grad frame lost its checkpointed prediction graph')
    assert z_cap['z'].requires_grad

    # Faithful in-graph recomputation of the write-back term (same live g,
    # h_c^post, fixed kernel and bilinear as the module's own step 8).
    wb = m.canvas_gate.view(1, -1, 1, 1) * F.interpolate(
        F.conv2d(h_cap['h'], m.canvas_lowpass_kernel,
                 padding=m.lowpass_kernel // 2, groups=CANVAS_CH),
        size=(H, W), mode='bilinear', align_corners=False)
    (latent_cur + latent_kpg + wb.abs().mean()).backward()

    def gsum(param):
        return (param.grad.abs().sum().item()
                if param.grad is not None else -1.0)

    scope = {
        'g': gsum(m.canvas_gate),
        'h_c_post': h_cap['h'].grad.abs().sum().item(),
        'posterior_mu': gsum(m.canvas_posterior_mu.weight),
        'prior_mu': gsum(m.canvas_prior_mu.weight),
        'cell_history': gsum(m.canvas_cell_history.update_conv.weight),
        'align_offset': gsum(m.canvas_align_offset_mask.weight),
        'align_deform': gsum(m.canvas_align_deform_conv.weight),
        'obs_summary': gsum(next(
            p for p in m.canvas_obs_summary.parameters() if p.ndim == 4)),
        'predictor': gsum(m.canvas_predictor[0].conv.weight),
        'encoder': gsum(next(p for p in m.encoder.parameters()
                             if p.ndim == 4)),
    }
    for k, v in scope.items():
        print(f'T4 grad[{k}] = {v:.4e}')
    for k in ('g', 'h_c_post', 'prior_mu', 'cell_history',
              'align_offset', 'align_deform', 'obs_summary', 'predictor'):
        assert scope[k] > 0, f'{k} lost gradient'
    assert scope['encoder'] == 0.0, 'encoder received canvas-side gradient'
    # Structural facts under this frozen design (addendum 1, documented):
    # - write-back source = h_c^post (M3 consumer statement), so
    #   canvas_cell_assim HAS an in-frame consumer and must train;
    # - z_c^post / canvas posterior heads keep the KL branch only -> the
    #   whole posterior path is exactly 0 under kl_scale=0 (in the real
    #   run the kl ramp trains it) — this is the addendum-1 consequence,
    #   not a bug;
    # - canvas_posterior_logstd: same KL-only isolation.
    assim_w = m.canvas_cell_assim.update_conv.weight
    assert assim_w.grad is not None and \
        float(assim_w.grad.abs().sum()) > 0.0, (
        'cell_assim lost its in-frame gradient (write-back source broken)')
    assert z_cap['z'].grad is None or \
        float(z_cap['z'].grad.abs().sum()) == 0.0, (
        'z_c^post received non-KL gradient under kl_scale=0')
    assert gsum(m.canvas_posterior_mu.weight) == 0.0
    assert gsum(m.canvas_posterior_logstd.weight) == 0.0
    print('T4 structural facts under kl_scale=0: cell_assim live via '
          'write-back (addendum 1), posterior path KL-isolated to 0')


# ---------------------------------------------------------------------------
# T5
# ---------------------------------------------------------------------------
def test_all_invalid_sequence_identity():
    m_on = build_canvas_fusion()
    m_off = build_canvas_off_fusion()
    for m in (m_on, m_off):
        m.eval()
    valid = torch.ones(B, dtype=torch.bool)
    invalid = torch.zeros(B, dtype=torch.bool)
    f0, f1, _ = feats(51)
    with torch.no_grad():
        # warm both models with a valid frame (identical dense states)
        m_on.reset_state()
        m_off.reset_state()
        m_on(f0, detach_state=True, sample_valid=valid)
        m_off(f0, detach_state=True, sample_valid=valid)
        h_c_before = m_on.h_c_state.clone()
        z_c_before = m_on.z_c_state.clone()
        out_on = m_on(f1, detach_state=True, sample_valid=invalid)[0]
        out_off = m_off(f1, detach_state=True, sample_valid=valid)[0]
    assert torch.isfinite(out_on).all(), 'all-invalid output not finite'
    assert not torch.isnan(out_on).any()
    assert torch.equal(out_on, out_off), (
        'all-invalid sequence did not skip the write-back')
    assert torch.equal(m_on.h_c_state, h_c_before), (
        'canvas h state updated on an all-invalid frame')
    assert torch.equal(m_on.z_c_state, z_c_before), (
        'canvas z state updated on an all-invalid frame')
    print('T5 all-invalid: output bit-identical to canvas-off parent, '
          'finite, canvas state untouched')


# ---------------------------------------------------------------------------
# T6
# ---------------------------------------------------------------------------
def _manual_mainline_kl(m, mu_q, logstd_q, mu_p, logstd_p):
    """The mainline kl_loss formula, verbatim op order, on any dims."""
    import math
    min_logstd = math.log(m.min_std)
    logstd_q = min_logstd + F.softplus(logstd_q - min_logstd)
    logstd_p = min_logstd + F.softplus(logstd_p - min_logstd)
    logstd_q = torch.clamp(logstd_q, max=0.0)
    logstd_p = torch.clamp(logstd_p, max=0.0)
    var_q = torch.exp(2.0 * logstd_q)
    var_p = torch.exp(2.0 * logstd_p)
    kl_raw = (logstd_p - logstd_q
              + (var_q + (mu_q - mu_p) ** 2) / (2.0 * var_p)
              - 0.5)
    if m.free_nats > 0:
        kl_clamped = torch.clamp(kl_raw, min=m.free_nats)
    else:
        kl_clamped = kl_raw
    return kl_clamped.flatten(1).mean(dim=1).mean()


def test_canvas_kl_mainline_form():
    # pred_weight=0 removes the pred term (predictor not built) so
    # latent_loss == (kl_dense + kl_canvas) * kl_scale exactly.
    m = build_canvas_fusion(pred_weight=0.0, kl_scale=1.0)
    m.train()
    freeze_bn(m)
    valid = torch.ones(B, dtype=torch.bool)
    f0, f1, _ = feats(61)
    names = ['prior_mu', 'prior_logstd', 'posterior_mu', 'posterior_logstd',
             'canvas_prior_mu', 'canvas_prior_logstd',
             'canvas_posterior_mu', 'canvas_posterior_logstd']
    rec = HookRecorder(m, names)
    try:
        with torch.no_grad():
            m.reset_state()
            m(f0, detach_state=True, sample_valid=valid)
            rec.clear()
            latent = m(f1, detach_state=True, sample_valid=valid)[2]
            cap = {k: rec.last(k) for k in names}
    finally:
        rec.remove()
    kl_dense_manual = _manual_mainline_kl(
        m, cap['posterior_mu'], cap['posterior_logstd'],
        cap['prior_mu'], cap['prior_logstd'])
    kl_canvas_manual = _manual_mainline_kl(
        m, cap['canvas_posterior_mu'], cap['canvas_posterior_logstd'],
        cap['canvas_prior_mu'], cap['canvas_prior_logstd'])
    expected = (kl_dense_manual + kl_canvas_manual) * m.kl_scale
    print(f'T6 latent={float(latent):.6f} '
          f'manual(dense+canvas)*scale={float(expected):.6f}')
    assert torch.equal(latent, expected), (
        'canvas KL is not the mainline formula on the canvas dims')
    assert torch.isfinite(latent)


# ---------------------------------------------------------------------------
# T7
# ---------------------------------------------------------------------------
def test_eval_mode_finite_no_sampling():
    m = build_canvas_fusion()
    m.eval()
    valid = torch.ones(B, dtype=torch.bool)
    f0, f1, _ = feats(71)
    outs = []
    for seed in (7, 1234):
        torch.manual_seed(seed)
        m.reset_state()
        with torch.no_grad():
            o0 = m(f0, detach_state=True, sample_valid=valid)
            o1 = m(f1, detach_state=True, sample_valid=valid)
        outs.append((o0, o1))
    for step, (a, b) in enumerate(zip(*outs)):
        assert torch.equal(a[0], b[0]), (
            f'eval output changed with the RNG seed at step {step} '
            '(posterior sampling not off)')
        for t in (a[0], a[1], a[2], b[0]):
            assert torch.isfinite(t).all()
    assert float(outs[0][1][5]['stat_pred_loss']) == 0.0, (
        'eval mode must not score the predictor')
    assert torch.isfinite(m._sgcb_canvas).all(), 'canvas ctx not finite'
    assert m._sgcb_canvas is not None and not m._sgcb_canvas.requires_grad, (
        'published canvas ctx must be detached')
    print('T7 eval: finite, RNG-seed invariant (sampling off), '
          'predictor idle, ctx published detached')


# ---------------------------------------------------------------------------
# T8
# ---------------------------------------------------------------------------
def _head_cfg():
    from mmcv import Config
    train_cfg = Config(dict(
        assigner=[dict(type='MaxIoUAssigner',
                       iou_calculator=dict(type='BboxOverlapsNearest3D'),
                       pos_iou_thr=0.5, neg_iou_thr=0.35, min_pos_iou=0.35,
                       ignore_iof_thr=-1)] * 4,
        allowed_border=0, pos_weight=-1, debug=False))
    test_cfg = Config(dict(
        use_rotate_nms=True, nms_across_levels=False, nms_pre=100,
        nms_post=100, max_num=100, score_thr=0.0, nms_thr=0.5,
        min_bbox_size=0))
    return dict(
        num_classes=4, in_channels=32, feat_channels=32,
        use_direction_classifier=True, dir_offset=0.0, dir_limit_offset=1.0,
        anchor_generator=dict(
            type='Anchor3DRangeGenerator',
            ranges=[[0, -40.0, -1.163, 70.4, 40.0, -1.163]] * 4,
            sizes=[[0.6, 0.8, 1.69], [0.78, 1.77, 1.60],
                   [1.84, 4.56, 1.70], [2.66, 10.76, 3.47]],
            rotations=[0, 1.57], reshape_out=False),
        assigner_per_size=True, diff_rad_by_sin=True, assign_per_class=True,
        bbox_coder=dict(type='DeltaXYZWLHRBBoxCoder'),
        loss_cls=dict(type='FocalLoss', use_sigmoid=True, gamma=2.0,
                      alpha=0.25, loss_weight=1.0),
        loss_bbox=dict(type='SmoothL1Loss', beta=1.0 / 9.0, loss_weight=2.0),
        loss_dir=dict(type='CrossEntropyLoss', use_sigmoid=False,
                      loss_weight=0.2),
        train_cfg=train_cfg, test_cfg=test_cfg)


def _build_heads(canvas_ctx_channels):
    from mmdet3d.models.builder import build_head
    sgcb = dict(keypoints='center_4corners_4mids', ctx_channels=16,
                hidden_dims=32, max_delta_trans=2.0, max_delta_size=1.0,
                max_delta_yaw=0.5, loss_nll_weight=0.05,
                loss_gate_weight=0.01, detach_ctx=True)
    head = build_head(dict(
        _head_cfg(), type='SGCBAnchor3DHead', sgcb=sgcb,
        canvas_ctx_channels=canvas_ctx_channels))
    head.init_weights()
    return head


def test_canvas_ctx_absent_bitwise():
    import me_rssm.sgcb  # noqa: F401  (registers SGCBAnchor3DHead)
    head_a = _build_heads(canvas_ctx_channels=0)   # exact v1 head
    head_b = _build_heads(canvas_ctx_channels=16)  # widened trunk
    # matched weights: copy v1 weights into the shared columns, zero the
    # extra canvas columns (the zero-contribution precondition).
    sd = head_a.state_dict()
    trunk_a = sd['sgcb_refiner.trunk.0.weight']
    in_a = trunk_a.shape[1]
    named = dict(head_b.named_parameters())
    head_b.sgcb_refiner.trunk[0].weight.data[:, :in_a] = trunk_a
    head_b.sgcb_refiner.trunk[0].weight.data[:, in_a:] = 0.0
    for k, v in sd.items():
        if k == 'sgcb_refiner.trunk.0.weight':
            continue
        if k in named:
            named[k].data.copy_(v)
        else:
            dict(head_b.named_buffers())[k].data.copy_(v)

    hb, cb, hh, ww = 2, 32, 12, 14
    g = torch.Generator().manual_seed(81)
    feat = torch.randn(hb, cb, hh, ww, generator=g)
    ctx = dict(h=torch.randn(hb, 16, ww, hh, generator=g),
               z=torch.randn(hb, 16, ww, hh, generator=g),
               radar_occ=torch.rand(hb, 1, hh, ww, generator=g))
    head_a.eval()
    head_b.eval()
    with torch.no_grad():
        head_a.set_sgcb_ctx(ctx)
        head_b.set_sgcb_ctx(ctx)
        cls_a, bbox_a, dir_a = head_a([feat], None)
        cls_b, bbox_b, dir_b = head_b([feat], None)
    assert torch.equal(cls_a[0], cls_b[0])
    assert torch.equal(dir_a[0], dir_b[0])
    assert torch.equal(bbox_a[0], bbox_b[0]), (
        'canvas_ctx key absent but the widened head diverged from v1')

    # the canvas pathway is live: with the canvas columns unblocked and
    # the key present, the gate head (the only head with non-zero weights
    # here — delta is zero-init by design, so bbox is insensitive at init)
    # must react to the canvas features.
    head_b.sgcb_refiner.trunk[0].weight.data[:, in_a:] = 0.01
    rec = HookRecorder(head_b.sgcb_refiner, ['gate_head'])
    ctx_c = dict(ctx)
    ctx_c['canvas_ctx'] = torch.randn(hb, 16, ww, hh, generator=g)
    try:
        with torch.no_grad():
            head_b.set_sgcb_ctx(ctx)
            head_b([feat], None)
            gate_without = rec.last('gate_head').clone()
            head_b.set_sgcb_ctx(ctx_c)
            head_b([feat], None)
            gate_with = rec.last('gate_head')
    finally:
        rec.remove()
    assert not torch.equal(gate_without, gate_with), (
        'canvas_ctx never reached the refiner trunk')
    print('T8 ctx absent: bit-identical to v1 head; canvas pathway live '
          '(gate reacts)')
