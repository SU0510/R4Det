# LACA + SGCB two-switch observation run (12e quick verification).
#
# Base: TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0.py (RSSM N3 BPTT0 arm).
#
# Unique variables of this run (both independently switchable for later
# single-variable attribution):
# 1. LACA ON: use_backward_projection=True with the official 9418d1
#    backward_ablation and the full BackwardProjection (DFA3D cross/self)
#    module inherited verbatim from the official config below. The
#    pretrained_tj4d.pth checkpoint carries the 97 backward_projection keys,
#    so LACA hot-starts instead of initialising from scratch.
# 2. SGCB head: pts_bbox_head type -> SGCBAnchor3DHead. The zero-initialised
#    delta head + gate(bias=-4) make the initial forward bit-equal (eps level)
#    to Anchor3DHead, so SGCB itself starts as a pure identity.
#
# Effective batch accounting: the mainline three-GPU run is
# bs2 x GA2 x 3 GPUs = 12. This single-GPU run uses bs2 x GA6 = 12. The
# cumulative *order* differs (6 local micro-batches per optimiser step vs 2
# per rank across 3 ranks); gradient-accumulation order effects are accepted
# for this observation run.
#
# Schedule note: this is a 12-epoch observation run (watchdog stops training
# after the epoch-12 val row); the LR horizon stays the 18e cosine of the
# base config on purpose (no rescale), so the LR at ep12 is comparable to the
# mainline 18e run at the same epoch.
custom_imports = dict(imports=['mmdet3d', 'mmdet3d.kl_hook', 'me_rssm.sgcb'])
_base_ = './TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0.py'

import os


def _official_config():
    from mmcv import Config
    return Config.fromfile(os.path.join(
        os.getcwd(), 'configs', 'r4det',
        'TJ4D-R4Det_det3d_2x4_12e_official_9418d1.py'))


_official = _official_config()

# Guard against hand-copy drift: take the LACA module straight from the
# official 9418d1 config instead of duplicating its 85-line dict here.
assert _official.model.get('backward_projection', None) is not None, (
    'official 9418d1 config must define model.backward_projection')
assert _official.model.backward_projection['type'] == 'BackwardProjection', (
    'official backward_projection type changed; re-check the LACA arm')

# Memory mechanics for the 24 GB single-GPU run: activation checkpointing
# around the two DFA3D transformer stacks. Values are bit-identical
# (RNG-preserving recompute); only speed changes. Off in the official
# config; without it bs2 LACA does not fit a 23.5 GB card (forward peak
# alone was 22.8 GiB and OOMed in the first training step).
_backward_projection = dict(_official.model.backward_projection)
_backward_projection['gradient_checkpointing'] = True

model = dict(
    use_backward_projection=True,
    backward_ablation=dict(pv_logits=True, depth_prob=True, cross=3, self=2),
    backward_projection=_backward_projection,
    temporal_fusion=dict(
        # SGCB publish hook: MotionAlignedRSSMFusion stores detached copies
        # of the deformable-aligned h/z states for the detector's context
        # injection (R4Det.py). Pure side channel; RSSM outputs unchanged.
        publish_aligned_states=True),
    pts_bbox_head=dict(
        type='SGCBAnchor3DHead',
        # One-point class-agnostic existence residual: reads current head
        # feature + published aligned RSSM h/z + radar occupancy, predicts one
        # logit per BEV location, broadcasts it to all class logits. Last conv
        # is zero-init -> bit-identical to the v1 baseline at step 0.
        existence=dict(
            enabled=True,
            hidden_dims=128,
            ctx_channels=256,
            use_hz=True,
            # Current posterior h_t/z_t (non-detached) for the existence
            # loss; the SGCB refiner keeps its detached aligned-history ctx.
            use_current_hz=True,
            # Main cls loss does not backprop through the residual; only
            # loss_existence trains the existence head and h_t/z_t.
            detach_cls=True,
            use_radar=True,
            loss_weight=0.1,
            focal_alpha=0.25,
            focal_gamma=2.0,
            hard_neg_beta=2.0,
            hard_neg_thr=0.1,
        ),
        sgcb=dict(
            keypoints='center_4corners_4mids',
            hidden_dims=256,
            max_delta_trans=2.0,
            max_delta_size=1.0,
            max_delta_yaw=0.5,
            loss_nll_weight=0.05,
            loss_gate_weight=0.01,
            detach_ctx=True,
            # per-anchor chunk width: 4096 anchors ~ 75 MiB sampling
            # transient per source at the official 248x216x8 grid
            sample_chunk_anchors=4096,
        ),
    ),
)

data = dict(
    samples_per_gpu=2,
    workers_per_gpu=4,
)

# Single-GPU gradient accumulation: 2 samples x 6 iters = 12, matching the
# three-GPU bs2 x GA2 x 3 mainline effective batch (see header note).
optimizer_config = dict(cumulative_iters=6)

del _official
del _official_config
