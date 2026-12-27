# SGCB + LACA + CanvasDynamics additive canvas: three-switch 18e run
# (three-GPU DDP, bs2 x GA2, effective batch 12).
#
# Base: the single-GPU SGCB observation config
# (TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb), i.e. mainline
# N3/BPTT0 + LACA (official 9418d1 backward_projection, gradient
# checkpointing) + SGCBAnchor3DHead. Deltas of THIS config over that base:
#
# 1. temporal_fusion -> CanvasDynamicsRSSMFusion (prereg
#    docs/canvas_dynamics_prereg_20261109.md, frozen): the dense
#    MotionAligned path is bit-identical (canvas_channels=0 would be the
#    exact parent); a stride-2 128ch canvas (h_c/z_c @ 108x124) runs
#    additively on top:
#    - obs_summary consumes e_t.DETACHED (encoder gradient from the canvas
#      is structurally zero);
#    - obs-blind evolution: h_c^pre = CanvasCellH(align_canvas(z_c^{t-1}),
#      h_c^{t-1}), the align offset conv sees only the canvas state;
#    - mainline KL form reused on the canvas dims (per-element
#      free_nats=1.0, shared kl_scale ramp, min/init_std unchanged);
#    - same-frame canvas-residual predictor (no cross-frame buffer), the
#      keep_pred_grad checkpoint mechanism is reused on the last burn-in
#      frame (accepts_keep_pred_grad declared by the fusion);
#    - write-back out = out_dense + g * up_bilinear(lowpass_fixed(z_c^post))
#      with a zero-initialised g in R^128 and a fixed depthwise Gaussian
#      (kernel 9, sigma = 9/3.6) — canvas starts as an exact identity;
#    - publish_canvas_ctx: h_c^post.detach() reaches the SGCB head as
#      ``canvas_ctx`` (M5).
#    publish_aligned_states=True (dense SGCB ctx) is inherited from the
#    base config's temporal_fusion dict.
# 2. pts_bbox_head.canvas_ctx_channels=128: the v1 SGCB trunk widens
#    769 -> 897 (= 256 + 256 + 256 + 1 + 128, prereg M5); with the
#    canvas_ctx key absent the head is bit-identical to v1 (T8).
#
# Protocol notes (prereg §3.8/§3.9):
# - workers stay at 4 (inherited from the base config);
# - three-GPU protocol returns to bs2 x GA2 (cumulative_iters=2; the base
#   overrode it to 6 for its single-GPU observation run), effective batch
#   12 unchanged;
# - evaluation.interval=2 + checkpoint interval=2 + max_keep_ckpts=8:
#   odd epochs carry no val/weights (known cost, folded into the
#   settlement rubric);
# - find_unused_parameters=False is SMOKE-GATED: the DDP 2-iter smoke must
#   confirm every parameter receives a gradient each iter. Known risk:
#   canvas_cell_assim is structurally gradient-free under BPTT0 (its
#   output h_c^post feeds only the detached state carry and the detached
#   ctx publish). On failure revert to True and record the DDP tax
#   increment (prereg §3.8 fallback clause).
_base_ = './TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb.py'

model = dict(
    temporal_fusion=dict(
        type='CanvasDynamicsRSSMFusion',
        canvas_channels=128,
        canvas_stride=2,
        pred_weight=1.0,
        lowpass_kernel=9,
        publish_canvas_ctx=True,
    ),
    pts_bbox_head=dict(
        canvas_ctx_channels=128,
    ),
)

evaluation = dict(interval=2)
checkpoint_config = dict(interval=2, max_keep_ckpts=8)

find_unused_parameters = False  # smoke-gated, see header note

optimizer_config = dict(cumulative_iters=2)
