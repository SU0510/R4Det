# SGCB + LACA + BufferedPredictiveRSSMFusion: three-switch 18e run on
# GPU 5/6/7 (three-GPU DDP, bs2 x GA2, effective batch 12).
#
# Base: the single-GPU SGCB observation config (TJ4D-R4Det_official_
# parity_N3_18e_rssm_bptt0_laca_sgcb), which itself is mainline N3/BPTT0
# + LACA (official 9418d1 backward_projection, gradient_checkpointing)
# + SGCBAnchor3DHead. Deltas of THIS config over that observation run:
#
# 1. temporal_fusion -> BufferedPredictiveRSSMFusion (v2 predictor):
#    - KL stays the mainline recipe (per-element free_nats=1.0, no
#      balancing; the balanced/per-cell variant was judged negative,
#      §208 -1.66, and is NOT retried);
#    - cross-frame residual-target prediction: g(h_t, mu_p, align(e_t))
#      is scored at frame t+1 against sg(e_{t+1} - align(e_{t+1}i)).
#      Closes all three confounds: dead gradient (§208.8), same-frame
#      causal leak (inline run 2026-11-07, probe PRIOR_BELOW_PERSISTENCE),
#      common-mode shortcut (§180);
#    - the detector passes keep_pred_grad=True on the LAST burn-in frame
#      so the buffered prediction carries a live graph under BPTT0 while
#      backbone/LACA stay no_grad (memory: fusion subgraph only,
#      ~0.8-1.4 GB).
# 2. Protocol: three-GPU DDP bs2 x GA2 (the single-GPU arm used bs2 x
#    GA6; effective batch 12 either way — BN statistics now span 2
#    samples per rank instead of 2 per card with 6 accumulation steps).
#
# Attribution note (prereg): this run changes predictor-related variables
# over BOTH the SGCB observation arm (adds predictor) and the inline_pred
# arm (adds SGCB, changes predictor wiring). Single-variable attribution
# of the SGCB delta requires the (already completed) SGCB observation
# run; single-variable attribution of the v2 predictor requires a
# follow-up arm (SGCB + LACA without predictor) if this run is positive.
_base_ = './TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb.py'

load_from = '/data/lurui/source/r4det_laca_sgcb_20261105/checkpoints/pretrained_tj4d.pth'

model = dict(
    temporal_fusion=dict(
        _delete_=True,
        type='BufferedPredictiveRSSMFusion',
        in_channels=256,
        out_channels=256,
        kernel_size=3,
        latent_dim=256,
        hidden_dim=128,
        action_dim=0,
        kl_scale=1.0,
        free_nats=1.0,
        min_std=0.1,
        init_std=0.2,
        pred_weight=1.0,
        align_kernel_size=3,
        align_deform_groups=1,
        align_z_state=True,
        publish_aligned_states=True,
        norm_cfg=dict(type='BN', requires_grad=True),
        act_cfg=dict(type='ReLU', inplace=True),
    ),
)

# Three-GPU protocol: bs1 x GA4 (effective batch 12 per optimizer step,
# same as mainline/inline_pred bs2 x GA2 — optimizer steps per epoch and
# the epoch-based schedules are unchanged). bs2 x GA2 OOMed twice on
# 24564 MiB cards (backward peak ~22.2 GiB + fragmentation); bs1 halves
# the whole activation profile with ~10 GiB margin. BN here operates on
# BEV maps (batch 1 x C x 248 x 216 => >53k spatial samples per channel),
# so the batch-1 statistics are statistically equivalent; deviation from
# the bs2 protocol is declared in the prereg.
data = dict(
    samples_per_gpu=1,
    workers_per_gpu=2,
)
optimizer_config = dict(
    _delete_=True,
    type='GradientCumulativeOptimizerHook',
    cumulative_iters=4,
    grad_clip=dict(max_norm=35, norm_type=2),
)
