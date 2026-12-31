# Stage A (option b) of the RSSM predictive pretraining arm.
# docs/rssm_predictive_pretrain_spec.md -- supersedes the dense_2e Stage A's
# reliance on the DEAD copy-recon (posterior sees its own target -> 0.00138).
#
# Inherits the bptt2 + future_write=None + box-off + eval-off + 2epoch base
# (..._rssmpretrain_stageA_dense_2e.py) and ADDS the grounded occupancy
# forecast objective:
#   - occ_pred_head reads h_{t-1} (the PREVIOUS deterministic state, before
#     the deformable alignment touches it with the current feat) and predicts
#     the CURRENT frame's raw-radar BEV occupancy -> a genuine 1-step
#     prediction gap the copy-recon lacks.
#   - target is GT-free (projected from raw radar points), foreground-weighted
#     BCE (radar occupancy is sparse).
#   - under bptt2 the current-frame forecast gradient traverses the in-graph
#     state chain -> trains transition/prior DYNAMICS. This is the mechanism
#     the stateless official GRU (zero history gradient) cannot express.
#
# The dead copy-recon is REMOVED (spec §2.3): forecast_cfg set -> the fusion
# returns reconstruction=None (decoder skipped), so it costs no memory and the
# forecast is the sole active RSSM signal. Carriers in Stage A = forecast + KL
# + props_latter. fw OFF, boxes OFF (3D), sgcb OFF (in box gate).
#
# Stage B remains trunk protocol verbatim (bptt0 + fw) warm-started from this
# stage's product; single variable vs trunk = the predictive pretrain stage.
_base_ = './TJ4D-R4Det_rssmpretrain_stageA_dense_2e.py'

# KL must TRAIN during the pretrain: the inherited KLScaleSchedulerHook ramps
# 0->1 over ep0-8 (detection warm-up semantics), which in a 2-epoch pretrain
# means scale=0 (ep1) and 0.125 (ep2) -- KL would be near-inert even with the
# R4Det.py wiring fixed. Pin it at 1.0 for the whole pretrain (free_nats=1.0
# inherited: loss = clamp(raw, min=1.0), real gradient from iter 1). mmcv list
# merge REPLACES custom_hooks wholesale; the merged base list contains only
# this hook, so redeclaring it alone is complete.
custom_hooks = [
    dict(type='KLScaleSchedulerHook',
         start_epoch=0, end_epoch=8, start_value=1.0, end_value=1.0),
]

model = dict(
    temporal_fusion=dict(
        forecast_occ=dict(
            enabled=True,
            loss_weight=1.0,
            # radar BEV occupancy is sparse -> up-weight occupied cells
            fg_alpha=5.0,
            head_hidden_dim=64,
        ),
        # §333 补遗 6 (user ruling): grounded posterior reconstruction --
        # decode the CURRENT frame's raw-radar BEV statistics from (h_t,
        # z_t): 4ch = [occ logit (fg-weighted BCE), Doppler velocity / z
        # height / SNR-RCS (masked L1 on occupied cells)]. The velocity
        # channel turns the posterior anchor from static presence into a
        # DYNAMICS anchor. Channel order PINNED by the repo
        # (RadarStaticDynamicScore velocity_dim=3 + pillar_encoder SNR
        # gating): in-model col3 = Doppler velocity, col4 = SNR/RCS.
        # Scales: vel_scale normalizes radial velocity (m/s), rcs_scale
        # normalizes SNR (raw); z is normalized by the point-cloud-range
        # height inside the target builder.
        posterior_occ=dict(
            enabled=True,
            loss_weight=1.0,
            fg_alpha=5.0,
            head_hidden_dim=64,
            vel_scale=20.0,
            # smoke probe: raw SNR mean ~13 -> normalize to O(1) so the rcs
            # L1 term does not dominate the 4ch loss
            rcs_scale=15.0,
            vel_weight=1.0,
            z_weight=1.0,
            rcs_weight=1.0,
        ),
    ),
)

# §333 补遗 6: sampling adds gradient variance and the user ruled 3 epochs
# (was 2) so the prior settles before the warm core is handed to Stage B.
runner = dict(type='EpochBasedRunner', max_epochs=3)

# ---- Memory: fw-OFF bptt2 uses GRADIENT CHECKPOINTING, not a smaller batch --
# bs1 is NOT an option: it breaks BatchNorm ("Expected more than 1 value per
# channel"). The documented wheel is _FutureStateCheckpoint (rssm_fusion.py:123)
# = detach the history backbone feat + recompute the RSSM state segment in
# backward (time-for-memory). fwbptt2 ran bptt2 at bs2 this way; its own
# 2026-12-11 smoke recorded that the UN-checkpointed variant OOMs (rssm_fusion
# .py:1252-1256). training_runs memory table (~L6398) agrees: N=3 bptt2 >24GiB
# at batch=2 "without gradient checkpointing or smaller batches".
# => Stage A keeps trunk bs2 x GA6 (eff 12) and checkpoints the fw-off history
# frames. INTEGRATED: the fusion forward takes the _FutureStateCheckpoint path
# for detach_state=False history frames, and R4Det's folded-window loop runs
# them under no_grad with rssm_history_losses=None (mirrors the fw write-target
# branch). The state chain stays LIVE -> the current-frame forecast gradient
# traverses the 2-step rollout and trains transition/prior (smoke G2: transition
# grad > 0). The launch env MUST export
# PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128,garbage_collection_threshold:0.6
# -- prior art §210.1 proved the bs2 edge OOM is allocator FRAGMENTATION (reserved
# >> allocated), not a reason to drop to bs1 (§210.1 hard-rejected bs1 on the
# depth-net BN1d "(1,33) Expected more than 1 value per channel" error).
# GPU Phase-1 smoke (GPU6, bs2, 2026-12-16): ALL_PASS, peak 20.37 GiB (~3.1 GiB
# headroom), forecast 0.83->0.50 over 8 iters, fw/3D-box losses absent, dead
# recon removed. The smoke sums losses with `'loss' in k` (SUBSTRING) to match
# the trainer's _parse_losses_fused (base.py:167); a startswith('loss') filter
# leaks the depth_loss_*/bev_mask_*_loss_*/range_loss_* graph branches.