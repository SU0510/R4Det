# BalancedPredictiveRSSMFusion: KL balancing + per-cell free-bits +
# next-frame prediction supervision.
#
# Base: TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head_no2d_igdr.py
#   (the 43.1449 mainline, ConcatConvFusion + MotionAlignedRSSMFusion)
#
# Three changes over the mainline temporal_fusion:
#   1. KL balancing: L_dyn = KL(sg(q)||p) + L_rep = KL(q||sg(p))
#      (beta_dyn=1.0 / beta_rep=0.1) — prior gets dedicated "learn dynamics"
#      gradient instead of bidirectional KL(q||p).
#   2. Per-cell free-bits: sum KL over latent channels per spatial cell,
#      clamp per-cell sum at 1.0 nat/cell. Replaces per-element
#      clamp(min=1.0) which zeroed 99.8% of gradients.
#   3. Next-frame prediction: predictor g(h_t, mu_p) -> e_hat_{t+1},
#      loss smooth_l1(e_hat_{t+1}, sg(e_{t+1})). Directly trains prior to
#      forecast next-frame observation encoding.
#
# Single-variable screen: KL + free-bits + prediction supervision vs
# mainline §107 baseline (prior cal_r2=0.4917, posterior_now=0.5553).
# 12e mechanism screen on single GPU 4 (bs2 x GA2, effective batch 4).
# AP not comparable (1-GPU vs 3-GPU); only §107 probe is the judge.

_base_ = './TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head_no2d_igdr.py'

_dim_ = 256

model = dict(
    temporal_fusion=dict(
        type='BalancedPredictiveRSSMFusion',
        in_channels=_dim_,
        out_channels=_dim_,
        kernel_size=3,
        latent_dim=_dim_,
        hidden_dim=128,
        action_dim=0,
        kl_scale=1.0,
        free_nats=0.0,          # not used; per-cell free-bits replaces per-element
        min_std=0.1,
        init_std=0.2,
        beta_dyn=1.0,
        beta_rep=0.1,
        free_nats_per_cell=1.0,
        pred_weight=1.0,
        align_kernel_size=3,
        align_deform_groups=1,
        align_z_state=True,
        norm_cfg=dict(type='BN', requires_grad=True),
        act_cfg=dict(type='ReLU', inplace=True),
    ),
    rssm_bptt_steps=1,          # match mainline default (BPTT1)
)

# ---- 12e schedule (screening, not full 24e) ----
max_epochs = 12
runner = dict(type='EpochBasedRunner', max_epochs=max_epochs)

# KL scale warm-up: shorten 0-10 -> 0-5 for 12e run
custom_hooks = [
    dict(
        type='KLScaleSchedulerHook',
        start_epoch=0,
        end_epoch=5,
        start_value=0.0,
        end_value=1.0,
    ),
]

# checkpoint every epoch (for §107 probe on ep12)
checkpoint_config = dict(interval=1)
