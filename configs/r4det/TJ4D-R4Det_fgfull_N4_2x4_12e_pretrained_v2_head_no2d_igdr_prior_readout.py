# Predictive Prior Readout (PPR) 12e single-GPU mechanism screen.
#
# Base: TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head_no2d_igdr.py
#   (the matched MotionAlignedRSSMFusion mainline stack).
#
# Single structural delta:
#   baseline: output = feat + output_proj(z_t)
#   PPR     : raw    = Conv3x3(Conv1x1([h_t, mu_p]))
#             output = feat + 0.05 * raw / RMS(raw)
#
# z_t still drives KL, reconstruction and the recurrent z_state.  There is no
# observation drop, JEPA target, or auxiliary prediction loss.  KL/free-bits
# and BPTT remain the mainline recipe; the 24e KL ramp is shortened
# proportionally to 0->5 for this 12e screen.
#
# Preregistration: docs/predictive_prior_readout_prereg_20261027.md

import me_rssm  # noqa: E402,F401  (registers PredictivePriorReadoutRSSMFusion)

_base_ = './TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head_no2d_igdr.py'

_dim_ = 256

model = dict(
    temporal_fusion=dict(
        type='PredictivePriorReadoutRSSMFusion',
        in_channels=_dim_,
        out_channels=_dim_,
        kernel_size=3,
        latent_dim=_dim_,
        hidden_dim=128,
        action_dim=0,
        kl_scale=1.0,
        free_nats=1.0,
        min_std=0.1,
        init_std=0.2,
        residual_scale=0.05,
        rms_eps=1e-6,
        align_kernel_size=3,
        align_deform_groups=1,
        align_z_state=True,
        norm_cfg=dict(type='BN', requires_grad=True),
        act_cfg=dict(type='ReLU', inplace=True),
    ),
    rssm_bptt_steps=1,
)

# 12e cosine schedule; only the horizon (and proportional KL ramp) changes.
max_epochs = 12
runner = dict(type='EpochBasedRunner', max_epochs=max_epochs)
lr_config = dict(
    policy='CosineAnnealing',
    warmup=None,
    min_lr_ratio=1e-5,
)
custom_hooks = [
    dict(
        type='KLScaleSchedulerHook',
        start_epoch=0,
        end_epoch=5,
        start_value=0.0,
        end_value=1.0,
    ),
]

# Probe checkpoints at ep4/ep8/ep12.
checkpoint_config = dict(interval=1)

# Avoid DataLoader IPC pressure beside the independent 5/6/7 run.
data = dict(workers_per_gpu=1)
