# Posterior-delta predictor consumed by the standard detection readout.
#
# A-4 oracle-future result (docs/training_runs_full.md section 182):
#   z_future = z_t + 0.25 * (z_{t+1} - z_t)
# gave a weak-positive paired Overall 3D delta of +0.7605.
#
# This screen makes that intervention deployable:
#   delta_hat = g([h_t, mu_p])
#   z_future_hat = z_t + 0.25 * delta_hat
#   output = feat + output_proj(z_future_hat)
#   L_delta = SmoothL1(delta_hat, sg(z_{t+1} - z_t))
#
# The inherited absolute next-frame observation predictor is disabled.
# Detection still uses the standard output_proj(z) path; there is no PPR,
# JEPA, future observation reconstruction, flow warp, or multi-step rollout.
# Explicit flow alignment is deliberately deferred because A-4 supports the
# small latent-delta interpolation but not a second forward-flow variable.
#
# Preregistration: docs/posterior_delta_readout_prereg_20261031.md

import me_rssm  # noqa: E402,F401  (registers the delta-readout fusion)

_base_ = './TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head_no2d_igdr.py'

_dim_ = 256

model = dict(
    temporal_fusion=dict(
        type='PosteriorDeltaReadoutRSSMFusion',
        in_channels=_dim_,
        out_channels=_dim_,
        kernel_size=3,
        latent_dim=_dim_,
        hidden_dim=128,
        action_dim=0,
        kl_scale=1.0,
        free_nats=0.0,
        min_std=0.1,
        init_std=0.2,
        beta_dyn=1.0,
        beta_rep=0.1,
        free_nats_per_cell=1.0,
        pred_weight=0.0,
        delta_weight=1.0,
        delta_alpha=0.25,
        align_kernel_size=3,
        align_deform_groups=1,
        align_z_state=True,
        norm_cfg=dict(type='BN', requires_grad=True),
        act_cfg=dict(type='ReLU', inplace=True),
    ),
    rssm_bptt_steps=1,
)

# 12e mechanism screen, not a three-GPU method run.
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
checkpoint_config = dict(interval=1)
data = dict(workers_per_gpu=1)
