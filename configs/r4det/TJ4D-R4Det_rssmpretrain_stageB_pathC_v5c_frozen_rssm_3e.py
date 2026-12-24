# Frozen-RSSM detection-ceiling diagnostic (3 GPUs, cumulative_iters=2).
#
# Base: PathC v5c (StageA v5c epoch_3 init), without IGDR, without changing
# the PathC loss weights, optimizer hyper-parameters, or LR schedule.
# Effective batch is kept at 12:
#   current single-GPU run: samples_per_gpu=2 x cumulative_iters=6 = 12
#   3-GPU DDP run:          3 x samples_per_gpu=2 x cumulative_iters=2 = 12
#
# temporal_fusion.* parameters are frozen by optimizer lr_mult=0.0 and
# decay_mult=0.0.  Weights therefore never update; the rest of the model
# (detection head, radar/2D/depth branches, etc.) trains with the original
# PathC optimizer settings.
_base_ = './TJ4D-R4Det_rssmpretrain_stageB_pathC_v5c_18e.py'

model = dict(freeze_rssm=True)
gradient_as_bucket_view = True

custom_imports = dict(imports=[
    'mmdet3d', 'mmdet3d.kl_hook', 'me_rssm.sgcb', 'me_rssm.nan_guard',
    'me_rssm.object_bev.short_run_hooks',
])
custom_hooks = [
    dict(type='StopAfterEpochHook', stop_epoch=3, priority='HIGH'),
]

data = dict(samples_per_gpu=2)

optimizer_config = dict(
    type='NaNGuardCumulativeOptimizerHook',
    cumulative_iters=2,
    grad_clip=dict(max_norm=35, norm_type=2))

optimizer = dict(
    paramwise_cfg=dict(
        custom_keys=dict({
            # Catch any temporal_fusion parameter not listed in the base
            # config, and override every base key below to zero as well.
            'temporal_fusion': dict(lr_mult=0.0, decay_mult=0.0),
            'temporal_fusion.align_h_offset_mask': dict(
                lr_mult=0.0, decay_mult=0.0),
            'temporal_fusion.align_z_offset_mask': dict(
                lr_mult=0.0, decay_mult=0.0),
            'temporal_fusion.align_h_deform_conv': dict(
                lr_mult=0.0, decay_mult=0.0),
            'temporal_fusion.align_z_deform_conv': dict(
                lr_mult=0.0, decay_mult=0.0),
            'temporal_fusion.transition': dict(
                lr_mult=0.0, decay_mult=0.0),
            'temporal_fusion.prior_mu': dict(
                lr_mult=0.0, decay_mult=0.0),
            'temporal_fusion.prior_logstd': dict(
                lr_mult=0.0, decay_mult=0.0),
            'temporal_fusion.encoder': dict(
                lr_mult=0.0, decay_mult=0.0),
            'temporal_fusion.posterior_mu': dict(
                lr_mult=0.0, decay_mult=0.0),
            'temporal_fusion.posterior_logstd': dict(
                lr_mult=0.0, decay_mult=0.0),
        })))
