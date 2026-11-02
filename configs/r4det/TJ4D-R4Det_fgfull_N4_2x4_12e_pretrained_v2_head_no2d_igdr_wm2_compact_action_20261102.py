# WM-2: compact action-conditioned RSSM, 12e single-GPU mechanism screen.
#
# Relative to the matched 12e detection recipe:
#   - add a parallel 16x16x32 compact world model;
#   - condition its transition on the previous frame's robust Doppler ego
#     velocity only (no current-feature deformable alignment);
#   - detach the compact observation encoder from the detector backbone;
#   - return the detection feature unchanged.
#
# Preregistration: docs/wm2_compact_action_rssm_prereg_20261102.md

import me_rssm  # noqa: E402,F401  (registers WM-2 + Doppler producer chain)

_base_ = './TJ4D-R4Det_fgfull_N4_2x4_12e_pretrained_v2_head_no2d_igdr_prior_readout.py'

_dim_ = 256
point_cloud_range = [0, -39.68, -4, 69.12, 39.68, 2]

model = dict(
    pts_voxel_encoder=dict(type='RadarPillarFeatureNetMotion'),
    pts_middle_encoder=dict(type='PointPillarsScatterMotion'),
    temporal_fusion=dict(
        _delete_=True,
        type='CompactActionConditionedRSSMFusion',
        in_channels=_dim_,
        latent_dim=32,
        hidden_dim=64,
        latent_size=(16, 16),
        action_hidden_dim=16,
        action_scale=5.0,
        pc_range=point_cloud_range,
        static_q=0.9,
        min_static_cells=32,
        free_nats_per_cell=0.5,
        beta_dyn=1.0,
        beta_rep=0.1,
        kl_scale=0.1,
        recon_weight=0.1,
        future_weight=0.2,
        min_std=0.1,
        init_std=0.2,
    ),
    rssm_bptt_steps=1,
)

max_epochs = 12
runner = dict(type='EpochBasedRunner', max_epochs=max_epochs)
lr_config = dict(
    policy='CosineAnnealing',
    warmup=None,
    min_lr_ratio=1e-5,
)
custom_hooks = []

# Probe checkpoints at ep4/ep8/ep12 without filling the remaining /data budget.
checkpoint_config = dict(interval=4)
data = dict(workers_per_gpu=1)

