"""R4Det native dense detector with an auxiliary object-BEV RSSM bank."""

import os

_base_ = [
    '../../configs/r4det/'
    'TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0.py'
]

custom_imports = dict(imports=[
    'mmdet3d',
    'me_rssm.object_bev.detector',
])

seed = 0
load_from = None
resume_from = None
find_unused_parameters = True
custom_hooks = []

_frontend_checkpoint = os.environ.get(
    'R4DET_FRONTEND_CHECKPOINT',
    '/data/lurui/work_dirs/'
    'fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed0_20261022/'
    'epoch_24.pth')

_pc_range = [0, -39.68, -4, 69.12, 39.68, 2]
_aggregation = dict(
    type='ObjectGeometryAggregation',
    feature_dim=128,
    img_channels=[256, 256, 256, 256, 256],
    bev_channels=256,
    pc_range=_pc_range,
    depth_range=(1, 73, 1),
    num_learnable_points=6,
    bev_x_is_height=False,
)

model = dict(
    type='ObjectBEVR4Det',
    seq_len=3,
    temporal_fusion=None,
    freeze_images=False,
    freeze_depths=False,
    freeze_radars=False,
    img_rpn_head=None,
    img_roi_head=None,
    frontend_checkpoint=_frontend_checkpoint,
    use_history=True,
    object_bev_aux_weight=1.0,
    object_bev_bank=dict(
        type='ObjectBEVQueryBank',
        num_classes=4,
        num_queries=128,
        num_memory=64,
        embed_dims=128,
        hidden_dim=128,
        latent_dim=32,
        num_layers=3,
        pc_range=_pc_range,
        aggregation=_aggregation,
        state_mode='rssm',
        kl_weight=0.001,
        prior_delta_scale=0.02,
        decoder_rank=16,
        decoder_resolution=7,
        support_scale=2.0,
        posterior_loss_weight=0.25,
        occupancy_loss_weight=0.1,
        prior_loss_weight=0.1,
    ),
    object_bev_writer=dict(
        type='ObjectBEVWriter',
        bev_channels=256,
        rank=16,
        pc_range=_pc_range,
        support_scale=2.0,
        chunk_size=8,
    ),
)

data = dict(
    train=dict(dataset=dict(seq_len=3)),
    val=dict(seq_len=3),
    test=dict(seq_len=3),
)
