"""R4Det frontend with explicit object-query RSSM state.

History-frame frontends run under no_grad to save activation memory.  The
object-query RSSM state is nevertheless carried through all three real frames
with BPTT; inherited ``rssm_bptt_steps=0`` refers only to the removed dense
temporal-fusion path and does not truncate the query-state chain.
"""

import os

_base_ = [
    '../../configs/r4det/'
    'TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0.py'
]

custom_imports = dict(imports=[
    'mmdet3d',
    'me_rssm.object_query.detector',
])

seed = 0
load_from = None
resume_from = None
find_unused_parameters = True
# The inherited KLScaleSchedulerHook targets the removed dense temporal fusion.
custom_hooks = []

_frontend_checkpoint = os.environ.get(
    'R4DET_FRONTEND_CHECKPOINT',
    '/data/lurui/work_dirs/'
    'fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed0_20261022/'
    'epoch_24.pth')

_aggregation = dict(
    type='ObjectGeometryAggregation',
    feature_dim=128,
    img_channels=[256, 256, 256, 256, 256],
    bev_channels=256,
    pc_range=[0, -39.68, -4, 69.12, 39.68, 2],
    depth_range=(1, 73, 1),
    num_learnable_points=6,
    bev_x_is_height=False,
)

model = dict(
    type='ObjectQueryR4Det',
    seq_len=3,
    rssm_bptt_steps=0,
    temporal_fusion=None,
    img_rpn_head=None,
    img_roi_head=None,
    freeze_images=False,
    freeze_depths=False,
    freeze_radars=False,
    frontend_checkpoint=_frontend_checkpoint,
    pts_bbox_head=dict(
        _delete_=True,
        type='ObjectQueryHead',
        num_classes=4,
        num_queries=128,
        num_memory=64,
        embed_dims=128,
        hidden_dim=128,
        latent_dim=32,
        num_layers=3,
        pc_range=[0, -39.68, -4, 69.12, 39.68, 2],
        aggregation=_aggregation,
        state_mode='rssm',
        kl_weight=0.001,
    ),
    train_cfg=dict(_delete_=True, pts=None),
    test_cfg=dict(
        _delete_=True,
        pts=dict(score_thr=0.05, max_num=100),
    ),
)

data = dict(
    train=dict(dataset=dict(seq_len=3)),
    val=dict(seq_len=3),
    test=dict(seq_len=3),
)
