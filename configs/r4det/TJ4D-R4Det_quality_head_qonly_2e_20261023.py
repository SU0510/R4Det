# Q-only screen: train only the dense quality convolution on the frozen source.
#
# Classification, box regression, direction, backbone, fusion and RSSM remain
# unchanged. Quality is class-specific and only Car/Truck participate in score
# fusion. Pedestrian/Cyclist scores therefore remain byte-identical.
_base_ = (
    '/data/lurui/work_dirs/'
    'gpmsf_formal24e_armA_dense_bptt1_seed0/'
    'TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head_no2d_igdr_'
    'gpmsf_formal24e_dense_bptt1.py')

model = dict(
    quality_head_only=True,
    pts_bbox_head=dict(
        use_iou_branch=True,
        iou_target_type='aligned_iou3d',
        iou_per_class=True,
        iou_negative_samples=32,
        iou_geometry_samples=2048,
        iou_score_fusion=True,
        iou_score_classes=[2, 3]))

lr = 0.0005
max_epochs = 2
optimizer = dict(
    type='AdamW', lr=lr, betas=(0.95, 0.99), weight_decay=0.01)
optimizer_config = dict(
    grad_clip=dict(max_norm=10, norm_type=2),
    type='GradientCumulativeOptimizerHook',
    cumulative_iters=2)
runner = dict(type='EpochBasedRunner', max_epochs=max_epochs)
lr_config = dict(
    policy='CosineAnnealing',
    warmup=None,
    warmup_iters=100,
    warmup_ratio=0.1,
    min_lr_ratio=1e-3)

load_from = (
    '/data/lurui/work_dirs/'
    'gpmsf_formal24e_armA_dense_bptt1_seed0/epoch_16.pth')
resume_from = None
checkpoint_config = dict(interval=1)
