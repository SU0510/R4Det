# Matched corrected-dataflow Q-only screen.
#
# The producer is the final-dataflow N3/BPTT0 run. Among saved checkpoints,
# epoch_18 has the highest validation Overall 3D moderate (41.3900); epoch_9
# is the all-epoch peak but has no saved weight. This choice was fixed before
# training or evaluating the Q branch.
#
# Only pts_bbox_head.conv_iou is trainable. Every producer, box-regression,
# classification, direction, fusion and RSSM parameter remains frozen. The
# legacy 12-channel conv_iou in the producer checkpoint is intentionally
# replaced by this fresh 48-channel per-class quality branch.
_base_ = './TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0.py'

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
    'fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed0_20261022/'
    'epoch_18.pth')
resume_from = None
checkpoint_config = dict(interval=1)
