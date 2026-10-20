# Matched C0 control for the dense-head geometry repair screen (2026-10-20).
#
# Source: immutable GP-MSF armA dense-BPTT1 seed0 epoch16 checkpoint/config.
# Only the training mode changes: every producer (backbone, image/radar necks,
# depth/LSS, fusion, RSSM and auxiliary heads) is frozen in eval mode and only
# the existing Anchor3DHead is optimized.  Anchor parameterization, encoded
# SmoothL1 and assignment remain byte-for-byte inherited from the source.
_base_ = '/data/lurui/work_dirs/gpmsf_formal24e_armA_dense_bptt1_seed0/TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head_no2d_igdr_gpmsf_formal24e_dense_bptt1.py'

model = dict(
    dense_head_only=True,
)

# Matched short screen.  Both C0 and G use four epochs, the same source
# checkpoint, optimizer, batch composition and validation protocol.  This is
# an interrupted window, so reports must state the actual epoch span (n=4).
lr = 0.00015
max_epochs = 4
optimizer = dict(type='AdamW', lr=lr, betas=(0.95, 0.99),
                 weight_decay=0.01)
optimizer_config = dict(
    grad_clip=dict(max_norm=35, norm_type=2),
    type='GradientCumulativeOptimizerHook',
    cumulative_iters=2)
runner = dict(type='EpochBasedRunner', max_epochs=max_epochs)
lr_config = dict(
    policy='CosineAnnealing',
    warmup=None,
    warmup_iters=500,
    warmup_ratio=0.1,
    min_lr_ratio=1e-5)

load_from = '/data/lurui/work_dirs/gpmsf_formal24e_armA_dense_bptt1_seed0/epoch_16.pth'
resume_from = None
checkpoint_config = dict(interval=1)
