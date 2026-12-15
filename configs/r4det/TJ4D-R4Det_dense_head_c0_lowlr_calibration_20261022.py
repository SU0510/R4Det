# Low-learning-rate C0 schedule calibration (2026-10-22).
#
# The prior 4e C0/G screen used lr=1.5e-4 and cumulative_iters=6.  C0 itself
# fell from source 42.1124 to 37.6199 @ ep1, so that schedule did not preserve
# the mature source head.  This arm changes only the optimization budget:
#   * lr 1.5e-4 -> 2e-5
#   * cosine horizon 4e -> 2e
# and keeps the source checkpoint, producer freeze, anchor parameterization,
# assignment, effective batch (cumulative_iters=6), and eval protocol fixed.
#
# C0 only.  Matched G must wait for this arm to pass the preregistered source
# retention gate in docs/dense_head_lowlr_c0_prereg_20261022.md.
_base_ = './TJ4D-R4Det_dense_head_c0_control_20261020.py'

lr = 0.00002
max_epochs = 2

optimizer = dict(type='AdamW', lr=lr, betas=(0.95, 0.99),
                 weight_decay=0.01)
optimizer_config = dict(
    grad_clip=dict(max_norm=35, norm_type=2),
    type='GradientCumulativeOptimizerHook',
    cumulative_iters=6)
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
