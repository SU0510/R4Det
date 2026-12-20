# Matched training screen for the candidate-geometry follow-up.
#
# Classification and IoU quality consume the RSSM-fused BEV. Bbox regression
# and direction classification consume the pre-RSSM BEV from the first
# optimizer step onward. This removes the train/inference mismatch of the
# earlier eval-only counterfactual while keeping every other model/data/loss
# setting inherited from the corrected N3/BPTT0 24e recipe.
#
# Single-GPU effective-batch matching:
#   reference: 3 GPUs * 2 samples/GPU * cumulative_iters 2 = 12
#   this run:  1 GPU  * 2 samples/GPU * cumulative_iters 6 = 12
#
# Preregistration:
#   docs/regression_pre_rssm_matched24e_gpu4_prereg_20261103.md
# Early screen at ep14, where the matched reference checkpoint exists;
# continue to ep24 only if the frozen gates pass.

_base_ = './TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0.py'

load_from = '/home/lurui/workspace/R4Det/checkpoints/pretrained_tj4d.pth'

model = dict(
    train_regression_from_pre_rssm=True,
    pts_bbox_head=dict(
        allow_train_reg_feats=True,
    ),
)

optimizer_config = dict(
    grad_clip=dict(max_norm=35, norm_type=2),
    type='GradientCumulativeOptimizerHook',
    cumulative_iters=6,
)
