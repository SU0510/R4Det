# Read-only regression-only counterfactual for the phase-1 candidate audit.
#
# The checkpoint and every learned parameter are unchanged. At validation,
# classification and IoU-quality readouts consume the RSSM-fused BEV, while
# bbox regression and direction classification consume the pre-RSSM BEV. This
# isolates whether the global RSSM residual is helping or hurting geometry.

_base_ = './TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0.py'

model = dict(counterfactual_regression_from_pre_rssm=True)
