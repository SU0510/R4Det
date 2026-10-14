# PROBE-ONLY config: GP-MSF arm + active_cells_only + BPTT0 + bs4 + no GA.
#
# Purpose (user request 2026-10-14): measure the *memory* footprint of running
# the arm at samples_per_gpu=4 with gradient accumulation removed, on top of
# rssm_bptt_steps=0.  Effective batch stays 3 ranks x 4 = 12 == the production
# 3 x 2 x cumulative_iters 2.  This is a FEASIBILITY PROBE only: bs4 changes the
# BN micro-batch (4 vs 2) and is an unvalidated protocol change with no AP
# evidence.  It must not be used for a training run or S0 without a separate
# pre-registration.
_base_ = './TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head_no2d_igdr_gpmsf_activecells_bptt0.py'

data = dict(samples_per_gpu=4)

# Drop GradientCumulativeOptimizerHook -> plain OptimizerHook (no accumulation).
optimizer_config = dict(
    _delete_=True,
    grad_clip=dict(max_norm=35, norm_type=2),
)
