# WM-1: strict causal prior + PPR readout, 12e single-GPU screen.
#
# Base: TJ4D-R4Det_fgfull_N4_2x4_12e_pretrained_v2_head_no2d_igdr_balanced_prior_readout.py
# The ONLY structural change in this arm is that the ConvGRU transition no
# longer deforms previous h/z using the current frame feature.  Current frame
# observation enters the posterior only.  PPR, KL balancing, free-bits, N4,
# BPTT1, optimizer and data stay at the matched screen recipe.
#
# Preregistration: docs/wm1_strict_prior_prereg_20261101.md

import me_rssm  # noqa: E402,F401  (registers StrictPriorReadoutRSSMFusion)

_base_ = './TJ4D-R4Det_fgfull_N4_2x4_12e_pretrained_v2_head_no2d_igdr_balanced_prior_readout.py'

model = dict(
    temporal_fusion=dict(
        type='StrictPriorReadoutRSSMFusion',
        free_nats=0.0,
        free_nats_per_cell=1.0,
        beta_dyn=1.0,
        beta_rep=0.1,
        residual_scale=0.05,
        rms_eps=1e-6,
    ),
    rssm_bptt_steps=1,
)
