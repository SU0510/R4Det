# KL-balanced PPR plus the BalancedPredictive-v1 next-frame predictor.
#
# Base: TJ4D-R4Det_fgfull_N4_2x4_12e_pretrained_v2_head_no2d_igdr_balanced_prior_readout.py
#
# Relative to the current KL-balanced PPR screen, the ONLY change is:
#   add predictor g([h_t, mu_p]) -> e_{t+1}
#   smooth-L1(prediction, sg(e_{t+1})), pred_weight=1.0
#
# PPR readout, beta_dyn=1.0, beta_rep=0.1, per-cell free-bits=1.0, N=4,
# BPTT=1, schedule and data remain inherited unchanged.
#
# Preregistration: docs/balanced_predictive_prior_readout_prereg_20261029.md

import me_rssm  # noqa: E402,F401  (registers the predictive PPR fusion)

_base_ = './TJ4D-R4Det_fgfull_N4_2x4_12e_pretrained_v2_head_no2d_igdr_balanced_prior_readout.py'

model = dict(
    temporal_fusion=dict(
        type='BalancedPredictivePriorReadoutRSSMFusion',
        pred_weight=1.0,
    ),
    rssm_bptt_steps=1,
)

# The inherited KL ramp still gates only the balanced KL term.  The future
# prediction term is active from step 1, matching BalancedPredictive v1.
