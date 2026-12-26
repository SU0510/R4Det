# Balance-v1 KL objective plus the PPR prior-mean readout.
#
# Base: TJ4D-R4Det_fgfull_N4_2x4_12e_pretrained_v2_head_no2d_igdr_prior_readout.py
#
# Relative to the current PPR screen, this arm keeps the PPR readout
#     output = feat + 0.05 * Conv3x3(Conv1x1([h_t, mu_p])) / RMS(...)
# and restores the frozen BalancedPredictiveRSSMFusion v1 KL objective:
#   1. Dreamer-style KL balancing: beta_dyn=1.0, beta_rep=0.1;
#   2. per-cell free-bits: 1.0 nat/cell instead of elementwise free_nats=1.0;
#
# There is intentionally NO next-frame predictor and no future target.  The KL
# change is still a two-part bundle (balancing plus per-cell free-bits), so it
# must not be described as a KL-balancing-only ablation.
#
# Preregistration: docs/balanced_prior_readout_prereg_20261028.md

import me_rssm  # noqa: E402,F401  (registers the balanced PPR fusion)

_base_ = './TJ4D-R4Det_fgfull_N4_2x4_12e_pretrained_v2_head_no2d_igdr_prior_readout.py'

model = dict(
    temporal_fusion=dict(
        type='KLBalancedPriorReadoutRSSMFusion',
        # BalancedPredictiveRSSMFusion.kl_loss owns the objective; the old
        # elementwise free_nats path is disabled.
        free_nats=0.0,
        free_nats_per_cell=1.0,
        beta_dyn=1.0,
        beta_rep=0.1,
        residual_scale=0.05,
        rms_eps=1e-6,
    ),
    rssm_bptt_steps=1,
)

# Keep the PPR 12e schedule and KL ramp inherited from the base config.  No
# future-prediction term exists in this arm.
