# BalancedPredictive-v1 training bundle plus the PPR prior-mean readout.
#
# Base: TJ4D-R4Det_fgfull_N4_2x4_12e_pretrained_v2_head_no2d_igdr_prior_readout.py
#
# Relative to the current PPR screen, this arm keeps the PPR readout
#     output = feat + 0.05 * Conv3x3(Conv1x1([h_t, mu_p])) / RMS(...)
# and restores the frozen BalancedPredictiveRSSMFusion v1 bundle:
#   1. Dreamer-style KL balancing: beta_dyn=1.0, beta_rep=0.1;
#   2. per-cell free-bits: 1.0 nat/cell instead of elementwise free_nats=1.0;
#   3. next-frame prediction from (h_t, mu_p) with pred_weight=1.0.
#
# This is intentionally a bundle heart, not a single-variable ablation.  It
# answers whether the PPR readout becomes useful when the prior is trained by
# the already-frozen balance-v1 recipe.  It must not be described as
# "KL balancing alone".
#
# Preregistration: docs/balanced_prior_readout_prereg_20261028.md

import me_rssm  # noqa: E402,F401  (registers the balanced PPR fusion)

_base_ = './TJ4D-R4Det_fgfull_N4_2x4_12e_pretrained_v2_head_no2d_igdr_prior_readout.py'

model = dict(
    temporal_fusion=dict(
        type='BalancedPredictivePriorReadoutRSSMFusion',
        # BalancedPredictiveRSSMFusion.kl_loss owns the objective; the old
        # elementwise free_nats path is disabled.
        free_nats=0.0,
        free_nats_per_cell=1.0,
        beta_dyn=1.0,
        beta_rep=0.1,
        pred_weight=1.0,
        residual_scale=0.05,
        rms_eps=1e-6,
    ),
    rssm_bptt_steps=1,
)

# Keep the PPR 12e schedule and KL ramp inherited from the base config.  The
# balance-v1 future-prediction term is active from step 1 and is not gated by
# kl_scale, matching the frozen BalancedPredictive v1 implementation.
