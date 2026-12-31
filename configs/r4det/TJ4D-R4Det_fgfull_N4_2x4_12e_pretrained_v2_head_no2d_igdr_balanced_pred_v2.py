# Pushed v2 of the BalancedPredictiveRSSMFusion 12e screen.
#
# Two changes over v1 (..._balanced_pred.py, which plateaued at
# next_frame cal_gap=-0.035 / win=0.423 at ep12, PRIOR_BELOW_PERSISTENCE):
#
#   A. pred_weight 1.0 -> 3.0. In v1 the predictor learned (stat_pred_loss fell
#      to ~0.001) but it was too lightly weighted relative to the KL term to
#      pull the prior toward forecasting; the prior barely moved ep8->ep12.
#
#   B. KL x LR overlap maximised: kl_scale = 1.0 from step 0 (constant, NO
#      ramp). v1 ramped kl_scale 0->1 over ep0-5, so the prior's full KL
#      gradient only began at ep5 — exactly when the cosine LR had already
#      decayed to ~0.63x peak. The effective prior-update strength
#      (kl_scale x LR) peaked at only 0.63 at ep5, and the high-LR window
#      (ep0-4, LR 0.75-1.0x) had kl_scale 0->0.8 (ep0 = 0.0, fully wasted).
#      The prior never got a "full KL x peak LR" epoch -> it could not be
#      reshaped enough during the productive LR window -> plateaued below
#      persistence.
#      KL balancing dissolves the original ramp rationale: L_dyn = KL(sg(q)||p)
#      is prior-only (q detached), so full KL from step 0 does NOT perturb the
#      posterior. L_rep (affects posterior) is weighted beta_rep=0.1, small.
#
# Single-GPU 12e screen; §107 probe on ep8/ep12 is the judge.
# Goal: cross PRIOR_BEATS_PERSISTENCE (v1 ep12: cal_gap -0.035, win 0.423).

_base_ = './TJ4D-R4Det_fgfull_N4_2x4_12e_pretrained_v2_head_no2d_igdr_balanced_pred.py'

model = dict(
    temporal_fusion=dict(
        pred_weight=3.0,
    ),
)

# Constant full KL from ep0: end_epoch=0 => compute_kl_scale returns
# end_value=1.0 for every epoch (epoch >= end_epoch(0) at ep0 already).
custom_hooks = [
    dict(
        type='KLScaleSchedulerHook',
        start_epoch=0,
        end_epoch=0,
        start_value=1.0,
        end_value=1.0,
    ),
]
