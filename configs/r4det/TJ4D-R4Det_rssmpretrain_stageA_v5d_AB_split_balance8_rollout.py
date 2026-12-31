# Stage A v5d-AB-split balance8 + H1 strict-history calibration config.
#
# This reproduces the balance8 model settings on top of v5c (main repo has no
# v5d config chain): forecast 2.5 / posterior 1.85 / prior 0.65 / RCS 4.5,
# use_prev_z=True, prior sample+logstd, separate continuous prior head.
# First screen is H1-only: the detection-consumer path observed t-1 ->
# strict transition -> prior_mu/logstd -> current-frame 4ch prior target.
# H2 rollout code is retained but its weight is parked at 0.0 so this
# calibration isolates H1; set rollout_loss_weight=0.25 for a later H2 arm.
_base_ = './TJ4D-R4Det_rssmpretrain_stageA_v5c_prior_aux.py'

model = dict(
    temporal_fusion=dict(
        forecast_occ=dict(
            # Forecast is auxiliary (occ_pred_head is not consumed by
            # detection); balance8 gradient audit showed its gradient went
            # mainly to encoder/posterior. Lower from 2.5 to free budget for
            # the detection-aligned H1 feature path.
            loss_weight=1.5,
            use_prev_z=True,
            rollout_horizons=(2,),
            # H2 parked; it is an auxiliary open-loop regularizer, not the
            # StageB detection main path.
            rollout_loss_weight=0.0,
            # Detection-consumer H1: keep raw-radar grounding but downweight
            # it; feature-space output_proj(mu_p) is the primary H1 target.
            strict_history_h1_weight=0.10,
            strict_history_h1_feature_weight=0.02,
            strict_history_h1_checkpoint=True,
        ),
        posterior_occ=dict(
            loss_weight=1.85,
        ),
        prior_occ=dict(
            loss_weight=0.65,
            use_prior_sample=True,
            use_logstd=True,
            separate_continuous_head=True,
            # Prior RCS was a proxy-balance outlier (4.5); reduce it so raw
            # RCS does not dominate prior grounding after H1 feature-space.
            rcs_weight=2.0,
            checkpoint=True,
        ),
    ),
)
