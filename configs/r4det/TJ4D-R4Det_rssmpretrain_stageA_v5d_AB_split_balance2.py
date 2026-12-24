# Stage A v5d-AB-split balance-2: refine between baseline and balance-1.
# Balance-1 (forecast 3.0 / posterior 1.25 / prior 0.75) gave:
#   step0  shares KL 37.8 / forecast 30.5 / post 19.9 / prior 11.9
#   step250 shares KL 2.0  / forecast 41.6 / post 48.8 / prior 7.6
#   step499 shares KL 3.1  / forecast 49.9 / post 30.7 / prior 16.3
# It over-corrected late prior and forecast while leaving early post low.
# Move back toward v5c: lower forecast and prior weight, raise posterior.
_base_ = './TJ4D-R4Det_rssmpretrain_stageA_v5d_AB_split_occ.py'

model = dict(
    temporal_fusion=dict(
        forecast_occ=dict(
            loss_weight=2.5,
        ),
        posterior_occ=dict(
            loss_weight=1.6,
        ),
        prior_occ=dict(
            loss_weight=0.6,
        ),
    ),
)
