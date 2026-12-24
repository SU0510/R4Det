# Stage A v5d-AB-split balance-3: single-variable prior_occ weight refinement.
# Balance-2 (forecast 2.5 / posterior 1.6 / prior 0.6) gave:
#   step0  shares KL 38.5 / forecast 25.9 / post 25.9 / prior 9.7
#   step250 shares KL 2.7  / forecast 35.5 / post 54.2 / prior 7.7
#   step499 shares KL 5.0  / forecast 34.1 / post 57.3 / prior 3.5
# KL/forecast/post are now near the A/B/C healthy band; only prior_recon
# falls below the 6-9% late target. Raise prior_occ only, keep other terms
# fixed so step0 and step250 stay stable.
_base_ = './TJ4D-R4Det_rssmpretrain_stageA_v5d_AB_split_balance2.py'

model = dict(
    temporal_fusion=dict(
        prior_occ=dict(
            loss_weight=0.65,
        ),
    ),
)
