# Stage A v5d-AB-split balance-1: first static weight rebalance.
# Basis (AB-split 500-step attribution, fixed batch [10188, 5281]):
#   core rssm_all shares step0 -> step250 -> step499
#     L_KL          38.6 -> 4.7 -> 1.4 %
#     L_forecast    20.8 -> 26.9 -> 16.0 %
#     L_post_recon  32.5 -> 63.4 -> 79.0 %
#     L_prior_recon  8.1 -> 5.1 -> 3.7 %
# post_recon decays much slower than forecast/prior/KL, so raise forecast and
# prior_occ, lower posterior_occ; keep KL and channel ratios unchanged for now.
_base_ = './TJ4D-R4Det_rssmpretrain_stageA_v5d_AB_split_occ.py'

model = dict(
    temporal_fusion=dict(
        forecast_occ=dict(
            loss_weight=3.0,
        ),
        posterior_occ=dict(
            loss_weight=1.25,
        ),
        prior_occ=dict(
            loss_weight=0.75,
        ),
    ),
)
