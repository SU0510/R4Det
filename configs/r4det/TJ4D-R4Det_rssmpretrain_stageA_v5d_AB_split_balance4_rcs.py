# Stage A v5d-AB-split balance-4: single-variable prior RCS channel calibration.
# Balance-3 kept the inherited v5c channel weights (occ/vel/z/rcs = .7/1.8/2.6/1.5),
# while the AB-split channel probe showed rcs gradient had fallen to ~0.010
# at step499 (occ .268, vel .080, z .076). Raise only rcs_weight 3x; keep
# overall prior_occ.loss_weight and all other weights fixed for attribution.
_base_ = './TJ4D-R4Det_rssmpretrain_stageA_v5d_AB_split_balance3.py'

model = dict(
    temporal_fusion=dict(
        prior_occ=dict(
            rcs_weight=4.5,
        ),
    ),
)
