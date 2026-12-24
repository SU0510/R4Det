# Stage A v5d-AB-split balance-5: final weight refinement after use_prev_z.
#
# balance4_usez (forecast 2.5 / posterior 1.6 / prior .65 / rcs 4.5, plus
# forecast_occ.use_prev_z=True) fixed H1 and raised RCS, but fixed-batch
# attribution showed forecast dominating early/mid (shares 45/61/42%) while
# posterior was low (20/29/48%).  Lower forecast to 1.8 and raise posterior to
# 1.9; keep prior 0.65 and rcs 4.5 so prior/RCS stay in the healthy band.
_base_ = './TJ4D-R4Det_rssmpretrain_stageA_v5d_AB_split_balance4_usez.py'

model = dict(
    temporal_fusion=dict(
        forecast_occ=dict(
            loss_weight=1.8,
        ),
        posterior_occ=dict(
            loss_weight=1.9,
        ),
    ),
)
