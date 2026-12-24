# Stage A v5d-AB-split balance-6: refine balance4_usez without chasing H2 open-loop.
# Based on top-level loss attribution (parent terms only):
#   balance4_usez step250 forecast 58.2% / posterior 27.5% (forecast too high);
#   step499 forecast 41.0% / posterior 47.1%; prior_recon 7.6-8.5% healthy.
# balance5_usez hit the mid forecast/posterior target but lowered forecast too far
# and left prior_recon at 5.7% late.  Move halfway: forecast 2.5->2.2,
# posterior 1.6->1.85; raise prior slightly 0.65->0.70; raise prior RCS
# 4.5->6.5 to close the remaining weakest-channel gap.  H2 open-loop is not a
# target here; H1 and teacher-forced H2 are the forecast checks.
_base_ = './TJ4D-R4Det_rssmpretrain_stageA_v5d_AB_split_balance4_usez.py'

model = dict(
    temporal_fusion=dict(
        forecast_occ=dict(
            loss_weight=2.2,
        ),
        posterior_occ=dict(
            loss_weight=1.85,
        ),
        prior_occ=dict(
            loss_weight=0.70,
            rcs_weight=6.5,
        ),
    ),
)
