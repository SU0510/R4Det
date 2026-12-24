# Stage A v5d-AB-split balance-4: fix first-history forecast collapse and
# prior RCS gradient weakness.
#
# 1) forecast_occ.use_prev_z=True: the forecast head receives both previous
#    deterministic h_{t-1} and previous posterior z_{t-1}.  At history frame
#    t=1, h0 is transition(zeros, zeros) and carries no observation; z0 is the
#    posterior of observed frame0.  Feeding h alone forced the H1 forecast to
#    an all-background constant.  This is leak-free: both h_{t-1}, z_{t-1} are
#    previous-frame states, never current feat.
# 2) prior_occ.rcs_weight=4.5 (3x the inherited 1.5): balance3's per-channel
#    probe had occ/vel/z/rcs gradients 0.268/0.080/0.076/0.010 at step499;
#    RCS was ~8x weaker than velocity/z.  Keep all other weights fixed so the
#    effect of the channel calibration is attributable.
_base_ = './TJ4D-R4Det_rssmpretrain_stageA_v5d_AB_split_balance3.py'

model = dict(
    temporal_fusion=dict(
        forecast_occ=dict(
            use_prev_z=True,
        ),
        prior_occ=dict(
            rcs_weight=4.5,
        ),
    ),
)
