# Stage A v5d-AB-split balance-7: keep balance4 forecast weight for H1 quality,
# while raising posterior/prior slightly and strengthening prior RCS.
# balance6_usez (forecast 2.2 / posterior 1.85 / prior 0.70 / rcs 6.5)
# improved mid shares (step250 forecast 39.0 / posterior 45.1) and RCS, but
# paired H1 probe regressed on all 16 samples (IoU 0.2622 -> 0.1907).  Restore
# forecast 2.5 (the only change likely to affect H1 head training directly);
# keep posterior 1.85, prior 0.70, prior RCS 6.5.
_base_ = './TJ4D-R4Det_rssmpretrain_stageA_v5d_AB_split_balance4_usez.py'

model = dict(
    temporal_fusion=dict(
        posterior_occ=dict(
            loss_weight=1.85,
        ),
        prior_occ=dict(
            loss_weight=0.70,
            rcs_weight=6.5,
        ),
    ),
)
