# Stage A v5d-AB-split balance-8: isolate posterior weight from prior/RCS changes.
# balance7_usez (forecast 2.5 / posterior 1.85 / prior 0.70 / rcs 6.5) improved
# mid shares but H1/H2 probes degraded; balance6/7 both shared prior 0.70 and
# rcs 6.5, while balance5 (prior 0.65 / rcs 4.5) kept H1 much closer to balance4.
# Test one variable only: keep balance4 forecast 2.5 / prior 0.65 / rcs 4.5,
# raise posterior 1.6 -> 1.85.  This targets only the mid forecast/post balance.
_base_ = './TJ4D-R4Det_rssmpretrain_stageA_v5d_AB_split_balance4_usez.py'

model = dict(
    temporal_fusion=dict(
        posterior_occ=dict(
            loss_weight=1.85,
        ),
    ),
)
