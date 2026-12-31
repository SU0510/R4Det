# Architecture comparison A0: posterior-only control.
# Same ep3 warm-start + KL4x/aux4/2 recipe; no history/prior consumer.
_base_ = './TJ4D-R4Det_rssmpretrain_stageB_v4_final_ep3_18e.py'

model = dict(
    temporal_fusion=dict(
        history_consumer=dict(enabled=False),
    ),
)
