# Architecture comparison A1: normal-forward aligned prior ->
# reliability-aware zero-init gate -> BEV residual.
_base_ = './TJ4D-R4Det_rssmpretrain_stageB_v4_final_ep3_18e.py'

model = dict(
    temporal_fusion=dict(
        history_consumer=dict(enabled=False),
        aligned_prior_consumer=dict(
            enabled=True,
            checkpoint=True,
            mode='bev_residual',
            norm='channel_rms',
            gate_activation='tanh',
            gate_scale=1.0,
        ),
    ),
)
