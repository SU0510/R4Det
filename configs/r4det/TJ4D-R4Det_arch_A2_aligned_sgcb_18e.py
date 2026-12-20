# Architecture comparison A2: normal-forward aligned prior ->
# independent zero-init SGCB/box-head readout (no dense BEV residual;
# original [channel-RMS aligned-prior readout, reliability, consistency]
# evidence map; aligned-prior block checkpointed for the 24GB budget).
_base_ = './TJ4D-R4Det_rssmpretrain_stageB_v4_final_ep3_18e.py'

model = dict(
    temporal_fusion=dict(
        history_consumer=dict(enabled=False),
        aligned_prior_consumer=dict(
            enabled=True,
            checkpoint=True,
            mode='sgcb_readout',
            norm='channel_rms',
        ),
    ),
    pts_bbox_head=dict(
        prior_readout=dict(
            enabled=True,
            in_channels=258, # 256 aligned-prior evidence + reliability + consistency
            hidden_dims=64,
        ),
    ),
)
