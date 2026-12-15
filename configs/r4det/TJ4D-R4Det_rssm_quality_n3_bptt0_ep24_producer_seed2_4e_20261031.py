_base_ = './TJ4D-R4Det_quality_head_qonly_n3_bptt0_ep24_producer_seed2_4e_20261031.py'

model = dict(
    temporal_fusion=dict(publish_quality_context=True),
    pts_bbox_head=dict(
        rssm_quality=True,
        rssm_quality_channels=512,
        rssm_quality_hidden_channels=64,
        rssm_quality_context_mode='real'))
