_base_ = './TJ4D-R4Det_quality_head_qonly_n3_bptt0_ep24_producer_seed1_4e_20261031.py'

# Candidate-local additive readout: freeze the full Q-only checkpoint
# (including conv_iou), then train a zero-initialized, bias-free residual on
# detached [anchor feature, RSSM h/z]. The source is the matched Q-only readout.
load_from = (
    '/data/lurui/work_dirs/'
    'qonly_ep24_threeproducer_seed1_20261031/'
    'epoch_4.pth')

model = dict(
    quality_head_only=True,
    quality_trainable_prefixes=('pts_bbox_head.rssm_quality_proj',),
    temporal_fusion=dict(publish_quality_context=True),
    pts_bbox_head=dict(
        rssm_quality=True,
        rssm_quality_channels=512,
        rssm_quality_hidden_channels=64,
        rssm_quality_context_mode='real',
        rssm_quality_residual_bias=False,
        rssm_quality_use_local_context=True))
