# Stage B v6 readout StageA-Max Max v3 (three StageB Max fixes).
#
# Base: StageA-Max draft config, StageA-Max ep3 initialization, 18 epochs.
# StageB Max v3 adds:
#   * prior_logstd raw hinge calibration (v2 baseline): weight 0.02,
#     target +0.05, beta 10;
#   * strict history consumer consumes history-only prior_logstd
#     reliability (reliability_mode='prior_logstd');
#   * aligned_prior_gate gate_scale=0.5 to prevent early gate saturation;
#   * prior_readout smooth residual caps: cls 1.0, bbox 0.25.
# StageB loss weights remain unchanged; detection-loss weight calibration is
# intentionally deferred until after these fixes are validated.
_base_ = './TJ4D-R4Det_rssmpretrain_stageB_v6_readout_stageAmax_max_18e.py'

max_epochs = 18
runner = dict(type='EpochBasedRunner', max_epochs=18)

model = dict(
    temporal_fusion=dict(
        prior_occ=dict(
            prior_logstd_calib_weight=0.02,
            prior_logstd_calib_target=0.05,
            prior_logstd_calib_beta=10.0,
        ),
        history_consumer=dict(
            gate_scale=0.5,
            reliability_mode='prior_logstd',
        ),
        aligned_prior_consumer=dict(
            gate_scale=0.5,
        ),
    ),
    pts_bbox_head=dict(
        prior_readout=dict(
            cls_residual_cap=1.0,
            bbox_residual_cap=0.25,
        ),
    ),
)

load_from = (
    '/data/lurui/work_dirs/'
    'predpretrain_stageA_v5d_balance8_max_h1feat_ckpt_seed0_gpu5_20261225/'
    'epoch_3.pth'
)
resume_from = None
work_dir = (
    '/data/lurui/work_dirs/'
    'stageB_v6_readout_stageAmax_max_v3_seed0_gpuTBD_20261225'
)
