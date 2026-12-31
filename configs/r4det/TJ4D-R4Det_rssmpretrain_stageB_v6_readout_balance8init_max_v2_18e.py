# Stage B v6 readout balance8-init Max v2 (prior_logstd raw hinge fix).
#
# Identical to balance8init_max_18e except for the StageB-only raw prior
# logstd calibration loss:
#   raw target = +0.05 -> effective prior std ~0.954 after the soft bound
#   (keeps prior > posterior, close to StageA balance8 prior_std ~0.953).
_base_ = './TJ4D-R4Det_rssmpretrain_stageB_v6_readout_balance8init_max_18e.py'

model = dict(
    temporal_fusion=dict(
        prior_occ=dict(
            prior_logstd_calib_weight=0.02,
            prior_logstd_calib_target=0.05,
            prior_logstd_calib_beta=10.0,
        ),
        history_consumer=dict(
            gate_scale=0.5,
        ),
    ),
)
work_dir = '/data/lurui/work_dirs/stageB_v6_readout_balance8init_max_v2_seed0_gpu7_20261225'
