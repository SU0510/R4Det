# Stage B Max v13 + H1 strict-history supervision + centered reliability.
#
# Follow-up to the v13_h1rel preflight audit (§413): raise the primary
# feature-space H1 weight 0.02 -> 0.05 (2.5x) and the raw prior_occ H1
# weight 0.10 -> 0.20 (2x), preserving the raw-downweighted design while
# lifting both H1 channels out of the tiny-gradient regime. Both H1
# channels are changed together (combined H1-scale screen, not a
# single-variable ablation).
# Base protocol: forecast_occ=1.2, prior_occ=0.35, StageA-Max ep3 init,
# seed0/deterministic 18e.
_base_ = './TJ4D-R4Det_rssmpretrain_stageB_v6_readout_stageAmax_max_v13_fc120_prior035_18e.py'

model = dict(
    temporal_fusion=dict(
        forecast_occ=dict(
            strict_history_h1_weight=0.20,
            strict_history_h1_feature_weight=0.05,
            strict_history_h1_checkpoint=True,
        ),
        history_consumer=dict(
            reliability_center_logstd=-0.10536051565782628,
            reliability_temperature=0.25,
        ),
        aligned_prior_consumer=dict(
            reliability_center_logstd=-0.10536051565782628,
            reliability_temperature=0.25,
        ),
    ),
)

work_dir = (
    '/data/lurui/work_dirs/'
    'stageB_v6_readout_stageAmax_max_v13_h1rel_r20f05_seed0_gpuTBD_20261227'
)
