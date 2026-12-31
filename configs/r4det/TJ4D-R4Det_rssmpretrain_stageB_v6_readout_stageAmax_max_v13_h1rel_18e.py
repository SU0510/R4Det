# Stage B Max v13 + H1 strict-history supervision + centered reliability.
#
# Based on the running v13 config (forecast_occ=1.2, prior_occ=0.35,
# StageA-Max ep3 initialization, seed0/deterministic 18e protocol).
# Two requested additions relative to v13 (bundled; not a single-variable
# ablation -- keep separate preflights if causal attribution is needed):
#   1. StageA-Max H1 strict-history supervision carried into StageB:
#      raw prior_occ weight 0.10, feature-space residual weight 0.02,
#      shared strict t-1 transition checkpoint.  H2 rollout stays off.
#   2. Centered, temperature-scaled prior_logstd reliability mapping:
#      reliability = sigmoid((center_logstd - constrained_logstd) / 0.25),
#      with center_logstd = log(0.9) (prior_std 0.90 maps to 0.5).
#      The previous 1/(1+std) / sigmoid(-logstd) mapping compressed
#      GPU6 v13 reliability to mean 0.534 / std 0.026 near the 0.5 floor.
# Both aligned-prior and history consumers use the same mapping.
_base_ = './TJ4D-R4Det_rssmpretrain_stageB_v6_readout_stageAmax_max_v13_fc120_prior035_18e.py'

model = dict(
    temporal_fusion=dict(
        forecast_occ=dict(
            strict_history_h1_weight=0.10,
            strict_history_h1_feature_weight=0.02,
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
    'stageB_v6_readout_stageAmax_max_v13_h1rel_seed0_gpuTBD_20261227'
)
