# Stage B v6 readout StageA-Max Max v4.
#
# Follow-up to Max v3 after 500-iter preflight:
#   * history gate input uses history-only s_norm (reliability modulates
#     residual only), avoiding double attenuation of the gate;
#   * prior_logstd raw hinge weight 0.04 (target +0.05, beta 10) to
#     accelerate raw prior logstd convergence.
# All other StageB Max v3 settings (aligned gate_scale=0.5, history
# reliability_mode='prior_logstd', prior_readout caps, StageA-Max ep3 init)
# are inherited unchanged.
_base_ = './TJ4D-R4Det_rssmpretrain_stageB_v6_readout_stageAmax_max_v3_18e.py'

model = dict(
    temporal_fusion=dict(
        prior_occ=dict(
            prior_logstd_calib_weight=0.04,
        ),
    ),
)

work_dir = (
    '/data/lurui/work_dirs/'
    'stageB_v6_readout_stageAmax_max_v4_seed0_gpuTBD_20261225'
)
