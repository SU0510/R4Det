# Stage B v6 readout StageA-Max Max v5.
#
# Root-cause follow-up to Max v4 for prior_logstd calibration:
#   * calibration loss is a strict one-sided upper-tail hinge (zero gradient
#     at/below target, so already-narrow channels are untouched);
#   * calibration logstd is computed from prior_logstd(h_t.detach()) so this
#     auxiliary loss updates only the prior_logstd head, not shared
#     transition/encoder parameters.
# Other Max v4 settings (history gate input s_norm, reliability on residual,
# aligned gate_scale=0.5, prior_readout caps, hinge weight 0.04) unchanged.
_base_ = './TJ4D-R4Det_rssmpretrain_stageB_v6_readout_stageAmax_max_v4_18e.py'

work_dir = (
    '/data/lurui/work_dirs/'
    'stageB_v6_readout_stageAmax_max_v5_seed0_gpuTBD_20261225'
)
