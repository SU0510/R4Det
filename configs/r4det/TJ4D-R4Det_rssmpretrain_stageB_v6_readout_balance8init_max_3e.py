# Stage B v6 readout Max calibration config (3 epochs).
#
# Keeps the StageB v6 loss weights unchanged for now; detection-loss-based
# calibration is planned separately.  Inherits balance8 StageA initialization
# and the StageA-matched use_prev_z / separate_continuous_head flags.
# Max changes live in shared code:
#   * current-frame invalid-history aux-loss masking (R4Det/RSSM);
#   * per-channel prior_logstd reliability modulation in SGCB prior evidence;
#   * aligned_prior_gate active in sgcb_readout mode (no dead gate);
#   * history gate scale reduced to 0.5 to reduce late saturation risk.
_base_ = './TJ4D-R4Det_rssmpretrain_stageB_v6_readout_balance8init_3e.py'

model = dict(
    temporal_fusion=dict(
        history_consumer=dict(
            gate_scale=0.5,
        ),
    ),
)

load_from = '/data/lurui/work_dirs/predpretrain_stageA_v5d_AB_split_balance8_seed0_gpu5_20261223/epoch_3.pth'
work_dir = '/data/lurui/work_dirs/stageB_v6_readout_balance8init_max_seed0_gpu5_20261224'
