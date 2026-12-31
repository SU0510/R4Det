# Stage B v6 readout StageA-Max Max v9.
#
# Root-cause fixes on top of v8:
#   * SGCB DKP: sample the actual decoded box geometry.  Removed the
#     anchor +-max_delta center/size warp (v8 probe: up to 16% center and
#     87% size positive anchors were silently clamped before sampling).
#   * SGCB logvar: detached-target calibration + fixed-sigma scale-
#     normalized regression; logvar no longer enters the regression NLL,
#     so it cannot collapse toward the clamp boundary (v8 floor 57%).
#   * prior_readout: cell-RMS feature normalization instead of only
#     channel-RMS; removes per-cell norm outliers (v8 input max ~17x,
#     residual/evidence corr .77-.85) while preserving reliability and
#     consistency scalar channels.
#   * history_consumer: per-cell RMS normalization (cell_rms) removes
#     per-cell norm outliers that made the gate*evidence residual depend on
#     hot cells; preserves signed tanh gate (zero-init) with bounded
#     amplitude (v8 probe residual/ref .21-.28 -> cell-rms probe .084).
# StageA-Max ep3 initialization, deterministic seed0, 18 epochs.
_base_ = './TJ4D-R4Det_rssmpretrain_stageB_v6_readout_stageAmax_max_v8_18e.py'

work_dir = (
    '/data/lurui/work_dirs/'
    'stageB_v6_readout_stageAmax_max_v9_seed0_gpu6_20261226'
)

model = dict(
    use_igdr=True,
    pts_bbox_head=dict(
        sgcb=dict(
            keypoints='decoded_4corners_4mids',
            loss_gate_weight=0.0,
            loss_nll_weight=0.05,
            logvar_min=-10.0,
            logvar_max=4.0,
            logvar_reg=0.1,
            gate_init_bias=0.0,
        ),
        prior_readout=dict(
            input_norm='cell_rms',
        ),
    ),
    temporal_fusion=dict(
        history_consumer=dict(
            enabled=True,
            norm='cell_rms',
            gate_activation='tanh',
            checkpoint=True,
            gate_scale=0.5,
            reliability_mode='prior_logstd',
        ),
    ),
)
