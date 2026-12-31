# Stage B v6 readout StageA-Max Max v8.
#
# Direct repairs on top of v7:
#   * IGDR enabled and repaired: bounded residual around RC_BEV, normalized
#     gate input, tiny nonzero residual init so gate_conv gets gradient.
#   * SGCB/DKP repaired: neutral gate init, all-anchor gate sparsity closed
#     (loss_gate_weight=0), scale-normalized NLL with bounded logvar
#     [-2, 2] + weak logvar prior, DKP keypoint center/size safety clamps.
#   * prior_readout consumes channel-RMS-normalized prior evidence so its
#     residual cannot scale-drift with aligned-prior feature norm.
# StageA-Max ep3 initialization, deterministic seed0, 18 epochs.
_base_ = './TJ4D-R4Det_rssmpretrain_stageB_v6_readout_stageAmax_max_v7_18e.py'

work_dir = (
    '/data/lurui/work_dirs/'
    'stageB_v6_readout_stageAmax_max_v8_seed0_gpu6_20261226'
)

model = dict(
    use_igdr=True,
    pts_bbox_head=dict(
        sgcb=dict(
            keypoints='decoded_4corners_4mids',
            loss_gate_weight=0.0,
            loss_nll_weight=0.05,
            logvar_min=-2.0,
            logvar_max=2.0,
            logvar_reg=0.01,
            gate_init_bias=0.0,
        ),
        prior_readout=dict(
            input_norm='channel_rms',
        ),
    ),
)
