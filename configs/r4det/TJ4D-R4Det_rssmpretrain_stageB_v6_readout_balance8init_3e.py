# Stage B v6 readout with Stage A v5d-AB-split balance8 initialization.
#
# balance8 Stage A uses two temporal_fusion arch flags that differ from the
# v5d-AB (non-split) initialization the v6 config was written for:
#   * forecast_occ.use_prev_z=True  -> occ_pred_head input is 512ch (h,z)
#   * prior_occ.separate_continuous_head=True -> prior_occ_cont_head exists
# Stage B must match those flags or the Stage A checkpoint cannot be loaded.
# Everything else (loss weights, KL betas, history/aligned-prior consumers,
# prior_readout) is kept identical to the v6 readout config.
_base_ = './TJ4D-R4Det_rssmpretrain_stageB_v6_readout_3e.py'

model = dict(
    temporal_fusion=dict(
        forecast_occ=dict(
            use_prev_z=True,
        ),
        prior_occ=dict(
            separate_continuous_head=True,
        ),
    ),
)

load_from = '/data/lurui/work_dirs/predpretrain_stageA_v5d_AB_split_balance8_seed0_gpu5_20261223/epoch_3.pth'
work_dir = '/data/lurui/work_dirs/stageB_v6_readout_balance8init_seed0_gpu7_20261224'
