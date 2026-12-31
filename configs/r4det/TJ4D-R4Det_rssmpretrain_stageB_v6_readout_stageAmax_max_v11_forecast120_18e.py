# Stage B Max v11: forecast_occ loss weight 1.8 -> 1.2 (single-variable calibration).
# Gradient audit on v9/v10/v11 (step100/250/500) selected this arm:
#   rssm_all aux/det 53.6% -> 42.5% at step500, det_head 29.19 -> 29.44;
#   prior/history/IGDR/SGCB health preserved.
# StageA-Max ep3 initialization, deterministic seed0, 18 epochs.
_base_ = './TJ4D-R4Det_rssmpretrain_stageB_v6_readout_stageAmax_max_v9_18e.py'

model = dict(
    temporal_fusion=dict(
        forecast_occ=dict(
            enabled=True,
            loss_weight=1.2,
        ),
    ),
)
