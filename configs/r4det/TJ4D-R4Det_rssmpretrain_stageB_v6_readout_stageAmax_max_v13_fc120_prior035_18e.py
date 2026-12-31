# Stage B Max v13: v11 forecast_occ=1.2 + prior_occ 0.5 -> 0.35.
# Selected prior-side single-variable calibration on top of v11:
#   rssm_all aux/det 46.2 -> 47.6 -> 48.1% across step100/250/500 (<50 stable);
#   prior_mu 53.5 -> 45.4 -> 39.3%; prior_logstd 339 -> 151 -> 159%;
#   health: prior_std .949 > posterior .918, history active .382, SGCB floor/clip 0.
# StageA-Max ep3 initialization, deterministic seed0, 18 epochs.
_base_ = './TJ4D-R4Det_rssmpretrain_stageB_v6_readout_stageAmax_max_v11_forecast120_18e.py'

model = dict(
    temporal_fusion=dict(
        prior_occ=dict(
            loss_weight=0.35,
        ),
    ),
)
