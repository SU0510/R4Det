# Stage A v5d-C: v5c + direct prior_logstd calibration toward detached
# posterior_logstd (smooth L1 on constrained logstd). New loss weight is
# calibrated by gradient probe before formal training. Only this term differs.
_base_ = './TJ4D-R4Det_rssmpretrain_stageA_v5c_prior_aux.py'

model = dict(
    temporal_fusion=dict(
        prior_occ=dict(
            prior_std_weight=0.1,
        ),
    ),
)
