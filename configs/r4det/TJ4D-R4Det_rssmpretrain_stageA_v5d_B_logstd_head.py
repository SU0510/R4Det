# Stage A v5d-B: v5c + feed prior_logstd into prior_occ_head input.
# Head input becomes cat([h_t, mu_p, logstd_p]); raw-radar prior reconstruction
# gets a direct path to prior_logstd. Only this flag differs from v5c.
_base_ = './TJ4D-R4Det_rssmpretrain_stageA_v5c_prior_aux.py'

model = dict(
    temporal_fusion=dict(
        prior_occ=dict(
            use_logstd=True,
        ),
    ),
)
