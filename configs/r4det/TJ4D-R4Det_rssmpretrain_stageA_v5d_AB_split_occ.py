# Stage A v5d-AB-split: AB with decoupled occupancy and continuous heads.
# Occupancy keeps the prior_logstd input (AB/B behavior); velocity/z/RCS use
# only [h_t, prior_mu] (A path), so prior_logstd no longer couples into the
# continuous radar channels. Loss weights stay at v5c/AB values initially.
_base_ = './TJ4D-R4Det_rssmpretrain_stageA_v5d_AB_sample_logstd.py'

model = dict(
    temporal_fusion=dict(
        prior_occ=dict(
            separate_continuous_head=True,
        ),
    ),
)
