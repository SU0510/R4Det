# Stage A v5d-AB: combine v5d-A (sample prior latent for prior_occ) and
# v5d-B (feed prior_logstd into prior_occ_head input). Same v5c loss weights:
# A and B individually calibrated with these weights; no new loss term is
# added, so keep prior_occ.loss_weight=0.5 and v5c channel/KL weights intact.
_base_ = './TJ4D-R4Det_rssmpretrain_stageA_v5c_prior_aux.py'

model = dict(
    temporal_fusion=dict(
        prior_occ=dict(
            use_prior_sample=True,
            use_logstd=True,
        ),
    ),
)
