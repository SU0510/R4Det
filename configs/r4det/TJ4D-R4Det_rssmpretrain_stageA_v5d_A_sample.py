# Stage A v5d-A: v5c + sample prior latent (mu_p + sigma_p * eps) for prior_occ.
# Goal: mirror posterior_occ path and let raw-radar prior reconstruction reach
# prior_logstd through reparameterized sampling. Only this flag differs from v5c.
_base_ = './TJ4D-R4Det_rssmpretrain_stageA_v5c_prior_aux.py'

model = dict(
    temporal_fusion=dict(
        prior_occ=dict(
            use_prior_sample=True,
        ),
    ),
)
