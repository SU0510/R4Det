# Stage A v5d-AB-split balance8 + strict prior multi-step rollout supervision.
#
# This reproduces the balance8 model settings on top of v5c (main repo has no
# v5d config chain): forecast 2.5 / posterior 1.85 / prior 0.65 / RCS 4.5,
# use_prev_z=True, prior sample+logstd, separate continuous prior head.
# The only new term is the strict prior rollout occupancy loss:
#   h_{t+1}, z_{t+1} = transition(z_t, h_t), prior_mu(h_{t+1})
#   forecast_head(_forecast_input(h, z)) -> occupancy target
# With seq_len=3 only H2 has a future target inside the window; horizon 3 is
# future-proof for seq_len>=4 and is skipped safely at N=3.
_base_ = './TJ4D-R4Det_rssmpretrain_stageA_v5c_prior_aux.py'

model = dict(
    temporal_fusion=dict(
        forecast_occ=dict(
            loss_weight=2.5,
            use_prev_z=True,
            rollout_horizons=(2, 3),
            rollout_loss_weight=0.25,
        ),
        posterior_occ=dict(
            loss_weight=1.85,
        ),
        prior_occ=dict(
            loss_weight=0.65,
            use_prior_sample=True,
            use_logstd=True,
            separate_continuous_head=True,
            rcs_weight=4.5,
        ),
    ),
)
