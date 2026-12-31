# Stage A v5c candidate: v5b state-only rebalanced pretrain + leak-free
# prior occupancy/velocity auxiliary supervision. The prior head reads
# (h_t, mu_p) from the state-only history path only; targets are loss-only.
_base_ = './TJ4D-R4Det_rssmpretrain_stageA_v5b_weights2x.py'

model = dict(
    temporal_fusion=dict(
        prior_occ=dict(
            loss_weight=0.5,
            occ_weight=0.7,
            vel_weight=1.8,
            z_weight=2.6,
            rcs_weight=1.5,
            fg_alpha=5.0,
            vel_scale=20.0,
            rcs_scale=15.0,
            masked_l1_norm='global',
            head_hidden_dim=64,
        ),
    ),
)
