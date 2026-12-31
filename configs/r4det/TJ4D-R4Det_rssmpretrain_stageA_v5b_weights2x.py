# Stage A v5b candidate: state-only alignment (v5) with 2x rebalance of
# KL / posterior-occ / proposal-latter weights to counter forecast dominance
# measured at v5 step300. Keeps all other v4 recipe and channel weights intact.
_base_ = './TJ4D-R4Det_rssmpretrain_stageA_v5_state_only.py'

model = dict(
    proposal_layer=dict(loss_weight=0.05),
    temporal_fusion=dict(
        kl_beta_dyn=0.25,
        kl_beta_rep=0.025,
        posterior_occ=dict(
            loss_weight=2.0,
        ),
    ),
)
