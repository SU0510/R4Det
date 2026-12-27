# Stage A v2 candidate: rebalanced RSSM predictive pretrain objective
# (2026-12-17; probe-calibration candidate, NOT yet a full training run).
#
# Changes vs ..._stageA_predictive_2e.py, motivated by ep2 valdiag + grad
# attribution (docs/training_runs_full.md §343/§345):
#   1. posterior_occ masked-L1 gradient dominance: vel/z/rcs channel weights
#      1.0 -> 0.05. Those three channels normalize by occupied cells only
#      (~0.9% of BEV), amplifying per-cell gradient ~100x vs global BCE; in
#      ep2 shared-RSSM gradient was 4.23 (post_recon) vs 0.079 (forecast).
#   2. forecast weight 1.0 -> 2.0: core predictive mechanism gets more share.
#   3. KL balancing (Dreamer-style): L_dyn=KL(sg(q)||p) for prior +
#      L_rep=KL(q||sg(p)) for posterior.  A balancing-only probe at
#      free_nats=1.0 kept prior_mu/prior_logstd gradients unchanged
#      (0.001145/0.000132) because 99.4% of elements stayed clamped.
#      A floor sweep on the same ep2 checkpoint (8-batch grad probe, GPU5)
#      gave at free_nats=0.5: clamped_ratio 0.418, prior_mu grad 0.0436
#      (38x), prior_logstd grad 0.0544 (~410x), KL shared-RSSM share 7.3x
#      forecast at beta_dyn=1.0/kl_scale=1.0.  To bring the KL share to the
#      intended ~0.5-0.8x forecast, scale the KL branch by 0.1:
#      kl_beta_dyn=0.1, kl_beta_rep=0.01, kl_scale=1.0 (equivalent to
#      beta 1.0/0.1 with kl_scale=0.1).  Never go to free_nats 0.1: the
#      historical single-branch 1.0->0.1 arm (§305/§306) collapsed to
#      raw KL 0.03; here floor 0.5 + stop-grad + posterior recon anchor is
#      the tested middle ground, still subject to a short training check.
#   All data/protocol/seed/epoch fields inherit the 3-epoch predictive Stage A.
_base_ = './TJ4D-R4Det_rssmpretrain_stageA_predictive_2e.py'

model = dict(
    temporal_fusion=dict(
        free_nats=0.5,
        kl_scale=1.0,
        kl_beta_dyn=0.1,
        kl_beta_rep=0.01,
        forecast_occ=dict(
            enabled=True,
            loss_weight=2.0,
            fg_alpha=5.0,
            head_hidden_dim=64,
        ),
        posterior_occ=dict(
            enabled=True,
            loss_weight=1.0,
            fg_alpha=5.0,
            head_hidden_dim=64,
            vel_scale=20.0,
            rcs_scale=15.0,
            vel_weight=0.05,
            z_weight=0.05,
            rcs_weight=0.05,
        ),
    ),
)
