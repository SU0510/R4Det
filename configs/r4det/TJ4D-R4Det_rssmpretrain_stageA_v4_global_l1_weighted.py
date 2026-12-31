# Stage A v4: evidence-based RSSM predictive-pretrain loss balance.
# Base: v3 global_l1 (global masked-L1, forecast 2.0, KL no-free balanced,
# props_latter 0.05, posterior block loss_weight 1.0).
#
# Evidence used for this revision (2026-12-18):
#   * v3 ep1/ep2 8-batch gradient-channel probes: by ep2 the long-run shares
#     vs forecast were occ 0.62, vel 0.18, z 0.10, rcs 0.13 (post total 0.71),
#     KL 0.16, props_latter 0.85.  props_latter had drifted from 0.73 (ep1)
#     to 0.85 (ep2); occ also drifted up, while rcs/z/KL drifted down.
#   * v4 fresh baseline 500-step control repeats: weights change both the
#     trajectory and decay curves (no fixed per-loss decay constant), so
#     weights are calibrated against the ep2 state then re-probed fresh.
#   * Separate occ_weight added in rssm_fusion.py (default 1.0) so occ can be
#     lowered independently of vel/z/rcs.
#
# Changes vs v3:
#   - props_latter loss_weight 0.05 -> 0.025 (target ~0.3-0.5x forecast).
#   - posterior occ channel weight 1.0 -> 0.7; vel 0.75 -> 1.8;
#     z 0.75 -> 2.6; rcs 0.75 -> 1.5.
#   - KL beta_dyn/rep 0.10/0.01 -> 0.125/0.0125 to arrest the ep1->ep2
#     KL/prior gradient share decline (ep2 KL share 0.165).
_base_ = './TJ4D-R4Det_rssmpretrain_stageA_v3_global_l1.py'

model = dict(
    proposal_layer=dict(loss_weight=0.025),
    temporal_fusion=dict(
        kl_beta_dyn=0.125,
        kl_beta_rep=0.0125,
        posterior_occ=dict(
            occ_weight=0.7,
            vel_weight=1.8,
            z_weight=2.6,
            rcs_weight=1.5,
        ),
    ),
)
