# Stage A v3 candidate: global-grid normalisation for posterior vel/z/rcs
# masked L1 (2026-12-18).  Single-variable fix vs v2_nofree:
#   - v2 `_masked_l1` divided by mask.sum() (occupied cells only, ~0.9% of
#     BEV), amplifying the per-cell gradient ~1/occ_frac (~109x) vs the
#     global-grid occupancy BCE.  On the v2 ep1 checkpoint this made
#     posterior_occ_head the dominant RSSM gradient (0.722 vs forecast 0.123;
#     5.87x) even with vel/z/rcs weights at 0.05; an occ-only probe showed
#     vel/z/rcs (not occ BCE) caused almost all of that gradient.
#   - v3 divides the masked L1 terms by the total BEV element count
#     (`masked_l1_norm='global'`); contribution is still restricted to
#     occupied cells by `mask`, but the gradient density no longer scales
#     with 1/occ_frac.  Initial channel weights 0.75 are calibrated from the
#     v2 ep1 probe (global weight w gives ~0.1266*w shared-RSSM L1 gradient
#     vs forecast 0.123; target post_recon ~0.8-1.0x forecast) and must be
#     re-verified by the 8-batch gradient probe + short fresh-init check.
#   - forecast weight 2.0, KL no-free balanced dyn/rep, and all data/protocol
#     fields inherit v2_nofree unchanged (do not add a second variable).
_base_ = './TJ4D-R4Det_rssmpretrain_stageA_v2_nofree.py'

model = dict(
    # props_latter (FRPN BEV-mask supervision) fingerprint calibrated on the
    # v2 ep1 checkpoint: at loss_weight 0.1 its shared-RSSM gradient was
    # 0.871x forecast.  Half it to 0.05 to bring the auxiliary term toward
    # the target 0.3-0.5x forecast (re-probe after change).
    proposal_layer=dict(loss_weight=0.05),
    temporal_fusion=dict(
        posterior_occ=dict(
            masked_l1_norm='global',
            vel_weight=0.75,
            z_weight=0.75,
            rcs_weight=0.75,
        ),
    ),
)
