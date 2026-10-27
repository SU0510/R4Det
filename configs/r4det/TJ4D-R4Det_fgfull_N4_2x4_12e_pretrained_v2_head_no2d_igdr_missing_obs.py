# MissingObsPredictiveRSSMFusion: DP-0 with the observation actually
# removed on dropped samples.
#
# Base: TJ4D-R4Det_fgfull_N4_2x4_12e_pretrained_v2_head_no2d_igdr_drop_pred.py
#   (same p=0.25, balanced KL 1.0/0.1, free bits 0.5, innovation loss)
#
# Preregistration: docs/missing_obs_prereg_20261026.md
#
# Single structural delta vs DP-0 (section 160): the fusion output is
#   DP-0     : output = output_proj(z) + feat          (feat survives a drop)
#   this arm : output = output_proj(z_p) + prev_feat   (dropped samples only)
# with prev_feat the previous frame's pre-fusion BEV, detached. DP-0's
# diagnostics showed the old drop only removed the residual correction, so
# the model could satisfy the task by shrinking it (kl_raw below the floor,
# latent static component inflated 4.8x). Here the current observation
# cannot carry a dropped sample: the only trainable route to the output is
# the prior, and the base is stale, so the residual must carry the change.
#
# Everything else (12e cosine, no KLScaleSchedulerHook, checkpoint every
# epoch, 1 dataloader worker, bs2 x GA2 single card) is inherited verbatim.

import me_rssm  # noqa: E402,F401  (registers MissingObsPredictiveRSSMFusion)

_base_ = './TJ4D-R4Det_fgfull_N4_2x4_12e_pretrained_v2_head_no2d_igdr_drop_pred.py'

model = dict(
    temporal_fusion=dict(
        type='MissingObsPredictiveRSSMFusion',
        missing_base='prev',
    ),
)
