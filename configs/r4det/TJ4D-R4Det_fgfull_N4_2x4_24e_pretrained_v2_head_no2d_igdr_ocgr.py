# ---------------------------------------------------------------------------
# OCGR v1 pre-registered candidate: dense candidate-conditioned geometry
# refinement. Base is the current no2d_igdr FG-FULL recipe; only the new
# Anchor3DHead refinement branch is enabled.
#
# The branch is identity-safe: its last 1x1 is zero initialized, it touches
# only bbox-code dims [dz, dw, dl, dh, dyaw] = [2, 3, 4, 5, 6], and the first
# validation version detaches the coarse bbox condition and BEV feature so the
# baseline detector remains a protected reference path.
# ---------------------------------------------------------------------------

_base_ = './TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head_no2d_igdr.py'

model = dict(
    pts_bbox_head=dict(
        ocgr_refine=True,
        ocgr_channels=64,
        ocgr_dims=(2, 3, 4, 5, 6),
        ocgr_residual_scale=(0.5, 0.5, 0.5, 0.5, 0.5),
        ocgr_detach_condition=True,
        ocgr_detach_features=True,
    ),
)
