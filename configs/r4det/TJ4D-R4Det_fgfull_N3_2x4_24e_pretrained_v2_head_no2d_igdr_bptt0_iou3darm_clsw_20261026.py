# N3 BPTT0 baseline + additive decoded rotated-3D IoU loss, class-conditional.
#
# Geometry-repair arm 6 (A6a): Arm1's loss pushed Car@0.5 +5.3 and Truck@0.5
# +1.4-2.4 but cost Cyclist@0.25 -5.8 to -7.1 on both recording windows, so the
# Overall reading was flat (+0.70 ep12-16 / -0.08 ep12-18).  Cylist/strict was
# unchanged while loose collapsed: the damage is boxes leaving the 0.25 band,
# not high-score boxes degrading.  Cyclist and Pedestrian are scored at IoU
# 0.25, so a 0.5-targeted geometric push spends capacity where it cannot pay.
#
# Single intended variable relative to the Arm1 config: the per-class IoU
# multiplier, class order ('Pedestrian', 'Cyclist', 'Car', 'Truck').
# Cyclist is excluded entirely rather than damped, so the arm answers one
# question: is the Car gain still there once the class trade is removed?
# Fallback arm A6b is the same config with Cyclist at 0.2.
#
# Everything else (anchors, assignment, SmoothL1 weight 2.0, schedule, data,
# seed, protocol) is identical to the N3 BPTT0 baseline.  Prereg:
# docs/nearmiss_geometry_arm6_prereg_20261026.md

_base_ = './TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0.py'

model = dict(
    pts_bbox_head=dict(
        loss_bbox3d=dict(
            type='RotatedIoU3DLossLidar',
            loss_weight=1.0,
            class_weights=[1.0, 0.0, 1.0, 1.0]),
    ),
)
