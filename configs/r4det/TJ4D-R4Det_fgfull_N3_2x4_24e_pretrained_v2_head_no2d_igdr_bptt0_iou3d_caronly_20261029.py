# Geometry arm A11: Car-only additive differentiable rotated-3D IoU loss.
#
# Single intended variable versus the matched N3/BPTT0 baseline:
#   loss_bbox3d.class_weights = [0, 0, 1, 0]
# Class order is ('Pedestrian', 'Cyclist', 'Car', 'Truck'), so only Car
# positive anchors receive IoU-loss gradients.
#
# Anchors, assignment, SmoothL1, data, schedule, seed and protocol remain
# identical to the matched baseline.  This arm tests whether the repeated
# Car@0.5 signal survives once every protected/other class is removed from the
# IoU loss.  Prereg:
# docs/nearmiss_geometry_arm11_caronly_prereg_20261029.md

_base_ = './TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0.py'

model = dict(
    pts_bbox_head=dict(
        loss_bbox3d=dict(
            type='RotatedIoU3DLossLidar',
            loss_weight=1.0,
            class_weights=[0.0, 0.0, 1.0, 0.0],
        ),
    ),
)
