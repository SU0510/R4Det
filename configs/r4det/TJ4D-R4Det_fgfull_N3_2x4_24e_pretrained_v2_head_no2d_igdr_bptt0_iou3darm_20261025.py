# N3 BPTT0 baseline + additive differentiable decoded rotated-3D IoU loss.
#
# Geometry-repair arm 1 (near-miss band conversion).  Single intended variable
# relative to TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0:
# the added loss_bbox3d term.  Anchors, assignment, SmoothL1 (weight 2.0),
# schedule, data, seed and protocol are untouched.  Rationale and oracle
# evidence: docs/nearmiss_geometry_arm1_prereg_20261025.md.
#
# The lidar-convention wrapper negates yaw before mmcv's diff_iou_rotated_3d;
# without that fix the kernel optimises the wrong geometry (validated against
# the evaluator's d3_box_overlap; see rotated_iou_loss_lidar.py header).

_base_ = './TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0.py'

model = dict(
    pts_bbox_head=dict(
        loss_bbox3d=dict(
            type='RotatedIoU3DLossLidar',
            loss_weight=1.0),
    ),
)
