# Matched low-learning-rate G after the C0 retention gate (2026-10-22).
#
# This config inherits the completed C0 calibration unchanged:
#   * lr=2e-5, max_epochs=2, cumulative_iters=6;
#   * the same immutable GP-MSF armA dense-BPTT1 seed0 epoch16 checkpoint;
#   * the same dense-head-only producer freeze, data, assignment and eval.
#
# Relative to that C0 arm, this is geometry package G only:
#   1. AlignedAnchor3DRangeGenerator samples the real [C,y,x] 216 x 248 head
#      grid at cell centres x=0.16..68.96, y=-39.52..39.52.
#   2. Encoded SmoothL1 remains active and a differentiable decoded rotated-3D
#      IoU loss is added with an explicit bottom-z contract.
#   3. Anchor sizes, slot count, two rotations and class mapping remain fixed.
#      The legacy-convention probe confirms the source Cyc/Car/Truck xy sizes.
_base_ = './TJ4D-R4Det_dense_head_c0_lowlr_calibration_20261022.py'

model = dict(
    dense_head_only=True,
    pts_bbox_head=dict(
        anchor_generator=dict(
            type='AlignedAnchor3DRangeGenerator',
            x_major=False,
            ranges=[
                [0.0, -39.68, -1.163, 69.12, 39.68, -1.163],  # Ped small
                [0.0, -39.68, -1.163, 69.12, 39.68, -1.163],  # Ped standard
                [0.0, -39.68, -1.163, 69.12, 39.68, -1.163],  # Ped large
                [0.0, -39.68, -1.353, 69.12, 39.68, -1.353],  # Cyc
                [0.0, -39.68, -1.363, 69.12, 39.68, -1.363],  # Car
                [0.0, -39.68, -1.403, 69.12, 39.68, -1.403],  # Truck
            ],
            sizes=[
                [0.50, 0.60, 1.60],    # Ped small (unchanged)
                [0.60, 0.80, 1.69],    # Ped standard (unchanged)
                [0.75, 0.90, 1.80],    # Ped large (unchanged)
                [0.78, 1.77, 1.60],    # Cyc: unchanged, verified legacy xy
                [1.84, 4.56, 1.70],    # Car: unchanged, verified legacy xy
                [2.66, 10.76, 3.47],   # Truck: unchanged, verified legacy xy
            ],
            rotations=[0, 1.57],
            reshape_out=False),
        # Keep encoded SmoothL1 and add a differentiable decoded geometry loss.
        loss_bbox3d=dict(
            type='RotatedIoU3DLoss',
            box_origin='bottom',
            loss_weight=1.0),
    ),
)
