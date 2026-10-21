# Legacy-convention geometry repair package G for the dense head (2026-10-21).
#
# This supersedes ..._g_geomfix_20261020.py.  That file swapped Cyc/Car/Truck
# local xy sizes after a probe accidentally used the new Box3DMode branch;
# training actually enables training_old_version before importing box
# structures, under which the source sizes already match GT tensor order.
#
# Matched against ..._dense_head_c0_control_20261020.py:
#   * same immutable GP-MSF armA dense-BPTT1 seed0 epoch16 source;
#   * same frozen producers and head-only optimization budget;
#   * same slot count, two rotations, class mapping and assignment.
#
# Research variables in this G:
#   1. AlignedAnchor3DRangeGenerator samples the real 216 x 248 head cells at
#      x=0.16..68.96, y=-39.52..39.52.  The head feature layout is [C,y,x], so
#      x_major stays False.  Do not reuse the old checkpoint decode grid.
#   2. Encoded SmoothL1 remains active and a differentiable decoded rotated-3D
#      IoU loss is added.  Its z contract is explicitly bottom-centre; the loss
#      converts z_center = z_bottom + h/2 before the MMCV differentiable kernel.
#   3. Anchor sizes are intentionally unchanged from C0: the legacy-convention
#      probe shows source abs(log xy residual) medians of [0.118,0.064],
#      [0.046,0.057] and [0.110,0.293] for Cyc/Car/Truck, while swapping
#      xy raises them to [0.851,0.830], [0.913,0.899] and [1.392,1.326].
_base_ = '/data/lurui/work_dirs/gpmsf_formal24e_armA_dense_bptt1_seed0/TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head_no2d_igdr_gpmsf_formal24e_dense_bptt1.py'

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

lr = 0.00015
max_epochs = 4
optimizer = dict(type='AdamW', lr=lr, betas=(0.95, 0.99),
                 weight_decay=0.01)
optimizer_config = dict(
    grad_clip=dict(max_norm=35, norm_type=2),
    type='GradientCumulativeOptimizerHook',
    cumulative_iters=2)
runner = dict(type='EpochBasedRunner', max_epochs=max_epochs)
lr_config = dict(
    policy='CosineAnnealing',
    warmup=None,
    warmup_iters=500,
    warmup_ratio=0.1,
    min_lr_ratio=1e-5)

load_from = '/data/lurui/work_dirs/gpmsf_formal24e_armA_dense_bptt1_seed0/epoch_16.pth'
resume_from = None
checkpoint_config = dict(interval=1)
