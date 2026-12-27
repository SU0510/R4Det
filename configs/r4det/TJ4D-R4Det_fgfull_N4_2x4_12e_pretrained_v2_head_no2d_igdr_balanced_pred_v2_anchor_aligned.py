# Corrected anchor-grid companion for the balanced-pred v2 screen.
#
# The already-trained v2 arm used 70.4 m / 80.0 m anchor endpoints while the
# actual BEV tensor is 216 x 248 cells over 69.12 m / 79.36 m. That legacy
# generator places the 216 x endpoints from 70.4 / 215 = 0.32744 m spacing
# (and analogously on y), so anchors drift from feature cells by up to ~1.44 m.
# Keep the v2 config immutable as an experiment record; use this derived config
# for any future run that needs a grid-aligned head.
_base_ = './TJ4D-R4Det_fgfull_N4_2x4_12e_pretrained_v2_head_no2d_igdr_balanced_pred_v2.py'

# Exact model extent. AlignedAnchor3DRangeGenerator places centers at cell
# centers: x = 0.16 ... 68.96 and y = -39.52 ... 39.52, matching 216 x 248.
# R4Det transposes the fused BEV back to [y=248, x=216] immediately before
# Anchor3DHead (the [x, y] layout is only used inside FRPN/RSSM).  Therefore
# the head must use the normal MMDetection3D [H=y, W=x] anchor convention;
# x_major=True would silently swap the x/y centre axes while preserving the
# tensor shape.
#
# This config changes the anchor grid, not the evaluation contract.  TJ4D's
# prediction filter historically used [0, -40, -3, 70.4, 40, 0]; changing it
# to the model extent changes which predicted centres enter AP.  Keep that
# filter fixed so a future C0/aligned comparison isolates the anchor grid.
# Corrected G and its C0 must also run from the same post-fix source snapshot,
# including producer, fusion, head, loss, and evaluation code; a frozen producer
# does not guarantee equivalence across different source revisions.
model_extent = [0, -39.68, -4, 69.12, 39.68, 2]

model = dict(
    pts_bbox_head=dict(
        anchor_generator=dict(
            type='AlignedAnchor3DRangeGenerator',
            x_major=False,
            ranges=[
                [0, -39.68, -1.163, 69.12, 39.68, -1.163],  # Ped small
                [0, -39.68, -1.163, 69.12, 39.68, -1.163],  # Ped standard
                [0, -39.68, -1.163, 69.12, 39.68, -1.163],  # Ped large
                [0, -39.68, -1.353, 69.12, 39.68, -1.353],  # Cyc
                [0, -39.68, -1.363, 69.12, 39.68, -1.363],  # Car
                [0, -39.68, -1.403, 69.12, 39.68, -1.403],  # Truck
            ],
        ),
    ),
)

evaluation_pcd_limit_range = [0, -40, -3, 70.4, 40, 0]
data = dict(
    val=dict(pcd_limit_range=evaluation_pcd_limit_range),
    test=dict(pcd_limit_range=evaluation_pcd_limit_range),
)
