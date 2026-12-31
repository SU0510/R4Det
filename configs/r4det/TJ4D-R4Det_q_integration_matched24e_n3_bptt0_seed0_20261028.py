# Matched full-detector Q integration run on the corrected-dataflow
# N3/BPTT0 baseline.  Frozen before launch on 2026-10-28.
#
# Single intended research change versus the seed-0 matched baseline:
#   * enable the per-class 48-channel quality branch;
#   * supervise it with exact same-class decoded rotated-3D IoU;
#   * fuse Q into the pre-topK/NMS score for Car/Truck only.
# Everything else (N3 frames, BPTT0, ConcatConv, losses other than the Q
# auxiliary loss, optimizer, batch, seed, 24e cosine schedule and eval) is
# inherited from the matched baseline.
#
# This is a fresh full-detector run from pretrained_tj4d.pth.  It is not a
# continuation of the fixed-producer Q-only screen and not the 100-iteration
# wiring preflight.

_base_ = './TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0.py'

model = dict(
    quality_head_only=False,
    dense_head_only=False,
    pts_bbox_head=dict(
        use_iou_branch=True,
        iou_target_type='aligned_iou3d',
        iou_per_class=True,
        iou_negative_samples=32,
        iou_geometry_samples=2048,
        iou_score_fusion=True,
        iou_score_classes=[2, 3],  # Car, Truck
    ))

# Keep the matched baseline cadence so ep18 can be evaluated Q-off/Q-on at the
# same checkpoint without result-dependent checkpoint selection.
checkpoint_config = dict(interval=2)
