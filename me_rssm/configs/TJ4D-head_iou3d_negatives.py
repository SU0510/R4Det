# Separate coverage ablation, not mixed with the target-only control.
_base_ = './TJ4D-head_iou3d.py'
model = dict(pts_bbox_head=dict(iou_negative_samples=128))
# Enable iou_score_fusion only for evaluation of newly supervised weights.
# Baseline scores vs sqrt fusion must be evaluated on the SAME checkpoint.
