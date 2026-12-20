# One-GPU Q integration preflight, fixed before launch on 2026-10-25.
#
# This is NOT an AP experiment. It answers whether the already-verified Q-head
# implementation can be enabled in the full N3/BPTT0 detector training path
# with finite losses/gradients and with the per-class quality score fused before
# top-k/NMS. The run is intentionally capped at 100 iterations and uses only
# GPU4. The corrected-dataflow N3/BPTT0 recipe is the base because the Q-only
# 2e/4e evidence was obtained from that family.
_base_ = './TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0.py'

model = dict(
    # No Q-only freeze: this preflight exercises the complete integration path.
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

data = dict(
    samples_per_gpu=2,
    workers_per_gpu=2,
)

# Iteration-based runner is used only to make the preflight stop cleanly after
# 100 iterations with exit code 0. Optimization otherwise follows the N3/BPTT0
# recipe: AdamW, cumulative_iters=2, deterministic seed 0, pretrained init.
runner = dict(type='IterBasedRunner', max_iters=100, max_epochs=None)
lr_config = dict(
    policy='CosineAnnealing',
    warmup=None,
    warmup_iters=0,
    warmup_ratio=0.1,
    min_lr_ratio=1e-5,
    by_epoch=False,
)
checkpoint_config = dict(interval=100, max_keep_ckpts=1)
log_config = dict(
    interval=10,
    hooks=[
        dict(type='TextLoggerHook'),
        dict(type='TensorboardLoggerHook'),
    ])
# The fixed pretrained detector contains no conv_iou tensors. The Q branch is
# therefore initialized by MMDetection and this run is not a continuation of a
# Q-only checkpoint.
evaluation = None
load_from = 'checkpoints/pretrained_tj4d.pth'
resume_from = None
