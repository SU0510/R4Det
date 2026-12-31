# Detection-head repair only. NOT launched; no AP claim.
# Same immutable GP-MSF armA D_ep16 source as the paired reader experiments.
_base_ = '/data/lurui/work_dirs/gpmsf_formal24e_armA_dense_bptt1_seed0/TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head_no2d_igdr_gpmsf_formal24e_dense_bptt1.py'

# Single training intervention: true aligned 3D IoU instead of XY centerness.
# Classification/regression/direction targets and assignment are unchanged.
model = dict(pts_bbox_head=dict(
    use_iou_branch=True,
    iou_target_type='aligned_iou3d',
    iou_negative_samples=0,
    iou_score_fusion=False,
    iou_score_classes=None))
load_from = '/data/lurui/work_dirs/gpmsf_formal24e_armA_dense_bptt1_seed0/epoch_16.pth'
resume_from = None
