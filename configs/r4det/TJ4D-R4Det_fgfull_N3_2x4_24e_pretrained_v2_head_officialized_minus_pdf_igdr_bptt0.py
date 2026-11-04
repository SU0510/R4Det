# Officialized feature/supervision stack on the corrected N3/BPTT0 mainline.
#
# Goal: keep the shared SGDet3D/R4Det components that the current mainline
# previously omitted, while explicitly excluding R4Det's own PDF and IGDR
# modules.
#
# Enabled relative to the current no2d_igdr mainline:
#   - GDC: depth_net.use_radar_depth=True.
#   - SRP: use_sa_radarnet=True and the six-channel radar-point contract.
#   - explicit 2D RPN.
#   - explicit 2D RoI bbox supervision.
#   - full inherited depth family: probability, absolute, dense/SAM2 and
#     foreground-relative objectives.
#   - inherited FRPN/BEV proposal and range-view foreground supervision.
#   - the initial R4Det Anchor3DHead: four anchor sizes / eight anchors, no
#     Pedestrian multi-anchor mapping, direction ignore list, IoU branch or
#     shared stem.
#
# Explicitly excluded:
#   - PDF / LACA / BackwardProjection: use_backward_projection=False.
#   - IGDR: use_igdr=False. The 2D RoI mask head and VLSAM-mask pipeline are
#     also disabled because that auxiliary prediction is not consumed by the
#     detector once IGDR is off.
#
# The temporal model, optimizer, schedule and data protocol remain those of the
# current N3/BPTT0 mainline except for the explicit head rollback.
_base_ = './TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head.py'

from mmcv import Config as _Config

_pipeline_source = (
    '/home/lurui/source/r4det_officialized_bundle_20261104/'
    'configs/r4det/TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head.py')
_pipeline_cfg = _Config.fromfile(_pipeline_source)
_train_pipeline = []
for _step in _pipeline_cfg.data.train.dataset.pipeline:
    if _step['type'] == 'LoadVLSAMAnnotations':
        continue
    _step = dict(_step)
    if _step['type'] == 'CustomCollect3D2':
        _step['keys'] = [
            key for key in _step['keys'] if key != 'gt_masks']
    _train_pipeline.append(_step)

load_from = '/home/lurui/workspace/R4Det/checkpoints/pretrained_tj4d.pth'
find_unused_parameters = True

model = dict(
    seq_len=3,
    rssm_bptt_steps=0,
    use_backward_projection=False,
    use_igdr=False,
    use_sa_radarnet=True,
    use_depth_supervision=True,
    use_props_supervision=True,
    use_msk2d_supervision=True,
    pts_voxel_encoder=dict(
        in_channels=6,
    ),
    depth_net=dict(
        use_radar_depth=True,
        # Match the repository's official 3D detection-stage depth recipe.
        loss_prob_weight=0.1,
        loss_abs_weight=0.01,
        loss_sam2_weight=0.02,
        # relative_loss_weight=0.04 is inherited from the current mainline.
    ),
    img_roi_head=dict(
        mask_roi_extractor=None,
        mask_head=None,
    ),
    pts_bbox_head=dict(
        anchor_class_mapping=None,
        ignore_dir_classes=[],
        use_iou_branch=False,
        anchor_generator=dict(
            _delete_=True,
            type='Anchor3DRangeGenerator',
            ranges=[
                [0, -40.0, -1.163, 70.4, 40.0, -1.163],
                [0, -40.0, -1.353, 70.4, 40.0, -1.353],
                [0, -40.0, -1.363, 70.4, 40.0, -1.363],
                [0, -40.0, -1.403, 70.4, 40.0, -1.403],
            ],
            sizes=[
                [0.6, 0.8, 1.69],
                [0.78, 1.77, 1.60],
                [1.84, 4.56, 1.70],
                [2.66, 10.76, 3.47],
            ],
            rotations=[0, 1.57],
            reshape_out=False,
        ),
    ),
    train_cfg=dict(
        pts=dict(
            assigner=[
                dict(
                    type='MaxIoUAssigner',
                    iou_calculator=dict(type='BboxOverlapsNearest3D'),
                    pos_iou_thr=0.35,
                    neg_iou_thr=0.2,
                    min_pos_iou=0.2,
                    ignore_iof_thr=-1,
                ),
                dict(
                    type='MaxIoUAssigner',
                    iou_calculator=dict(type='BboxOverlapsNearest3D'),
                    pos_iou_thr=0.35,
                    neg_iou_thr=0.2,
                    min_pos_iou=0.2,
                    ignore_iof_thr=-1,
                ),
                dict(
                    type='MaxIoUAssigner',
                    iou_calculator=dict(type='BboxOverlapsNearest3D'),
                    pos_iou_thr=0.5,
                    neg_iou_thr=0.35,
                    min_pos_iou=0.35,
                    ignore_iof_thr=-1,
                ),
                dict(
                    type='MaxIoUAssigner',
                    iou_calculator=dict(type='BboxOverlapsNearest3D'),
                    pos_iou_thr=0.5,
                    neg_iou_thr=0.35,
                    min_pos_iou=0.35,
                    ignore_iof_thr=-1,
                ),
            ],
        ),
    ),
)

data = dict(
    # Match the matched mainline control recipe.
    workers_per_gpu=2,
    train=dict(dataset=dict(seq_len=3, pipeline=_train_pipeline)),
    val=dict(seq_len=3),
    test=dict(seq_len=3),
)

checkpoint_config = dict(interval=2)
