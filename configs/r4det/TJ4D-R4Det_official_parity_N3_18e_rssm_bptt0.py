# Official R4Det main @9418d1 control with the RSSM research variable.
#
# Parity scope:
# - Official detection dataflow, augmentation, evaluator, NMS and eight-anchor
#   head from TJ4D-R4Det_det3d_2x4_12e_official_9418d1.py.
# - Official AdamW 18e recipe and effective batch 12.
# - Only explicit research deltas: MotionAlignedRSSM, N3 temporal input,
#   BPTT0, and PDF/IGDR disabled. Mask-only VLSAM loading is omitted because
#   its only consumer (IGDR) is disabled.
custom_imports = dict(imports=['mmdet3d', 'mmdet3d.kl_hook'])
_base_ = './TJ4D-R4Det_det3d_2x4_12e_official_9418d1.py'

import os


def _official_config():
    from mmcv import Config
    return Config.fromfile(os.path.join(
        os.getcwd(), 'configs', 'r4det',
        'TJ4D-R4Det_det3d_2x4_12e_official_9418d1.py'))


_official = _official_config()


def _detection_pipeline(name):
    steps = []
    for original in _official[name]:
        if original['type'] in ('LoadVLSAMAnnotations', 'gen2DMask'):
            continue
        step = dict(original)
        if step['type'] == 'LoadMyDepthFromFile':
            # Official loader, local hardlink of the same TJ4D depth maps.
            step['depth_base_path'] = (
                '/data/TJ4D/training/depth_npy_predict')
        if step['type'] == 'CustomCollect3D2':
            step['keys'] = [k for k in step['keys'] if k != 'gt_masks']
            step['meta_keys'] = tuple(
                k for k in step['meta_keys'] if k != 'bbox_Mask')
        steps.append(step)
    return steps


train_pipeline = _detection_pipeline('train_pipeline')
test_pipeline = _detection_pipeline('test_pipeline')
eval_pipeline = test_pipeline
del _detection_pipeline
del _official
del _official_config

load_from = '/home/lurui/workspace/R4Det/checkpoints/pretrained_tj4d.pth'
find_unused_parameters = True

model = dict(
    seq_len=3,
    rssm_bptt_steps=0,
    use_backward_projection=False,
    use_igdr=False,
    use_msk2d_supervision=True,
    use_depth_supervision=True,
    use_props_supervision=True,
    pts_voxel_encoder=dict(in_channels=6),
    img_roi_head=dict(
        mask_roi_extractor=None,
        mask_head=None,
    ),
    temporal_fusion=dict(
        _delete_=True,
        type='MotionAlignedRSSMFusion',
        in_channels=256,
        out_channels=256,
        kernel_size=3,
        latent_dim=256,
        hidden_dim=128,
        action_dim=0,
        kl_scale=1.0,
        free_nats=1.0,
        min_std=0.1,
        init_std=0.2,
        align_kernel_size=3,
        align_deform_groups=1,
        align_z_state=True,
        norm_cfg=dict(type='BN', requires_grad=True),
        act_cfg=dict(type='ReLU', inplace=True),
    ),
)

data = dict(
    samples_per_gpu=2,
    workers_per_gpu=2,
    train=dict(dataset=dict(
        seq_len=3,
        pipeline=train_pipeline,
    )),
    val=dict(
        seq_len=3,
        pipeline=test_pipeline,
    ),
    test=dict(
        seq_len=3,
        pipeline=test_pipeline,
    ),
)

checkpoint_config = dict(interval=2)
optimizer_config = dict(
    _delete_=True,
    type='GradientCumulativeOptimizerHook',
    cumulative_iters=2,
    grad_clip=dict(max_norm=35, norm_type=2),
)

custom_hooks = [
    dict(
        type='KLScaleSchedulerHook',
        start_epoch=0,
        end_epoch=8,
        start_value=0.0,
        end_value=1.0,
    ),
]
