custom_imports = dict(imports=[
    'mmdet3d', 'mmdet3d.kl_hook', 'me_rssm.sgcb', 'me_rssm.nan_guard'
])
find_unused_parameters = True
dataset_type = 'TJ4DDataset'
data_root = 'data/TJ4D/'
class_names = ['Pedestrian', 'Cyclist', 'Car', 'Truck']
input_modality = dict(use_lidar=True, use_camera=True)
file_client_args = dict(backend='disk')
point_cloud_range = [0, -39.68, -4, 69.12, 39.68, 2]
post_center_range = [-10, -49.68, -9, 79.12, 49.68, 7]
voxel_size = [0.32, 0.32, 6.0]
grid_config = dict(
    xbound=[0, 69.12, 0.32],
    ybound=[-39.68, 39.68, 0.32],
    zbound=[-4, 2, 6.0],
    dbound=[1.0, 73, 1.0])
code_weights = [2.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
code_size = 8
backward_ablation = dict(pv_logits=True, depth_prob=True, cross=3, self=2)
focusradardepth_ablation = dict(foreground_loss_alpha=5.0)
painting_ablation = dict(pv_logits=False, depth_prob=True)
use_box3d_supervision = True
use_depth_supervision = True
use_props_supervision = True
use_msk2d_supervision = True
use_backward_projection = True
use_sa_radarnet = True
use_radar_depth = True
freeze_depths = False
freeze_radars = False
use_grid_mask = False
freeze_images = True
camera_stream = 'LSS'
loss_depth_prob = 0.1
loss_bev_seg = 0.1
loss_range_seg = 0.1
use_inst_supervision = True
img_norm_cfg = dict(
    mean=[103.53, 116.28, 123.675], std=[1.0, 1.0, 1.0], to_rgb=False)
ida_aug_conf = dict(
    resize_lim=(0.4, 0.5),
    final_dim=(480, 640),
    final_dim_test=(480, 640),
    bot_pct_lim=(0.0, 0.0),
    top_pct_lim=(0.0, 0.1),
    rot_lim=(-2.7, 2.7),
    rand_flip=True)
bda_aug_conf = dict(
    rot_range=(-0.3925, 0.3925),
    scale_ratio_range=(0.95, 1.05),
    translation_std=(1.0, 1.0, 0.0),
    flip_dx_ratio=0.0,
    flip_dy_ratio=0.5)
inst_feat_dim = 256
bev_h_ = 216
bev_w_ = 248
img_channels = 256
rad_channels = 384
downsample = 8
num_in_height = 8
_num_layers_cross_ = 3
_num_points_pillr_ = 8
_num_points_cross_ = 8
_num_levels_ = 1
_num_cams_ = 1
_dim_ = 256
_pos_dim_ = 128
_ffn_dim_ = 512
num_3d_proposals = 300
_num_layers_self_ = 2
_num_points_self_ = 8
bev_grid_size = [216, 248, 1]
model = dict(
    type='R4Det',
    mask_save_dir='./work_dirs/my_mask_outputs/',
    bev_h_=216,
    bev_w_=248,
    img_channels=256,
    rad_channels=384,
    num_classes=4,
    num_in_height=8,
    use_depth_supervision=True,
    use_props_supervision=True,
    use_box3d_supervision=True,
    use_backward_projection=True,
    use_sa_radarnet=True,
    use_grid_mask=False,
    freeze_images=True,
    freeze_depths=False,
    freeze_radars=False,
    camera_stream='LSS',
    point_cloud_range=[0, -39.68, -4, 69.12, 39.68, 2],
    grid_config=dict(
        xbound=[0, 69.12, 0.32],
        ybound=[-39.68, 39.68, 0.32],
        zbound=[-4, 2, 6.0],
        dbound=[1.0, 73, 1.0]),
    img_norm_cfg=dict(
        mean=[103.53, 116.28, 123.675], std=[1.0, 1.0, 1.0], to_rgb=False),
    backward_ablation=dict(pv_logits=True, depth_prob=True, cross=3, self=2),
    focusradardepth_ablation=dict(foreground_loss_alpha=5.0),
    painting_ablation=dict(pv_logits=False, depth_prob=True),
    img_rpn_head=dict(
        type='RPNHead',
        in_channels=256,
        feat_channels=256,
        anchor_generator=dict(
            type='AnchorGenerator',
            scales=[8],
            ratios=[0.5, 1.0, 2.0],
            strides=[4, 8, 16, 32, 64]),
        bbox_coder=dict(
            type='DeltaXYWHBBoxCoder',
            target_means=[0.0, 0.0, 0.0, 0.0],
            target_stds=[1.0, 1.0, 1.0, 1.0]),
        loss_cls=dict(
            type='CrossEntropyLoss', use_sigmoid=True, loss_weight=1.0),
        loss_bbox=dict(type='L1Loss', loss_weight=1.0)),
    img_roi_head=dict(
        type='StandardRoIHead',
        bbox_roi_extractor=dict(
            type='SingleRoIExtractor',
            roi_layer=dict(type='RoIAlign', output_size=7, sampling_ratio=0),
            out_channels=256,
            featmap_strides=[4, 8, 16, 32]),
        bbox_head=dict(
            type='Shared2FCBBoxHead',
            in_channels=256,
            fc_out_channels=1024,
            roi_feat_size=7,
            num_classes=4,
            bbox_coder=dict(
                type='DeltaXYWHBBoxCoder',
                target_means=[0.0, 0.0, 0.0, 0.0],
                target_stds=[0.1, 0.1, 0.2, 0.2]),
            reg_class_agnostic=False,
            loss_cls=dict(
                type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0),
            loss_bbox=dict(type='L1Loss', loss_weight=1.0)),
        mask_roi_extractor=dict(
            type='SingleRoIExtractor',
            roi_layer=dict(type='RoIAlign', output_size=14, sampling_ratio=0),
            out_channels=256,
            featmap_strides=[4, 8, 16, 32]),
        mask_head=dict(
            type='FCNMaskHead',
            num_convs=4,
            in_channels=256,
            conv_out_channels=256,
            num_classes=4,
            loss_mask=dict(
                type='CrossEntropyLoss', use_mask=True, loss_weight=1.0))),
    instance_feature_fusion_layer=dict(in_channels=512, out_channels=256),
    img_backbone=dict(
        type='ResNet',
        depth=50,
        num_stages=4,
        out_indices=(0, 1, 2, 3),
        frozen_stages=1,
        norm_cfg=dict(type='BN', requires_grad=False),
        norm_eval=True,
        style='caffe'),
    img_neck=dict(
        type='FPN',
        in_channels=[256, 512, 1024, 2048],
        out_channels=256,
        norm_cfg=dict(type='BN', requires_grad=False),
        num_outs=5),
    img_view_transformer=dict(
        type='ViewTransformerLSS',
        downsample=8,
        grid_config=dict(
            xbound=[0, 69.12, 0.32],
            ybound=[-39.68, 39.68, 0.32],
            zbound=[-4, 2, 6.0],
            dbound=[1.0, 73, 1.0]),
        data_config=dict(
            resize_lim=(0.4, 0.5),
            final_dim=(480, 640),
            final_dim_test=(480, 640),
            bot_pct_lim=(0.0, 0.0),
            top_pct_lim=(0.0, 0.1),
            rot_lim=(-2.7, 2.7),
            rand_flip=True)),
    depth_net=dict(
        type='GeometryDepth_Net',
        use_radar_depth=True,
        use_extra_depth=False,
        data_config=dict(
            resize_lim=(0.4, 0.5),
            final_dim=(480, 640),
            final_dim_test=(480, 640),
            bot_pct_lim=(0.0, 0.0),
            top_pct_lim=(0.0, 0.1),
            rot_lim=(-2.7, 2.7),
            rand_flip=True),
        downsample=8,
        input_channels=1280,
        numC_input=256,
        numC_Trans=256,
        cam_channels=33,
        grid_config=dict(
            xbound=[0, 69.12, 0.32],
            ybound=[-39.68, 39.68, 0.32],
            zbound=[-4, 2, 6.0],
            dbound=[1.0, 73, 1.0]),
        loss_depth_type='kld',
        loss_prob_weight=0.1,
        loss_abs_weight=0.01,
        loss_sam2_weight=0.02,
        foreground_loss_alpha=5.0,
        relative_loss_weight=0.04),
    rangeview_foreground=dict(
        type='MRF3Net',
        input_channel=256,
        output_channel=1,
        base_channel=256,
        mask_thre_train=0.95,
        mask_thre_test=0.7,
        loss_box=0.1,
        loss_seg=0.1),
    pts_voxel_layer=dict(
        max_num_points=10,
        point_cloud_range=[0, -39.68, -4, 69.12, 39.68, 2],
        voxel_size=[0.16, 0.16, 6.0],
        max_voxels=(16000, 40000)),
    pts_voxel_encoder=dict(
        type='RadarPillarFeatureNet',
        in_channels=6,
        feat_channels=[64],
        with_distance=False,
        voxel_size=[0.16, 0.16, 6.0],
        point_cloud_range=[0, -39.68, -4, 69.12, 39.68, 2],
        legacy=False,
        with_velocity_snr_center=True),
    pts_middle_encoder=dict(
        type='PointPillarsScatter', in_channels=64, output_shape=[496, 432]),
    pts_backbone=dict(
        type='SECOND',
        in_channels=64,
        layer_nums=[3, 5, 5],
        layer_strides=[2, 2, 2],
        out_channels=[64, 128, 256]),
    pts_neck=dict(
        type='SECONDFPN',
        in_channels=[64, 128, 256],
        upsample_strides=[1, 2, 4],
        out_channels=[128, 128, 128]),
    RCFusion=dict(
        type='Cross_Modal_Fusion',
        kernel_size=3,
        img_channels=256,
        rad_channels=384,
        out_channels=256),
    proposal_layer=dict(
        type='FRPN',
        in_channels=256,
        scale_factor=1.0,
        mask_thre=0.4,
        topk_rate_test=0.01,
        loss_weight=0.045),
    temporal_fusion=dict(
        type='MotionAlignedRSSMFusion',
        in_channels=256,
        out_channels=256,
        kernel_size=3,
        latent_dim=256,
        hidden_dim=128,
        action_dim=0,
        kl_scale=1.0,
        free_nats=0.0,
        min_std=0.1,
        init_std=0.2,
        align_kernel_size=3,
        align_deform_groups=1,
        align_z_state=True,
        norm_cfg=dict(type='BN', requires_grad=True),
        act_cfg=dict(type='ReLU', inplace=True),
        publish_aligned_states=True,
        future_write=None,
        kl_beta_dyn=0.225,
        kl_beta_rep=0.0225,
        forecast_occ=dict(
            enabled=True,
            loss_weight=1.8,
            fg_alpha=5.0,
            head_hidden_dim=64,
            use_prev_z=False),
        posterior_occ=dict(
            enabled=True,
            loss_weight=0.9,
            fg_alpha=5.0,
            head_hidden_dim=64,
            vel_scale=20.0,
            rcs_scale=15.0,
            occ_weight=0.7,
            vel_weight=1.8,
            z_weight=2.6,
            rcs_weight=1.5,
            masked_l1_norm='global'),
        prior_occ=dict(
            loss_weight=0.5,
            occ_weight=0.7,
            vel_weight=1.8,
            z_weight=2.6,
            rcs_weight=1.5,
            fg_alpha=5.0,
            vel_scale=20.0,
            rcs_scale=15.0,
            masked_l1_norm='global',
            head_hidden_dim=64,
            use_logstd=True,
            use_prior_sample=True,
            separate_continuous_head=False,
            prior_std_weight=0.0,
            checkpoint=True),
        history_consumer=dict(
            enabled=True,
            norm='channel_rms',
            gate_activation='tanh',
            gate_scale=1.0,
            checkpoint=True),
        aligned_prior_consumer=dict(
            enabled=True,
            checkpoint=True,
            mode='sgcb_readout',
            norm='channel_rms',
            consistency_mode='none'),
        align_offset_mode='state_only',
        align_mode='deform'),
    backward_projection=dict(
        type='BackwardProjection',
        bev_h_=216,
        bev_w_=248,
        grid_config=dict(
            xbound=[0, 69.12, 0.32],
            ybound=[-39.68, 39.68, 0.32],
            zbound=[-4, 2, 6.0],
            dbound=[1.0, 73, 1.0]),
        data_config=dict(
            resize_lim=(0.4, 0.5),
            final_dim=(480, 640),
            final_dim_test=(480, 640),
            bot_pct_lim=(0.0, 0.0),
            top_pct_lim=(0.0, 0.1),
            rot_lim=(-2.7, 2.7),
            rand_flip=True),
        in_channels=256,
        out_channels=256,
        point_cloud_range=[0, -39.68, -4, 69.12, 39.68, 2],
        mlp_prior=True,
        embed_dims=256,
        cross_transformer=dict(
            type='PerceptionTransformer_DFA3D',
            rotate_prev_bev=True,
            use_shift=True,
            embed_dims=256,
            num_cams=1,
            encoder=dict(
                type='BEVFormerEncoder_DFA3D',
                num_layers=3,
                pc_range=[0, -39.68, -4, 69.12, 39.68, 2],
                data_config=dict(
                    resize_lim=(0.4, 0.5),
                    final_dim=(480, 640),
                    final_dim_test=(480, 640),
                    bot_pct_lim=(0.0, 0.0),
                    top_pct_lim=(0.0, 0.1),
                    rot_lim=(-2.7, 2.7),
                    rand_flip=True),
                num_points_in_pillar=8,
                return_intermediate=False,
                transformerlayers=dict(
                    type='BEVFormerLayer',
                    attn_cfgs=[
                        dict(
                            type='SpatialCrossAttention_DFA3D',
                            pc_range=[0, -39.68, -4, 69.12, 39.68, 2],
                            num_cams=1,
                            deformable_attention=dict(
                                type='MSDeformableAttention3D_DFA3D',
                                embed_dims=256,
                                num_points=8,
                                num_levels=1),
                            embed_dims=256)
                    ],
                    ffn_cfgs=dict(
                        type='FFN',
                        embed_dims=256,
                        feedforward_channels=512,
                        num_fcs=2,
                        ffn_drop=0.1,
                        act_cfg=dict(type='ReLU', inplace=True)),
                    operation_order=('cross_attn', 'norm', 'ffn', 'norm')))),
        self_transformer=dict(
            type='PerceptionTransformer_DFA3D',
            rotate_prev_bev=True,
            use_shift=True,
            embed_dims=256,
            num_cams=1,
            use_level_embeds=False,
            use_cams_embeds=False,
            encoder=dict(
                type='BEVFormerEncoder_DFA3D',
                num_layers=2,
                pc_range=[0, -39.68, -4, 69.12, 39.68, 2],
                data_config=dict(
                    resize_lim=(0.4, 0.5),
                    final_dim=(480, 640),
                    final_dim_test=(480, 640),
                    bot_pct_lim=(0.0, 0.0),
                    top_pct_lim=(0.0, 0.1),
                    rot_lim=(-2.7, 2.7),
                    rand_flip=True),
                return_intermediate=False,
                transformerlayers=dict(
                    type='BEVFormerLayer',
                    attn_cfgs=[
                        dict(
                            type='DeformSelfAttention',
                            embed_dims=256,
                            num_levels=1,
                            num_points=8)
                    ],
                    ffn_cfgs=dict(
                        type='FFN',
                        embed_dims=256,
                        feedforward_channels=512,
                        num_fcs=2,
                        ffn_drop=0.1,
                        act_cfg=dict(type='ReLU', inplace=True)),
                    operation_order=('self_attn', 'norm', 'ffn', 'norm')))),
        positional_encoding=dict(
            type='LearnedPositionalEncoding',
            num_feats=128,
            row_num_embed=216,
            col_num_embed=248),
        gradient_checkpointing=True),
    pts_bbox_head=dict(
        type='SGCBAnchor3DHead',
        num_classes=4,
        in_channels=256,
        feat_channels=256,
        use_direction_classifier=True,
        dir_offset=0.0,
        dir_limit_offset=1.0,
        anchor_generator=dict(
            type='Anchor3DRangeGenerator',
            ranges=[[0, -40.0, -1.163, 70.4, 40.0, -1.163],
                    [0, -40.0, -1.353, 70.4, 40.0, -1.353],
                    [0, -40.0, -1.363, 70.4, 40.0, -1.363],
                    [0, -40.0, -1.403, 70.4, 40.0, -1.403]],
            sizes=[[0.6, 0.8, 1.69], [0.78, 1.77, 1.6], [1.84, 4.56, 1.7],
                   [2.66, 10.76, 3.47]],
            rotations=[0, 1.57],
            reshape_out=False),
        assigner_per_size=True,
        diff_rad_by_sin=True,
        assign_per_class=True,
        bbox_coder=dict(type='DeltaXYZWLHRBBoxCoder'),
        loss_cls=dict(
            type='FocalLoss',
            use_sigmoid=True,
            gamma=2.0,
            alpha=0.25,
            loss_weight=1.0),
        loss_bbox=dict(
            type='SmoothL1Loss', beta=0.1111111111111111, loss_weight=2.0),
        loss_dir=dict(
            type='CrossEntropyLoss', use_sigmoid=False, loss_weight=0.2),
        sgcb=dict(
            keypoints='decoded_4corners_4mids',
            hidden_dims=256,
            max_delta_trans=2.0,
            max_delta_size=1.0,
            max_delta_yaw=0.5,
            loss_nll_weight=0.05,
            loss_gate_weight=0.01,
            detach_ctx=True,
            sample_chunk_anchors=4096),
        prior_readout=dict(enabled=True, in_channels=258, hidden_dims=64)),
    train_cfg=dict(
        img_rpn=dict(
            assigner=dict(
                type='MaxIoUAssigner',
                pos_iou_thr=0.7,
                neg_iou_thr=0.3,
                min_pos_iou=0.3,
                match_low_quality=True,
                ignore_iof_thr=-1),
            sampler=dict(
                type='RandomSampler',
                num=256,
                pos_fraction=0.5,
                neg_pos_ub=-1,
                add_gt_as_proposals=False),
            allowed_border=-1,
            pos_weight=-1,
            debug=False),
        img_rpn_proposal=dict(
            nms_across_levels=False,
            nms_pre=2000,
            nms_post=1000,
            max_per_img=1000,
            nms=dict(type='nms', iou_threshold=0.7),
            min_bbox_size=0),
        img_rcnn=dict(
            assigner=dict(
                type='MaxIoUAssigner',
                pos_iou_thr=0.5,
                neg_iou_thr=0.5,
                min_pos_iou=0.5,
                match_low_quality=True,
                ignore_iof_thr=-1),
            sampler=dict(
                type='RandomSampler',
                num=512,
                pos_fraction=0.25,
                neg_pos_ub=-1,
                add_gt_as_proposals=True),
            mask_size=28,
            pos_weight=-1,
            debug=False),
        pts=dict(
            assigner=[
                dict(
                    type='MaxIoUAssigner',
                    iou_calculator=dict(type='BboxOverlapsNearest3D'),
                    pos_iou_thr=0.35,
                    neg_iou_thr=0.2,
                    min_pos_iou=0.2,
                    ignore_iof_thr=-1),
                dict(
                    type='MaxIoUAssigner',
                    iou_calculator=dict(type='BboxOverlapsNearest3D'),
                    pos_iou_thr=0.35,
                    neg_iou_thr=0.2,
                    min_pos_iou=0.2,
                    ignore_iof_thr=-1),
                dict(
                    type='MaxIoUAssigner',
                    iou_calculator=dict(type='BboxOverlapsNearest3D'),
                    pos_iou_thr=0.5,
                    neg_iou_thr=0.35,
                    min_pos_iou=0.35,
                    ignore_iof_thr=-1),
                dict(
                    type='MaxIoUAssigner',
                    iou_calculator=dict(type='BboxOverlapsNearest3D'),
                    pos_iou_thr=0.5,
                    neg_iou_thr=0.35,
                    min_pos_iou=0.35,
                    ignore_iof_thr=-1)
            ],
            allowed_border=0,
            pos_weight=-1,
            debug=False)),
    test_cfg=dict(
        img_rpn=dict(
            nms_across_levels=False,
            nms_pre=1000,
            nms_post=1000,
            max_per_img=1000,
            nms=dict(type='nms', iou_threshold=0.7),
            min_bbox_size=0),
        img_rcnn=dict(
            score_thr=0.05,
            nms=dict(type='nms', iou_threshold=0.5),
            max_per_img=100,
            mask_thr_binary=0.5),
        pts=dict(
            use_rotate_nms=True,
            nms_across_levels=False,
            nms_pre=1000,
            nms_post=300,
            max_num=300,
            score_thr=0.0,
            nms_thr=0.5,
            min_bbox_size=0)),
    seq_len=3,
    rssm_bptt_steps=2,
    use_igdr=False,
    use_msk2d_supervision=True,
    meta_info=dict(
        figures_path=
        '/data/lurui/work_dirs/stageB_final_B1_seed0_gpu5_20261219/figures_path',
        project_name='TJ4D-R4Det_arch_B1_state_only_nocons_18e'))
train_pipeline = [
    dict(
        type='LoadPointsFromFile',
        coord_type='LIDAR',
        load_dim=8,
        use_dim=[0, 1, 2, 3, 5]),
    dict(type='LoadImageFromFile', to_float32=True),
    dict(
        type='loadSegmentation',
        data_root='data/TJ4D/',
        dataset='TJ4D',
        seg_type='detectron2'),
    dict(
        type='LoadAnnotations3D',
        with_bbox_3d=True,
        with_label_3d=True,
        with_bbox=True,
        with_label=True),
    dict(
        type='LoadVLSAMAnnotations',
        ann_root_path='/data/yanzexin/TJ4D/annotations/',
        mask_root_path='/data/yanzexin/TJ4D/'),
    dict(
        type='LoadMyDepthFromFile',
        depth_base_path='/data/TJ4D/training/depth_npy_predict'),
    dict(
        type='ImageAug3D2',
        data_aug_conf=dict(
            resize_lim=(0.4, 0.5),
            final_dim=(480, 640),
            final_dim_test=(480, 640),
            bot_pct_lim=(0.0, 0.0),
            top_pct_lim=(0.0, 0.1),
            rot_lim=(-2.7, 2.7),
            rand_flip=True),
        is_train=True),
    dict(type='DownsampleDepthMap', target_shape=(60, 80)),
    dict(
        type='GlobalRotScaleTransFlipAll',
        bda_aug_conf=dict(
            rot_range=(-0.3925, 0.3925),
            scale_ratio_range=(0.95, 1.05),
            translation_std=(1.0, 1.0, 0.0),
            flip_dx_ratio=0.0,
            flip_dy_ratio=0.5),
        is_train=True),
    dict(
        type='PointsRangeFilter',
        point_cloud_range=[0, -39.68, -4, 69.12, 39.68, 2]),
    dict(
        type='ObjectRangeFilter',
        point_cloud_range=[0, -39.68, -4, 69.12, 39.68, 2]),
    dict(type='PointShuffle'),
    dict(
        type='Normalize',
        mean=[103.53, 116.28, 123.675],
        std=[1.0, 1.0, 1.0],
        to_rgb=False),
    dict(type='Pad', size_divisor=32),
    dict(type='CreateDepthFromLiDAR', data_root='data/TJ4D/', dataset='TJ4D'),
    dict(type='CreateDepthFromRaDAR', filter_min=0.0, filter_max=80.0),
    dict(type='gen2DMask', use_seg=False, use_softlabel=False, is_train=True),
    dict(
        type='DefaultFormatBundle3D',
        class_names=['Pedestrian', 'Cyclist', 'Car', 'Truck']),
    dict(
        type='CustomCollect3D2',
        keys=[
            'points', 'img', 'gt_bboxes_3d', 'gt_labels_3d', 'gt_bboxes',
            'gt_labels', 'gt_masks', 'my_gt_depth'
        ],
        meta_keys=('filename', 'ori_shape', 'img_shape', 'lidar2img',
                   'depth2img', 'cam2img', 'pad_shape', 'scale_factor', 'flip',
                   'pcd_horizontal_flip', 'pcd_vertical_flip', 'box_mode_3d',
                   'box_type_3d', 'img_norm_cfg', 'pcd_trans', 'sample_idx',
                   'pcd_scale_factor', 'pcd_rotation', 'pts_filename',
                   'transformation_3d_flow', 'img_aug_matrix',
                   'lidar_aug_matrix', 'lidar2cam', 'gt_depths', 'cam_aware',
                   'bda_rot', 'segmentation', 'depth_comple', 'bbox_Mask',
                   'radar_depth'))
]
test_pipeline = [
    dict(
        type='LoadPointsFromFile',
        coord_type='LIDAR',
        load_dim=8,
        use_dim=[0, 1, 2, 3, 5]),
    dict(type='LoadImageFromFile', to_float32=True),
    dict(
        type='loadSegmentation',
        data_root='data/TJ4D/',
        dataset='TJ4D',
        seg_type='detectron2'),
    dict(
        type='LoadAnnotations3D',
        with_bbox_3d=True,
        with_label_3d=True,
        with_bbox=True,
        with_label=True),
    dict(
        type='ImageAug3D2',
        data_aug_conf=dict(
            resize_lim=(0.4, 0.5),
            final_dim=(480, 640),
            final_dim_test=(480, 640),
            bot_pct_lim=(0.0, 0.0),
            top_pct_lim=(0.0, 0.1),
            rot_lim=(-2.7, 2.7),
            rand_flip=True),
        is_train=False),
    dict(
        type='GlobalRotScaleTransFlipAll',
        bda_aug_conf=dict(
            rot_range=(-0.3925, 0.3925),
            scale_ratio_range=(0.95, 1.05),
            translation_std=(1.0, 1.0, 0.0),
            flip_dx_ratio=0.0,
            flip_dy_ratio=0.5),
        is_train=False),
    dict(
        type='PointsRangeFilter',
        point_cloud_range=[0, -39.68, -4, 69.12, 39.68, 2]),
    dict(
        type='Normalize',
        mean=[103.53, 116.28, 123.675],
        std=[1.0, 1.0, 1.0],
        to_rgb=False),
    dict(type='Pad', size_divisor=32),
    dict(type='CreateDepthFromRaDAR', filter_min=0.0, filter_max=80.0),
    dict(type='gen2DMask', use_seg=False, use_softlabel=False, is_train=False),
    dict(
        type='DefaultFormatBundle3D',
        class_names=['Pedestrian', 'Cyclist', 'Car', 'Truck'],
        with_label=False),
    dict(
        type='CustomCollect3D2',
        keys=[
            'points', 'img', 'gt_bboxes_3d', 'gt_labels_3d', 'gt_bboxes',
            'gt_labels'
        ],
        meta_keys=('filename', 'ori_shape', 'img_shape', 'lidar2img',
                   'depth2img', 'cam2img', 'pad_shape', 'scale_factor', 'flip',
                   'pcd_horizontal_flip', 'pcd_vertical_flip', 'box_mode_3d',
                   'box_type_3d', 'img_norm_cfg', 'pcd_trans', 'sample_idx',
                   'pcd_scale_factor', 'pcd_rotation', 'pts_filename',
                   'transformation_3d_flow', 'img_aug_matrix',
                   'lidar_aug_matrix', 'lidar2cam', 'gt_depths', 'cam_aware',
                   'bda_rot', 'segmentation', 'depth_comple', 'bbox_Mask',
                   'radar_depth'))
]
eval_pipeline = [
    dict(
        type='LoadPointsFromFile',
        coord_type='LIDAR',
        load_dim=8,
        use_dim=[0, 1, 2, 3, 5]),
    dict(type='LoadImageFromFile', to_float32=True),
    dict(
        type='loadSegmentation',
        data_root='data/TJ4D/',
        dataset='TJ4D',
        seg_type='detectron2'),
    dict(
        type='LoadAnnotations3D',
        with_bbox_3d=True,
        with_label_3d=True,
        with_bbox=True,
        with_label=True),
    dict(
        type='ImageAug3D2',
        data_aug_conf=dict(
            resize_lim=(0.4, 0.5),
            final_dim=(480, 640),
            final_dim_test=(480, 640),
            bot_pct_lim=(0.0, 0.0),
            top_pct_lim=(0.0, 0.1),
            rot_lim=(-2.7, 2.7),
            rand_flip=True),
        is_train=False),
    dict(
        type='GlobalRotScaleTransFlipAll',
        bda_aug_conf=dict(
            rot_range=(-0.3925, 0.3925),
            scale_ratio_range=(0.95, 1.05),
            translation_std=(1.0, 1.0, 0.0),
            flip_dx_ratio=0.0,
            flip_dy_ratio=0.5),
        is_train=False),
    dict(
        type='PointsRangeFilter',
        point_cloud_range=[0, -39.68, -4, 69.12, 39.68, 2]),
    dict(
        type='Normalize',
        mean=[103.53, 116.28, 123.675],
        std=[1.0, 1.0, 1.0],
        to_rgb=False),
    dict(type='Pad', size_divisor=32),
    dict(type='CreateDepthFromRaDAR', filter_min=0.0, filter_max=80.0),
    dict(type='gen2DMask', use_seg=False, use_softlabel=False, is_train=False),
    dict(
        type='DefaultFormatBundle3D',
        class_names=['Pedestrian', 'Cyclist', 'Car', 'Truck'],
        with_label=False),
    dict(
        type='CustomCollect3D2',
        keys=[
            'points', 'img', 'gt_bboxes_3d', 'gt_labels_3d', 'gt_bboxes',
            'gt_labels'
        ],
        meta_keys=('filename', 'ori_shape', 'img_shape', 'lidar2img',
                   'depth2img', 'cam2img', 'pad_shape', 'scale_factor', 'flip',
                   'pcd_horizontal_flip', 'pcd_vertical_flip', 'box_mode_3d',
                   'box_type_3d', 'img_norm_cfg', 'pcd_trans', 'sample_idx',
                   'pcd_scale_factor', 'pcd_rotation', 'pts_filename',
                   'transformation_3d_flow', 'img_aug_matrix',
                   'lidar_aug_matrix', 'lidar2cam', 'gt_depths', 'cam_aware',
                   'bda_rot', 'segmentation', 'depth_comple', 'bbox_Mask',
                   'radar_depth'))
]
data = dict(
    samples_per_gpu=2,
    workers_per_gpu=4,
    train=dict(
        type='RepeatDataset',
        times=2,
        dataset=dict(
            type='TJ4DDataset',
            data_root='data/TJ4D/',
            ann_file='data/TJ4D/TJ4D_infos_train.pkl',
            split='training',
            pts_prefix='velodyne_reduced',
            pipeline=[
                dict(
                    type='LoadPointsFromFile',
                    coord_type='LIDAR',
                    load_dim=8,
                    use_dim=[0, 1, 2, 3, 5]),
                dict(type='LoadImageFromFile', to_float32=True),
                dict(
                    type='loadSegmentation',
                    data_root='data/TJ4D/',
                    dataset='TJ4D',
                    seg_type='detectron2'),
                dict(
                    type='LoadAnnotations3D',
                    with_bbox_3d=True,
                    with_label_3d=True,
                    with_bbox=True,
                    with_label=True),
                dict(
                    type='LoadVLSAMAnnotations',
                    ann_root_path='/data/yanzexin/TJ4D/annotations/',
                    mask_root_path='/data/yanzexin/TJ4D/'),
                dict(
                    type='LoadMyDepthFromFile',
                    depth_base_path='/data/TJ4D/training/depth_npy_predict'),
                dict(
                    type='ImageAug3D2',
                    data_aug_conf=dict(
                        resize_lim=(0.4, 0.5),
                        final_dim=(480, 640),
                        final_dim_test=(480, 640),
                        bot_pct_lim=(0.0, 0.0),
                        top_pct_lim=(0.0, 0.1),
                        rot_lim=(-2.7, 2.7),
                        rand_flip=True),
                    is_train=True),
                dict(type='DownsampleDepthMap', target_shape=(60, 80)),
                dict(
                    type='GlobalRotScaleTransFlipAll',
                    bda_aug_conf=dict(
                        rot_range=(-0.3925, 0.3925),
                        scale_ratio_range=(0.95, 1.05),
                        translation_std=(1.0, 1.0, 0.0),
                        flip_dx_ratio=0.0,
                        flip_dy_ratio=0.5),
                    is_train=True),
                dict(
                    type='PointsRangeFilter',
                    point_cloud_range=[0, -39.68, -4, 69.12, 39.68, 2]),
                dict(
                    type='ObjectRangeFilter',
                    point_cloud_range=[0, -39.68, -4, 69.12, 39.68, 2]),
                dict(type='PointShuffle'),
                dict(
                    type='Normalize',
                    mean=[103.53, 116.28, 123.675],
                    std=[1.0, 1.0, 1.0],
                    to_rgb=False),
                dict(type='Pad', size_divisor=32),
                dict(
                    type='CreateDepthFromLiDAR',
                    data_root='data/TJ4D/',
                    dataset='TJ4D'),
                dict(
                    type='CreateDepthFromRaDAR',
                    filter_min=0.0,
                    filter_max=80.0),
                dict(
                    type='gen2DMask',
                    use_seg=False,
                    use_softlabel=False,
                    is_train=True),
                dict(
                    type='DefaultFormatBundle3D',
                    class_names=['Pedestrian', 'Cyclist', 'Car', 'Truck']),
                dict(
                    type='CustomCollect3D2',
                    keys=[
                        'points', 'img', 'gt_bboxes_3d', 'gt_labels_3d',
                        'gt_bboxes', 'gt_labels', 'gt_masks', 'my_gt_depth'
                    ],
                    meta_keys=('filename', 'ori_shape', 'img_shape',
                               'lidar2img', 'depth2img', 'cam2img',
                               'pad_shape', 'scale_factor', 'flip',
                               'pcd_horizontal_flip', 'pcd_vertical_flip',
                               'box_mode_3d', 'box_type_3d', 'img_norm_cfg',
                               'pcd_trans', 'sample_idx', 'pcd_scale_factor',
                               'pcd_rotation', 'pts_filename',
                               'transformation_3d_flow', 'img_aug_matrix',
                               'lidar_aug_matrix', 'lidar2cam', 'gt_depths',
                               'cam_aware', 'bda_rot', 'segmentation',
                               'depth_comple', 'bbox_Mask', 'radar_depth'))
            ],
            modality=dict(use_lidar=True, use_camera=True),
            classes=['Pedestrian', 'Cyclist', 'Car', 'Truck'],
            test_mode=False,
            box_type_3d='LiDAR',
            seq_len=3)),
    val=dict(
        type='TJ4DDataset',
        data_root='data/TJ4D/',
        ann_file='data/TJ4D/TJ4D_infos_val.pkl',
        split='training',
        pts_prefix='velodyne_reduced',
        pipeline=[
            dict(
                type='LoadPointsFromFile',
                coord_type='LIDAR',
                load_dim=8,
                use_dim=[0, 1, 2, 3, 5]),
            dict(type='LoadImageFromFile', to_float32=True),
            dict(
                type='loadSegmentation',
                data_root='data/TJ4D/',
                dataset='TJ4D',
                seg_type='detectron2'),
            dict(
                type='LoadAnnotations3D',
                with_bbox_3d=True,
                with_label_3d=True,
                with_bbox=True,
                with_label=True),
            dict(
                type='ImageAug3D2',
                data_aug_conf=dict(
                    resize_lim=(0.4, 0.5),
                    final_dim=(480, 640),
                    final_dim_test=(480, 640),
                    bot_pct_lim=(0.0, 0.0),
                    top_pct_lim=(0.0, 0.1),
                    rot_lim=(-2.7, 2.7),
                    rand_flip=True),
                is_train=False),
            dict(
                type='GlobalRotScaleTransFlipAll',
                bda_aug_conf=dict(
                    rot_range=(-0.3925, 0.3925),
                    scale_ratio_range=(0.95, 1.05),
                    translation_std=(1.0, 1.0, 0.0),
                    flip_dx_ratio=0.0,
                    flip_dy_ratio=0.5),
                is_train=False),
            dict(
                type='PointsRangeFilter',
                point_cloud_range=[0, -39.68, -4, 69.12, 39.68, 2]),
            dict(
                type='Normalize',
                mean=[103.53, 116.28, 123.675],
                std=[1.0, 1.0, 1.0],
                to_rgb=False),
            dict(type='Pad', size_divisor=32),
            dict(type='CreateDepthFromRaDAR', filter_min=0.0, filter_max=80.0),
            dict(
                type='gen2DMask',
                use_seg=False,
                use_softlabel=False,
                is_train=False),
            dict(
                type='DefaultFormatBundle3D',
                class_names=['Pedestrian', 'Cyclist', 'Car', 'Truck'],
                with_label=False),
            dict(
                type='CustomCollect3D2',
                keys=[
                    'points', 'img', 'gt_bboxes_3d', 'gt_labels_3d',
                    'gt_bboxes', 'gt_labels'
                ],
                meta_keys=('filename', 'ori_shape', 'img_shape', 'lidar2img',
                           'depth2img', 'cam2img', 'pad_shape', 'scale_factor',
                           'flip', 'pcd_horizontal_flip', 'pcd_vertical_flip',
                           'box_mode_3d', 'box_type_3d', 'img_norm_cfg',
                           'pcd_trans', 'sample_idx', 'pcd_scale_factor',
                           'pcd_rotation', 'pts_filename',
                           'transformation_3d_flow', 'img_aug_matrix',
                           'lidar_aug_matrix', 'lidar2cam', 'gt_depths',
                           'cam_aware', 'bda_rot', 'segmentation',
                           'depth_comple', 'bbox_Mask', 'radar_depth'))
        ],
        modality=dict(use_lidar=True, use_camera=True),
        classes=['Pedestrian', 'Cyclist', 'Car', 'Truck'],
        test_mode=False,
        box_type_3d='LiDAR',
        seq_len=3),
    test=dict(
        type='TJ4DDataset',
        data_root='data/TJ4D/',
        ann_file='data/TJ4D/TJ4D_infos_val.pkl',
        split='training',
        pts_prefix='velodyne_reduced',
        pipeline=[
            dict(
                type='LoadPointsFromFile',
                coord_type='LIDAR',
                load_dim=8,
                use_dim=[0, 1, 2, 3, 5]),
            dict(type='LoadImageFromFile', to_float32=True),
            dict(
                type='loadSegmentation',
                data_root='data/TJ4D/',
                dataset='TJ4D',
                seg_type='detectron2'),
            dict(
                type='LoadAnnotations3D',
                with_bbox_3d=True,
                with_label_3d=True,
                with_bbox=True,
                with_label=True),
            dict(
                type='ImageAug3D2',
                data_aug_conf=dict(
                    resize_lim=(0.4, 0.5),
                    final_dim=(480, 640),
                    final_dim_test=(480, 640),
                    bot_pct_lim=(0.0, 0.0),
                    top_pct_lim=(0.0, 0.1),
                    rot_lim=(-2.7, 2.7),
                    rand_flip=True),
                is_train=False),
            dict(
                type='GlobalRotScaleTransFlipAll',
                bda_aug_conf=dict(
                    rot_range=(-0.3925, 0.3925),
                    scale_ratio_range=(0.95, 1.05),
                    translation_std=(1.0, 1.0, 0.0),
                    flip_dx_ratio=0.0,
                    flip_dy_ratio=0.5),
                is_train=False),
            dict(
                type='PointsRangeFilter',
                point_cloud_range=[0, -39.68, -4, 69.12, 39.68, 2]),
            dict(
                type='Normalize',
                mean=[103.53, 116.28, 123.675],
                std=[1.0, 1.0, 1.0],
                to_rgb=False),
            dict(type='Pad', size_divisor=32),
            dict(type='CreateDepthFromRaDAR', filter_min=0.0, filter_max=80.0),
            dict(
                type='gen2DMask',
                use_seg=False,
                use_softlabel=False,
                is_train=False),
            dict(
                type='DefaultFormatBundle3D',
                class_names=['Pedestrian', 'Cyclist', 'Car', 'Truck'],
                with_label=False),
            dict(
                type='CustomCollect3D2',
                keys=[
                    'points', 'img', 'gt_bboxes_3d', 'gt_labels_3d',
                    'gt_bboxes', 'gt_labels'
                ],
                meta_keys=('filename', 'ori_shape', 'img_shape', 'lidar2img',
                           'depth2img', 'cam2img', 'pad_shape', 'scale_factor',
                           'flip', 'pcd_horizontal_flip', 'pcd_vertical_flip',
                           'box_mode_3d', 'box_type_3d', 'img_norm_cfg',
                           'pcd_trans', 'sample_idx', 'pcd_scale_factor',
                           'pcd_rotation', 'pts_filename',
                           'transformation_3d_flow', 'img_aug_matrix',
                           'lidar_aug_matrix', 'lidar2cam', 'gt_depths',
                           'cam_aware', 'bda_rot', 'segmentation',
                           'depth_comple', 'bbox_Mask', 'radar_depth'))
        ],
        modality=dict(use_lidar=True, use_camera=True),
        classes=['Pedestrian', 'Cyclist', 'Car', 'Truck'],
        test_mode=False,
        box_type_3d='LiDAR',
        seq_len=3))
lr = 0.0002
max_epochs = 18
optimizer = dict(
    type='AdamW',
    lr=0.0002,
    betas=(0.95, 0.99),
    weight_decay=0.01,
    paramwise_cfg=dict(
        custom_keys=dict({
            'ifgd_fusion.conv_gamma': dict(lr_mult=0.1),
            'ifgd_fusion.conv_beta': dict(lr_mult=0.1),
            'ifgd_fusion.ebev_bn': dict(lr_mult=0.1),
            'temporal_fusion.align_h_offset_mask': dict(
                lr_mult=0.0, decay_mult=0.0),
            'temporal_fusion.align_z_offset_mask': dict(
                lr_mult=0.0, decay_mult=0.0),
            'temporal_fusion.align_h_deform_conv': dict(lr_mult=0.1),
            'temporal_fusion.align_z_deform_conv': dict(lr_mult=0.1),
            'temporal_fusion.transition': dict(lr_mult=0.25),
            'temporal_fusion.prior_mu': dict(lr_mult=0.25),
            'temporal_fusion.prior_logstd': dict(lr_mult=0.25),
            'temporal_fusion.encoder': dict(lr_mult=0.5),
            'temporal_fusion.posterior_mu': dict(lr_mult=0.5),
            'temporal_fusion.posterior_logstd': dict(lr_mult=0.5)
        })))
optimizer_config = dict(
    type='NaNGuardCumulativeOptimizerHook',
    cumulative_iters=6,
    grad_clip=dict(max_norm=35, norm_type=2))
runner = dict(type='EpochBasedRunner', max_epochs=18)
lr_config = dict(
    policy='CosineAnnealing',
    warmup=None,
    warmup_iters=500,
    warmup_ratio=0.1,
    min_lr_ratio=1e-05)
momentum_config = None
evaluation = dict(
    interval=1,
    pipeline=[
        dict(
            type='LoadPointsFromFile',
            coord_type='LIDAR',
            load_dim=8,
            use_dim=[0, 1, 2, 3, 5]),
        dict(type='LoadImageFromFile', to_float32=True),
        dict(
            type='loadSegmentation',
            data_root='data/TJ4D/',
            dataset='TJ4D',
            seg_type='detectron2'),
        dict(
            type='LoadAnnotations3D',
            with_bbox_3d=True,
            with_label_3d=True,
            with_bbox=True,
            with_label=True),
        dict(
            type='ImageAug3D2',
            data_aug_conf=dict(
                resize_lim=(0.4, 0.5),
                final_dim=(480, 640),
                final_dim_test=(480, 640),
                bot_pct_lim=(0.0, 0.0),
                top_pct_lim=(0.0, 0.1),
                rot_lim=(-2.7, 2.7),
                rand_flip=True),
            is_train=False),
        dict(
            type='GlobalRotScaleTransFlipAll',
            bda_aug_conf=dict(
                rot_range=(-0.3925, 0.3925),
                scale_ratio_range=(0.95, 1.05),
                translation_std=(1.0, 1.0, 0.0),
                flip_dx_ratio=0.0,
                flip_dy_ratio=0.5),
            is_train=False),
        dict(
            type='PointsRangeFilter',
            point_cloud_range=[0, -39.68, -4, 69.12, 39.68, 2]),
        dict(
            type='Normalize',
            mean=[103.53, 116.28, 123.675],
            std=[1.0, 1.0, 1.0],
            to_rgb=False),
        dict(type='Pad', size_divisor=32),
        dict(type='CreateDepthFromRaDAR', filter_min=0.0, filter_max=80.0),
        dict(
            type='gen2DMask',
            use_seg=False,
            use_softlabel=False,
            is_train=False),
        dict(
            type='DefaultFormatBundle3D',
            class_names=['Pedestrian', 'Cyclist', 'Car', 'Truck'],
            with_label=False),
        dict(
            type='CustomCollect3D2',
            keys=[
                'points', 'img', 'gt_bboxes_3d', 'gt_labels_3d', 'gt_bboxes',
                'gt_labels'
            ],
            meta_keys=('filename', 'ori_shape', 'img_shape', 'lidar2img',
                       'depth2img', 'cam2img', 'pad_shape', 'scale_factor',
                       'flip', 'pcd_horizontal_flip', 'pcd_vertical_flip',
                       'box_mode_3d', 'box_type_3d', 'img_norm_cfg',
                       'pcd_trans', 'sample_idx', 'pcd_scale_factor',
                       'pcd_rotation', 'pts_filename',
                       'transformation_3d_flow', 'img_aug_matrix',
                       'lidar_aug_matrix', 'lidar2cam', 'gt_depths',
                       'cam_aware', 'bda_rot', 'segmentation', 'depth_comple',
                       'bbox_Mask', 'radar_depth'))
    ])
checkpoint_config = dict(interval=1)
log_config = dict(
    interval=50,
    hooks=[dict(type='TextLoggerHook'),
           dict(type='TensorboardLoggerHook')])
dist_params = dict(backend='nccl')
log_level = 'INFO'
# StageB v6: AB Stage-A init (state-only + prior aux) with the audited
# prior_readout LeakyReLU + direct prior_logstd supervision fixes.
# Keep grounded forecast/posterior/prior reconstruction and KL aux;
# enable leak-free aligned-prior evidence plus strict-history residual, both
# with channel-RMS normalization and zero-init bounded gates.
load_from = '/data/lurui/work_dirs/predpretrain_stageA_v5d_AB_sample_logstd_seed0_gpu5_20261222/epoch_3.pth'
resume_from = None
workflow = [('train', 1)]
device = 'cuda'
custom_hooks = [
    dict(
        type='KLScaleSchedulerHook',
        start_epoch=0,
        end_epoch=8,
        start_value=1.0,
        end_value=1.0)
]
_backward_projection = dict(
    type='BackwardProjection',
    bev_h_=216,
    bev_w_=248,
    grid_config=dict(
        xbound=[0, 69.12, 0.32],
        ybound=[-39.68, 39.68, 0.32],
        zbound=[-4, 2, 6.0],
        dbound=[1.0, 73, 1.0]),
    data_config=dict(
        resize_lim=(0.4, 0.5),
        final_dim=(480, 640),
        final_dim_test=(480, 640),
        bot_pct_lim=(0.0, 0.0),
        top_pct_lim=(0.0, 0.1),
        rot_lim=(-2.7, 2.7),
        rand_flip=True),
    in_channels=256,
    out_channels=256,
    point_cloud_range=[0, -39.68, -4, 69.12, 39.68, 2],
    mlp_prior=True,
    embed_dims=256,
    cross_transformer=dict(
        type='PerceptionTransformer_DFA3D',
        rotate_prev_bev=True,
        use_shift=True,
        embed_dims=256,
        num_cams=1,
        encoder=dict(
            type='BEVFormerEncoder_DFA3D',
            num_layers=3,
            pc_range=[0, -39.68, -4, 69.12, 39.68, 2],
            data_config=dict(
                resize_lim=(0.4, 0.5),
                final_dim=(480, 640),
                final_dim_test=(480, 640),
                bot_pct_lim=(0.0, 0.0),
                top_pct_lim=(0.0, 0.1),
                rot_lim=(-2.7, 2.7),
                rand_flip=True),
            num_points_in_pillar=8,
            return_intermediate=False,
            transformerlayers=dict(
                type='BEVFormerLayer',
                attn_cfgs=[
                    dict(
                        type='SpatialCrossAttention_DFA3D',
                        pc_range=[0, -39.68, -4, 69.12, 39.68, 2],
                        num_cams=1,
                        deformable_attention=dict(
                            type='MSDeformableAttention3D_DFA3D',
                            embed_dims=256,
                            num_points=8,
                            num_levels=1),
                        embed_dims=256)
                ],
                ffn_cfgs=dict(
                    type='FFN',
                    embed_dims=256,
                    feedforward_channels=512,
                    num_fcs=2,
                    ffn_drop=0.1,
                    act_cfg=dict(type='ReLU', inplace=True)),
                operation_order=('cross_attn', 'norm', 'ffn', 'norm')))),
    self_transformer=dict(
        type='PerceptionTransformer_DFA3D',
        rotate_prev_bev=True,
        use_shift=True,
        embed_dims=256,
        num_cams=1,
        use_level_embeds=False,
        use_cams_embeds=False,
        encoder=dict(
            type='BEVFormerEncoder_DFA3D',
            num_layers=2,
            pc_range=[0, -39.68, -4, 69.12, 39.68, 2],
            data_config=dict(
                resize_lim=(0.4, 0.5),
                final_dim=(480, 640),
                final_dim_test=(480, 640),
                bot_pct_lim=(0.0, 0.0),
                top_pct_lim=(0.0, 0.1),
                rot_lim=(-2.7, 2.7),
                rand_flip=True),
            return_intermediate=False,
            transformerlayers=dict(
                type='BEVFormerLayer',
                attn_cfgs=[
                    dict(
                        type='DeformSelfAttention',
                        embed_dims=256,
                        num_levels=1,
                        num_points=8)
                ],
                ffn_cfgs=dict(
                    type='FFN',
                    embed_dims=256,
                    feedforward_channels=512,
                    num_fcs=2,
                    ffn_drop=0.1,
                    act_cfg=dict(type='ReLU', inplace=True)),
                operation_order=('self_attn', 'norm', 'ffn', 'norm')))),
    positional_encoding=dict(
        type='LearnedPositionalEncoding',
        num_feats=128,
        row_num_embed=216,
        col_num_embed=248),
    gradient_checkpointing=True)
_sgcb_frag = dict(keypoints='decoded_4corners_4mids')
_tf = dict(
    future_write=None,
    free_nats=0.0,
    kl_scale=1.0,
    kl_beta_dyn=0.125,
    kl_beta_rep=0.0125,
    forecast_occ=dict(
        enabled=True, loss_weight=4.0, fg_alpha=5.0, head_hidden_dim=64),
    posterior_occ=dict(
        enabled=True,
        loss_weight=2.0,
        fg_alpha=5.0,
        head_hidden_dim=64,
        vel_scale=20.0,
        rcs_scale=15.0,
        occ_weight=0.7,
        vel_weight=1.8,
        z_weight=2.6,
        rcs_weight=1.5,
        masked_l1_norm='global'),
    history_consumer=dict(
        enabled=True,
        norm='channel_rms',
        gate_activation='tanh',
        checkpoint=True))
work_dir = '/data/lurui/work_dirs/stageB_v6_readout_seed0_gpu7_20261224_resume18e'
gpu_ids = range(0, 1)
