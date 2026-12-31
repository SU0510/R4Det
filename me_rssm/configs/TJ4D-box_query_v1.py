# Frozen source, deterministic N4 reader stage. Requires launch_gate.json.
# Source snapshot is intentionally immutable and local to the registered checkpoint.
_base_ = '/data/lurui/work_dirs/gpmsf_formal24e_armA_dense_bptt1_seed0/TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head_no2d_igdr_gpmsf_formal24e_dense_bptt1.py'

custom_imports = {'imports': ['me_rssm', 'me_rssm.box_query.dataset', 'me_rssm.box_query.hooks'],
 'allow_failed_imports': False}

model = {'type': 'BoxQueryR4Det',
 'box_query_reader': {'bev_channels': 256,
                      'image_channels': 256,
                      'dim': 128,
                      'num_layers': 3,
                      'heads': 4,
                      'image_levels': [0, 1, 2],
                      'pc_range': [0.0, -39.68, -4.0, 69.12, 39.68, 2.0],
                      'radar_channels': 5,
                      'radar_points': 32,
                      'radar_xy_expand': 1.5,
                      'target_classes': [2, 3],
                      'use_image': True,
                      'use_radar': True,
                      'bounds': [1.0, 0.7, 0.7, 0.7],
                      'assign_bev_iou': 0.15,
                      'quality_weight': 0.5},
 'box_query_mode': 'geometry',
 'meta_info': {'project_name': 'TJ4D_box_query_v1',
               'figures_path': '/data/lurui/work_dirs/box_query_v1/figures_path'}}

data = {'samples_per_gpu': 1,
 'workers_per_gpu': 2,
 'train': {'_delete_': True,
           'type': 'BoxQuerySequenceSubset',
           'dataset': {'type': 'TJ4DDataset',
                       'data_root': 'data/TJ4D/',
                       'ann_file': 'data/TJ4D/TJ4D_infos_train.pkl',
                       'split': 'training',
                       'pts_prefix': 'velodyne_reduced',
                       'pipeline': [{'type': 'LoadPointsFromFile',
                                     'coord_type': 'LIDAR',
                                     'load_dim': 8,
                                     'use_dim': [0, 1, 2, 3, 5]},
                                    {'type': 'LoadImageFromFile', 'to_float32': True},
                                    {'type': 'LoadAnnotations3D',
                                     'with_bbox_3d': True,
                                     'with_label_3d': True},
                                    {'type': 'ImageAug3D2',
                                     'data_aug_conf': {'resize_lim': (0.4, 0.5),
                                                       'final_dim': (480, 640),
                                                       'final_dim_test': (480, 640),
                                                       'bot_pct_lim': (0.0, 0.0),
                                                       'top_pct_lim': (0.0, 0.1),
                                                       'rot_lim': (-2.7, 2.7),
                                                       'rand_flip': True},
                                     'is_train': False},
                                    {'type': 'GlobalRotScaleTransFlipAll',
                                     'bda_aug_conf': {'rot_range': (-0.3925, 0.3925),
                                                      'scale_ratio_range': (0.95, 1.05),
                                                      'translation_std': (1.0, 0.0, 0.0),
                                                      'flip_dx_ratio': 0.0,
                                                      'flip_dy_ratio': 0.5},
                                     'is_train': False},
                                    {'type': 'PointsRangeFilter',
                                     'point_cloud_range': [0, -39.68, -4, 69.12, 39.68, 2]},
                                    {'type': 'Normalize',
                                     'mean': [103.53, 116.28, 123.675],
                                     'std': [1.0, 1.0, 1.0],
                                     'to_rgb': False},
                                    {'type': 'Pad', 'size_divisor': 32},
                                    {'type': 'DefaultFormatBundle3D',
                                     'class_names': ['Pedestrian', 'Cyclist', 'Car', 'Truck'],
                                     'with_label': False},
                                    {'type': 'CustomCollect3D2',
                                     'keys': ['points', 'img', 'gt_bboxes_3d', 'gt_labels_3d'],
                                     'meta_keys': ('filename',
                                                   'ori_shape',
                                                   'img_shape',
                                                   'lidar2img',
                                                   'depth2img',
                                                   'cam2img',
                                                   'pad_shape',
                                                   'scale_factor',
                                                   'flip',
                                                   'pcd_horizontal_flip',
                                                   'pcd_vertical_flip',
                                                   'box_mode_3d',
                                                   'box_type_3d',
                                                   'img_norm_cfg',
                                                   'pcd_trans',
                                                   'sample_idx',
                                                   'pcd_scale_factor',
                                                   'pcd_rotation',
                                                   'pts_filename',
                                                   'transformation_3d_flow',
                                                   'img_aug_matrix',
                                                   'lidar_aug_matrix',
                                                   'lidar2cam',
                                                   'gt_depths',
                                                   'cam_aware',
                                                   'bda_rot')}],
                       'modality': {'use_lidar': True, 'use_camera': True},
                       'classes': ['Pedestrian', 'Cyclist', 'Car', 'Truck'],
                       'test_mode': True,
                       'box_type_3d': 'LiDAR',
                       'seq_len': 4},
           'split_file': 'docs/box_query_v1_split_20261018.json',
           'role': 'fit'}}

optimizer = {'_delete_': True, 'type': 'AdamW', 'lr': 0.0003, 'weight_decay': 0.01}

optimizer_config = {'_delete_': True, 'type': 'OptimizerHook', 'grad_clip': {'max_norm': 10.0, 'norm_type': 2}}

lr_config = {'_delete_': True, 'policy': 'CosineAnnealing', 'min_lr_ratio': 0.1, 'warmup': None}

custom_hooks = [{'type': 'BoxQueryPreflightHook',
  'receipt': '/data/lurui/work_dirs/box_query_v1/launch_gate.json',
  'plan': 'me_rssm/box_query/experiment_v1.json'}]

runner = {'type': 'EpochBasedRunner', 'max_epochs': 16}

load_from = '/data/lurui/work_dirs/gpmsf_formal24e_armA_dense_bptt1_seed0/epoch_16.pth'

resume_from = None

checkpoint_config = {'interval': 1, 'max_keep_ckpts': -1}

evaluation = {'interval': 1}

find_unused_parameters = True

seed = 20261018

work_dir = '/data/lurui/work_dirs/box_query_v1'

fp16 = None
