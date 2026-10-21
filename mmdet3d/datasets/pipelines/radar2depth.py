import os
import torch
import cv2
import numpy as np
from mmdet.datasets.builder import PIPELINES
from PIL import Image
from mmdet3d.core.points import LiDARPoints
import mmcv
from copy import deepcopy

@PIPELINES.register_module()
class CreateDepthFromRaDAR:
    def __init__(self, filter_min, filter_max):
        # filter_min_max
        self.filter_min = filter_min
        self.filter_max = filter_max
        
    def __call__(self, results):
        H, W = results['img_shape']
        img_metas = deepcopy(results)
        rots, trans, intrins, post_rots, post_trans = results['cam_aware'][:5]
        img_metas['cam2img'][:2, :3] = post_rots[:2, :2] @ img_metas['cam2img'][:2, :3]
        img_metas['cam2img'][:2, 2] = post_trans[:2] + img_metas['cam2img'][:2, 2]
        img_metas['lidar2img'] = img_metas['cam2img'] @ img_metas['lidar2cam']
        img_metas['lidar2img'] = img_metas['lidar2img'] @ np.linalg.inv(img_metas['lidar_aug_matrix'])
        lidar2img = img_metas['lidar2img']

        radar_depth = np.full((H, W), np.inf, dtype=np.float32)
        radar_point = results['points'].tensor.numpy()[:, :3]

        # Apply the lidar to image transformation
        pts_hom = np.concatenate((radar_point, np.ones((radar_point.shape[0], 1))), axis=1)  # Convert to homogeneous coordinates
        img_pts = np.matmul(lidar2img, pts_hom.T).T  # Apply transformation
        depth = img_pts[:, 2]

        valid_depth = (np.isfinite(depth) & (depth > self.filter_min)
                       & (depth < self.filter_max))
        with np.errstate(divide='ignore', invalid='ignore'):
            uv = img_pts[:, :2] / depth[:, None]

        # Filter points that are within the image boundaries. Compute
        # validity before division so invalid points cannot create NaN/inf
        # coordinates that later get cast to indices.
        valid_mask = valid_depth & np.isfinite(uv).all(axis=1)
        valid_mask &= ((uv[:, 0] >= 0) & (uv[:, 0] < W)
                       & (uv[:, 1] >= 0) & (uv[:, 1] < H))
        uv = uv[valid_mask]
        depth_values = depth[valid_mask]
        x_indices = np.floor(uv[:, 0]).astype(int)
        y_indices = np.floor(uv[:, 1]).astype(int)

        # A radar return is a surface sample: when several returns fall in the
        # same pixel, retain the nearest one deterministically.
        np.minimum.at(radar_depth, (y_indices, x_indices), depth_values)
        radar_depth[~np.isfinite(radar_depth)] = 0.0
        results['radar_depth'] = radar_depth

        #exit(0)
        return results