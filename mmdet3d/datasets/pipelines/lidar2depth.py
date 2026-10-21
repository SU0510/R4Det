import os
import torch
import cv2
import numpy as np
from mmdet.datasets.builder import PIPELINES

@PIPELINES.register_module()
class CreateDepthFromLiDAR:
    def __init__(self,
        data_root=None,
        dataset='kitti'
    ):
        self.data_root = data_root
        self.dataset = dataset
        assert self.dataset in ['kitti', 'VoD', 'TJ4D']

    def __call__(self, results):
        # rots, trans, intrins, post_rots, post_trans = results['cam_aware'][:5]
        # _, sensor2sensors, focal_length, baseline = results['cam_aware'][5:]
        imgs = results['img']
        img_h, img_w = imgs.shape[:2]
        
        if self.dataset == 'kitti':
            train_or_test = results['img_path'].split("/")[-3] # using velodyne_reduced or velodyne
            lidar_filename = os.path.join(self.data_root, train_or_test, "velodyne", results['lidar_points']['lidar_path'])
            lidar_points = np.fromfile(lidar_filename, dtype=np.float32).reshape(-1, 4)
            lidar_points = torch.from_numpy(lidar_points[:, :3]).float()
            rots, trans, intrins, post_rots, post_trans = results['cam_aware'][:5]
        if self.dataset == 'VoD':
            lidar_root = os.path.join(self.data_root.split("/")[0],self.data_root.split("/")[1], 'lidar')
            training_or_testing = results['pts_filename'].split('/')[3]
            index_num = results['pts_filename'].split('/')[5].split('.')[0]
            lidar_calib_path = os.path.join(lidar_root, training_or_testing, 'calib', index_num+'.txt')
            with open(lidar_calib_path, 'r') as f:
                lines = f.readlines()
            P2 = np.array([float(info) for info in lines[2].split(' ')[1:13]]).reshape([3, 4]); P2 = self._extend_matrix(P2)
            rect = np.array([float(info) for info in lines[4].split(' ')[1:10]]).reshape([3, 3]); rect_4x4 = np.zeros([4, 4], dtype=rect.dtype); rect_4x4[3, 3] = 1.; rect_4x4[:3, :3] = rect; rect = rect_4x4
            Trv2c = np.array([float(info) for info in lines[5].split(' ')[1:13]]).reshape([3, 4]); Trv2c = self._extend_matrix(Trv2c)
            lidar2cam = rect @ Trv2c
            lidar2cam = torch.Tensor(lidar2cam)
            cam2lidar = lidar2cam.inverse()
            rots = cam2lidar[:3, :3] # rot @ cam_3d = lidar_3d, here cam_3d is Column vector
            trans = cam2lidar[:3, 3] # cam_3d + tran = lidar_3d
            intrins, post_rots, post_trans = results['cam_aware'][2:5]
            lidar_filename = lidar_calib_path.replace('calib', 'velodyne').replace('txt','bin')
            lidar_points = np.fromfile(lidar_filename, dtype=np.float32).reshape(-1, 4)
            lidar_points = torch.from_numpy(lidar_points[:, :3]).float()
        if self.dataset == 'TJ4D':
            # Resolve both files from the actual point-cloud path. Splitting
            # an absolute path at component 2 yields the dataset directory,
            # not the train/test split, and global calib/txt replacements can
            # corrupt unrelated parts of the path.
            lidar_filename = os.path.normpath(results['pts_filename'])
            split_root = os.path.dirname(os.path.dirname(lidar_filename))
            index_num = os.path.splitext(os.path.basename(lidar_filename))[0]
            lidar_calib_path = os.path.join(split_root, 'calib', index_num+'.txt')
            with open(lidar_calib_path, 'r') as f:
                lines = f.readlines()
            P2 = np.array([float(info) for info in lines[2].split(' ')[1:13]]).reshape([3, 4]); P2 = self._extend_matrix(P2)
            rect = np.array([float(info) for info in lines[4].split(' ')[1:10]]).reshape([3, 3]); rect_4x4 = np.zeros([4, 4], dtype=rect.dtype); rect_4x4[3, 3] = 1.; rect_4x4[:3, :3] = rect; rect = rect_4x4
            Trv2c = np.array([float(info) for info in lines[5].split(' ')[1:13]]).reshape([3, 4]); Trv2c = self._extend_matrix(Trv2c)
            lidar2cam = rect @ Trv2c
            lidar2cam = torch.Tensor(lidar2cam)
            cam2lidar = lidar2cam.inverse()
            rots = cam2lidar[:3, :3] # rot @ cam_3d = lidar_3d, here cam_3d is Column vector
            trans = cam2lidar[:3, 3] # cam_3d + tran = lidar_3d
            intrins, post_rots, post_trans = results['cam_aware'][2:5]
            lidar_points = np.fromfile(lidar_filename, dtype=np.float32).reshape(-1, 8)
            lidar_points = torch.from_numpy(lidar_points[:, :3]).float()
        
        # This pipeline deliberately reloads the raw LiDAR file above instead
        # of consuming ``results['points']`` after BEV augmentation/range
        # filtering. The points here are therefore already in the original
        # sensor frame; applying ``inv(lidar_aug_matrix)`` would remove the
        # augmentation a second time and corrupt depth supervision.

        # [num_point, num_img, 3] in format [u, v, d]
        projected_points = self.project_points(lidar_points, rots, trans, intrins, post_rots, post_trans)

        # Snap to the nearest pixel first, then validate the integer index.
        # Validating the pre-rounded coordinate allows values in [W - 0.5, W)
        # to round to W and index outside the depth map.
        pixel_uv = torch.round(projected_points[..., :2]).long()
        point_depth = projected_points[..., 2]
        valid_mask = ((pixel_uv[..., 0] >= 0) & (pixel_uv[..., 0] < img_w)
                      & (pixel_uv[..., 1] >= 0)
                      & (pixel_uv[..., 1] < img_h)
                      & torch.isfinite(point_depth) & (point_depth > 0)
                      & (point_depth <= 80))

        gt_depths = torch.full(
            (img_h, img_w), float('inf'),
            dtype=projected_points.dtype, device=projected_points.device)
        flat_indices = (pixel_uv[..., 1] * img_w + pixel_uv[..., 0])[valid_mask]
        valid_depths = point_depth[valid_mask]
        if flat_indices.numel() > 0:
            # Multiple returns can land in one pixel. Keep the nearest return
            # deterministically instead of relying on duplicate-index writes.
            gt_depths.view(-1).scatter_reduce_(
                0, flat_indices, valid_depths, reduce='amin',
                include_self=True)
        gt_depths = torch.where(
            torch.isfinite(gt_depths), gt_depths,
            torch.zeros_like(gt_depths))
        results['gt_depths'] = gt_depths

        return results

    def project_points(self, points, rots, trans, intrins, post_rots, post_trans):
        '''
            rots, trans: original camera2lidar extrinsics
            post_rots, post_trans: image aug caused, same as change cam2img
        '''
        
        # preprocessing initialization
        points = points.view(-1, 1, 3) # N, 1, 3
        points = points - trans.view(1, -1, 3) # N, v, 3
        inv_rots = rots.inverse().view(-1, 3, 3).unsqueeze(0) # 1, v, 3, 3
        points = (inv_rots @ points.unsqueeze(-1)) # 1, v, 3, 3 @ N, v, 3, 1 = N, v, 3, 1
        
        # from lidar to camera
        points = torch.cat((points, torch.ones((points.shape[0], points.shape[1], 1, 1))), dim=2) # N, v, 4, 1
        points = (intrins.view(-1, 4, 4).unsqueeze(0) @ points).squeeze(-1) # N, v, 4
        
        # post processing for depth
        points_d = points[..., 2:3] # N, v, 1
        eps = torch.finfo(points_d.dtype).tiny
        points_uv = points[..., :2] / points_d.clamp_min(eps) # N, v, 2
        
        # from raw pixel to transformed pixel
        points_uv = post_rots[:2, :2].view(-1, 2, 2).unsqueeze(0) @ points_uv.unsqueeze(-1)
        points_uv = points_uv.squeeze(-1) + post_trans.view(-1, 3)[:, :2].unsqueeze(0)
        points_uvd = torch.cat((points_uv, points_d), dim=2)
        
        return points_uvd
    
    def _extend_matrix(self, mat):
        mat = np.concatenate([mat, np.array([[0., 0., 0., 1.]])], axis=0)
        return mat