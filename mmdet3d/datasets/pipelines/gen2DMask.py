import os
import torch
import cv2
import numpy as np
from mmdet.datasets.builder import PIPELINES
from PIL import Image
from mmdet3d.core.points import LiDARPoints
import mmcv

@PIPELINES.register_module()
class gen2DMask:
    def __init__(self, use_seg=False, use_softlabel=False, is_train=True):
        # use preprocessing seg
        self.is_train = is_train
        self.use_seg = use_seg
        self.use_softlabel = use_softlabel
    def __call__(self, results):

        if not self.is_train:
            H, W = results['img_shape']
            bbox_Mask = np.zeros((H, W), dtype=np.bool_)
            results['bbox_Mask'] = bbox_Mask.astype(np.float32)
            return results
        
        H, W = results['img_shape']
        bbox_Mask = np.zeros((H, W), dtype=np.bool_)
        
        gt_bboxes = np.asarray(results['gt_bboxes'])
        gt_labels = np.asarray(results['gt_labels'])
        if gt_bboxes.size:
            gt_bboxes = gt_bboxes[gt_labels != -1]

        # whether using softlabel
        y_coords, x_coords = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')
        for bbox in gt_bboxes:
            bbox = np.asarray(bbox, dtype=np.float64).reshape(-1)
            if bbox.shape[0] != 4 or not np.isfinite(bbox).all():
                continue
            # Clip before slicing: Python negative indices wrap around and
            # would paint the opposite image border for partially
            # out-of-frame detections.
            x1 = int(np.clip(np.floor(bbox[0]), 0, W))
            y1 = int(np.clip(np.floor(bbox[1]), 0, H))
            x2 = int(np.clip(np.ceil(bbox[2]), 0, W))
            y2 = int(np.clip(np.ceil(bbox[3]), 0, H))
            if x1 >= x2 or y1 >= y2:
                continue

            if not self.use_softlabel:
                bbox_Mask[y1:y2, x1:x2] = True
            else:
                y_center = (y1 + y2) / 2
                x_center = (x1 + x2) / 2
                bbox_height = y2 - y1
                bbox_width_ = x2 - x1
                sigma = min(bbox_height, bbox_width_) / 6
                if sigma <= 0:
                    continue
                gaussian_map = self.gaussian_2d(
                    x_coords, y_coords, x_center, y_center, sigma)
                bbox_Mask = np.maximum(bbox_Mask, gaussian_map)
        # cv2.imwrite('bbox_Mask.png', 255.0*bbox_Mask)
        # cv2.imwrite('correspoding_img.png', results['img'])
        results['bbox_Mask'] = bbox_Mask.astype(np.float32)
        
        return results

    def gaussian_2d(self, x, y, x0, y0, sigma=1):
        return np.exp(-((x - x0)**2 + (y - y0)**2) / (2 * sigma**2))