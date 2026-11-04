"""Current-frame object-query detector built on the R4Det frontend.

The detector owns sequence scheduling only.  Every call starts with local
``state=None``; the registered head owns query state and loss.  History frame
frontends run without gradients while the object-state transition remains in
the autograd graph.  The current frontend is always differentiable.
"""

from contextlib import contextmanager

import torch
import torch.nn as nn

from mmdet.models import DETECTORS
from mmdet3d.core import bbox3d2result
from mmdet3d.models.detectors.R4Det import R4Det

from .head import ObjectQueryHead


_FRONTEND_PREFIXES = (
    'img_backbone.',
    'img_neck.',
    'pts_voxel_encoder.',
    'pts_middle_encoder.',
    'pts_backbone.',
    'pts_neck.',
    'depth_net.',
    'img_view_transformer.',
    'cross_attention.',
    'rangeview_foreground.',
    'proposal_layer_former.',
    'proposal_layer_latter.',
    'backward_projection.',
    'adaptive_collapse_conv.',
    'PaintBEVFusion.',
)
_OBSERVATION_KEYS = (
    'bev', 'img_feats', 'depth_probs', 'lidar2img', 'image_hw')


def _strip_module_prefix(key):
    while key.startswith('module.'):
        key = key[len('module.'):]
    return key


def _is_frontend_key(key):
    key = _strip_module_prefix(key)
    return any(key.startswith(prefix) for prefix in _FRONTEND_PREFIXES)


def load_frontend_checkpoint(module, checkpoint, map_location='cpu'):
    """Load only shared frontend tensors from a legacy R4Det checkpoint.

    The legacy head and temporal-fusion tensors are deliberately skipped.  All
    frontend tensors present in the receiving module must exist in the source;
    silent partial frontend loading is therefore an error.  Normal MMDetection
    ``resume_from`` is untouched and still loads the complete new state.
    """
    payload = torch.load(checkpoint, map_location=map_location)
    if isinstance(payload, dict) and 'state_dict' in payload:
        payload = payload['state_dict']
    if not isinstance(payload, dict):
        raise TypeError('checkpoint must contain a state_dict mapping')

    source = {}
    for raw_key, value in payload.items():
        key = _strip_module_prefix(str(raw_key))
        if key in source:
            raise RuntimeError('duplicate checkpoint key after prefix strip: '
                               '{}'.format(key))
        source[key] = value

    target_keys = {
        key for key in module.state_dict() if _is_frontend_key(key)}
    source_keys = {key for key in source if _is_frontend_key(key)}
    missing = sorted(target_keys - source_keys)
    if missing:
        raise RuntimeError(
            'frontend checkpoint is missing {} shared tensors: {}'.format(
                len(missing), missing[:8]))

    selected = {key: source[key] for key in sorted(target_keys)}
    incompatible = module.load_state_dict(selected, strict=False)
    if incompatible.unexpected_keys:
        raise RuntimeError('unexpected frontend keys: {}'.format(
            incompatible.unexpected_keys[:8]))
    if set(selected) != target_keys:
        raise RuntimeError('frontend tensors were not loaded exactly')

    return {
        'loaded': sorted(selected),
        'skipped': sorted(set(source) - set(selected)),
        'checkpoint': str(checkpoint),
    }


@contextmanager
def _batch_norm_eval(module):
    """Run history extraction with frozen BN state, preserving other modes."""
    states = []
    for submodule in module.modules():
        if isinstance(submodule, nn.modules.batchnorm._BatchNorm):
            states.append((submodule, submodule.training))
            submodule.training = False
    try:
        yield
    finally:
        for submodule, was_training in states:
            submodule.training = was_training


def _detach_observation(observation):
    result = {}
    for key, value in observation.items():
        if torch.is_tensor(value):
            result[key] = value.detach()
        elif isinstance(value, (list, tuple)):
            result[key] = type(value)(
                item.detach() if torch.is_tensor(item) else item
                for item in value)
        else:
            result[key] = value
    return result


@DETECTORS.register_module()
class ObjectQueryR4Det(R4Det):
    """R4Det frontend plus an explicit object-query state decoder."""

    def __init__(self, frontend_checkpoint=None, **kwargs):
        if kwargs.get('temporal_fusion') is not None:
            raise ValueError('ObjectQueryR4Det requires temporal_fusion=None')
        # R4Det calls ``self.init_weights()`` inside its constructor.  Install
        # these attributes before that virtual dispatch so the shared frontend
        # checkpoint is loaded exactly once, after base initialization.
        object.__setattr__(self, 'frontend_checkpoint', frontend_checkpoint)
        object.__setattr__(self, 'frontend_load_report', {})
        object.__setattr__(self, '_frontend_init_done', False)
        super().__init__(**kwargs)
        if self.temporal_fusion is not None:
            raise ValueError('parent constructed an unexpected temporal fusion')
        if not isinstance(self.pts_bbox_head, ObjectQueryHead):
            raise TypeError('pts_bbox_head must build ObjectQueryHead')
        if self.with_rpn or self.with_roi_head:
            raise ValueError('object-query detector does not use 2D RPN/RoI')
        if self.freeze_images or self.freeze_depths or self.freeze_radars:
            raise ValueError('the current-frame frontend must remain trainable')

    def init_weights(self):
        """Initialize once, then restore only shared frontend tensors."""
        if self._frontend_init_done:
            return
        super().init_weights()
        if self.frontend_checkpoint:
            self.frontend_load_report = load_frontend_checkpoint(
                self, self.frontend_checkpoint)
        self._frontend_init_done = True

    @staticmethod
    def _normalise_sequence_inputs(points, img, img_metas):
        if hasattr(img_metas, 'data'):
            img_metas = img_metas.data
        if not torch.is_tensor(img) or img.dim() != 5:
            raise ValueError('img must have shape [B,N,3,H,W]')
        batch_size = img.shape[0]
        if not isinstance(points, (list, tuple)) or len(points) != batch_size:
            raise ValueError('points must be a list with one sequence per image')
        if not isinstance(img_metas, (list, tuple)) or len(img_metas) != batch_size:
            raise ValueError('img_metas must contain one sequence per image')
        return img_metas, batch_size

    def _split_sequence(self, points, img, img_metas):
        img_metas, batch_size = self._normalise_sequence_inputs(
            points, img, img_metas)
        if img.shape[1] != self.seq_len:
            raise ValueError('image sequence length must equal seq_len')
        if any(len(sample) != self.seq_len for sample in points):
            raise ValueError('point sequences must equal seq_len')
        if any(len(meta) != self.seq_len for meta in img_metas):
            raise ValueError('meta sequences must equal seq_len')
        frame_points = [[sample[t] for sample in points]
                        for t in range(self.seq_len)]
        frame_img = [img[:, t, ...] for t in range(self.seq_len)]
        frame_img_metas = [[meta[t] for meta in img_metas]
                           for t in range(self.seq_len)]
        for t, metas in enumerate(frame_img_metas):
            if len(metas) != batch_size or any(
                    not isinstance(meta, dict) for meta in metas):
                raise ValueError('img_metas must be [B][seq_len] dicts')
            if any('is_prev_frame_valid' not in meta for meta in metas):
                raise KeyError('every frame needs is_prev_frame_valid')
        frame_valid = [
            torch.tensor([bool(meta[t]['is_prev_frame_valid'])
                          for meta in img_metas],
                         dtype=torch.bool, device=img.device)
            for t in range(self.seq_len)]
        return (frame_points, frame_img, frame_img_metas, frame_valid,
                batch_size)

    @staticmethod
    def _attach_frame_gt(frame_img_metas, frame_gt_boxes, frame_gt_labels):
        for t, metas in enumerate(frame_img_metas):
            for index, meta in enumerate(metas):
                boxes = frame_gt_boxes[t][index]
                labels = frame_gt_labels[t][index]
                meta['gt_bboxes_3d'] = boxes.to(labels.device)
                meta['gt_labels_3d'] = labels

    def _valid_image_hw(self, img_metas, device):
        present = ['valid_image_hw' in meta for meta in img_metas]
        if not any(present):
            return None
        if not all(present):
            raise ValueError('valid_image_hw must be present for every sample')
        values = []
        for meta in img_metas:
            value = meta['valid_image_hw']
            if torch.is_tensor(value):
                value = value.reshape(-1).tolist()
            values.append([int(value[0]), int(value[1])])
        return torch.tensor(values, dtype=torch.float32, device=device)

    def _make_observation(self, feature_dict, img, img_metas):
        if not isinstance(feature_dict, dict):
            raise TypeError('extract_feat must return a dict')
        for key in ('img_feats', 'pts_feats', 'pd_depths',
                    'reader_lidar2img'):
            if key not in feature_dict:
                raise KeyError('extract_feat output missing {}'.format(key))
        if img.dim() != 4 or img.shape[1] != 3:
            raise NotImplementedError('exactly one camera is supported')

        lidar2img = feature_dict['reader_lidar2img']
        if not torch.is_tensor(lidar2img):
            raise TypeError('reader_lidar2img must be a tensor')
        if lidar2img.dim() == 4:
            if lidar2img.shape[1] != 1:
                raise NotImplementedError('multi-camera input is unsupported')
            lidar2img = lidar2img[:, 0]
        elif lidar2img.dim() != 3:
            raise ValueError('reader_lidar2img must be [B,N,4,4] or [B,4,4]')
        if lidar2img.shape[1:] != (4, 4):
            raise ValueError('lidar2img must end in [4,4]')

        pts_feats = feature_dict['pts_feats']
        if not isinstance(pts_feats, (list, tuple)) or not pts_feats:
            raise ValueError('pts_feats must be a non-empty sequence')
        bev = pts_feats[0]
        depth_probs = feature_dict['pd_depths']
        img_feats = feature_dict['img_feats']
        if not torch.is_tensor(bev) or not torch.is_tensor(depth_probs):
            raise TypeError('bev and depth_probs must be tensors')
        if not isinstance(img_feats, (list, tuple)) or not img_feats:
            raise ValueError('img_feats must be a non-empty sequence')

        batch_size, height, width = img.shape[0], img.shape[-2], img.shape[-1]
        if lidar2img.shape[0] != batch_size or bev.shape[0] != batch_size:
            raise ValueError('frontend outputs and image batch disagree')
        if depth_probs.dim() != 4 or depth_probs.shape[0] != batch_size:
            raise ValueError('pd_depths must be [B,D,H,W]')
        for level, feat in enumerate(img_feats):
            if not torch.is_tensor(feat) or feat.dim() != 4 or \
                    feat.shape[0] != batch_size:
                raise ValueError('img_feats[{}] must be a [B,C,H,W] tensor'
                                 .format(level))

        aggregation = getattr(self.pts_bbox_head, 'aggregation', None)
        if aggregation is not None and hasattr(aggregation, 'bev_x_is_height'):
            expected = ((self.bev_h_, self.bev_w_)
                        if aggregation.bev_x_is_height
                        else (self.bev_w_, self.bev_h_))
            if tuple(bev.shape[-2:]) != expected:
                raise ValueError(
                    'BEV axes {} disagree with bev_x_is_height={} expected {}'
                    .format(tuple(bev.shape[-2:]),
                            aggregation.bev_x_is_height, expected))

        image_hw = torch.tensor(
            [[height, width]] * batch_size,
            dtype=torch.float32, device=img.device)
        observation = {
            'bev': bev,
            'img_feats': img_feats,
            'depth_probs': depth_probs,
            'lidar2img': lidar2img,
            'image_hw': image_hw,
        }
        valid_hw = self._valid_image_hw(img_metas, img.device)
        if valid_hw is not None:
            observation['valid_image_hw'] = valid_hw
        if set(observation) - (set(_OBSERVATION_KEYS) |
                               {'valid_image_hw'}):
            raise AssertionError('observation whitelist was violated')
        return observation

    def _add_frontend_losses(self, losses, feature_dict, img_metas,
                             my_gt_depth):
        if self.use_depth_supervision and self.depth_net is not None:
            rangeview = feature_dict.get('rangeview_logit')
            rangeview_for_depth = (
                rangeview.sigmoid().detach()
                if rangeview is not None else None)
            losses.update(self.depth_net.get_depth_loss(
                feature_dict['gt_depths'], feature_dict['pd_depths'],
                feature_dict['precise_depth'], rangeview_for_depth,
                my_gt_depth=my_gt_depth, img_metas=img_metas))

        mask_logits = feature_dict.get('bev_mask_logit', {})
        if self.use_props_supervision and self.proposal_layer_former is not None:
            former = mask_logits.get('former')
            if former is not None:
                values = self.proposal_layer_former.get_bev_mask_loss(
                    feature_dict['gt_bev_mask'], former)
                losses.update({'{}_former'.format(key): value
                               for key, value in values.items()})
        if self.use_props_supervision and self.proposal_layer_latter is not None:
            latter = mask_logits.get('latter')
            if latter is not None:
                values = self.proposal_layer_latter.get_bev_mask_loss(
                    feature_dict['gt_bev_mask'], latter)
                losses.update({'{}_latter'.format(key): value
                               for key, value in values.items()})
        if self.use_msk2d_supervision and self.rangeview_foreground is not None:
            losses.update(self.rangeview_foreground.get_range_view_mask_loss(
                feature_dict['bbox_Mask'], feature_dict['segmentation'],
                feature_dict['rangeview_logit']))

    def forward_train(self,
                      points=None,
                      img_metas=None,
                      gt_bboxes_3d=None,
                      gt_labels_3d=None,
                      img=None,
                      my_gt_depth=None,
                      **kwargs):
        if gt_bboxes_3d is None or gt_labels_3d is None:
            raise ValueError('object-query training requires current-frame GT')
        (frame_points, frame_img, frame_img_metas, frame_valid,
         batch_size) = self._split_sequence(points, img, img_metas)
        if len(gt_bboxes_3d) != batch_size or len(gt_labels_3d) != batch_size:
            raise ValueError('GT must contain one sequence per image')
        if any(len(seq) != self.seq_len for seq in gt_bboxes_3d) or any(
                len(seq) != self.seq_len for seq in gt_labels_3d):
            raise ValueError('GT sequences must match seq_len')

        frame_gt_boxes = [[sample[t] for sample in gt_bboxes_3d]
                          for t in range(self.seq_len)]
        frame_gt_labels = [[sample[t] for sample in gt_labels_3d]
                           for t in range(self.seq_len)]
        self._attach_frame_gt(
            frame_img_metas, frame_gt_boxes, frame_gt_labels)
        current_metas = frame_img_metas[-1]
        my_gt_depth = my_gt_depth[-1] if isinstance(my_gt_depth, list) else my_gt_depth

        state = None
        prediction = None
        current_features = None
        for t in range(self.seq_len):
            valid_t = frame_valid[t]
            history = t < self.seq_len - 1
            if history and not valid_t.any():
                continue
            if history:
                with torch.no_grad(), _batch_norm_eval(self):
                    features = self.extract_feat(
                        frame_points[t], frame_img[t], frame_img_metas[t],
                        is_valid_mask=valid_t, feat_or_dict=1,
                        curr_frame_supervision=False)
                observation = _detach_observation(
                    self._make_observation(
                        features, frame_img[t], frame_img_metas[t]))
            else:
                last_hist_valid = (frame_valid[-2] if self.seq_len > 1 else
                                   torch.ones(batch_size, dtype=torch.bool,
                                              device=img.device))
                features = self.extract_feat(
                    frame_points[t], frame_img[t], frame_img_metas[t],
                    is_valid_mask=last_hist_valid, feat_or_dict=1,
                    curr_frame_supervision=True)
                current_features = features
                observation = self._make_observation(
                    features, frame_img[t], frame_img_metas[t])

            prediction = self.pts_bbox_head.forward_frame(
                observation, state=state,
                valid_mask=(torch.ones(batch_size, dtype=torch.bool,
                                       device=img.device)
                            if not history else valid_t),
                deterministic=False)
            state = prediction['state']

        if prediction is None or current_features is None:
            raise RuntimeError('current frame did not execute')
        losses = self.pts_bbox_head.loss(
            prediction, frame_gt_boxes[-1], frame_gt_labels[-1])
        self._add_frontend_losses(
            losses, current_features, current_metas, my_gt_depth)
        return losses

    def simple_test(self, points, img_metas, img=None, rescale=False,
                    **kwargs):
        (frame_points, frame_img, frame_img_metas, frame_valid,
         batch_size) = self._split_sequence(points, img, img_metas)
        state = None
        prediction = None
        with torch.no_grad():
            for t in range(self.seq_len):
                valid_t = frame_valid[t]
                if t < self.seq_len - 1 and not valid_t.any():
                    continue
                with _batch_norm_eval(self):
                    features = self.extract_feat(
                        frame_points[t], frame_img[t], frame_img_metas[t],
                        is_valid_mask=valid_t, feat_or_dict=1,
                        curr_frame_supervision=t == self.seq_len - 1)
                observation = self._make_observation(
                    features, frame_img[t], frame_img_metas[t])
                prediction = self.pts_bbox_head.forward_frame(
                    observation, state=state,
                    valid_mask=(torch.ones(batch_size, dtype=torch.bool,
                                           device=img.device)
                                if t == self.seq_len - 1 else valid_t),
                    deterministic=True)
                state = prediction['state']
        if prediction is None:
            raise RuntimeError('current frame did not execute')

        bbox_list = self.pts_bbox_head.get_bboxes(
            prediction, frame_img_metas[-1], rescale=rescale)
        results = []
        for boxes, scores, labels in bbox_list:
            results.append({'pts_bbox': bbox3d2result(
                boxes, scores, labels)})
        return results


__all__ = ['ObjectQueryR4Det', 'load_frontend_checkpoint']
