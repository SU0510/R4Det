"""R4Det integration for the auxiliary object-query BEV branch.

The real query bank lives in :mod:`me_rssm.object_bev.bank` and the local
writer lives in :mod:`me_rssm.object_bev.geometry`.  This module only owns
sequence scheduling, loss aggregation, checkpoint restore, and the hand-off
between the writer and the original dense ``Anchor3DHead``.
"""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
from mmdet.models import DETECTORS

from mmdet3d.models.detectors.R4Det import R4Det
from me_rssm.object_query.detector import (
    ObjectQueryR4Det,
    _FRONTEND_PREFIXES,
    _batch_norm_eval,
    _detach_observation,
    _strip_module_prefix,
)
from .bank import ObjectBEVQueryBank
from .geometry import ObjectBEVWriter


DEFAULT_CHECKPOINT = (
    '/data/lurui/work_dirs/'
    'fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed0_20261022/'
    'epoch_24.pth')
_CHECKPOINT_PREFIXES = tuple(_FRONTEND_PREFIXES) + (
    'RCFusion.',
    'pts_bbox_head.',
)


def _build_module(spec, default_cls, **defaults):
    if isinstance(spec, nn.Module):
        return spec
    cfg = copy.deepcopy(dict(spec or {}))
    cfg.pop('type', None)
    for key, value in defaults.items():
        cfg.setdefault(key, value)
    return default_cls(**cfg)


def load_object_bev_checkpoint(module, checkpoint, map_location='cpu'):
    """Load only original frontend and dense-head tensors, exactly once."""
    payload = torch.load(checkpoint, map_location=map_location)
    if isinstance(payload, dict) and 'state_dict' in payload:
        payload = payload['state_dict']
    if not isinstance(payload, dict):
        raise TypeError('checkpoint must contain a state_dict mapping')

    source = {}
    for raw_key, value in payload.items():
        key = _strip_module_prefix(str(raw_key))
        if key in source:
            raise RuntimeError('duplicate checkpoint key after prefix strip: {}'.format(key))
        source[key] = value

    def selected_key(key):
        return any(key.startswith(prefix) for prefix in _CHECKPOINT_PREFIXES)

    target = module.state_dict()
    target_keys = {key for key in target if selected_key(key)}
    source_keys = {key for key in source if selected_key(key)}
    missing = sorted(target_keys - source_keys)
    if missing:
        raise RuntimeError(
            'checkpoint is missing {} frontend/head tensors: {}'.format(
                len(missing), missing[:8]))
    bad_shape = []
    for key in sorted(target_keys):
        src = source[key]
        if not torch.is_tensor(src) or tuple(src.shape) != tuple(target[key].shape):
            bad_shape.append(key)
    if bad_shape:
        raise RuntimeError('checkpoint shape mismatch: {}'.format(bad_shape[:8]))

    selected = {key: source[key] for key in sorted(target_keys)}
    incompatible = module.load_state_dict(selected, strict=False)
    if incompatible.unexpected_keys:
        raise RuntimeError('unexpected checkpoint keys: {}'.format(
            incompatible.unexpected_keys[:8]))
    if set(selected) != target_keys:
        raise RuntimeError('checkpoint tensors were not loaded exactly')
    return {
        'loaded': sorted(selected),
        'skipped': sorted(set(source) - set(selected)),
        'checkpoint': str(checkpoint),
    }


@DETECTORS.register_module()
class ObjectBEVR4Det(R4Det):
    """R4Det with an auxiliary query bank and local BEV write-back."""

    _normalise_sequence_inputs = staticmethod(
        ObjectQueryR4Det._normalise_sequence_inputs)
    _split_sequence = ObjectQueryR4Det._split_sequence
    _attach_frame_gt = staticmethod(ObjectQueryR4Det._attach_frame_gt)
    _valid_image_hw = ObjectQueryR4Det._valid_image_hw
    _add_frontend_losses = ObjectQueryR4Det._add_frontend_losses

    def __init__(self,
                 object_bev_bank=None,
                 object_bev_writer=None,
                 frontend_checkpoint=DEFAULT_CHECKPOINT,
                 use_history=True,
                 object_bev_aux_weight=1.0,
                 **kwargs):
        if kwargs.get('temporal_fusion') is not None:
            raise ValueError('ObjectBEVR4Det requires temporal_fusion=None')
        if kwargs.get('img_rpn_head') is not None or kwargs.get('img_roi_head') is not None:
            raise ValueError('object-BEV detector requires the no2d base')
        object.__setattr__(self, 'frontend_checkpoint', frontend_checkpoint)
        object.__setattr__(self, 'frontend_load_report', {})
        object.__setattr__(self, '_shared_init_done', False)
        object.__setattr__(self, 'use_history', bool(use_history))
        object.__setattr__(self, 'object_bev_aux_weight', float(object_bev_aux_weight))
        super().__init__(**kwargs)
        if self.temporal_fusion is not None:
            raise ValueError('parent constructed an unexpected dense temporal fusion')
        if type(self.pts_bbox_head).__name__ != 'Anchor3DHead':
            raise TypeError('pts_bbox_head must remain Anchor3DHead')
        if self.with_rpn or self.with_roi_head:
            raise ValueError('object-BEV detector requires the no2d base')
        if self.freeze_images or self.freeze_depths or self.freeze_radars:
            raise ValueError('current frontend must remain trainable')

        pc_range = tuple(self.point_cloud_range)
        depth_range = tuple(self.grid_config.get('dbound', (1, 73, 1)))
        aggregation = dict(
            type='ObjectGeometryAggregation',
            feature_dim=128,
            img_channels=[self.img_channels] * 5,
            bev_channels=self.img_channels,
            pc_range=list(pc_range),
            depth_range=depth_range,
            num_learnable_points=6,
            bev_x_is_height=False,
        )
        self.object_bev_bank = _build_module(
            object_bev_bank, ObjectBEVQueryBank,
            num_classes=self.num_classes,
            pc_range=pc_range,
            aggregation=aggregation,
            state_mode='rssm')
        self.object_bev_writer = _build_module(
            object_bev_writer, ObjectBEVWriter,
            bev_channels=self.img_channels,
            pc_range=pc_range,
            support_scale=2.0,
            chunk_size=8)

    def init_weights(self):
        """Initialize once and restore frontend + original dense head once."""
        if self._shared_init_done:
            return
        super().init_weights()
        if self.frontend_checkpoint:
            self.frontend_load_report = load_object_bev_checkpoint(
                self, self.frontend_checkpoint)
        self._shared_init_done = True

    def _make_observation(self, feature_dict, img, img_metas):
        observation = ObjectQueryR4Det._make_observation(
            self, feature_dict, img, img_metas)
        aggregation = getattr(self.object_bev_bank, 'aggregation', None)
        if aggregation is not None and hasattr(aggregation, 'bev_x_is_height'):
            expected = ((self.bev_w_, self.bev_h_)
                        if not aggregation.bev_x_is_height
                        else (self.bev_h_, self.bev_w_))
            if tuple(observation['bev'].shape[-2:]) != expected:
                raise ValueError(
                    'BEV axes {} disagree with H=y/W=x expectation {}'.format(
                        tuple(observation['bev'].shape[-2:]), expected))
        return observation

    def _extract_frame_features(self, points, img, img_metas, valid_mask,
                                history):
        if not history:
            return self.extract_feat(
                points, img, img_metas, is_valid_mask=valid_mask,
                feat_or_dict=1, curr_frame_supervision=True)
        with torch.no_grad(), _batch_norm_eval(self):
            return self.extract_feat(
                points, img, img_metas, is_valid_mask=valid_mask,
                feat_or_dict=1, curr_frame_supervision=False)

    def _bank_frame(self, features, img, img_metas, state, frame_valid,
                    deterministic, detach_observation):
        observation = self._make_observation(features, img, img_metas)
        if detach_observation:
            observation = _detach_observation(observation)
        prediction = self.object_bev_bank.forward_frame(
            observation, state=state, valid_mask=frame_valid,
            deterministic=deterministic)
        if not isinstance(prediction, dict):
            raise TypeError('ObjectBEVQueryBank.forward_frame must return dict')
        return prediction, observation

    @staticmethod
    def _confidence(prediction):
        return prediction['all_cls_scores'][-1].sigmoid().amax(dim=-1)

    @staticmethod
    def _slice_current_ignore(gt_bboxes_ignore, seq_len):
        if gt_bboxes_ignore is None:
            return None
        result = []
        for value in gt_bboxes_ignore:
            if isinstance(value, (list, tuple)) and len(value) == seq_len:
                result.append(value[-1])
            else:
                result.append(value)
        return result

    @staticmethod
    def _current_frame_value(value, seq_len, frames_are_lists=True):
        if value is None:
            return None
        if frames_are_lists and isinstance(value, (list, tuple)) and len(value) == seq_len:
            return value[-1]
        return value

    @staticmethod
    def _correct_reg_feats(reg_feats, residual):
        if reg_feats is None:
            return None
        if isinstance(reg_feats, torch.Tensor):
            reg_feats = [reg_feats]
        corrected = []
        for index, feat in enumerate(reg_feats):
            if tuple(feat.shape) != tuple(residual.shape):
                raise ValueError(
                    'reg_feats shape mismatch with writer residual at level '
                    '{}: {} != {}'.format(index, tuple(feat.shape), tuple(residual.shape)))
            corrected.append(feat + residual)
        return corrected

    @staticmethod
    def _add_aux_entry(output, key, value, valid_weight, aux_weight):
        name = 'object_bev.' + key
        weighted = value * valid_weight
        if key.startswith('loss'):
            weighted = weighted * aux_weight
        output[name] = output.get(name, value.new_zeros(())) + weighted

    def forward_train(self,
                      points=None,
                      img_metas=None,
                      gt_bboxes_3d=None,
                      gt_labels_3d=None,
                      img=None,
                      gt_bboxes_ignore=None,
                      bev_semantic_mask=None,
                      my_gt_depth=None,
                      **kwargs):
        if gt_bboxes_3d is None or gt_labels_3d is None:
            raise ValueError('object-BEV training requires current-frame GT')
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
        self._attach_frame_gt(frame_img_metas, frame_gt_boxes, frame_gt_labels)

        state = None
        records = []
        current_features = None
        current_prediction = None
        for t in range(self.seq_len):
            valid_t = frame_valid[t]
            history = t < self.seq_len - 1
            if history and not valid_t.any():
                continue
            features = self._extract_frame_features(
                frame_points[t], frame_img[t], frame_img_metas[t],
                valid_t, history=history)
            bank_state = state if self.use_history else None
            prediction, _ = self._bank_frame(
                features, frame_img[t], frame_img_metas[t], bank_state,
                valid_t, deterministic=False, detach_observation=history)
            state = prediction['state']
            records.append((prediction, frame_gt_boxes[t],
                            frame_gt_labels[t], int(valid_t.sum().item())))
            if not history:
                current_features = features
                current_prediction = prediction

        if current_features is None or current_prediction is None:
            raise RuntimeError('current frame did not execute')

        losses = {}
        total_valid = sum(item[3] for item in records)
        if total_valid:
            for prediction, gt_boxes_t, gt_labels_t, valid_count in records:
                if valid_count == 0:
                    continue
                current = self.object_bev_bank.loss_aux(
                    prediction, gt_boxes_t, gt_labels_t)
                valid_weight = float(valid_count) / float(total_valid)
                for key, value in current.items():
                    if not torch.is_tensor(value):
                        value = prediction['final_features'].new_tensor(float(value))
                    if 'count' in key:
                        name = 'object_bev.' + key
                        losses[name] = losses.get(
                            name, value.new_zeros(())) + value
                    else:
                        self._add_aux_entry(
                            losses, key, value, valid_weight,
                            self.object_bev_aux_weight)

        anchors = current_prediction['all_anchors'][-1]
        decoded = current_prediction['decoded']
        query_valid = current_prediction['query_valid_mask']
        corrected_bev, writer_diagnostics = self.object_bev_writer(
            current_features['pts_feats'][0], anchors, decoded,
            self._confidence(current_prediction), query_valid)
        residual = writer_diagnostics['residual']
        dense_features = dict(current_features)
        dense_features['pts_feats'] = [
            corrected_bev] + list(current_features['pts_feats'][1:])
        reg_feats = current_features.get('rssm_pre_fusion_feats')
        if reg_feats is not None:
            reg_feats = self._correct_reg_feats(reg_feats, residual)

        current_metas = frame_img_metas[-1]
        current_gt_boxes = frame_gt_boxes[-1]
        current_gt_labels = frame_gt_labels[-1]
        current_ignore = self._slice_current_ignore(
            gt_bboxes_ignore, self.seq_len)
        point_losses, _ = self.forward_pts_train(
            dense_features['pts_feats'], current_gt_boxes, current_gt_labels,
            current_metas, current_ignore, bev_semantic_mask,
            reg_feats=reg_feats)
        losses.update(point_losses)
        current_my_gt_depth = self._current_frame_value(
            my_gt_depth, self.seq_len)
        self._add_frontend_losses(
            losses, current_features, current_metas, current_my_gt_depth)

        valid_queries = query_valid.bool()
        kl_raw = current_prediction.get('kl_raw')
        if kl_raw is None:
            kl_raw = current_prediction['final_features'].detach().sum() * 0.0
        else:
            kl_raw = kl_raw.detach()
        if kl_raw.dim() == 2:
            kl_raw = kl_raw.masked_fill(~valid_queries, 0.0).sum() / (
                valid_queries.sum().clamp(min=1).to(kl_raw.dtype))
        losses['object_bev.kl_raw'] = kl_raw
        zero = current_prediction['final_features'].detach().sum() * 0.0
        free_nats_fraction = current_prediction.get('free_nats_fraction', zero)
        posterior_std_mean = current_prediction.get('posterior_std_mean', zero)
        losses['object_bev.free_nats_fraction'] = free_nats_fraction.detach()
        losses['object_bev.posterior_std_mean'] = posterior_std_mean.detach()
        losses['object_bev.write_l1'] = writer_diagnostics['write_l1'].detach()
        losses['object_bev.support_fraction'] = writer_diagnostics['support_fraction'].detach()
        return losses

    def simple_test(self, points, img_metas, img=None, rescale=False,
                    **kwargs):
        (frame_points, frame_img, frame_img_metas, frame_valid,
         batch_size) = self._split_sequence(points, img, img_metas)
        state = None
        current_features = None
        current_prediction = None
        current_metas = None
        with torch.no_grad():
            start = self.seq_len - 1 if not self.use_history else 0
            for t in range(start, self.seq_len):
                valid_t = frame_valid[t]
                history = t < self.seq_len - 1
                if history and not valid_t.any():
                    continue
                with _batch_norm_eval(self):
                    features = self.extract_feat(
                        frame_points[t], frame_img[t], frame_img_metas[t],
                        is_valid_mask=valid_t, feat_or_dict=1,
                        curr_frame_supervision=t == self.seq_len - 1)
                bank_state = state if self.use_history else None
                prediction, _ = self._bank_frame(
                    features, frame_img[t], frame_img_metas[t], bank_state,
                    valid_t, deterministic=True, detach_observation=False)
                state = prediction['state']
                if not history:
                    current_features = features
                    current_prediction = prediction
                    current_metas = frame_img_metas[t]
        if current_features is None or current_prediction is None or current_metas is None:
            raise RuntimeError('current frame did not execute')

        anchors = current_prediction['all_anchors'][-1]
        decoded = current_prediction['decoded']
        query_valid = current_prediction['query_valid_mask']
        corrected_bev, writer_diagnostics = self.object_bev_writer(
            current_features['pts_feats'][0], anchors, decoded,
            self._confidence(current_prediction), query_valid)
        dense_feats = [corrected_bev] + list(current_features['pts_feats'][1:])
        reg_feats = current_features.get('rssm_pre_fusion_feats')
        if reg_feats is not None:
            reg_feats = self._correct_reg_feats(
                reg_feats, writer_diagnostics['residual'])
        bbox_results, _ = self.simple_test_pts(
            dense_feats, current_metas, rescale=rescale, reg_feats=reg_feats)
        return [{'pts_bbox': result} for result in bbox_results]


__all__ = [
    'DEFAULT_CHECKPOINT',
    'ObjectBEVR4Det',
    'load_object_bev_checkpoint',
]
