#!/usr/bin/env python3
"""Stage-A read-only audit of Car/Truck class-conditioned candidates.

For every moderate Truck GT this script answers where a usable candidate was
lost: raw geometry, pre-topK selection, per-class NMS, final max_num, class
identity, or score ranking.  The deployed forward/postprocess is reproduced
bit-for-bit and never modified.

Official claims are limited to KITTI per-frame matching at the source
best-F1 operating point.  This is not a full counterfactual AP experiment.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import pickle
import sys
import time
from collections import Counter
from pathlib import Path

import numba
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.audit_pre_nms_recall import (  # noqa: E402
    select_indices, sha256_file, tensor_digest, write_json)
from tools.audit_pre_nms_match_quality import moderate_flags  # noqa: E402
from tools.pre_nms_geometry import pairwise_iou64  # noqa: E402

MODEL_CLASSES = ('Pedestrian', 'Cyclist', 'Car', 'Truck')
CAR = 2
TRUCK = 3
STRICT_3D_OVERLAP = 0.5
DIAGNOSTIC_REASONABLE_IOU = 0.1
MODERATE_DIFFICULTY = 1
SCORE_LEVELS = (0.01, 0.05, 0.10, 0.25)
STATUS_IGNORED_CLASS = -1
STATUS_BELOW_SCORE = 0
STATUS_TP = 1
STATUS_IGNORED_GT = 2
STATUS_DONTCARE = 3
STATUS_DUPLICATE_FP = 4
STATUS_BACKGROUND_FP = 5


def _cfg_get(cfg, key, default=None):
    return cfg.get(key, default)


def _finite_float(value, default=None):
    value = float(value)
    return value if np.isfinite(value) else default


def _rank_desc(values, value):
    values = np.asarray(values)
    return 1 + int(np.count_nonzero(values > value))


def _limit_period_torch(value, offset=0.5, period=np.pi):
    import torch
    return value - torch.floor(value / period + offset) * period


def _drop_detection(anno, index):
    """Return a copied KITTI anno with one detection removed."""
    count = len(anno['name'])
    out = {}
    for key, value in anno.items():
        if isinstance(value, np.ndarray) and value.shape[:1] == (count,):
            keep = np.arange(count) != int(index)
            out[key] = value[keep]
        else:
            out[key] = copy.deepcopy(value)
    return out


def _append_detection(anno, source, source_index, name, score):
    """Append one detection copied from ``source[source_index]``."""
    out = {key: copy.deepcopy(value) for key, value in anno.items()}
    for key in ('name', 'truncated', 'occluded', 'alpha', 'bbox',
                'dimensions', 'location', 'rotation_y', 'score',
                'sample_idx'):
        if key not in out:
            continue
        old = np.asarray(out[key])
        if key == 'name':
            value = np.asarray([name], dtype=old.dtype)
        elif key == 'score':
            value = np.asarray([score], dtype=old.dtype)
        elif key == 'sample_idx':
            value = np.asarray([source[key][source_index]], dtype=old.dtype)
        else:
            value = np.asarray([source[key][source_index]], dtype=old.dtype)
        out[key] = np.concatenate((old, value), axis=0)
    return out


def _pick_best(values, mask=None, prefer='max'):
    values = np.asarray(values)
    if mask is None:
        mask = np.ones(len(values), dtype=bool)
    else:
        mask = np.asarray(mask, dtype=bool)
    ids = np.flatnonzero(mask)
    if not len(ids):
        return -1
    if prefer == 'max':
        local = int(ids[np.argmax(values[ids])])
    else:
        local = int(ids[np.argmin(values[ids])])
    return local


def classify_truck_geometry(raw_argmax, raw_iou, truck_score,
                            pre_present, after_truck_present,
                            final_truck_present, truck_second_present,
                            score_levels=SCORE_LEVELS):
    """Pure hierarchical geometry-stage reason used by tests and the audit."""
    raw_argmax = np.asarray(raw_argmax, dtype=np.int64)
    raw_iou = np.asarray(raw_iou, dtype=np.float64)
    truck_score = np.asarray(truck_score, dtype=np.float64)
    pre_present = np.asarray(pre_present, dtype=bool)
    after_truck_present = np.asarray(after_truck_present, dtype=bool)
    final_truck_present = np.asarray(final_truck_present, dtype=bool)
    truck_second_present = np.asarray(truck_second_present, dtype=bool)
    if not (len(raw_argmax) == len(raw_iou) == len(truck_score) ==
            len(pre_present) == len(after_truck_present) ==
            len(final_truck_present) == len(truck_second_present)):
        raise ValueError('candidate reason arrays disagree')

    reachable = raw_iou > STRICT_3D_OVERLAP
    mask_truck = raw_argmax == TRUCK
    mask_car_second = (raw_argmax == CAR) & truck_second_present
    flags = {
        'final_truck_geometry_reachable': bool(np.any(reachable & final_truck_present)),
        'final_car_geometry_reachable': bool(np.any(reachable & ~final_truck_present)),
        'argmax_truck_reachable': bool(np.any(reachable & mask_truck)),
        'argmax_truck_topk_lost': bool(np.any(reachable & mask_truck & ~pre_present)),
        'argmax_truck_nms_lost': bool(np.any(reachable & mask_truck & pre_present & ~after_truck_present)),
        'argmax_truck_maxnum_lost': bool(np.any(reachable & mask_truck & after_truck_present & ~final_truck_present)),
        'car_argmax_truck_second_reachable': bool(np.any(reachable & mask_car_second)),
        'other_argmax_truck_second_reachable': bool(np.any(reachable & ~mask_truck & ~mask_car_second)),
    }
    for level in score_levels:
        flags['truck_score_ge_%g_reachable' % level] = bool(
            np.any(reachable & (truck_score > level)))

    if flags['final_truck_geometry_reachable']:
        reason = 'final_truck_geometry_reachable'
    elif flags['argmax_truck_topk_lost']:
        reason = 'argmax_truck_geometry_lost_by_topk'
    elif flags['argmax_truck_nms_lost']:
        reason = 'argmax_truck_geometry_lost_by_nms'
    elif flags['argmax_truck_maxnum_lost']:
        reason = 'argmax_truck_geometry_lost_by_max_num'
    elif flags['car_argmax_truck_second_reachable']:
        reason = 'car_argmax_truck_second_geometry_reachable'
    elif flags['other_argmax_truck_second_reachable']:
        reason = 'other_argmax_truck_second_geometry_reachable'
    elif len(raw_iou) and float(raw_iou.max()) > .25:
        reason = 'geometry_between_0_25_and_0_5'
    elif len(raw_iou) and float(raw_iou.max()) > DIAGNOSTIC_REASONABLE_IOU:
        reason = 'geometry_between_0_1_and_0_25'
    elif len(raw_iou) and float(raw_iou.max()) > 0:
        reason = 'geometry_only_at_or_below_0_1'
    else:
        reason = 'no_raw_candidate'
    return reason, flags


def _decode_all_candidates(head, cls_scores, bbox_preds, dir_preds, anchors,
                           nms_pre):
    """Decode all raw candidates and the deployed pre-topK subset."""
    import torch
    raw_boxes, raw_base_boxes, raw_scores = [], [], []
    raw_levels, raw_local_ids = [], []
    pre_rows, pre_levels, pre_local_ids, pre_raw_ids = [], [], [], []
    per_level = []
    offset = 0
    if dir_preds is None:
        dir_preds = [None] * len(cls_scores)
    for level, (cls_score, bbox_pred, dir_pred, anchor) in enumerate(
            zip(cls_scores, bbox_preds, dir_preds, anchors)):
        scores = cls_score.permute(1, 2, 0).reshape(-1, head.num_classes).sigmoid()
        base_boxes = head.bbox_coder.decode(
            anchor, bbox_pred.permute(1, 2, 0).reshape(-1, head.box_code_size))
        if dir_pred is not None:
            direction = dir_pred.permute(1, 2, 0).reshape(-1, 2).argmax(dim=1)
        else:
            direction = torch.zeros(len(base_boxes), dtype=torch.long,
                                    device=base_boxes.device)
        boxes = base_boxes.clone()
        dir_rot = _limit_period_torch(boxes[:, 6] - head.dir_offset,
                                      head.dir_limit_offset, np.pi)
        boxes[:, 6] = dir_rot + head.dir_offset + np.pi * direction.to(boxes.dtype)
        if not torch.isfinite(scores).all() or not torch.isfinite(boxes[:, :7]).all():
            raise ArithmeticError('nonfinite raw candidate')
        local = torch.arange(len(scores), device=scores.device)
        if nms_pre > 0 and len(scores) > nms_pre:
            local = scores.max(1).values.topk(nms_pre).indices
        raw_boxes.append(boxes.detach().float().cpu())
        raw_base_boxes.append(base_boxes.detach().float().cpu())
        raw_scores.append(scores.detach().float().cpu())
        raw_levels.append(torch.full((len(scores),), level, dtype=torch.int16))
        raw_local_ids.append(torch.arange(len(scores), dtype=torch.int32))
        pre_rows.append(local.detach().cpu())
        pre_levels.append(torch.full((len(local),), level, dtype=torch.int16))
        pre_local_ids.append(local.detach().int().cpu())
        pre_raw_ids.append(local.detach().cpu().long() + offset)
        per_level.append(dict(level=level, raw_count=len(scores), pre_count=len(local)))
        offset += len(scores)
    result = dict(
        raw_boxes=torch.cat(raw_boxes).numpy(),
        raw_base_boxes=torch.cat(raw_base_boxes).numpy(),
        raw_scores=torch.cat(raw_scores).numpy(),
        raw_levels=torch.cat(raw_levels).numpy(),
        raw_local_ids=torch.cat(raw_local_ids).numpy(),
        pre_boxes=torch.cat([raw_boxes[level][rows] for level, rows in
                             enumerate(pre_rows)]).numpy(),
        pre_base_boxes=torch.cat([raw_base_boxes[level][rows] for level, rows in
                                  enumerate(pre_rows)]).numpy(),
        pre_scores=torch.cat([raw_scores[level][rows] for level, rows in
                              enumerate(pre_rows)]).numpy(),
        pre_levels=torch.cat(pre_levels).numpy(),
        pre_local_ids=torch.cat(pre_local_ids).numpy(),
        pre_raw_ids=torch.cat(pre_raw_ids).numpy(),
        per_level=per_level,
    )
    # ``pre_boxes`` above must be decoded subsets, not level-major raw tensors.
    result['pre_boxes'] = np.concatenate([
        raw_boxes[level][rows].numpy() for level, rows in enumerate(pre_rows)])
    result['pre_base_boxes'] = np.concatenate([
        raw_base_boxes[level][rows].numpy() for level, rows in enumerate(pre_rows)])
    result['pre_scores'] = np.concatenate([
        raw_scores[level][rows].numpy() for level, rows in enumerate(pre_rows)])
    return result


def _replay_multiclass_nms(head, decoded, input_meta, cfg):
    """Exact multiclass NMS replay retaining raw-candidate identities."""
    import torch
    from mmdet3d.core import nms_bev, nms_normal_bev, xywhr2xyxyr
    if not head.use_sigmoid_cls:
        raise ValueError('Stage-A audit requires sigmoid class scores')
    pre_boxes = torch.from_numpy(decoded['pre_boxes']).cuda()
    pre_base_boxes = torch.from_numpy(decoded['pre_base_boxes']).cuda()
    pre_scores = torch.from_numpy(decoded['pre_scores']).cuda()
    pre_raw_ids = torch.from_numpy(decoded['pre_raw_ids']).cuda()
    box_type = input_meta['box_type_3d']
    boxes_for_nms = xywhr2xyxyr(
        box_type(pre_base_boxes, box_dim=pre_base_boxes.shape[-1]).bev)
    score_thr = float(_cfg_get(cfg, 'score_thr', 0.))
    nms_thr = float(_cfg_get(cfg, 'nms_thr', .2))
    use_rotate_nms = bool(_cfg_get(cfg, 'use_rotate_nms', True))
    nms_func = nms_bev if use_rotate_nms else nms_normal_bev
    after_boxes, after_scores, after_labels, after_raw_ids = [], [], [], []
    for class_id in range(head.num_classes):
        class_mask = pre_scores[:, class_id] > score_thr
        if not bool(class_mask.any()):
            continue
        class_scores = pre_scores[class_mask, class_id]
        selected = nms_func(boxes_for_nms[class_mask], class_scores, nms_thr)
        after_boxes.append(pre_boxes[class_mask][selected])
        after_scores.append(class_scores[selected])
        after_labels.append(torch.full((len(selected),), class_id,
                                       dtype=torch.long, device=pre_scores.device))
        after_raw_ids.append(pre_raw_ids[class_mask][selected])
    if after_boxes:
        after_boxes = torch.cat(after_boxes)
        after_scores = torch.cat(after_scores)
        after_labels = torch.cat(after_labels)
        after_raw_ids = torch.cat(after_raw_ids)
        final_boxes, final_scores, final_labels, final_raw_ids = (
            after_boxes, after_scores, after_labels, after_raw_ids)
        max_num = int(_cfg_get(cfg, 'max_num', 300))
        if len(final_boxes) > max_num:
            order = final_scores.sort(descending=True).indices[:max_num]
            final_boxes = final_boxes[order]
            final_scores = final_scores[order]
            final_labels = final_labels[order]
            final_raw_ids = final_raw_ids[order]
    else:
        after_boxes = pre_boxes.new_zeros((0, pre_boxes.shape[-1]))
        after_scores = pre_boxes.new_zeros((0,))
        after_labels = torch.zeros(0, dtype=torch.long, device=pre_boxes.device)
        after_raw_ids = torch.zeros(0, dtype=torch.long, device=pre_boxes.device)
        final_boxes = after_boxes
        final_scores = after_scores
        final_labels = after_labels
        final_raw_ids = after_raw_ids
    return dict(
        after_boxes=after_boxes.detach().cpu().numpy(),
        after_scores=after_scores.detach().cpu().numpy(),
        after_labels=after_labels.detach().cpu().numpy(),
        after_raw_ids=after_raw_ids.detach().cpu().numpy(),
        final_boxes=final_boxes.detach().cpu().numpy(),
        final_scores=final_scores.detach().cpu().numpy(),
        final_labels=final_labels.detach().cpu().numpy(),
        final_raw_ids=final_raw_ids.detach().cpu().numpy(),
    )


def _assert_output_matches(name, replay, outputs, tolerance=2e-6):
    boxes, scores, labels = outputs[:3]
    boxes = boxes.tensor.detach().float().cpu().numpy() if hasattr(boxes, 'tensor') else np.asarray(boxes)
    scores = scores.detach().float().cpu().numpy() if hasattr(scores, 'detach') else np.asarray(scores)
    labels = labels.detach().long().cpu().numpy() if hasattr(labels, 'detach') else np.asarray(labels)
    if replay['boxes'].shape != boxes.shape:
        raise AssertionError('%s box shape %r != %r' % (name, replay['boxes'].shape, boxes.shape))
    if not np.allclose(replay['boxes'], boxes, atol=tolerance, rtol=0):
        error = float(np.max(np.abs(replay['boxes'] - boxes))) if boxes.size else 0.
        raise AssertionError('%s box replay mismatch: %.3g' % (name, error))
    if not np.array_equal(replay['scores'], scores):
        raise AssertionError('%s score replay mismatch' % name)
    if not np.array_equal(replay['labels'], labels):
        raise AssertionError('%s label replay mismatch' % name)


class Capture:
    def __init__(self, head):
        self.head = head
        self.record = None
        self.calls = 0
        self.original = head.get_bboxes_single
        self.enabled = True

    def __enter__(self):
        def wrapped(cls_scores, bbox_preds, dir_cls_preds, anchors, input_meta,
                    cfg=None, rescale=False, iou_scores=None):
            if not self.enabled:
                return self.original(cls_scores, bbox_preds, dir_cls_preds,
                                     anchors, input_meta, cfg, rescale,
                                     iou_scores=iou_scores)
            self.calls += 1
            actual_cfg = self.head.test_cfg if cfg is None else cfg
            result = self.original(cls_scores, bbox_preds, dir_cls_preds,
                                   anchors, input_meta, cfg, rescale,
                                   iou_scores=iou_scores)
            unchanged = tensor_digest(result)
            decoded = _decode_all_candidates(
                self.head, cls_scores, bbox_preds, dir_cls_preds, anchors,
                int(_cfg_get(actual_cfg, 'nms_pre', -1)))
            replay = _replay_multiclass_nms(self.head, decoded, input_meta, actual_cfg)
            _assert_output_matches('final', dict(
                boxes=replay['final_boxes'], scores=replay['final_scores'],
                labels=replay['final_labels']), result)
            unlimited_cfg = copy.deepcopy(actual_cfg)
            unlimited_cfg['max_num'] = len(decoded['pre_boxes']) * self.head.num_classes + 1
            unlimited = self.original(cls_scores, bbox_preds, dir_cls_preds,
                                      anchors, input_meta, unlimited_cfg, rescale,
                                      iou_scores=iou_scores)
            _assert_output_matches('after_nms', dict(
                boxes=replay['after_boxes'], scores=replay['after_scores'],
                labels=replay['after_labels']), unlimited)
            if tensor_digest(result) != unchanged:
                raise AssertionError('diagnostic replay mutated deployed output')
            boxes = result[0]
            replay['box_type_3d'] = type(boxes)
            self.record = dict(
                sample_idx=str(input_meta.get('sample_idx')),
                score_thr=float(_cfg_get(actual_cfg, 'score_thr', 0.)),
                nms_thr=float(_cfg_get(actual_cfg, 'nms_thr', .2)),
                nms_pre=int(_cfg_get(actual_cfg, 'nms_pre', -1)),
                max_num=int(_cfg_get(actual_cfg, 'max_num', 300)),
                decoded=decoded,
                replay=replay,
                output=result,
                unlimited=unlimited,
            )
            return result
        self.head.get_bboxes_single = wrapped
        return self

    def __exit__(self, *exc):
        self.head.get_bboxes_single = self.original


def kitti_from_output(dataset, output, info):
    """Reproduce TJ4DDataset.convert_valid_bboxes while retaining indices."""
    import torch
    from mmdet3d.core.bbox import Box3DMode, LiDARInstance3DBoxes, points_cam2img
    box_preds = output['boxes_3d']
    scores = output['scores_3d']
    labels = output['labels_3d']
    if len(box_preds) == 0:
        empty = {
            'name': np.asarray([], dtype='<U16'),
            'truncated': np.asarray([], dtype=np.float32),
            'occluded': np.asarray([], dtype=np.int32),
            'alpha': np.asarray([], dtype=np.float32),
            'bbox': np.zeros((0, 4), dtype=np.float32),
            'dimensions': np.zeros((0, 3), dtype=np.float32),
            'location': np.zeros((0, 3), dtype=np.float32),
            'rotation_y': np.asarray([], dtype=np.float32),
            'score': np.asarray([], dtype=np.float32),
            'sample_idx': np.asarray([], dtype=np.int64),
        }
        return empty, np.zeros(0, dtype=np.int64)
    boxes = LiDARInstance3DBoxes(box_preds.tensor.clone(), box_dim=box_preds.box_dim)
    boxes.limit_yaw(offset=.5, period=np.pi * 2)
    if len(boxes) == 0:
        raise AssertionError('unexpected empty box container')
    rect = info['calib']['R0_rect'].astype(np.float32)
    trv2c = info['calib']['Tr_velo_to_cam'].astype(np.float32)
    p2 = boxes.tensor.new_tensor(info['calib']['P2'].astype(np.float32))
    camera = boxes.convert_to(Box3DMode.CAM, rect @ trv2c)
    corners = camera.corners
    image_corners = points_cam2img(corners, p2)
    minxy = torch.min(image_corners, dim=1)[0]
    maxxy = torch.max(image_corners, dim=1)[0]
    bbox = torch.cat([minxy, maxxy], dim=1)
    image_shape = boxes.tensor.new_tensor(info['image']['image_shape'])
    valid_camera = ((bbox[:, 0] < image_shape[1]) &
                    (bbox[:, 1] < image_shape[0]) &
                    (bbox[:, 2] > 0) & (bbox[:, 3] > 0))
    limit_range = boxes.tensor.new_tensor(dataset.pcd_limit_range)
    valid_pcd = ((boxes.center > limit_range[:3]) &
                 (boxes.center < limit_range[3:])).all(-1)
    valid = valid_camera & valid_pcd
    valid_indices = torch.nonzero(valid, as_tuple=False).flatten()
    if not len(valid_indices):
        return kitti_from_output(dataset, {
            'boxes_3d': boxes[:0], 'scores_3d': scores[:0],
            'labels_3d': labels[:0]}, info)
    bbox = bbox[valid_indices].clone()
    image_shape2 = info['image']['image_shape'][:2]
    bbox[:, 2:] = torch.minimum(
        bbox[:, 2:], boxes.tensor.new_tensor(
            np.ascontiguousarray(image_shape2[::-1])))
    bbox[:, :2] = torch.maximum(
        bbox[:, :2], boxes.tensor.new_tensor([0, 0]))
    camera_np = camera[valid_indices].tensor.detach().cpu().numpy()
    lidar_np = boxes[valid_indices].tensor.detach().cpu().numpy()
    score_np = scores[valid_indices].detach().cpu().numpy()
    label_np = labels[valid_indices].detach().cpu().numpy()
    sample_idx = info['image']['image_idx']
    names = np.asarray([dataset.CLASSES[int(x)] for x in label_np], dtype='<U16')
    alpha = (-np.arctan2(-lidar_np[:, 1], lidar_np[:, 0]) + camera_np[:, 6]).astype(np.float32)
    anno = {
        'name': names,
        'truncated': np.zeros(len(names), dtype=np.float32),
        'occluded': np.zeros(len(names), dtype=np.int32),
        'alpha': alpha,
        'bbox': bbox.detach().cpu().numpy().astype(np.float32),
        'dimensions': camera_np[:, 3:6].astype(np.float32),
        'location': camera_np[:, :3].astype(np.float32),
        'rotation_y': camera_np[:, 6].astype(np.float32),
        'score': score_np.astype(np.float32),
        'sample_idx': np.full(len(names), sample_idx, dtype=np.int64),
    }
    return anno, valid_indices.cpu().numpy().astype(np.int64)


def _state_lookup(decoded, replay):
    pre = {int(raw_id): i for i, raw_id in enumerate(decoded['pre_raw_ids'])}
    after = {(int(raw_id), int(label)): i for i, (raw_id, label) in enumerate(
        zip(replay['after_raw_ids'], replay['after_labels']))}
    final = {(int(raw_id), int(label)): i for i, (raw_id, label) in enumerate(
        zip(replay['final_raw_ids'], replay['final_labels']))}
    return pre, after, final


def _class_state(raw_id, class_id, decoded, replay, pre_lookup,
                 after_lookup, final_lookup):
    raw_score = float(decoded['raw_scores'][raw_id, class_id])
    out = dict(
        raw=True,
        raw_score=raw_score,
        raw_rank=_rank_desc(decoded['raw_scores'][:, class_id], raw_score),
        pre=False, after_nms=False, final=False,
        pre_index=None, after_nms_index=None, final_index=None,
        pre_score=None, after_nms_score=None, final_score=None,
        pre_rank=None, after_nms_rank=None, final_rank=None,
    )
    pre_index = pre_lookup.get(raw_id)
    if pre_index is not None:
        out.update(pre=True, pre_index=int(pre_index), pre_score=raw_score,
                   pre_rank=_rank_desc(decoded['pre_scores'][:, class_id], raw_score))
    after_index = after_lookup.get((raw_id, class_id))
    if after_index is not None:
        class_mask = replay['after_labels'] == class_id
        out.update(after_nms=True, after_nms_index=int(after_index),
                   after_nms_score=float(replay['after_scores'][after_index]),
                   after_nms_rank=_rank_desc(replay['after_scores'][class_mask],
                                             replay['after_scores'][after_index]))
    final_index = final_lookup.get((raw_id, class_id))
    if final_index is not None:
        class_mask = replay['final_labels'] == class_id
        out.update(final=True, final_index=int(final_index),
                   final_score=float(replay['final_scores'][final_index]),
                   final_rank=_rank_desc(replay['final_scores'][class_mask],
                                         replay['final_scores'][final_index]))
    return out


def _candidate_shortlist(raw_iou_column, decoded, replay, pre_lookup,
                         after_lookup, final_lookup, score_thr):
    raw_scores = decoded['raw_scores']
    argmax = raw_scores.argmax(axis=1)
    second = np.argsort(-raw_scores, axis=1)[:, 1]
    reasons = {}

    def add(index, reason):
        if index is None or index < 0:
            return
        reasons.setdefault(int(index), []).append(reason)

    add(_pick_best(raw_iou_column), 'best_raw_iou')
    add(_pick_best(raw_iou_column, argmax == TRUCK), 'best_argmax_truck_iou')
    add(_pick_best(raw_iou_column, (argmax == CAR) & (second == TRUCK)),
        'best_car_argmax_truck_second_iou')
    add(int(raw_scores[:, TRUCK].argmax()), 'best_raw_truck_score')
    for level in SCORE_LEVELS:
        mask = (raw_iou_column > STRICT_3D_OVERLAP) & (raw_scores[:, TRUCK] > level)
        add(_pick_best(raw_iou_column, mask), 'best_iou_truck_score_gt_%g' % level)
    pre_ids = decoded['pre_raw_ids']
    if len(pre_ids):
        pre_local = int(np.argmax(raw_iou_column[pre_ids]))
        add(int(pre_ids[pre_local]), 'best_pre_iou')
    after_mask = replay['after_labels'] == TRUCK
    if bool(after_mask.any()):
        after_ids = replay['after_raw_ids'][after_mask]
        add(int(after_ids[np.argmax(raw_iou_column[after_ids])]), 'best_after_nms_truck_iou')
    final_truck_mask = replay['final_labels'] == TRUCK
    if bool(final_truck_mask.any()):
        final_ids = replay['final_raw_ids'][final_truck_mask]
        add(int(final_ids[np.argmax(raw_iou_column[final_ids])]), 'best_final_truck_iou')
    final_car_mask = replay['final_labels'] == CAR
    if bool(final_car_mask.any()):
        final_ids = replay['final_raw_ids'][final_car_mask]
        add(int(final_ids[np.argmax(raw_iou_column[final_ids])]), 'best_final_car_iou')
    not_pre = np.ones(len(raw_scores), dtype=bool)
    not_pre[pre_ids] = False
    if bool(not_pre.any()):
        add(_pick_best(raw_scores.max(axis=1), not_pre), 'topk_boundary')
    # Also retain a Truck-score leader among Car-argmax candidates, even if
    # its geometry is not the best. This is the likely class-aware reader input.
    add(_pick_best(raw_scores[:, TRUCK], argmax == CAR),
        'highest_truck_score_among_car_argmax')
    del score_thr, pre_lookup, after_lookup, final_lookup
    ordered = sorted(reasons, key=lambda rid: (
        -float(raw_iou_column[rid]), -float(raw_scores[rid, TRUCK]), rid))
    return ordered[:24], reasons


def _candidate_record(raw_id, gt_index, iou, decoded, replay, pre_lookup,
                      after_lookup, final_lookup, reasons):
    raw_scores = decoded['raw_scores']
    argmax = int(raw_scores[raw_id].argmax())
    order = np.argsort(-raw_scores[raw_id])
    second = int(order[1]) if len(order) > 1 else -1
    record = dict(
        raw_id=int(raw_id),
        gt_index=int(gt_index),
        anchor_level=int(decoded['raw_levels'][raw_id]),
        anchor_local_id=int(decoded['raw_local_ids'][raw_id]),
        box=decoded['raw_boxes'][raw_id, :7].astype(float).tolist(),
        source_argmax=argmax,
        source_argmax_score=float(raw_scores[raw_id, argmax]),
        second_class=second,
        second_score=float(raw_scores[raw_id, second]) if second >= 0 else None,
        car_score=float(raw_scores[raw_id, CAR]),
        truck_score=float(raw_scores[raw_id, TRUCK]),
        iou_truck_gt=float(iou),
        geometry_reachable=bool(iou > STRICT_3D_OVERLAP),
        selection_reasons=list(reasons),
        car_state=_class_state(raw_id, CAR, decoded, replay, pre_lookup,
                               after_lookup, final_lookup),
        truck_state=_class_state(raw_id, TRUCK, decoded, replay, pre_lookup,
                                 after_lookup, final_lookup),
    )
    return record


def analyze_truck_frame(record, gt_boxes, gt_labels, moderate, dataset_index):
    """Summarize every moderate Truck GT in one captured frame."""
    gt_boxes = np.asarray(gt_boxes, dtype=np.float32)
    gt_labels = np.asarray(gt_labels, dtype=np.int64)
    moderate = np.asarray(moderate, dtype=bool)
    if len(gt_boxes) != len(gt_labels) or len(gt_labels) != len(moderate):
        raise ValueError('GT/moderate alignment mismatch')
    truck_gt_ids = np.flatnonzero((gt_labels == TRUCK) & moderate)
    decoded, replay = record['decoded'], record['replay']
    pre_lookup, after_lookup, final_lookup = _state_lookup(decoded, replay)
    rows = []
    if len(truck_gt_ids):
        raw_iou, raw_receipt = pairwise_iou64(
            decoded['raw_boxes'], gt_boxes[truck_gt_ids])
        if len(decoded['pre_boxes']):
            pre_iou, pre_receipt = pairwise_iou64(
                decoded['pre_boxes'], gt_boxes[truck_gt_ids])
        else:
            pre_iou = np.zeros((0, len(truck_gt_ids)), dtype=np.float32)
            pre_receipt = dict(invalid_prediction_count=0)
        if len(replay['after_boxes']):
            after_iou, after_receipt = pairwise_iou64(
                replay['after_boxes'], gt_boxes[truck_gt_ids])
        else:
            after_iou = np.zeros((0, len(truck_gt_ids)), dtype=np.float32)
            after_receipt = dict(invalid_prediction_count=0)
        if len(replay['final_boxes']):
            final_iou, final_receipt = pairwise_iou64(
                replay['final_boxes'], gt_boxes[truck_gt_ids])
        else:
            final_iou = np.zeros((0, len(truck_gt_ids)), dtype=np.float32)
            final_receipt = dict(invalid_prediction_count=0)
    else:
        raw_iou = np.zeros((len(decoded['raw_boxes']), 0), dtype=np.float32)
        pre_iou = np.zeros((len(decoded['pre_boxes']), 0), dtype=np.float32)
        after_iou = np.zeros((len(replay['after_boxes']), 0), dtype=np.float32)
        final_iou = np.zeros((len(replay['final_boxes']), 0), dtype=np.float32)
        raw_receipt = dict(invalid_prediction_count=
                           int((~np.isfinite(decoded['raw_boxes'][:, :7])).any(1).sum()))
        pre_receipt = after_receipt = final_receipt = raw_receipt

    argmax = decoded['raw_scores'].argmax(axis=1)
    order = np.argsort(-decoded['raw_scores'], axis=1)
    second = order[:, 1]
    pre_ids = decoded['pre_raw_ids']
    after_truck_mask = replay['after_labels'] == TRUCK
    after_truck_ids = replay['after_raw_ids'][after_truck_mask]
    final_truck_mask = replay['final_labels'] == TRUCK
    final_truck_ids = replay['final_raw_ids'][final_truck_mask]
    final_car_mask = replay['final_labels'] == CAR
    final_car_ids = replay['final_raw_ids'][final_car_mask]

    for column, gt_index in enumerate(truck_gt_ids.tolist()):
        iou = raw_iou[:, column]
        if len(pre_ids):
            pre_column = pre_iou[:, column]
            best_pre_iou = float(pre_column.max())
        else:
            best_pre_iou = 0.
        if len(after_truck_ids):
            best_after_truck_iou = float(iou[after_truck_ids].max())
            best_after_any_iou = float(after_iou[:, column].max())
        else:
            best_after_truck_iou = 0.
            best_after_any_iou = float(after_iou[:, column].max()) if len(after_iou) else 0.
        best_final_truck_iou = float(iou[final_truck_ids].max()) if len(final_truck_ids) else 0.
        best_final_car_iou = float(iou[final_car_ids].max()) if len(final_car_ids) else 0.
        best_final_any_iou = float(final_iou[:, column].max()) if len(final_iou) else 0.
        pre_present = np.zeros(len(iou), dtype=bool)
        pre_present[pre_ids] = True
        after_truck_present = np.zeros(len(iou), dtype=bool)
        after_truck_present[after_truck_ids] = True
        final_truck_present = np.zeros(len(iou), dtype=bool)
        final_truck_present[final_truck_ids] = True
        truck_second_present = second == TRUCK
        car_second_present = (argmax == CAR) & truck_second_present
        reason, flags = classify_truck_geometry(
            argmax, iou, decoded['raw_scores'][:, TRUCK], pre_present,
            after_truck_present, final_truck_present, truck_second_present)
        reachable = iou > STRICT_3D_OVERLAP
        raw_pass_argmax = np.bincount(argmax[reachable], minlength=4).tolist()
        raw_pass_truck_second = np.bincount(
            second[reachable], minlength=4).tolist()
        shortlist, why = _candidate_shortlist(
            iou, decoded, replay, pre_lookup, after_lookup, final_lookup,
            record['score_thr'])
        candidates = [
            _candidate_record(rid, int(gt_index), iou[rid], decoded, replay,
                              pre_lookup, after_lookup, final_lookup, why[rid])
            for rid in shortlist
        ]
        final_truck_indices = np.flatnonzero(final_truck_mask).tolist()
        final_car_indices = np.flatnonzero(final_car_mask).tolist()
        row = dict(
            gt_index=int(gt_index),
            label=TRUCK,
            gt_box=gt_boxes[gt_index, :7].astype(float).tolist(),
            range_m=float(np.linalg.norm(gt_boxes[gt_index, :2])),
            primary_reason=reason,
            reason_flags=flags,
            candidate_geometry=dict(
                raw_any_max_iou=float(iou.max()) if len(iou) else 0.,
                raw_argmax_truck_max_iou=float(iou[argmax == TRUCK].max()) if bool((argmax == TRUCK).any()) else 0.,
                raw_car_argmax_truck_second_max_iou=float(iou[car_second_present].max()) if bool(car_second_present.any()) else 0.,
                pre_any_max_iou=best_pre_iou,
                after_nms_any_max_iou=best_after_any_iou,
                after_nms_truck_max_iou=best_after_truck_iou,
                final_any_max_iou=best_final_any_iou,
                final_truck_max_iou=best_final_truck_iou,
                final_car_max_iou=best_final_car_iou,
                raw_reachable_count=int(reachable.sum()),
                raw_reachable_argmax_counts=raw_pass_argmax,
                raw_reachable_argmax_second_counts=raw_pass_truck_second,
            ),
            score_stage_matrix={
                '%g' % level: dict(
                    raw_reachable=int((reachable & (decoded['raw_scores'][:, TRUCK] > level)).sum()),
                    pre_reachable=int((reachable & pre_present &
                                       (decoded['raw_scores'][:, TRUCK] > level)).sum()),
                    after_nms_truck_reachable=int((reachable & after_truck_present &
                                                   (decoded['raw_scores'][:, TRUCK] > level)).sum()),
                    final_truck_reachable=int((reachable & final_truck_present &
                                               (decoded['raw_scores'][:, TRUCK] > level)).sum()),
                ) for level in SCORE_LEVELS
            },
            final_truck_indices=final_truck_indices,
            final_car_indices=final_car_indices,
            candidates=candidates,
        )
        rows.append(row)
    topk_cut = float(np.min(decoded['pre_scores'].max(axis=1))) if len(pre_ids) else None
    not_pre = np.ones(len(decoded['raw_scores']), dtype=bool)
    not_pre[pre_ids] = False
    boundary = None
    if bool(not_pre.any()):
        best_outside = float(decoded['raw_scores'].max(axis=1)[not_pre].max())
        boundary = dict(pre_min_max_score=topk_cut, best_outside_max_score=best_outside,
                        gap=best_outside - topk_cut if topk_cut is not None else None)
    return dict(
        dataset_index=int(dataset_index),
        sample_idx=record['sample_idx'],
        candidate_counts=dict(
            raw=len(decoded['raw_boxes']), pre_nms=len(decoded['pre_boxes']),
            after_nms=len(replay['after_boxes']), final=len(replay['final_boxes'])),
        score_thr=record['score_thr'], nms_thr=record['nms_thr'],
        nms_pre=record['nms_pre'], max_num=record['max_num'],
        per_level=decoded['per_level'], topk_boundary=boundary,
        iou_receipts=dict(raw=raw_receipt, pre=pre_receipt,
                          after_nms=after_receipt, final=final_receipt),
        truck_gt_rows=rows,
    )


@numba.njit(cache=True)
def _image_pair_overlap(box, query):
    iw = min(box[2], query[2]) - max(box[0], query[0])
    if iw <= 0:
        return 0.0
    ih = min(box[3], query[3]) - max(box[1], query[1])
    if ih <= 0:
        return 0.0
    return iw * ih / ((box[2] - box[0]) * (box[3] - box[1]))


@numba.njit(cache=True)
def trace_statistics_with_gt(overlaps, gt_data, dt_data, ignored_gt, ignored_dt,
                             dontcare, metric, min_overlap, threshold):
    """Official matcher mirror with explicit TP/ignored GT assignments."""
    det_size = dt_data.shape[0]
    gt_size = gt_data.shape[0]
    scores = dt_data[:, -1]
    assigned = np.zeros(det_size, dtype=np.bool_)
    below = np.zeros(det_size, dtype=np.bool_)
    assigned_gt = np.full(det_size, -1, dtype=np.int64)
    status = np.full(det_size, STATUS_IGNORED_CLASS, dtype=np.int8)
    for det in range(det_size):
        if ignored_dt[det] == 0:
            status[det] = STATUS_BELOW_SCORE
            if scores[det] < threshold:
                below[det] = True
    tp = fp = fn = ignored_assignments = 0
    no_detection = -10000000
    for gt in range(gt_size):
        if ignored_gt[gt] == -1:
            continue
        det_idx = -1
        valid_detection = no_detection
        max_overlap = 0.0
        assigned_ignored = False
        for det in range(det_size):
            if ignored_dt[det] == -1 or assigned[det] or below[det]:
                continue
            overlap = overlaps[det, gt]
            if (overlap > min_overlap and
                    (overlap > max_overlap or assigned_ignored) and
                    ignored_dt[det] == 0):
                max_overlap = overlap
                det_idx = det
                valid_detection = 1
                assigned_ignored = False
            elif (overlap > min_overlap and valid_detection == no_detection
                  and ignored_dt[det] == 1):
                det_idx = det
                valid_detection = 1
                assigned_ignored = True
        if valid_detection == no_detection and ignored_gt[gt] == 0:
            fn += 1
        elif (valid_detection != no_detection and
              (ignored_gt[gt] == 1 or ignored_dt[det_idx] == 1)):
            assigned[det_idx] = True
            assigned_gt[det_idx] = gt
            status[det_idx] = STATUS_IGNORED_GT
            ignored_assignments += 1
        elif valid_detection != no_detection:
            tp += 1
            assigned[det_idx] = True
            assigned_gt[det_idx] = gt
            status[det_idx] = STATUS_TP
    dontcare_suppressed = 0
    if metric == 0:
        for dc in range(dontcare.shape[0]):
            for det in range(det_size):
                if assigned[det] or ignored_dt[det] != 0 or below[det]:
                    continue
                overlap = _image_pair_overlap(
                    dt_data[det, :4], dontcare[dc])
                if overlap > min_overlap:
                    assigned[det] = True
                    status[det] = STATUS_DONTCARE
                    dontcare_suppressed += 1
    duplicate_fp = background_fp = 0
    for det in range(det_size):
        if assigned[det] or ignored_dt[det] != 0 or below[det]:
            continue
        duplicate = False
        for gt in range(gt_size):
            if ignored_gt[gt] == 0 and overlaps[det, gt] > min_overlap:
                duplicate = True
                break
        if duplicate:
            duplicate_fp += 1
            status[det] = STATUS_DUPLICATE_FP
        else:
            background_fp += 1
            status[det] = STATUS_BACKGROUND_FP
    fp = duplicate_fp + background_fp
    return (tp, fp, fn, duplicate_fp, background_fp, ignored_assignments,
            dontcare_suppressed, status, assigned_gt)


def frame_official_trace(gt_anno, dt_anno, class_name, threshold,
                         difficulty=MODERATE_DIFFICULTY):
    """Exact official KITTI-3D per-frame trace at one fixed threshold."""
    from mmdet3d.core.evaluation.kitti_utils import eval as kitti
    from tools.decompose_official_ap import KITTI_CLASS_IDS, frame_overlap, trace_statistics
    gt_copy = copy.deepcopy(gt_anno)
    class_id = KITTI_CLASS_IDS[class_name]
    num_valid, ignored_gt, ignored_dt, dontcare = kitti.clean_data(
        gt_copy, dt_anno, class_id, difficulty)
    ignored_gt = np.asarray(ignored_gt, dtype=np.int64)
    ignored_dt = np.asarray(ignored_dt, dtype=np.int64)
    dontcare = (np.zeros((0, 4), dtype=np.float64) if not len(dontcare)
                else np.stack(dontcare, 0).astype(np.float64))
    gt_data = np.concatenate(
        [gt_copy['bbox'], gt_copy['alpha'][..., np.newaxis]], axis=1)
    dt_data = np.concatenate(
        [dt_anno['bbox'], dt_anno['alpha'][..., np.newaxis],
         dt_anno['score'][..., np.newaxis]], axis=1)
    overlaps = frame_overlap(gt_copy, dt_anno, 2)
    trace = trace_statistics_with_gt(
        overlaps, gt_data, dt_data, ignored_gt, ignored_dt, dontcare, 2,
        STRICT_3D_OVERLAP, float(threshold))
    official = kitti.compute_statistics_jit(
        overlaps, gt_data, dt_data, ignored_gt, ignored_dt, dontcare, 2,
        min_overlap=STRICT_3D_OVERLAP, thresh=float(threshold), compute_fp=True)
    if (int(trace[0]), int(trace[1]), int(trace[2])) != tuple(
            int(x) for x in official[:3]):
        raise AssertionError('extended trace disagrees with official matcher')
    reference = trace_statistics(
        overlaps, gt_data, dt_data, ignored_gt, ignored_dt, dontcare, 2,
        STRICT_3D_OVERLAP, float(threshold))
    if not np.array_equal(trace[7], reference[7]):
        raise AssertionError('extended trace statuses disagree with reference')
    return dict(
        tp=int(trace[0]), fp=int(trace[1]), fn=int(trace[2]),
        duplicate_fp=int(trace[3]), background_fp=int(trace[4]),
        ignored_gt_assignments=int(trace[5]),
        dontcare_suppressed=int(trace[6]), valid_gt=int(num_valid),
        threshold=float(threshold), status=trace[7].astype(np.int64).tolist(),
        assigned_gt=trace[8].astype(np.int64).tolist(),
    )


def _counterfactual_switch(frame, row, candidate, car_trace, truck_trace,
                           gt_annos, dt_annos):
    car_state = candidate['car_state']
    if not car_state['final']:
        return None
    final_index = int(car_state['final_index'])
    dt_index = frame['final_to_dt'][final_index]
    gt_index = int(row['gt_index'])
    if dt_index < 0:
        return dict(status='car_final_rejected_by_kitti_validity')
    truck_state = candidate['truck_state']
    original_car_tp = int(car_trace['assigned_gt'][dt_index]) == gt_index
    original_car_total_tp = int(car_trace['tp'])
    ordinal = int(frame['audit_ordinal'])
    source_dt = dt_annos[ordinal]
    switched_base = _drop_detection(source_dt, dt_index)
    add_truck = not truck_state['final']
    results = {}
    for variant, score in (
            ('same_score', float(car_state['final_score'])),
            ('truck_class_score', float(candidate['truck_score']))):
        switched = copy.deepcopy(switched_base)
        if add_truck:
            switched = _append_detection(
                switched, source_dt, dt_index, 'Truck', score)
        truck_result = frame_official_trace(
            gt_annos[ordinal], switched, 'Truck', truck_trace['threshold'])
        car_result = frame_official_trace(
            gt_annos[ordinal], switched, 'Car', car_trace['threshold'])
        new_index = len(switched['name']) - 1 if add_truck else None
        target_truck_tp = gt_index in truck_result['assigned_gt']
        new_truck_tp = (new_index is not None and
                        int(truck_result['assigned_gt'][new_index]) == gt_index)
        target_car_tp_after = gt_index in car_result['assigned_gt']
        car_tp_delta = int(car_result['tp']) - original_car_total_tp
        results[variant] = dict(
            score=score,
            score_ge_truck_threshold=bool(score >= truck_trace['threshold']),
            target_truck_tp=bool(target_truck_tp),
            new_detection_truck_tp=bool(new_truck_tp),
            target_car_tp_before=bool(original_car_tp),
            target_car_tp_after=bool(target_car_tp_after),
            car_tp_delta=car_tp_delta,
            car_tp_lost=bool(car_tp_delta < 0),
            duplicate_truck_present_before=bool(
                gt_index in truck_trace['assigned_gt']),
        )
    return dict(
        status='evaluated', candidate_raw_id=int(candidate['raw_id']),
        candidate_iou_truck_gt=float(candidate['iou_truck_gt']),
        final_index=final_index, dt_index=int(dt_index), add_new_truck=bool(add_truck),
        car_threshold=float(car_trace['threshold']),
        truck_threshold=float(truck_trace['threshold']), variants=results,
    )


def _ap_reference_compare(curves, reference_json):
    if not reference_json:
        return None
    reference = json.loads(Path(reference_json).read_text())
    metrics = reference.get('metrics')
    reference_scope = 'top_level_metrics'
    if not isinstance(metrics, dict):
        candidates = [
            (name, value.get('metrics')) for name, value in reference.items()
            if isinstance(value, dict) and isinstance(value.get('metrics'), dict)]
        preferred = [item for item in candidates if item[0] == 'topk_1000']
        selected = preferred or candidates
        if len(selected) == 1:
            reference_scope, metrics = selected[0][0], selected[0][1]
        else:
            metrics = None
    keys = {
        'Car': 'pts_bbox/KITTI/Car_3D_moderate_strict',
        'Truck': 'pts_bbox/KITTI/Truck_3D_moderate_strict',
    }
    actual = {key: round(float(curves[key]['ap']), 4) for key in keys}
    expected = ({key: metrics.get(value) for key, value in keys.items()}
                if metrics is not None else {key: None for key in keys})
    return dict(reference_path=str(Path(reference_json).resolve()),
                reference_scope=reference_scope,
                actual=actual, expected=expected,
                exact=(metrics is not None and
                       all(expected[key] == actual[key] for key in keys)))


def _pickle_compare(path, reference_path):
    if not reference_path:
        return None
    with open(path, 'rb') as handle:
        actual = pickle.load(handle)
    with open(reference_path, 'rb') as handle:
        expected = pickle.load(handle)
    return _pickle_compare_loaded(
        actual, expected, sha256_file(path), sha256_file(reference_path))


def _pickle_compare_loaded(actual, expected, actual_sha256=None,
                           reference_sha256=None):
    if len(actual) != len(expected):
        return dict(exact=False, reason='frame count', actual=len(actual),
                    expected=len(expected))
    for frame, (left, right) in enumerate(zip(actual, expected)):
        if set(left) != set(right):
            reason = ('reference_is_raw_pts_bbox_not_kitti'
                      if set(right) == {'pts_bbox'} else 'keys')
            return dict(exact=False, reason=reason, frame=frame,
                        actual_keys=sorted(left), reference_keys=sorted(right))
        for key in left:
            a, b = np.asarray(left[key]), np.asarray(right[key])
            if a.shape != b.shape or not np.array_equal(a, b):
                return dict(exact=False, reason='value', frame=frame, key=key,
                            actual_shape=list(a.shape), expected_shape=list(b.shape))
    return dict(exact=True, n_frames=len(actual),
                sha256=actual_sha256, reference_sha256=reference_sha256)


def aggregate_report(frames, n_dataset):
    rows = [row for frame in frames for row in frame['truck_gt_rows']]
    def summarize(subset):
        n = len(subset)
        reasons = Counter(row['primary_reason'] for row in subset)
        flags = Counter()
        for row in subset:
            flags.update(key for key, value in row['reason_flags'].items() if value)
        geometry = {}
        for key in ('raw_any_max_iou', 'raw_argmax_truck_max_iou',
                    'raw_car_argmax_truck_second_max_iou', 'pre_any_max_iou',
                    'after_nms_any_max_iou', 'after_nms_truck_max_iou',
                    'final_any_max_iou', 'final_truck_max_iou',
                    'final_car_max_iou'):
            values = [row['candidate_geometry'][key] for row in subset]
            geometry[key] = dict(
                ge_0_5=sum(value > .5 for value in values),
                ge_0_25=sum(value > .25 for value in values),
                ge_0_1=sum(value > .1 for value in values),
                median=float(np.median(values)) if values else None,
            )
        def variant(row, name, key):
            return bool(row.get('class_switch_counterfactual', {}).get('variants', {})
                        .get(name, {}).get(key))

        official = dict(
            source_truck_tp=sum(bool(row.get('official_source_truck_tp')) for row in subset),
            source_truck_geometry_but_not_tp=sum(
                bool(row['reason_flags']['final_truck_geometry_reachable']) and
                not bool(row.get('official_source_truck_tp')) for row in subset),
            direct_car_switch_evaluated=sum(
                bool(row.get('class_switch_counterfactual', {}).get('status') == 'evaluated')
                for row in subset),
            direct_car_switch_same_score_tp=sum(
                variant(row, 'same_score', 'target_truck_tp') for row in subset),
            direct_car_switch_truck_score_tp=sum(
                variant(row, 'truck_class_score', 'target_truck_tp') for row in subset),
            direct_car_switch_same_score_new_detection_tp=sum(
                variant(row, 'same_score', 'new_detection_truck_tp') for row in subset),
            direct_car_switch_truck_score_new_detection_tp=sum(
                variant(row, 'truck_class_score', 'new_detection_truck_tp') for row in subset),
            direct_car_switch_same_score_new_tp_without_existing_truck=sum(
                variant(row, 'same_score', 'new_detection_truck_tp') and
                not variant(row, 'same_score', 'duplicate_truck_present_before')
                for row in subset),
            direct_car_switch_truck_score_new_tp_without_existing_truck=sum(
                variant(row, 'truck_class_score', 'new_detection_truck_tp') and
                not variant(row, 'truck_class_score', 'duplicate_truck_present_before')
                for row in subset),
            direct_car_switch_same_score_car_damage=sum(
                variant(row, 'same_score', 'car_tp_lost') for row in subset),
            direct_car_switch_truck_score_car_damage=sum(
                variant(row, 'truck_class_score', 'car_tp_lost') for row in subset),
        )
        return dict(count=n, reasons=dict(reasons), flags=dict(flags),
                    geometry=geometry, official=official)
    return dict(
        n_frames=n_dataset,
        n_truck_gt=len(rows),
        all=summarize(rows),
        by_range={name: summarize([
            row for row in rows if low <= row['range_m'] < high])
            for name, low, high in (('0-20m', 0, 20), ('20-40m', 20, 40),
                                    ('40m+', 40, float('inf')))},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('config', 'checkpoint', 'out-dir'):
        parser.add_argument('--' + key, required=True)
    parser.add_argument('--gpu-id', type=int, default=0)
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--start-index', type=int, default=0)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--shard-index', type=int, default=0)
    parser.add_argument('--num-shards', type=int, default=1)
    parser.add_argument('--parity-interval', type=int, default=100)
    parser.add_argument(
        '--reference-kitti-pkl', default=None,
        help=('same-schema KITTI result pkl, e.g. kittipts_bbox.pkl; '
              'raw prediction.pkl with pts_bbox is not comparable here'))
    parser.add_argument(
        '--reference-json', default=None,
        help='top-level metrics report or multi-run decomposition JSON')
    args = parser.parse_args()
    if (args.workers < 0 or args.shard_index < 0 or args.num_shards < 1
            or args.start_index < 0):
        parser.error('invalid workers/shard/start arguments')
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if visible not in ('4', '5', '6', '7'):
        parser.error('exactly one physical GPU4/5/6/7 required')
    if visible and args.gpu_id not in (0, int(visible)):
        parser.error('--gpu-id must be 0 (remapped) or the physical CUDA id')

    import torch
    import training_old_version
    training_old_version.use_old_version()
    from mmcv import Config
    from mmcv.parallel import MMDataParallel
    from mmcv.runner import load_checkpoint
    from mmdet3d.datasets import build_dataloader, build_dataset
    from mmdet3d.models import build_model
    try:
        from mmdet.utils import compat_cfg, setup_multi_processes
    except ImportError:
        from mmdet3d.utils import compat_cfg, setup_multi_processes
    from tools.decompose_official_ap import (
        CLASS_NAMES as DECOMP_CLASSES,
        aggregate_trace,
        calculate_overlaps,
        official_curve,
        prepare_class_data,
    )
    if tuple(DECOMP_CLASSES) != MODEL_CLASSES:
        raise AssertionError('decompose class order changed')

    logical_gpu_id = 0 if visible else args.gpu_id
    torch.cuda.set_device(logical_gpu_id)
    torch.manual_seed(0)
    np.random.seed(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    out = Path(args.out_dir)
    out.mkdir(parents=False, exist_ok=False)
    started = time.monotonic()
    cfg = compat_cfg(Config.fromfile(args.config))
    setup_multi_processes(cfg)
    cfg.model.pretrained, cfg.model.train_cfg = None, None
    cfg.data.val.test_mode = True
    dataset = build_dataset(cfg.data.val)
    if tuple(dataset.CLASSES) != MODEL_CLASSES:
        raise AssertionError('model class order changed')
    indices = select_indices(
        len(dataset), args.shard_index, args.num_shards, 0)
    indices = indices[args.start_index:]
    if args.limit:
        indices = indices[:args.limit]
    if not indices:
        raise ValueError('empty shard')
    cfg.model.meta_info = dict(
        project_name=Path(args.config).stem, figures_path=str(out / 'figures'))
    (out / 'figures').mkdir()
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    checkpoint = load_checkpoint(model, args.checkpoint, map_location='cpu')
    state = checkpoint.get('state_dict', checkpoint)
    if state and all(key.startswith('module.') for key in state):
        state = {key[7:]: value for key, value in state.items()}
    actual = model.state_dict()
    missing = sorted(set(actual) - set(state))
    unexpected = sorted(set(state) - set(actual))
    allowed = {'cross_attention.offset_bounds', 'cross_attention.z_refs',
               'cross_attention._pos_enc'}
    if missing or set(unexpected) - allowed:
        raise AssertionError('unverified checkpoint mismatch %r %r' %
                             (missing, unexpected))
    if any(not torch.equal(actual[key].cpu(), state[key].cpu()) for key in actual):
        raise AssertionError('loaded model differs from checkpoint state')
    model.CLASSES = dataset.CLASSES
    model = MMDataParallel(model.cuda(logical_gpu_id).eval(),
                           device_ids=[logical_gpu_id]).eval()
    head = model.module.pts_bbox_head
    if not head.use_sigmoid_cls or head.iou_score_fusion:
        raise ValueError('original sigmoid/non-fused score path required')
    before = tensor_digest(model.module.state_dict())
    loader = build_dataloader(
        torch.utils.data.Subset(dataset, indices), samples_per_gpu=1,
        workers_per_gpu=args.workers, dist=False, shuffle=False, seed=0)
    frames, dt_annos, gt_annos = [], [], []
    parity_checks = 0
    ignored_gt_count = 0
    with Capture(head) as capture, open(out / 'frames.jsonl', 'w', buffering=1) as stream:
        for ordinal, data in enumerate(loader):
            index = indices[ordinal]
            capture.record = None
            capture.calls = 0
            if ordinal % args.parity_interval == 0:
                capture.enabled = False
                with torch.random.fork_rng(devices=[logical_gpu_id]), torch.no_grad():
                    reference = model(return_loss=False, rescale=True,
                                      **copy.deepcopy(data))
                reference_hash = tensor_digest(reference)
                capture.enabled = True
            with torch.no_grad():
                outputs = model(return_loss=False, rescale=True, **data)
            if len(outputs) != 1 or capture.record is None or capture.calls != 1:
                raise AssertionError('requires one sample and one captured head call')
            if ordinal % args.parity_interval == 0:
                if tensor_digest(outputs) != reference_hash:
                    raise AssertionError('wrapped/unwrapped output parity failed')
                parity_checks += 1
            info = dataset.data_infos[index]
            ann = dataset.get_ann_info(index)
            gt_boxes = ann['gt_bboxes_3d'].tensor.detach().cpu().numpy()
            gt_labels = np.asarray(ann['gt_labels_3d'], dtype=np.int64)
            flags = moderate_flags(info['annos'])
            if len(flags) != len(gt_labels):
                raise AssertionError('moderate/GT alignment mismatch')
            valid = (gt_labels >= 0) & (gt_labels < len(MODEL_CLASSES))
            ignored_gt_count += int((~valid).sum())
            # ``get_ann_info`` already removes DontCare, matching clean_data.
            frame = analyze_truck_frame(
                capture.record, gt_boxes, gt_labels, flags, index)
            expected_id = str(info['image']['image_idx'])
            if frame['sample_idx'] != expected_id:
                raise AssertionError('frame identity mismatch')
            frame['audit_ordinal'] = ordinal
            output_dict = dict(
                boxes_3d=outputs[0]['pts_bbox']['boxes_3d'],
                scores_3d=outputs[0]['pts_bbox']['scores_3d'],
                labels_3d=outputs[0]['pts_bbox']['labels_3d'])
            dt_anno, valid_final_indices = kitti_from_output(
                dataset, output_dict, info)
            final_count = len(output_dict['boxes_3d'])
            final_to_dt = np.full(final_count, -1, dtype=np.int64)
            final_to_dt[np.asarray(valid_final_indices, dtype=np.int64)] = np.arange(
                len(valid_final_indices), dtype=np.int64)
            frame['final_to_dt'] = final_to_dt.tolist()
            frame['kitti_detection_count'] = int(len(dt_anno['name']))
            frames.append(frame)
            dt_annos.append(dt_anno)
            gt_annos.append(copy.deepcopy(info['annos']))
            stream.write(json.dumps(frame, allow_nan=False) + '\n')
            if ordinal == 0 or (ordinal + 1) % 10 == 0:
                progress = dict(
                    status='running', completed=len(frames), expected=len(indices),
                    elapsed_seconds=time.monotonic() - started,
                    parity_checks=parity_checks,
                    source_truck_gt=sum(len(f['truck_gt_rows']) for f in frames),
                )
                write_json(out / 'progress.json', progress)
                print('[stage-a]', json.dumps(progress), flush=True)
    after = tensor_digest(model.module.state_dict())
    if before != after:
        raise AssertionError('audit changed model state')
    if len(set(frame['sample_idx'] for frame in frames)) != len(frames):
        raise AssertionError('duplicate frame IDs')
    with open(out / 'predictions.pkl', 'wb') as handle:
        pickle.dump(dt_annos, handle)

    # Reproduce the official source operating points and attach exact per-frame
    # TP/assignment roles.  This is not a counterfactual AP run.
    metric = 2
    overlaps = calculate_overlaps(gt_annos, dt_annos, metric)
    prepared = {
        name: prepare_class_data(gt_annos, dt_annos,
                                 MODEL_CLASSES.index(name), MODERATE_DIFFICULTY)
        for name in ('Car', 'Truck')
    }
    curves = {}
    traces = {}
    status_series = {}
    for name in ('Car', 'Truck'):
        curve = official_curve(
            overlaps, prepared[name], metric, STRICT_3D_OVERLAP)
        point = curve['best_f1_point']
        threshold = (curve['thresholds'][point] if point is not None else -1.)
        trace = aggregate_trace(
            overlaps, prepared[name], metric, STRICT_3D_OVERLAP,
            threshold, keep_status=True)
        trace.pop('_statuses')
        curves[name] = curve
        traces[name] = trace
        status_series[name] = trace
    # Recompute exact assignments per frame at the source best-F1 thresholds.
    source_threshold = {}
    for name in ('Car', 'Truck'):
        point = curves[name]['best_f1_point']
        source_threshold[name] = (
            float(curves[name]['thresholds'][point])
            if point is not None else -1.)
    frame_traces = []
    for ordinal, frame in enumerate(frames):
        car_trace = frame_official_trace(
            gt_annos[ordinal], dt_annos[ordinal], 'Car',
            source_threshold['Car'])
        truck_trace = frame_official_trace(
            gt_annos[ordinal], dt_annos[ordinal], 'Truck',
            source_threshold['Truck'])
        frame_traces.append(dict(Car=car_trace, Truck=truck_trace))
        for row in frame['truck_gt_rows']:
            row['official_source_truck_tp'] = bool(
                row['gt_index'] in truck_trace['assigned_gt'])
            # Keep a compact record of source status for every stored candidate.
            for candidate in row['candidates']:
                for class_name, state_key in (('Car', 'car_state'),
                                              ('Truck', 'truck_state')):
                    state = candidate[state_key]
                    if state['final']:
                        dt_index = frame['final_to_dt'][state['final_index']]
                        if dt_index >= 0:
                            state['official_final_status'] = int(
                                frame_traces[-1][class_name]['status'][dt_index])
                            state['official_final_assigned_gt'] = int(
                                frame_traces[-1][class_name]['assigned_gt'][dt_index])
                        else:
                            state['official_final_status'] = STATUS_IGNORED_CLASS
                            state['official_final_assigned_gt'] = -1
                    else:
                        state['official_final_status'] = None
                        state['official_final_assigned_gt'] = None
            if (row['reason_flags']['final_truck_geometry_reachable'] and
                    not row['official_source_truck_tp']):
                row['primary_reason'] = 'final_truck_geometry_but_not_official_tp'
            eligible = [
                candidate for candidate in row['candidates']
                if candidate['car_state']['final'] and
                candidate['iou_truck_gt'] > STRICT_3D_OVERLAP
                and frame['final_to_dt'][candidate['car_state']['final_index']] >= 0
            ]
            if eligible:
                best = max(eligible, key=lambda candidate: (
                    candidate['iou_truck_gt'], candidate['car_state']['final_score'],
                    -candidate['raw_id']))
                cf = _counterfactual_switch(
                    frame, row, best, frame_traces[-1]['Car'],
                    frame_traces[-1]['Truck'], gt_annos, dt_annos)
                row['class_switch_counterfactual'] = cf
                best['class_switch_counterfactual'] = cf
            else:
                row['class_switch_counterfactual'] = dict(
                    status='no_final_car_candidate_with_iou_gt_0_5')

    # Save the exact source predictions and, when supplied, verify identity with
    # the frozen K1000 replay.
    pickle_comparison = _pickle_compare(
        out / 'predictions.pkl', args.reference_kitti_pkl)
    ap_comparison = _ap_reference_compare(curves, args.reference_json)
    aggregate = aggregate_report(frames, len(frames))
    report = dict(
        schema_version=1, status='complete',
        scope=('Stage-A class-conditioned candidate audit. Diagnostic candidate '
               'matching is not official recall; official roles are per-frame '
               'KITTI matching at source best-F1 thresholds, not AP.'),
        config=str(Path(args.config).resolve()),
        checkpoint=str(Path(args.checkpoint).resolve()),
        checkpoint_epoch=checkpoint.get('meta', {}).get('epoch'),
        classes=list(MODEL_CLASSES), split='val',
        n_frames=len(frames), dataset_size=len(dataset),
        dataset_indices=indices, shard_index=args.shard_index,
        num_shards=args.num_shards, start_index=args.start_index,
        cuda_visible_devices=visible,
        gpu_id=logical_gpu_id, physical_cuda_visible_devices=visible,
        ignored_gt_count=ignored_gt_count,
        source_commit=os.environ.get('PRENMS_SOURCE_COMMIT'),
        sources={str(Path(path).resolve()): sha256_file(path) for path in (
            args.config, args.checkpoint, cfg.data.val.ann_file, __file__,
            ROOT / 'tools/pre_nms_geometry.py',
            ROOT / 'tools/decompose_official_ap.py')},
        state_digest_before=before, state_digest_after=after,
        parity_checks=parity_checks,
        elapsed_seconds=time.monotonic() - started,
        source_official=dict(
            overlap='strict_3d_0.5', difficulty='moderate',
            thresholds=source_threshold,
        ),
        curves=curves,
        official_source_trace=traces,
        aggregate=aggregate,
        pickle_comparison=pickle_comparison,
        ap_reference_comparison=ap_comparison,
        frames=frames,
    )
    report['source_official'] = dict(
        overlap='strict_3d_0.5', difficulty='moderate',
        thresholds=source_threshold, car=curves['Car'],
        truck=curves['Truck'], per_frame_traces=[
            dict(dataset_index=frame['dataset_index'],
                 car=frame_traces[i]['Car'], truck=frame_traces[i]['Truck'])
            for i, frame in enumerate(frames)],
    )
    write_json(out / 'report.json', report)
    write_json(out / 'progress.json', dict(
        status='complete', completed=len(frames), expected=len(indices)))
    print('[stage-a] COMPLETE', out / 'report.json', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
