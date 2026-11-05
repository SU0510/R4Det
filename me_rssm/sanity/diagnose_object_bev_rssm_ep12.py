#!/usr/bin/env python3
"""Read-only ep12 diagnostics for the ObjectBEV RSSM checkpoint.

One normal pass collects queried geometry and the two history interventions.
Full val is evaluated separately for normal, cleared-history and shuffled-history.
Ground truth is used only after the model call for diagnostic matching.

Predeclared proxy rules:
  * same predicted/GT class;
  * query-GT association: BEV IoU >= 0.1 OR BEV centre distance <= 1.0 m;
  * adjacent-frame geometry track proxy: greedy same-class association at
    centre distance <= 2.0 m, then track-id continuity;
  * diagnostic miss: no final detection of the same class with score >= 0.05
    and BEV IoU >= 0.1.
These are geometry proxies, not GT track IDs or identity accuracy.
"""

import argparse
import copy
import hashlib
import json
import math
import os
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CLASS_NAMES = ('Pedestrian', 'Cyclist', 'Car', 'Truck')
PRIMARY_KEY = 'pts_bbox/KITTI/Overall_3D_moderate'
PER_CLASS = {
    'Pedestrian': 'pts_bbox/KITTI/Pedestrian_3D_moderate_loose',
    'Cyclist': 'pts_bbox/KITTI/Cyclist_3D_moderate_loose',
    'Car': 'pts_bbox/KITTI/Car_3D_moderate_strict',
    'Truck': 'pts_bbox/KITTI/Truck_3D_moderate_strict',
}
QUERY_IOU = 0.1
QUERY_DISTANCE = 1.0
QUERY_CANDIDATE_DISTANCE = 5.0
TRACK_DISTANCE = 2.0
ACTIVE_CONFIDENCE = 0.25
DETECTION_SCORE = 0.05
DETECTION_IOU = 0.1
SHUFFLE_SEED = 20261104
MODES = ('normal', 'clear_history', 'shuffled_history', 'no_write')


def _box_bev(box):
    """Return [x, y, w, l, yaw] from an 8D anchor or 7D KITTI box."""
    box = np.asarray(box, dtype=np.float32)
    if box.shape[-1] == 8:
        dims = np.exp(box[..., 3:6])
        yaw = np.arctan2(box[..., 6], box[..., 7])
        return np.stack((box[..., 0], box[..., 1], dims[..., 0],
                         dims[..., 1], yaw), axis=-1)
    if box.shape[-1] >= 7:
        return box[..., [0, 1, 3, 4, 6]].astype(np.float32)
    raise ValueError('box must have 7 or 8 values: {}'.format(box.shape))


def _anchors_bev(anchors):
    anchors = np.asarray(anchors, dtype=np.float32)
    dims = np.exp(anchors[..., 3:6])
    yaw = np.arctan2(anchors[..., 6], anchors[..., 7])
    return np.stack((anchors[..., 0], anchors[..., 1], dims[..., 0],
                     dims[..., 1], yaw), axis=-1)


def _corners(box):
    x, y, w, l, yaw = [float(v) for v in box]
    half = np.array([[-w / 2, -l / 2], [w / 2, -l / 2],
                     [w / 2, l / 2], [-w / 2, l / 2]], dtype=np.float64)
    c, s = math.cos(yaw), math.sin(yaw)
    rotation = np.array([[c, -s], [s, c]], dtype=np.float64)
    return half @ rotation.T + np.array([x, y], dtype=np.float64)


def _polygon_area(poly):
    if len(poly) < 3:
        return 0.0
    poly = np.asarray(poly, dtype=np.float64)
    return 0.5 * abs(np.dot(poly[:, 0], np.roll(poly[:, 1], 1)) -
                     np.dot(poly[:, 1], np.roll(poly[:, 0], 1)))


def _clip(subject, clip):
    output = [np.asarray(p, dtype=np.float64) for p in subject]
    for i in range(len(clip)):
        a, b = clip[i], clip[(i + 1) % len(clip)]
        edge = b - a
        input_poly, output = output, []

        def inside(point):
            return edge[0] * (point[1] - a[1]) - edge[1] * (
                point[0] - a[0]) >= -1e-10

        def intersect(p, q):
            dp, dq = q - p, b - a
            denom = dp[0] * dq[1] - dp[1] * dq[0]
            if abs(denom) < 1e-12:
                return q
            offset = a - p
            t = (offset[0] * dq[1] - offset[1] * dq[0]) / denom
            return p + t * dp

        if not input_poly:
            break
        previous = input_poly[-1]
        for current in input_poly:
            if inside(current):
                if not inside(previous):
                    output.append(intersect(previous, current))
                output.append(current)
            elif inside(previous):
                output.append(intersect(previous, current))
            previous = current
    return output


def bev_iou(box_a, box_b):
    box_a = np.asarray(box_a, dtype=np.float32)
    box_b = np.asarray(box_b, dtype=np.float32)
    if box_a.shape[-1] != 5:
        box_a = _box_bev(box_a)
    if box_b.shape[-1] != 5:
        box_b = _box_bev(box_b)
    poly_a, poly_b = _corners(box_a), _corners(box_b)
    inter = _polygon_area(_clip(poly_a, poly_b))
    union = _polygon_area(poly_a) + _polygon_area(poly_b) - inter
    return float(inter / union) if union > 1e-12 else 0.0


def _centre_distance(a, b):
    return float(np.linalg.norm(np.asarray(a[:2]) - np.asarray(b[:2])))


def match_queries_to_gt(query_boxes, query_classes, gt_boxes, gt_labels):
    """Return one GT index per query, or -1 when no allowed proxy match."""
    query_boxes = np.asarray(query_boxes, dtype=np.float32)
    query_classes = np.asarray(query_classes, dtype=np.int64)
    gt_boxes = np.asarray(gt_boxes, dtype=np.float32)
    gt_labels = np.asarray(gt_labels, dtype=np.int64)
    result = np.full(len(query_boxes), -1, dtype=np.int64)
    if not len(query_boxes) or not len(gt_boxes):
        return result
    for q, qbox in enumerate(query_boxes):
        candidates = np.where(gt_labels == query_classes[q])[0]
        best, best_key = -1, None
        for g in candidates:
            distance = _centre_distance(qbox, gt_boxes[g])
            if distance > QUERY_CANDIDATE_DISTANCE:
                continue
            iou = bev_iou(qbox, gt_boxes[g])
            allowed = iou >= QUERY_IOU or distance <= QUERY_DISTANCE
            if not allowed:
                continue
            key = (iou, -distance)
            if best_key is None or key > best_key:
                best, best_key = int(g), key
        result[q] = best
    return result


def covering_queries(query_boxes, query_classes, gt_box, gt_label):
    """Return every query satisfying the declared geometric coverage rule."""
    query_boxes = np.asarray(query_boxes, dtype=np.float32)
    query_classes = np.asarray(query_classes, dtype=np.int64)
    result = []
    for q, qbox in enumerate(query_boxes):
        if query_classes[q] != gt_label:
            continue
        distance = _centre_distance(qbox, gt_box)
        if distance > QUERY_CANDIDATE_DISTANCE:
            continue
        if distance <= QUERY_DISTANCE or bev_iou(qbox, gt_box) >= QUERY_IOU:
            result.append(q)
    return np.asarray(result, dtype=np.int64)


def match_detections_to_gt(det_boxes, det_scores, det_labels,
                           gt_boxes, gt_labels):
    matched = np.zeros(len(gt_boxes), dtype=bool)
    det_boxes = np.asarray(det_boxes, dtype=np.float32)
    det_scores = np.asarray(det_scores, dtype=np.float32)
    det_labels = np.asarray(det_labels, dtype=np.int64)
    gt_boxes = np.asarray(gt_boxes, dtype=np.float32)
    gt_labels = np.asarray(gt_labels, dtype=np.int64)
    for g, gt_box in enumerate(gt_boxes):
        candidates = np.where(
            (det_labels == gt_labels[g]) &
            (det_scores >= DETECTION_SCORE))[0]
        for d in candidates:
            if _centre_distance(gt_box, det_boxes[d]) > 5.0:
                continue
            if bev_iou(gt_box, det_boxes[d]) >= DETECTION_IOU:
                matched[g] = True
                break
    return matched


def track_geometry_proxy(gt_boxes, gt_labels, distance=TRACK_DISTANCE):
    """Create per-frame track IDs using greedy adjacent geometry association."""
    track_ids = [np.full(len(boxes), -1, dtype=np.int64)
                 for boxes in gt_boxes]
    next_track = 0
    for index in range(len(gt_boxes[0])):
        track_ids[0][index] = next_track
        next_track += 1
    for t in range(1, len(gt_boxes)):
        previous_boxes, previous_labels = gt_boxes[t - 1], gt_labels[t - 1]
        current_boxes, current_labels = gt_boxes[t], gt_labels[t]
        edges = []
        for p, pbox in enumerate(previous_boxes):
            for c, cbox in enumerate(current_boxes):
                if previous_labels[p] != current_labels[c]:
                    continue
                distance_pc = _centre_distance(pbox, cbox)
                if distance_pc <= distance:
                    edges.append((distance_pc, p, c))
        used_previous, used_current = set(), set()
        for _, p, c in sorted(edges):
            if p in used_previous or c in used_current:
                continue
            track_ids[t][c] = track_ids[t - 1][p]
            used_previous.add(p)
            used_current.add(c)
        for c in range(len(current_boxes)):
            if c not in used_current:
                track_ids[t][c] = next_track
                next_track += 1
    return track_ids


def shuffle_history_state(state, sample_indices, frame_index, seed=SHUFFLE_SEED):
    """Permute only h/z/feature among each sample's valid history slots."""
    if state is None:
        return None
    shuffled = dict(state)
    for key in ('feature', 'h', 'z'):
        shuffled[key] = state[key].clone()
    valid = state['valid'].detach().bool().cpu()
    for batch_index, sample_index in enumerate(sample_indices):
        indices = torch.nonzero(valid[batch_index], as_tuple=False).flatten()
        if indices.numel() < 2:
            continue
        rng = np.random.RandomState(
            int(seed) + int(sample_index) * 17 + int(frame_index))
        permuted = indices.numpy()[rng.permutation(indices.numel())]
        source = torch.as_tensor(permuted, device=state['h'].device,
                                 dtype=torch.long)
        target = indices.to(device=state['h'].device)
        for key in ('feature', 'h', 'z'):
            shuffled[key][batch_index, target] = state[key][batch_index, source]
    return shuffled


def _flat_tensor(value):
    if hasattr(value, 'tensor'):
        value = value.tensor
    return np.asarray(value.detach().cpu() if torch.is_tensor(value) else value)


def _boxes_and_labels(value, labels):
    boxes = _flat_tensor(value).reshape(-1, _flat_tensor(value).shape[-1])
    labels = _flat_tensor(labels).reshape(-1).astype(np.int64)
    keep = (labels >= 0) & (labels < len(CLASS_NAMES))
    return boxes[keep], labels[keep]


def _unwrap(value):
    from mmcv.parallel import DataContainer
    return value.data if isinstance(value, DataContainer) else value


def _batch_sequence(value, batch_size, seq_len):
    """Strip DataLoader/DataContainer singleton wrappers around a batch list."""
    value = _unwrap(value)
    while (isinstance(value, list) and len(value) == 1 and
           isinstance(value[0], list) and
           not (batch_size == 1 and len(value[0]) == seq_len)):
        value = value[0]
    return value


def _infer_batch_size(data):
    value = _unwrap(data['img'])
    while isinstance(value, list) and len(value) == 1:
        value = value[0]
    return int(value.shape[0])


def extract_gt_sequences(data, batch_size, seq_len):
    boxes = _batch_sequence(data['gt_bboxes_3d'], batch_size, seq_len)
    labels = _batch_sequence(data['gt_labels_3d'], batch_size, seq_len)
    if len(boxes) != batch_size or len(labels) != batch_size:
        raise RuntimeError('GT batch shape mismatch: {} {} vs {}'.format(
            len(boxes), len(labels), batch_size))
    result = []
    for batch_index in range(batch_size):
        frames = []
        for t in range(seq_len):
            box_item = boxes[batch_index][t]
            label_item = labels[batch_index][t]
            box_array, label_array = _boxes_and_labels(box_item, label_item)
            frames.append((box_array, label_array))
        result.append(frames)
    return result


def _query_slot_ids(model, state, batch_size):
    """Reconstruct the slot id carried by every query at this frame."""
    bank = getattr(model, 'object_bev_bank', model)
    device = bank.init_anchors.device
    result = []
    for batch_index in range(batch_size):
        if state is None:
            slots = torch.arange(
                bank.num_queries, device=device, dtype=torch.long)
        else:
            valid = state['valid'][batch_index].bool()
            keep = valid.nonzero(as_tuple=False).flatten()
            count = min(int(keep.numel()), bank.num_memory)
            keep = keep[:count]
            birth_count = bank.num_queries - count
            birth_start = int(state['next_id'][batch_index].item())
            birth = torch.arange(
                birth_start, birth_start + birth_count,
                device=device, dtype=torch.long)
            slots = torch.cat([state['slot_id'][batch_index, keep], birth])
        result.append(slots.detach().cpu().numpy().astype(np.int64))
    return result


def _cpu_prediction(prediction, batch_index, num_memory, slot_ids):
    scores = prediction['all_cls_scores'][-1][batch_index].detach().cpu()
    confidence = scores.sigmoid().amax(dim=-1)
    selected = torch.topk(confidence, num_memory).indices
    return {
        'anchors': prediction['all_anchors'][-1][batch_index].detach().cpu().numpy(),
        'scores': scores.numpy(),
        'classes': scores.argmax(dim=-1).numpy().astype(np.int64),
        'confidence': confidence.numpy(),
        'query_valid': prediction['query_valid_mask'][batch_index].detach().cpu().numpy(),
        'query_slot_ids': slot_ids[batch_index],
        'history_mask': prediction['history_mask'][batch_index].detach().cpu().numpy(),
        'history_count': int(prediction['history_counts'][batch_index].item()),
        'selected_query_indices': selected.numpy().astype(np.int64),
        'selected_slot_ids': prediction['state']['slot_id'][batch_index].detach().cpu().numpy(),
        'state_valid': prediction['state']['valid'][batch_index].detach().cpu().numpy(),
    }


def run_batch(model, data, sample_indices, gt_sequences, mode, captures,
              shuffle_seed, batch_norm_eval):
    from mmcv.parallel import scatter

    model_data = {key: data[key] for key in ('points', 'img', 'img_metas')
                  if key in data}
    scattered = scatter(
        model_data, [next(model.parameters()).device.index or 0])[0]
    (frame_points, frame_img, frame_metas, frame_valid,
     batch_size) = model._split_sequence(
        scattered['points'], scattered['img'], scattered['img_metas'])
    if batch_size != len(sample_indices):
        raise RuntimeError('batch/sample-index mismatch')

    state = None
    current_features = current_prediction = current_metas = None
    writer_metrics = []
    with torch.no_grad(), batch_norm_eval(model):
        for t in range(model.seq_len):
            valid_t = frame_valid[t]
            history = t < model.seq_len - 1
            if history and not valid_t.any():
                continue
            features = model.extract_feat(
                frame_points[t], frame_img[t], frame_metas[t],
                is_valid_mask=valid_t, feat_or_dict=1,
                curr_frame_supervision=t == model.seq_len - 1)
            bank_state = state
            if mode == 'clear_history':
                bank_state = None
            elif mode == 'shuffled_history':
                bank_state = shuffle_history_state(
                    bank_state, sample_indices, t, shuffle_seed)
            slot_ids = _query_slot_ids(model, bank_state, batch_size)
            prediction, _ = model._bank_frame(
                features, frame_img[t], frame_metas[t], bank_state,
                valid_t, deterministic=True, detach_observation=False)
            state = prediction['state']
            if mode == 'normal':
                for b, dataset_index in enumerate(sample_indices):
                    record = _cpu_prediction(
                        prediction, b, model.object_bev_bank.num_memory,
                        slot_ids)
                    record['frame_valid'] = bool(valid_t[b].item())
                    record['gt_boxes'], record['gt_labels'] = \
                        gt_sequences[b][t]
                    captures[dataset_index][t] = record
            if not history:
                current_features = features
                current_prediction = prediction
                current_metas = frame_metas[t]

        anchors = current_prediction['all_anchors'][-1]
        decoded = current_prediction['decoded']
        query_valid = current_prediction['query_valid_mask']
        raw_bev = current_features['pts_feats'][0]
        corrected_bev, writer_diagnostics = model.object_bev_writer(
            raw_bev, anchors, decoded,
            model._confidence(current_prediction), query_valid)
        residual = writer_diagnostics['residual']
        relative = (residual.flatten(1).norm(dim=1) /
                    raw_bev.flatten(1).norm(dim=1).clamp(min=1e-12))
        for b in range(batch_size):
            writer_metrics.append({
                'sample_index': int(sample_indices[b]),
                'write_l1': float(writer_diagnostics['write_l1']),
                'support_fraction': float(
                    writer_diagnostics['support_fraction']),
                'residual_relative_l2': float(relative[b]),
                'write_applied': mode != 'no_write',
            })

        dense_features = dict(current_features)
        if mode == 'no_write':
            dense_features['pts_feats'] = [raw_bev] + list(
                current_features['pts_feats'][1:])
            reg_feats = current_features.get('rssm_pre_fusion_feats')
        else:
            dense_features['pts_feats'] = [
                corrected_bev] + list(current_features['pts_feats'][1:])
            reg_feats = current_features.get('rssm_pre_fusion_feats')
            if reg_feats is not None:
                reg_feats = model._correct_reg_feats(reg_feats, residual)
        bbox_results, _ = model.simple_test_pts(
            dense_features['pts_feats'], current_metas, rescale=True,
            reg_feats=reg_feats)
    return [{'pts_bbox': result} for result in bbox_results], writer_metrics


def _match_pred_boxes(boxes_a, labels_a, boxes_b, labels_b):
    pairs = []
    for a, box_a in enumerate(boxes_a):
        for b, box_b in enumerate(boxes_b):
            if labels_a[a] != labels_b[b]:
                continue
            distance = _centre_distance(box_a, box_b)
            if distance > 5.0:
                continue
            iou = bev_iou(box_a, box_b)
            if iou >= DETECTION_IOU:
                pairs.append((iou, a, b))
    used_a, used_b, matched = set(), set(), []
    for iou, a, b in sorted(pairs, reverse=True):
        if a in used_a or b in used_b:
            continue
        used_a.add(a)
        used_b.add(b)
        matched.append((a, b, iou))
    return matched, len(boxes_a) - len(used_a), len(boxes_b) - len(used_b)


def _yaw_delta(a, b):
    delta = (float(a) - float(b)) % (2 * math.pi)
    return min(delta, 2 * math.pi - delta)


def compare_box_outputs(reference, counterfactual):
    stats = defaultdict(lambda: dict(
        normal=0, counterfactual=0, matched=0, removed=0, added=0,
        centre_shift=[], dimension_abs=[], yaw_abs=[]))
    for ref, alt in zip(reference, counterfactual):
        ref_box = _flat_tensor(ref['pts_bbox']['boxes_3d'])
        alt_box = _flat_tensor(alt['pts_bbox']['boxes_3d'])
        ref_label = _flat_tensor(ref['pts_bbox']['labels_3d']).astype(np.int64)
        alt_label = _flat_tensor(alt['pts_bbox']['labels_3d']).astype(np.int64)
        for class_id, name in enumerate(CLASS_NAMES):
            ref_mask, alt_mask = ref_label == class_id, alt_label == class_id
            rb, ab = ref_box[ref_mask], alt_box[alt_mask]
            if not len(rb) and not len(ab):
                continue
            matches, removed, added = _match_pred_boxes(
                rb, ref_label[ref_mask], ab, alt_label[alt_mask])
            row = stats[name]
            row['normal'] += len(rb)
            row['counterfactual'] += len(ab)
            row['matched'] += len(matches)
            row['removed'] += removed
            row['added'] += added
            for a, b, _ in matches:
                row['centre_shift'].append(_centre_distance(rb[a], ab[b]))
                row['dimension_abs'].append(float(np.abs(
                    rb[a][3:6] - ab[b][3:6]).mean()))
                row['yaw_abs'].append(_yaw_delta(rb[a][6], ab[b][6]))
    output = {}
    for name, row in stats.items():
        output[name] = {
            key: (float(np.mean(value)) if isinstance(value, list) and value
                  else float(0.0))
            for key, value in row.items()
            if isinstance(value, list)
        }
        output[name].update({
            key: int(value) for key, value in row.items()
            if not isinstance(value, list)
        })
    return output


def _empty_counter():
    return {'determined': 0, 'proxy_switch': 0, 'non_determinable': 0}


def analyze_query_records(records, outputs):
    switch_total = _empty_counter()
    switch_by_class = {name: _empty_counter() for name in CLASS_NAMES}
    missed_total = {
        'gt': 0, 'missed': 0, 'covered_any': 0, 'covered_active': 0,
        'history_link_undetermined': 0, 'previous_covered': 0,
        'entered_history': 0, 'retained': 0, 'evicted': 0,
    }
    missed_by_class = {name: dict(missed_total) for name in CLASS_NAMES}
    full_history_samples = 0

    for dataset_index, sequence in enumerate(records):
        if any(record is None or not record['frame_valid']
               for record in sequence):
            continue
        full_history_samples += 1
        frame_boxes = [record['gt_boxes'] for record in sequence]
        frame_labels = [record['gt_labels'] for record in sequence]
        tracks = track_geometry_proxy(frame_boxes, frame_labels)
        associations = []
        for record in sequence:
            associations.append(match_queries_to_gt(
                _anchors_bev(record['anchors']), record['classes'],
                record['gt_boxes'], record['gt_labels']))

        for t in range(2):
            left, right = associations[t], associations[t + 1]
            right_by_slot = {
                int(slot): query_index
                for query_index, slot in enumerate(
                    sequence[t + 1]['query_slot_ids'])
            }
            for left_query, slot in enumerate(sequence[t]['query_slot_ids']):
                right_query = right_by_slot.get(int(slot))
                if right_query is None:
                    continue
                if (not sequence[t]['query_valid'][left_query] or
                        not sequence[t + 1]['query_valid'][right_query]):
                    continue
                class_name = CLASS_NAMES[
                    int(sequence[t + 1]['classes'][right_query])]
                counters = (switch_total, switch_by_class[class_name])
                left_gt, right_gt = left[left_query], right[right_query]
                if (left_gt < 0 or right_gt < 0 or
                        tracks[t][left_gt] < 0 or tracks[t + 1][right_gt] < 0):
                    for counter in counters:
                        counter['non_determinable'] += 1
                    continue
                for counter in counters:
                    counter['determined'] += 1
                    if tracks[t][left_gt] != tracks[t + 1][right_gt]:
                        counter['proxy_switch'] += 1

        current = sequence[2]
        pred = outputs[dataset_index]['pts_bbox']
        det_boxes = _flat_tensor(pred['boxes_3d'])
        det_scores = _flat_tensor(pred['scores_3d'])
        det_labels = _flat_tensor(pred['labels_3d']).astype(np.int64)
        gt_matched = match_detections_to_gt(
            det_boxes, det_scores, det_labels,
            current['gt_boxes'], current['gt_labels'])
        for gt_index, matched in enumerate(gt_matched):
            class_id = int(current['gt_labels'][gt_index])
            name = CLASS_NAMES[class_id]
            for row in (missed_total, missed_by_class[name]):
                row['gt'] += 1
            if matched:
                continue
            for row in (missed_total, missed_by_class[name]):
                row['missed'] += 1
            covered = covering_queries(
                _anchors_bev(current['anchors']), current['classes'],
                current['gt_boxes'][gt_index], current['gt_labels'][gt_index])
            if len(covered):
                for row in (missed_total, missed_by_class[name]):
                    row['covered_any'] += 1
                if any(current['confidence'][q] >= ACTIVE_CONFIDENCE
                       for q in covered):
                    for row in (missed_total, missed_by_class[name]):
                        row['covered_active'] += 1
            current_track = tracks[2][gt_index]
            previous = np.where(tracks[1] == current_track)[0] if current_track >= 0 \
                else np.empty(0, dtype=np.int64)
            if not len(previous):
                for row in (missed_total, missed_by_class[name]):
                    row['history_link_undetermined'] += 1
                continue
            previous_gt = int(previous[0])
            previous_queries = covering_queries(
                _anchors_bev(sequence[1]['anchors']), sequence[1]['classes'],
                sequence[1]['gt_boxes'][previous_gt],
                sequence[1]['gt_labels'][previous_gt])
            if len(previous_queries):
                for row in (missed_total, missed_by_class[name]):
                    row['previous_covered'] += 1
            selected_previous = sequence[1]['selected_query_indices']
            selected_current = set(
                int(v) for v in sequence[2]['selected_query_indices'])
            positions = []
            for query_index in previous_queries:
                hit = np.where(selected_previous == query_index)[0]
                positions.extend(int(v) for v in hit)
            if positions:
                for row in (missed_total, missed_by_class[name]):
                    row['entered_history'] += 1
                if any(position in selected_current for position in positions):
                    for row in (missed_total, missed_by_class[name]):
                        row['retained'] += 1
                else:
                    for row in (missed_total, missed_by_class[name]):
                        row['evicted'] += 1

    def rates(counter):
        out = dict(counter)
        determined = counter.get('determined', 0)
        if determined:
            out['proxy_switch_rate'] = counter['proxy_switch'] / determined
        if determined + counter.get('non_determinable', 0):
            out['non_determinable_fraction'] = (
                counter.get('non_determinable', 0) /
                (determined + counter.get('non_determinable', 0)))
        missed = counter.get('missed', 0)
        if missed:
            out['covered_any_fraction'] = counter['covered_any'] / missed
            out['covered_active_fraction'] = counter['covered_active'] / missed
            out['entered_history_fraction'] = (
                counter['entered_history'] / missed)
            out['retained_fraction_of_missed'] = counter['retained'] / missed
            out['evicted_fraction_of_missed'] = counter['evicted'] / missed
        return out

    for name in CLASS_NAMES:
        switch_by_class[name] = rates(switch_by_class[name])
        missed_by_class[name] = rates(missed_by_class[name])
    return {
        'scope': {
            'samples_total': len(records),
            'samples_full_history': full_history_samples,
            'samples_invalid_history_excluded': (
                len(records) - full_history_samples),
            'invalid_history_fraction': (
                (len(records) - full_history_samples) /
                max(len(records), 1)),
            'samples_used': full_history_samples,
        },
        'query_switch': {
            'definition': 'model slot_id continuity across adjacent frames; a '
                          'slot switches when its geometry-proxy track id '
                          'changes; no identity claim',
            'overall': rates(switch_total),
            'by_class': switch_by_class,
        },
        'missed_gt_coverage': {
            'definition': 'current GT missed by loose final-detection proxy; '
                          'query coverage and history entry use geometry-only '
                          't1->t2 proxy continuity, never a current-frame ID',
            'overall': rates(missed_total),
            'by_class': missed_by_class,
        },
    }


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _copy_eval_sources():
    shutil.copy(ROOT / 'tools/eval_tools/TJ4D-eval.py',
                ROOT / 'mmdet3d/core/evaluation/kitti_utils/eval.py')
    shutil.copy(ROOT / 'tools/eval_tools/TJ4D-kitti_dataset.py',
                ROOT / 'mmdet3d/datasets/kitti_dataset.py')


def _cpu_tree(value):
    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: _cpu_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_tree(item) for item in value)
    return value


def _eval_kwargs(cfg, prefix):
    from me_rssm.sanity.eval_dump_c import eval_kwargs_from_cfg
    return eval_kwargs_from_cfg(
        cfg, 'bbox', {'pklfile_prefix': str(prefix)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--shuffle-seed', type=int, default=SHUFFLE_SEED)
    parser.add_argument('--reuse', action='store_true',
                        help='reuse completed mode outputs from out-dir')
    args = parser.parse_args()

    if os.environ.get('CUDA_VISIBLE_DEVICES') != '4':
        raise RuntimeError('diagnostic is restricted to approved GPU4')
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / 'summary.json'
    if summary_path.exists() and not args.reuse:
        raise RuntimeError('diagnostic output already exists: ' + str(out_dir))
    _copy_eval_sources()

    from mmcv import Config
    from mmcv.runner import load_checkpoint
    from mmdet.apis import set_random_seed
    from mmdet3d.datasets import build_dataloader, build_dataset
    from mmdet3d.models import build_model
    from me_rssm.object_bev.detector import _batch_norm_eval

    set_random_seed(0, deterministic=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.cuda.set_device(args.gpu)

    cfg = Config.fromfile(args.config)
    cfg.model.pretrained = None
    cfg.model.train_cfg = None
    figures = out_dir / 'figures'
    figures.mkdir(exist_ok=True)
    cfg.model.meta_info = {'figures_path': str(figures),
                           'project_name': 'TJ4D'}
    dataset_cfg = copy.deepcopy(cfg.data.val)
    dataset_cfg.pop('samples_per_gpu', None)
    dataset = build_dataset(dataset_cfg, dict(test_mode=True))
    if args.limit:
        dataset.data_infos = copy.deepcopy(dataset.data_infos[:args.limit])
    loader = build_dataloader(
        dataset, samples_per_gpu=args.batch_size,
        workers_per_gpu=args.workers, dist=False, shuffle=False, seed=0)

    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    model.CLASSES = dataset.CLASSES
    load_checkpoint(model, args.checkpoint, map_location='cpu')
    model.cuda(args.gpu).eval()
    checkpoint = torch.load(args.checkpoint, map_location='cpu')
    if int(checkpoint.get('meta', {}).get('epoch', -1)) != 12:
        raise RuntimeError('expected epoch-12 checkpoint')
    if 'optimizer' not in checkpoint:
        raise RuntimeError('checkpoint lacks optimizer state')
    checkpoint_report = {
        'checkpoint_keys': sorted(checkpoint.keys()),
        'state_dict_key_count': len(checkpoint.get('state_dict', {})),
        'optimizer_present': True,
        'meta_epoch': int(checkpoint.get('meta', {}).get('epoch', -1)),
    }

    image_index_to_dataset = {
        int(info['image']['image_idx']): index
        for index, info in enumerate(dataset.data_infos)}
    records = [[None] * model.seq_len for _ in range(len(dataset))]
    outputs, writer_metrics, sample_order = {}, {}, {}
    started_all = time.time()

    for mode in MODES:
        mode_path = out_dir / (mode + '_predictions.pkl')
        if args.reuse and mode_path.exists():
            from mmcv import load
            outputs[mode] = load(str(mode_path))
            sample_order[mode] = json.loads(
                (out_dir / (mode + '_sample_order.json')).read_text())
            if mode == 'normal':
                records = torch.load(str(out_dir / 'query_records.pt'))
                writer_metrics[mode] = json.loads(
                    (out_dir / 'writer_metrics.json').read_text())
            continue
        mode_outputs, mode_writer, indices = [], [], []
        progress = __import__('mmcv').ProgressBar(len(dataset))
        for data in loader:
            batch_size = _infer_batch_size(data)
            metas = _batch_sequence(
                data['img_metas'], batch_size, model.seq_len)
            ids = [image_index_to_dataset[int(seq[-1]['sample_idx'])]
                   for seq in metas]
            indices.extend(ids)
            gt_sequences = extract_gt_sequences(
                data, len(ids), model.seq_len)
            with torch.no_grad():
                batch_outputs, batch_writer = run_batch(
                    model, data, ids, gt_sequences, mode, records,
                    args.shuffle_seed, _batch_norm_eval)
            mode_outputs.extend(batch_outputs)
            mode_writer.extend(batch_writer)
            progress.update(len(batch_outputs))
        if len(mode_outputs) != len(dataset):
            raise RuntimeError('incomplete outputs: {} != {}'.format(
                len(mode_outputs), len(dataset)))
        outputs[mode] = mode_outputs
        sample_order[mode] = indices
        if mode == 'normal':
            writer_metrics[mode] = mode_writer
            torch.save(records, str(out_dir / 'query_records.pt'))
            with open(out_dir / 'writer_metrics.json', 'w') as handle:
                json.dump(mode_writer, handle, indent=2, sort_keys=True)
        from mmcv import dump
        dump(_cpu_tree(mode_outputs), str(mode_path))
        with open(out_dir / (mode + '_sample_order.json'), 'w') as handle:
            json.dump(indices, handle)
        torch.cuda.empty_cache()

    if not (sample_order['normal'] == sample_order['clear_history'] ==
            sample_order['shuffled_history'] == sample_order['no_write']):
        raise RuntimeError('sample order changed across diagnostic modes')

    metrics = {}
    for mode in MODES:
        metrics[mode] = {
            key: float(value)
            for key, value in dataset.evaluate(
                outputs[mode], **_eval_kwargs(
                    cfg, out_dir / (mode + '_kitti'))).items()
        }
        with open(out_dir / (mode + '_ap.json'), 'w') as handle:
            json.dump(metrics[mode], handle, indent=2, sort_keys=True)

    deltas = {}
    for mode in MODES[1:]:
        deltas[mode] = {
            key: metrics[mode][key] - metrics['normal'][key]
            for key in metrics['normal'] if key in metrics[mode]
        }
        deltas[mode]['--primary--'] = (
            metrics[mode][PRIMARY_KEY] - metrics['normal'][PRIMARY_KEY])

    diagnostics = analyze_query_records(records, outputs['normal'])
    box_changes = {
        mode: compare_box_outputs(outputs['normal'], outputs[mode])
        for mode in MODES[1:]
    }
    normal_writer = writer_metrics['normal']
    writer_summary = {
        'write_l1_mean': float(np.mean([r['write_l1'] for r in normal_writer])),
        'support_fraction_mean': float(np.mean(
            [r['support_fraction'] for r in normal_writer])),
        'residual_relative_l2_mean': float(np.mean(
            [r['residual_relative_l2'] for r in normal_writer])),
    }

    summary = {
        'status': 'subset_complete' if args.limit else 'full_val_complete',
        'config': str(Path(args.config).resolve()),
        'checkpoint': str(Path(args.checkpoint).resolve()),
        'checkpoint_sha256': _sha256(args.checkpoint),
        'checkpoint_epoch': int(checkpoint['meta']['epoch']),
        'dataset_size': len(dataset),
        'limit': args.limit,
        'batch_size': args.batch_size,
        'workers': args.workers,
        'seed': 0,
        'shuffle_seed': args.shuffle_seed,
        'elapsed_seconds': time.time() - started_all,
        'metrics': metrics,
        'metric_deltas': deltas,
        'primary': {mode: metrics[mode][PRIMARY_KEY] for mode in MODES},
        'per_class': {
            mode: {name: metrics[mode][key] for name, key in PER_CLASS.items()}
            for mode in MODES
        },
        'box_changes': box_changes,
        'writer_summary': writer_summary,
        'load_checkpoint': checkpoint_report,
        'sample_order_sha256': hashlib.sha256(
            json.dumps(sample_order['normal']).encode()).hexdigest(),
        'definitions': {
            'query_iou': QUERY_IOU,
            'query_distance_m': QUERY_DISTANCE,
            'query_candidate_distance_m': QUERY_CANDIDATE_DISTANCE,
            'track_proxy_distance_m': TRACK_DISTANCE,
            'active_confidence': ACTIVE_CONFIDENCE,
            'detection_score': DETECTION_SCORE,
            'detection_iou': DETECTION_IOU,
            'clear_history': 'state=None at every frame; inputs/weights fixed',
            'no_write': 'normal history; final writer residual bypassed exactly',
            'shuffled_history': 'within-sample permutation of h/z/feature '
                                'among valid memory slots; anchors, masks, '
                                'slot ids, current observation and weights fixed',
            'shuffle_distribution_limit': 'global within-sample shuffle can mix '
                                          'classes and ranges; effect is not a '
                                          'pure identity-correspondence test',
            'identity_claim': 'none; all cross-frame links are geometric proxies',
        },
        'diagnostics': diagnostics,
    }
    with open(summary_path, 'w') as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
    print(json.dumps({
        'status': summary['status'],
        'primary': summary['primary'],
        'summary': str(summary_path),
    }, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
