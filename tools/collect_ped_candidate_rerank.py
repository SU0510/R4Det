#!/usr/bin/env python3
"""Collect a read-only Pedestrian candidate pool for offline reranking.

The script runs one frozen detector checkpoint on GPU4, captures the deployed
pre-NMS top-k plus a larger Pedestrian-score pool, and writes candidate-local
features and GT metadata. It does not alter predictions, train a network, or
evaluate AP.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(os.environ.get('R4DET_FROZEN_SOURCE', str(ROOT))).resolve()
if str(SOURCE) not in sys.path:
    sys.path.insert(0, str(SOURCE))

from tools.audit_pre_nms_recall import (  # noqa: E402
    CLASS_NAMES, sha256_file, tensor_digest, write_json,
)
from tools.audit_pre_nms_match_quality import moderate_flags  # noqa: E402


FEATURE_NAMES = (
    'ped_score', 'cyc_score', 'car_score', 'truck_score',
    'max_score', 'other_max_score', 'ped_margin', 'ped_argmax',
    'ped_score_rank', 'level',
    'x', 'y', 'abs_y', 'z', 'log_w', 'log_l', 'log_h',
    'range', 'sin_yaw', 'cos_yaw', 'log_bev_area', 'length_width',
    'height_width', 'z_minus_ped_prior', 'log_w_ratio', 'log_l_ratio',
    'log_h_ratio', 'finite_geometry',
)


def _fuse_scores(head, scores, quality_map):
    """Apply the source-head quality fusion, including its scalar layout."""
    if not getattr(head, 'iou_score_fusion', False):
        return scores
    if quality_map is None:
        raise ValueError('quality map required for fused candidate scores')
    quality_channels = head.num_anchors * (
        head.num_classes if head.iou_per_class else 1)
    if quality_map.ndim != 3 or quality_map.shape[0] != quality_channels:
        raise ValueError('quality map channel layout mismatch')
    from mmdet3d.models.dense_heads.iou3d_quality import (
        fuse_iou3d_scores, fuse_iou3d_scores_per_class)
    if head.iou_per_class:
        quality = quality_map.permute(1, 2, 0).reshape(-1, head.num_classes)
        return fuse_iou3d_scores_per_class(
            scores, quality, head.iou_score_classes)
    quality = quality_map.permute(1, 2, 0).reshape(-1)
    return fuse_iou3d_scores(
        scores, quality, head.num_classes, head.iou_score_classes)


def _to_numpy(value):
    import torch
    if isinstance(value, torch.Tensor):
        return value.detach().float().cpu().numpy()
    return value


def candidate_features(class_scores, boxes, levels):
    """GT-free candidate features; input boxes are LiDAR bottom centres."""
    import numpy as np
    scores = np.asarray(class_scores, dtype=np.float32)
    boxes = np.asarray(boxes, dtype=np.float32)
    levels = np.asarray(levels, dtype=np.float32)
    n = len(scores)
    if scores.shape != (n, len(CLASS_NAMES)) or boxes.shape[0] != n:
        raise ValueError('candidate feature layout mismatch')
    eps = np.float32(1e-6)
    clipped_scores = np.clip(scores, eps, 1.0 - eps)
    # Scores are probabilities; rank is computed over the per-frame cache only.
    ped = scores[:, 0]
    order = np.argsort(-ped, kind='stable')
    rank = np.empty(n, dtype=np.float32)
    if n:
        rank[order] = np.arange(n, dtype=np.float32) / max(n - 1, 1)
    others = scores.copy()
    others[:, 0] = -1.0
    other_max = others.max(axis=1)
    geom = boxes[:, :7]
    valid = (np.isfinite(geom).all(axis=1) &
             (geom[:, 3:6] > 0).all(axis=1))
    safe_dims = np.where(valid[:, None], geom[:, 3:6], 1.0)
    w, l, h = safe_dims[:, 0], safe_dims[:, 1], safe_dims[:, 2]
    z = np.where(valid, geom[:, 2], 0.0)
    yaw = np.where(valid, geom[:, 6], 0.0)
    x = np.where(valid, geom[:, 0], 0.0)
    y = np.where(valid, geom[:, 1], 0.0)
    range_m = np.hypot(x, y)
    features = np.column_stack((
        ped,
        scores[:, 1],
        scores[:, 2],
        scores[:, 3],
        scores.max(axis=1),
        other_max,
        ped - other_max,
        (ped >= other_max).astype(np.float32),
        rank,
        levels,
        x,
        y,
        np.abs(y),
        z,
        np.log(w),
        np.log(l),
        np.log(h),
        range_m,
        np.sin(yaw),
        np.cos(yaw),
        np.log(w * l),
        l / np.maximum(w, eps),
        h / np.maximum(w, eps),
        z - 1.70,
        np.log(np.maximum(w, eps) / 0.60),
        np.log(np.maximum(l, eps) / 0.80),
        np.log(np.maximum(h, eps) / 1.69),
        valid.astype(np.float32),
    )).astype(np.float32)
    if features.shape[1] != len(FEATURE_NAMES):
        raise AssertionError('feature name/count mismatch')
    return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)


class CandidateCapture:
    """Capture exactly one postprocessing call without changing its return."""

    def __init__(self, head, nms_pre_min=1000, per_anchor_topk=0,
                 per_cell_topk=0, ped_anchor_per_cell_topk=0):
        self.head = head
        self.nms_pre_min = int(nms_pre_min)
        self.per_anchor_topk = int(per_anchor_topk)
        self.per_cell_topk = int(per_cell_topk)
        self.ped_anchor_per_cell_topk = int(ped_anchor_per_cell_topk)
        self.record = None
        self.calls = 0
        self.enabled = True
        self.original = head.get_bboxes_single

    def __enter__(self):
        def wrapped(cls_scores, bbox_preds, dir_cls_preds, mlvl_anchors,
                    input_meta, cfg=None, rescale=False, iou_scores=None):
            if not self.enabled:
                return self.original(
                    cls_scores, bbox_preds, dir_cls_preds, mlvl_anchors,
                    input_meta, cfg, rescale, iou_scores=iou_scores)
            import numpy as np
            import torch
            self.calls += 1
            actual_cfg = self.head.test_cfg if cfg is None else cfg
            result = self.original(
                cls_scores, bbox_preds, dir_cls_preds, mlvl_anchors,
                input_meta, cfg, rescale, iou_scores=iou_scores)
            selected_boxes, selected_scores, selected_levels = [], [], []
            selected_anchor_ids = []
            baseline_masks = []
            raw_count = 0
            per_level = []
            for level, (cs, bp, anchor) in enumerate(
                    zip(cls_scores, bbox_preds, mlvl_anchors)):
                scores = cs.permute(1, 2, 0).reshape(
                    -1, self.head.num_classes).sigmoid()
                if self.head.iou_score_fusion:
                    if iou_scores is None or len(iou_scores) <= level:
                        raise ValueError('quality side-channel missing')
                    scores = _fuse_scores(
                        self.head, scores, iou_scores[level])
                max_scores = scores.max(dim=1).values
                n = int(scores.shape[0])
                raw_count += n
                k = int(actual_cfg.get('nms_pre', self.nms_pre_min))
                if k <= 0:
                    k = n
                k = min(k, n)
                m = min(self.nms_pre_min, n)
                topk_ids = max_scores.topk(k).indices
                ped_ids = scores[:, 0].topk(m).indices
                anchor_ids_all = torch.arange(
                    n, device=scores.device) % self.head.num_anchors
                pool_ids = [topk_ids, ped_ids]
                # Keep a small, fixed quota from every anchor slot. Global
                # Ped-score top-k can otherwise be dominated by one prior.
                if self.per_anchor_topk > 0:
                    for anchor_id in range(self.head.num_anchors):
                        local = torch.nonzero(
                            anchor_ids_all == anchor_id, as_tuple=False).squeeze(1)
                        take = min(self.per_anchor_topk, len(local))
                        if take:
                            local_scores = scores[local, 0]
                            pool_ids.append(local[local_scores.topk(take).indices])
                cells = n // self.head.num_anchors
                if self.per_cell_topk > 0:
                    # Flatten order is spatial-cell-major, anchor-minor.
                    local = scores[:, 0].reshape(
                        cells, self.head.num_anchors)
                    take = min(self.per_cell_topk, self.head.num_anchors)
                    local_ids = local.topk(take, dim=1).indices
                    offsets = (torch.arange(cells, device=scores.device) *
                               self.head.num_anchors).unsqueeze(1)
                    pool_ids.append((local_ids + offsets).reshape(-1))
                if self.ped_anchor_per_cell_topk > 0:
                    mapping = getattr(self.head, 'anchor_class_mapping', None)
                    if mapping is None:
                        raise ValueError('Ped anchor slots require anchor_class_mapping')
                    num_rot = len(self.head.anchor_generator.rotations)
                    ped_anchors = torch.tensor(
                        [a for a in range(self.head.num_anchors)
                         if int(mapping[a // num_rot]) == 0],
                        device=scores.device, dtype=torch.long)
                    ped_scores = scores[:, 0].reshape(
                        cells, self.head.num_anchors).index_select(1, ped_anchors)
                    take = min(self.ped_anchor_per_cell_topk, len(ped_anchors))
                    local_ids = ped_scores.topk(take, dim=1).indices
                    flat_ids = ped_anchors[local_ids]
                    offsets = (torch.arange(cells, device=scores.device) *
                               self.head.num_anchors).unsqueeze(1)
                    pool_ids.append((flat_ids + offsets).reshape(-1))
                ids = torch.unique(torch.cat(tuple(pool_ids)), sorted=True)
                baseline = torch.isin(ids, topk_ids).to(torch.uint8)
                boxes = self.head.bbox_coder.decode(
                    anchor[ids], bp.permute(1, 2, 0).reshape(
                        -1, self.head.box_code_size)[ids])
                selected_boxes.append(boxes.detach().float().cpu())
                selected_scores.append(scores[ids].detach().float().cpu())
                selected_levels.append(torch.full(
                    (len(ids),), level, dtype=torch.long))
                selected_anchor_ids.append(anchor_ids_all[ids].cpu())
                baseline_masks.append(baseline.cpu())
                per_level.append(dict(
                    level=level, raw_count=n, topk_count=k,
                    ped_topk_count=m, per_anchor_topk=self.per_anchor_topk,
                    per_cell_topk=self.per_cell_topk,
                    ped_anchor_per_cell_topk=self.ped_anchor_per_cell_topk,
                    selected_count=len(ids)))
            if not selected_boxes:
                raise AssertionError('empty candidate capture')
            db = torch.cat(selected_boxes)
            ds = torch.cat(selected_scores)
            dl = torch.cat(selected_levels)
            da = torch.cat(selected_anchor_ids)
            dm = torch.cat(baseline_masks).bool()
            boxes_np = db.numpy()
            scores_np = ds.numpy()
            levels_np = dl.numpy()
            features = candidate_features(scores_np, boxes_np, levels_np)
            labels = scores_np.argmax(axis=1).astype(np.int64)
            self.record = dict(
                sample_idx=str(input_meta.get('sample_idx')),
                boxes=boxes_np,
                class_scores=scores_np,
                features=features,
                labels=labels,
                levels=levels_np,
                anchor_ids=da.numpy(),
                baseline_topk=dm.numpy().astype(np.uint8),
                raw_count=raw_count,
                selected_count=len(boxes_np),
                per_level=per_level,
                configured_nms_pre=int(actual_cfg.get('nms_pre', -1)),
                configured_max_num=int(actual_cfg.get('max_num', -1)),
                score_thr=float(actual_cfg.get('score_thr', 0.0)),
            )
            return result
        self.head.get_bboxes_single = wrapped
        return self

    def __exit__(self, *exc):
        self.head.get_bboxes_single = self.original


def _append_array(frames, key, value):
    frames.setdefault(key, []).append(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--gpu-id', type=int, default=0,
                        help='logical GPU id under CUDA_VISIBLE_DEVICES=4')
    parser.add_argument('--source-root', default=str(SOURCE))
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--ped-topk', type=int, default=4096)
    parser.add_argument('--per-anchor-topk', type=int, default=0)
    parser.add_argument('--per-cell-topk', type=int, default=0)
    parser.add_argument('--ped-anchor-per-cell-topk', type=int, default=0)
    parser.add_argument('--indices-file', default='',
                        help='optional JSON list of dataset indices for a targeted smoke')
    parser.add_argument('--parity-interval', type=int, default=100)
    args = parser.parse_args()
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if visible != '4':
        parser.error('Stage-A collection is GPU4-only: set CUDA_VISIBLE_DEVICES=4')
    source = Path(args.source_root).resolve()
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    import numpy as np
    import torch
    import training_old_version
    training_old_version.use_old_version()
    from mmcv import Config
    from mmcv.parallel import MMDataParallel
    from mmcv.runner import load_checkpoint
    from mmdet3d.datasets import build_dataset, build_dataloader
    from mmdet3d.models import build_model
    try:
        from mmdet.utils import compat_cfg, setup_multi_processes
    except ImportError:
        from mmdet3d.utils import compat_cfg, setup_multi_processes

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    torch.cuda.set_device(args.gpu_id)
    torch.manual_seed(0)
    np.random.seed(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    out = Path(args.out_dir)
    out.mkdir(parents=False, exist_ok=False)
    started = time.monotonic()
    cfg = compat_cfg(Config.fromfile(args.config))
    setup_multi_processes(cfg)
    cfg.model.pretrained = None
    cfg.model.train_cfg = None
    cfg.data.val.test_mode = True
    dataset = build_dataset(cfg.data.val)
    if tuple(dataset.CLASSES) != CLASS_NAMES:
        raise AssertionError('class order changed')
    indices = list(range(len(dataset)))
    if args.indices_file:
        indices = [int(value) for value in json.loads(
            Path(args.indices_file).read_text())]
        if len(set(indices)) != len(indices):
            raise ValueError('indices file contains duplicates')
        if any(index < 0 or index >= len(dataset) for index in indices):
            raise ValueError('indices file out of range')
    elif args.limit:
        indices = indices[:args.limit]
    if not indices:
        raise ValueError('empty dataset selection')
    cfg.model.meta_info = dict(
        project_name=Path(args.config).stem,
        figures_path=str(out / 'figures'))
    (out / 'figures').mkdir()
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    checkpoint = load_checkpoint(model, args.checkpoint, map_location='cpu')
    state = checkpoint.get('state_dict', checkpoint)
    if state and all(key.startswith('module.') for key in state):
        state = {key[7:]: value for key, value in state.items()}
    actual = model.state_dict()
    missing = sorted(set(actual) - set(state))
    unexpected = sorted(set(state) - set(actual))
    allowed = {'cross_attention.offset_bounds',
               'cross_attention.z_refs', 'cross_attention._pos_enc'}
    if missing or set(unexpected) - allowed:
        raise AssertionError('checkpoint mismatch {} {}'.format(missing, unexpected))
    if any(not torch.equal(actual[key].cpu(), state[key].cpu())
           for key in actual):
        raise AssertionError('loaded model differs from checkpoint state')
    model.CLASSES = dataset.CLASSES
    model = MMDataParallel(model.cuda(args.gpu_id).eval(),
                           device_ids=[args.gpu_id]).eval()
    head = model.module.pts_bbox_head
    if not head.use_sigmoid_cls:
        raise ValueError('sigmoid score path required')
    before = tensor_digest(model.module.state_dict())
    loader = build_dataloader(
        torch.utils.data.Subset(dataset, indices),
        samples_per_gpu=1, workers_per_gpu=args.workers,
        dist=False, shuffle=False, seed=0)
    frames = {}
    frame_meta = []
    gt_boxes_all, gt_labels_all, gt_mod_all = [], [], []
    gt_offsets = [0]
    candidate_offsets = [0]
    parity_checks = 0
    ignored_gt = 0
    started = time.monotonic()
    write_json(out / 'progress.json', dict(
        status='initializing', completed=0, expected=len(indices),
        ped_topk=args.ped_topk, gpu=visible))
    with CandidateCapture(head, nms_pre_min=args.ped_topk,
                          per_anchor_topk=args.per_anchor_topk,
                          per_cell_topk=args.per_cell_topk,
                          ped_anchor_per_cell_topk=args.ped_anchor_per_cell_topk) as capture, \
            open(out / 'frames.jsonl', 'w', buffering=1) as stream:
        for local_index, data in enumerate(loader):
            index = indices[local_index]
            capture.record = None
            capture.calls = 0
            if args.parity_interval > 0 and local_index % args.parity_interval == 0:
                capture.enabled = False
                with torch.random.fork_rng(devices=[args.gpu_id]):
                    with torch.no_grad():
                        reference = model(return_loss=False, rescale=True,
                                          **copy.deepcopy(data))
                reference_digest = tensor_digest(reference)
                capture.enabled = True
            with torch.no_grad():
                outputs = model(return_loss=False, rescale=True, **data)
            if len(outputs) != 1 or capture.record is None or capture.calls != 1:
                raise AssertionError('requires one sample and one head call')
            if args.parity_interval > 0 and local_index % args.parity_interval == 0:
                if tensor_digest(outputs) != reference_digest:
                    raise AssertionError('wrapped/unwrapped output parity failed')
                parity_checks += 1
            ann = dataset.get_ann_info(index)
            labels = torch.as_tensor(ann['gt_labels_3d']).cpu().long()
            valid = (labels >= 0) & (labels < len(CLASS_NAMES))
            ignored_gt += int((~valid).sum())
            gt_boxes = ann['gt_bboxes_3d'].tensor.detach().cpu().float()
            flags = moderate_flags(dataset.data_infos[index]['annos'])
            if len(flags) != len(labels):
                raise AssertionError('moderate flags/annotation order mismatch')
            gt_boxes = gt_boxes[valid].numpy()
            gt_labels = labels[valid].numpy()
            gt_mod = flags[valid.numpy()]
            rec = capture.record
            expected_id = str(dataset.data_infos[index]['image']['image_idx'])
            if rec['sample_idx'] != expected_id:
                raise AssertionError('frame identity mismatch')
            sample_idx = int(rec['sample_idx'])
            frame = dict(
                dataset_index=index,
                sample_idx=sample_idx,
                sequence_proxy=(sample_idx // 10000) * 10000,
                candidate_count=rec['selected_count'],
                raw_count=rec['raw_count'],
                baseline_topk_count=int(rec['baseline_topk'].sum()),
                baseline_ped_quota=int(
                    ((rec['baseline_topk'] == 1) & (rec['labels'] == 0)).sum()),
                configured_nms_pre=rec['configured_nms_pre'],
                configured_max_num=rec['configured_max_num'],
                per_level=rec['per_level'],
                gt_count=len(gt_labels),
                gt_moderate_count=int(gt_mod.sum()),
            )
            frame_meta.append(frame)
            _append_array(frames, 'boxes', rec['boxes'].astype(np.float32))
            _append_array(frames, 'class_scores', rec['class_scores'].astype(np.float32))
            _append_array(frames, 'features', rec['features'].astype(np.float32))
            _append_array(frames, 'labels', rec['labels'].astype(np.int64))
            _append_array(frames, 'levels', rec['levels'].astype(np.int64))
            _append_array(frames, 'anchor_ids', rec['anchor_ids'].astype(np.int64))
            _append_array(frames, 'baseline_topk', rec['baseline_topk'].astype(np.uint8))
            gt_boxes_all.append(gt_boxes.astype(np.float32))
            gt_labels_all.append(gt_labels.astype(np.int64))
            gt_mod_all.append(gt_mod.astype(np.uint8))
            candidate_offsets.append(candidate_offsets[-1] + rec['selected_count'])
            gt_offsets.append(gt_offsets[-1] + len(gt_labels))
            stream.write(json.dumps(frame, allow_nan=False) + '\n')
            if local_index == 0 or (local_index + 1) % 10 == 0:
                write_json(out / 'progress.json', dict(
                    status='running', completed=len(frame_meta),
                    expected=len(indices), elapsed_seconds=time.monotonic() - started,
                    parity_checks=parity_checks))
                print('[ped-rerank-collect]', json.dumps(dict(
                    completed=len(frame_meta), expected=len(indices),
                    elapsed_seconds=round(time.monotonic() - started, 2))),
                    flush=True)
    after = tensor_digest(model.module.state_dict())
    if before != after:
        raise AssertionError('candidate capture changed model state')
    if not frame_meta or len(frame_meta) != len(indices):
        raise AssertionError('incomplete frame cache')
    for key in ('boxes', 'class_scores', 'features', 'labels', 'levels',
                'anchor_ids', 'baseline_topk'):
        if len(frames[key]) != len(frame_meta):
            raise AssertionError('missing candidate array {}'.format(key))
    packed = {key: np.concatenate(value) for key, value in frames.items()}
    packed['candidate_offsets'] = np.asarray(candidate_offsets, dtype=np.int64)
    packed['anchor_ids'] = np.concatenate(frames['anchor_ids']) if frames['anchor_ids'] else np.zeros(0, np.int64)
    packed['gt_boxes'] = np.concatenate(gt_boxes_all) if gt_boxes_all else np.zeros((0, 7), np.float32)
    packed['gt_labels'] = np.concatenate(gt_labels_all) if gt_labels_all else np.zeros(0, np.int64)
    packed['gt_moderate'] = np.concatenate(gt_mod_all) if gt_mod_all else np.zeros(0, np.uint8)
    packed['gt_offsets'] = np.asarray(gt_offsets, dtype=np.int64)
    packed['frame_sample_idx'] = np.asarray(
        [f['sample_idx'] for f in frame_meta], dtype=np.int64)
    packed['frame_dataset_index'] = np.asarray(
        [f['dataset_index'] for f in frame_meta], dtype=np.int64)
    packed['frame_sequence_proxy'] = np.asarray(
        [f['sequence_proxy'] for f in frame_meta], dtype=np.int64)
    packed['frame_candidate_count'] = np.asarray(
        [f['candidate_count'] for f in frame_meta], dtype=np.int64)
    packed['frame_raw_count'] = np.asarray(
        [f['raw_count'] for f in frame_meta], dtype=np.int64)
    packed['frame_baseline_count'] = np.asarray(
        [f['baseline_topk_count'] for f in frame_meta], dtype=np.int64)
    packed['frame_ped_quota'] = np.asarray(
        [f['baseline_ped_quota'] for f in frame_meta], dtype=np.int64)
    np.savez_compressed(out / 'candidate_cache.npz', **packed)
    (out / 'feature_names.json').write_text(
        json.dumps(list(FEATURE_NAMES), indent=2) + '\n')
    report = dict(
        schema_version=1,
        status='complete',
        scope=('frozen-checkpoint Pedestrian candidate pool; diagnostics only; '
               'not AP and no network training'),
        source_root=str(source),
        source_commit=os.environ.get('R4DET_SOURCE_COMMIT'),
        config=str(Path(args.config).resolve()),
        checkpoint=str(Path(args.checkpoint).resolve()),
        source_policy='frozen b403963 source archive',
        checkpoint_epoch=checkpoint.get('meta', {}).get('epoch'),
        cuda_visible_devices=visible,
        gpu_id=args.gpu_id,
        ped_topk=args.ped_topk,
        per_anchor_topk=args.per_anchor_topk,
        per_cell_topk=args.per_cell_topk,
        ped_anchor_per_cell_topk=args.ped_anchor_per_cell_topk,
        requested_indices=(str(Path(args.indices_file).resolve())
                           if args.indices_file else None),
        n_frames=len(frame_meta),
        dataset_size=len(dataset),
        ignored_gt_count=ignored_gt,
        candidate_count=int(sum(f['candidate_count'] for f in frame_meta)),
        raw_count=int(sum(f['raw_count'] for f in frame_meta)),
        baseline_topk_count=int(sum(f['baseline_topk_count'] for f in frame_meta)),
        parity_checks=parity_checks,
        state_digest_before=before,
        state_digest_after=after,
        elapsed_seconds=time.monotonic() - started,
        hashes={str(Path(p).resolve()): sha256_file(p)
                for p in (args.config, args.checkpoint, __file__)},
        frames=frame_meta,
    )
    write_json(out / 'collection_report.json', report)
    write_json(out / 'progress.json', dict(
        status='complete', completed=len(frame_meta), expected=len(indices)))
    print('[ped-rerank-collect] COMPLETE', out / 'candidate_cache.npz', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
