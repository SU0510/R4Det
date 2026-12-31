#!/usr/bin/env python3
"""Read-only pre-NMS official-match and score/quality correlation audit.

This distinguishes candidate coverage from one-to-one matching and records
whether classification scores or the auxiliary IoU branch rank true 3D
quality.  It never changes deployed predictions or model state.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools.audit_pre_nms_recall import (
    CLASS_NAMES, MIXED_THRESHOLDS, pairwise_iou64, select_indices,
    sha256_file, tensor_digest, write_json)


def limit_period(value, offset=0.5, period=np.pi):
    import torch
    return value - torch.floor(value / period + offset) * period


def moderate_flags(annos):
    """Return target-class flags aligned with get_ann_info's class order."""
    names = [str(name) for name in annos['name']]
    flags = []
    for index, name in enumerate(names):
        if name == 'DontCare':
            continue
        if name.lower() not in tuple(value.lower() for value in CLASS_NAMES):
            flags.append(False)
            continue
        difficulty = int(annos['difficulty'][index])
        distance = float(np.linalg.norm(np.asarray(annos['location'][index], dtype=np.float64)))
        if difficulty >= 0:
            difficulty = 0 if 0 < distance <= 50 else 1 if distance <= 70 else 2
        flags.append(difficulty in (0, 1))
    return np.asarray(flags, dtype=bool)


def candidate_iou(boxes, gt_boxes):
    boxes = np.asarray(boxes, dtype=np.float32)
    gt_boxes = np.asarray(gt_boxes, dtype=np.float32)
    values, _ = pairwise_iou64(boxes, gt_boxes)
    return np.asarray(values, dtype=np.float32)


def match_one_to_one(iou, pred_scores, pred_labels, gt_labels, gt_moderate,
                     class_scores=None, score_thr=0.):
    """Greedy KITTI-3D matching: GT order, highest IoU, unassigned preds.

    ``class_scores`` is used for pre-NMS candidate space: every class is matched
    independently from all candidates whose score for that class is positive.
    ``pred_labels`` is used for actual NMS outputs, which already have one class.
    """
    iou = np.asarray(iou, dtype=np.float32)
    gt_labels = np.asarray(gt_labels, dtype=np.int64)
    gt_moderate = np.asarray(gt_moderate, dtype=bool)
    if class_scores is not None:
        class_scores = np.asarray(class_scores, dtype=np.float32)
        if class_scores.shape != (len(iou), len(CLASS_NAMES)):
            raise ValueError('pre-NMS class score layout mismatch')
    else:
        pred_scores = np.asarray(pred_scores, dtype=np.float32)
        pred_labels = np.asarray(pred_labels, dtype=np.int64)
        if len(pred_scores) != len(iou) or len(pred_labels) != len(iou):
            raise ValueError('NMS prediction layout mismatch')
    matched_gt = []
    matched_pred = []
    by_class = {}
    for class_id, name in enumerate(CLASS_NAMES):
        gt_ids = np.flatnonzero((gt_labels == class_id) & gt_moderate)
        if class_scores is not None:
            pred_ids = np.flatnonzero(class_scores[:, class_id] > score_thr)
            candidate_scores = class_scores[pred_ids, class_id]
        else:
            pred_ids = np.flatnonzero(pred_labels == class_id)
            candidate_scores = pred_scores[pred_ids]
        assigned = np.zeros(len(pred_ids), dtype=bool)
        threshold = MIXED_THRESHOLDS[class_id]
        tp = 0
        matched_scores = []
        matched_ious = []
        for gt_id in gt_ids:
            available = pred_ids[~assigned]
            if not len(available):
                continue
            overlaps = iou[available, gt_id]
            best = int(np.argmax(overlaps))
            if float(overlaps[best]) > threshold:
                pred_id = int(available[best])
                local_id = int(np.flatnonzero(pred_ids == pred_id)[0])
                assigned[local_id] = True
                matched_gt.append(int(gt_id)); matched_pred.append(pred_id)
                matched_scores.append(float(candidate_scores[local_id]))
                matched_ious.append(float(overlaps[best]))
                tp += 1
        fn = len(gt_ids) - tp
        by_class[name] = dict(valid_gt=len(gt_ids), tp=tp, fn=fn,
                              tp_rate=tp / len(gt_ids) if len(gt_ids) else None,
                              matched_score_median=float(np.median(matched_scores)) if matched_scores else None,
                              matched_iou_median=float(np.median(matched_ious)) if matched_ious else None)
    return dict(valid_gt=int(gt_moderate.sum()), tp=int(sum(x['tp'] for x in by_class.values())),
                fn=int(sum(x['fn'] for x in by_class.values())), by_class=by_class,
                matched_gt=matched_gt, matched_pred=matched_pred)



def _correlation(x, y):
    from scipy.stats import pearsonr, spearmanr
    x = np.asarray(x, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return dict(n=int(len(x)), pearson=None, spearman=None)
    return dict(n=int(len(x)), pearson=float(pearsonr(x, y)[0]),
                spearman=float(spearmanr(x, y)[0]))


def quality_arrays(candidate_iou_matrix, class_scores, quality, matched_pred, gt_labels):
    """Candidate-level quality targets for later global correlation."""
    class_scores = np.asarray(class_scores, dtype=np.float32)
    quality = np.asarray(quality, dtype=np.float32)
    pred_labels = class_scores.argmax(axis=1).astype(np.uint8)
    scores = class_scores.max(axis=1).astype(np.float32)
    if not len(scores) or candidate_iou_matrix.shape[1] == 0:
        empty = np.zeros(0, dtype=np.float32)
        return dict(label=np.zeros(0, dtype=np.uint8), score=empty, quality=empty,
                    iou_any=empty, iou_same=empty, gt_class_score=empty,
                    matched=np.zeros(0, dtype=bool))
    iou_any_id = candidate_iou_matrix.argmax(axis=1)
    iou_any = candidate_iou_matrix[np.arange(len(scores)), iou_any_id]
    same = (pred_labels[:, None] == np.asarray(gt_labels, dtype=np.uint8)[None, :])
    iou_same = np.where(same, candidate_iou_matrix, 0.).max(axis=1)
    gt_class_score = class_scores[np.arange(len(scores)), np.asarray(gt_labels)[iou_any_id]]
    matched = np.zeros(len(scores), dtype=bool)
    if len(matched_pred):
        matched[np.asarray(matched_pred, dtype=np.int64)] = True
    return dict(label=pred_labels, score=scores, quality=quality.astype(np.float32),
                iou_any=iou_any.astype(np.float32), iou_same=iou_same.astype(np.float32),
                gt_class_score=gt_class_score.astype(np.float32), matched=matched)


def correlate_arrays(arrays):
    classes = ('all',) + CLASS_NAMES
    result = {}
    for class_name in classes:
        class_id = None if class_name == 'all' else CLASS_NAMES.index(class_name)
        mask = np.ones(len(arrays['score']), dtype=bool) if class_id is None else arrays['label'] == class_id
        subset = {key: value[mask] for key, value in arrays.items()}
        entry = {'count': int(mask.sum())}
        for subset_name, active in (
                ('all', np.ones(len(subset['score']), dtype=bool)),
                ('score_gt_1e-3', subset['score'] > 1e-3),
                ('iou_any_gt_0_1', subset['iou_any'] > .1),
                ('same_class_iou_gt_0_1', subset['iou_same'] > .1)):
            selected = {key: value[active] for key, value in subset.items()}
            entry[subset_name] = {
                'count': int(active.sum()),
                'score_vs_iou_any': _correlation(selected['score'], selected['iou_any']),
                'gt_class_score_vs_iou_any': _correlation(selected['gt_class_score'], selected['iou_any']),
                'score_vs_iou_same': _correlation(selected['score'], selected['iou_same']),
                'quality_vs_iou_any': _correlation(selected['quality'], selected['iou_any']),
                'quality_vs_iou_same': _correlation(selected['quality'], selected['iou_same'])}
        result[class_name] = entry
    return result


class Capture:
    def __init__(self, head):
        self.head = head; self.record = None; self.calls = 0
        self.original = head.get_bboxes_single

    def __enter__(self):
        def wrapped(cls_scores, bbox_preds, dir_cls_preds, anchors, input_meta,
                    cfg=None, rescale=False, iou_scores=None):
            self.calls += 1
            actual_cfg = self.head.test_cfg if cfg is None else cfg
            result = self.original(cls_scores, bbox_preds, dir_cls_preds, anchors,
                                   input_meta, cfg, rescale, iou_scores=iou_scores)
            unchanged = tensor_digest(result)
            quality = None
            if getattr(self.head, 'use_iou_branch', False):
                side = getattr(self.head, '_iou_preds', None)
                if side is None or len(side) != len(cls_scores):
                    raise RuntimeError('IoU branch side-channel missing for audit')
                quality = [value[0].detach() for value in side]
            pre = decode_candidates(self.head, cls_scores, bbox_preds,
                                    dir_cls_preds, anchors, actual_cfg, quality)
            unlimited_cfg = copy.deepcopy(actual_cfg)
            unlimited_cfg['max_num'] = len(pre['boxes']) * self.head.num_classes + 1
            unlimited = self.original(cls_scores, bbox_preds, dir_cls_preds, anchors,
                                      input_meta, unlimited_cfg, rescale, iou_scores=iou_scores)
            if tensor_digest(result) != unchanged:
                raise AssertionError('diagnostic postprocessing mutated predictions')
            self.record = dict(sample_idx=str(input_meta.get('sample_idx')), pre=pre,
                               score_thr=float(actual_cfg.get('score_thr', 0.)))
            for key, output in (('post', result), ('after_nms', unlimited)):
                self.record[key] = dict(
                    boxes=output[0].tensor.detach().float().cpu().numpy(),
                    scores=output[1].detach().float().cpu().numpy(),
                    labels=output[2].detach().long().cpu().numpy())
            return result
        self.head.get_bboxes_single = wrapped
        return self

    def __exit__(self, *exc):
        self.head.get_bboxes_single = self.original


def decode_candidates(head, cls_scores, bbox_preds, dir_preds, anchors, cfg, quality=None):
    boxes_all, class_all, quality_all = [], [], []
    for level, (cls_score, bbox_pred, dir_pred, anchor) in enumerate(
            zip(cls_scores, bbox_preds, dir_preds, anchors)):
        scores = cls_score.permute(1, 2, 0).reshape(-1, head.num_classes).sigmoid()
        boxes = head.bbox_coder.decode(anchor, bbox_pred.permute(1, 2, 0).reshape(-1, head.box_code_size))
        k = cfg.get('nms_pre', -1)
        ids = torch_topk(scores, k)
        dir_score = dir_pred.permute(1, 2, 0).reshape(-1, 2).argmax(dim=1)[ids]
        boxes = boxes[ids].clone()
        direction = limit_period(boxes[:, 6] - head.dir_offset, head.dir_limit_offset, np.pi)
        boxes[:, 6] = direction + head.dir_offset + np.pi * dir_score.to(boxes.dtype)
        boxes_all.append(boxes.detach().float().cpu().numpy())
        class_all.append(scores[ids].detach().float().cpu().numpy())
        if quality is not None:
            value = quality[level]
            if value.ndim != 3 or value.shape[0] != head.num_anchors:
                raise ValueError('quality side-channel layout mismatch')
            value = value.permute(1, 2, 0).reshape(-1)[ids]
            quality_all.append(value.detach().float().cpu().numpy())
    return dict(boxes=np.concatenate(boxes_all), class_scores=np.concatenate(class_all),
                quality=np.concatenate(quality_all) if quality_all else None)


def torch_topk(scores, k):
    import torch
    ids = torch.arange(len(scores), device=scores.device)
    if k > 0 and len(scores) > k:
        ids = scores.max(1).values.topk(k).indices
    return ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True); parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--out-dir', required=True); parser.add_argument('--gpu-id', type=int, required=True)
    parser.add_argument('--shard-index', type=int, default=0); parser.add_argument('--num-shards', type=int, default=1)
    parser.add_argument('--limit', type=int, default=0); parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if visible not in ('3', '5', '6', '7'):
        parser.error('exactly one physical project GPU3/5/6/7 required')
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
    torch.cuda.set_device(args.gpu_id); torch.manual_seed(0); np.random.seed(0)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    out = Path(args.out_dir); out.mkdir(parents=False, exist_ok=False)
    started = time.monotonic()
    cfg = compat_cfg(Config.fromfile(args.config)); setup_multi_processes(cfg)
    cfg.model.pretrained, cfg.model.train_cfg = None, None
    cfg.data.val.test_mode = True
    dataset = build_dataset(cfg.data.val)
    if tuple(dataset.CLASSES) != CLASS_NAMES:
        raise AssertionError('class order changed')
    indices = select_indices(len(dataset), args.shard_index, args.num_shards, args.limit)
    if not indices: raise ValueError('empty shard')
    cfg.model.meta_info = dict(project_name=Path(args.config).stem, figures_path=str(out / 'figures'))
    (out / 'figures').mkdir()
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    checkpoint = load_checkpoint(model, args.checkpoint, map_location='cpu')
    state = checkpoint.get('state_dict', checkpoint)
    if state and all(key.startswith('module.') for key in state):
        state = {key[7:]: value for key, value in state.items()}
    actual = model.state_dict()
    missing, unexpected = sorted(set(actual) - set(state)), sorted(set(state) - set(actual))
    allowed = {'cross_attention.offset_bounds', 'cross_attention.z_refs', 'cross_attention._pos_enc'}
    if missing or set(unexpected) - allowed:
        raise AssertionError(f'unverified checkpoint mismatch {missing, unexpected}')
    if any(not torch.equal(actual[key].cpu(), state[key].cpu()) for key in actual):
        raise AssertionError('loaded model differs from checkpoint state')
    model.CLASSES = dataset.CLASSES
    model = MMDataParallel(model.cuda(args.gpu_id).eval(), device_ids=[args.gpu_id]).eval()
    head = model.module.pts_bbox_head
    if not head.use_iou_branch or head.iou_score_fusion:
        raise ValueError('unfused IoU branch required')
    before = tensor_digest(model.module.state_dict())
    loader = build_dataloader(torch.utils.data.Subset(dataset, indices), samples_per_gpu=1,
                              workers_per_gpu=args.workers, dist=False, shuffle=False, seed=0)
    frames = []
    arrays = {key: [] for key in ('label', 'score', 'quality', 'iou_any', 'iou_same',
                                  'gt_class_score', 'matched')}
    with Capture(head) as capture, open(out / 'frames.jsonl', 'w', buffering=1) as stream:
        for local, data in enumerate(loader):
            index = indices[local]; capture.record = None; capture.calls = 0
            with torch.no_grad():
                outputs = model(return_loss=False, rescale=True, **data)
            if len(outputs) != 1 or capture.calls != 1 or capture.record is None:
                raise AssertionError('requires one sample and one head call')
            ann = dataset.get_ann_info(index)
            gt_boxes = ann['gt_bboxes_3d'].tensor.detach().cpu().numpy()
            gt_labels = np.asarray(ann['gt_labels_3d'], dtype=np.int64)
            moderate = moderate_flags(dataset.data_infos[index]['annos'])
            if len(moderate) != len(gt_labels):
                raise AssertionError('moderate flags do not align with annotation order')
            valid = (gt_labels >= 0) & (gt_labels < len(CLASS_NAMES))
            gt_boxes, gt_labels, moderate = gt_boxes[valid], gt_labels[valid], moderate[valid]
            pre = capture.record['pre']
            pre_iou = candidate_iou(pre['boxes'], gt_boxes)
            pre_labels = pre['class_scores'].argmax(axis=1)
            pre_scores = pre['class_scores'].max(axis=1)
            stage_matches = {}
            full_pre_match = match_one_to_one(
                pre_iou, pre_scores, pre_labels, gt_labels, moderate,
                class_scores=pre['class_scores'], score_thr=capture.record['score_thr'])
            stage_matches['pre_nms'] = {key: value for key, value in full_pre_match.items()
                                        if key not in ('matched_gt', 'matched_pred')}
            for stage_name, boxes, scores, labels in (
                    ('after_nms', capture.record['after_nms']['boxes'],
                     capture.record['after_nms']['scores'], capture.record['after_nms']['labels']),
                    ('post_nms', capture.record['post']['boxes'],
                     capture.record['post']['scores'], capture.record['post']['labels'])):
                iou = candidate_iou(boxes, gt_boxes)
                match = match_one_to_one(iou, scores, labels, gt_labels, moderate)
                stage_matches[stage_name] = {key: value for key, value in match.items()
                                             if key not in ('matched_gt', 'matched_pred')}
            candidate = quality_arrays(pre_iou, pre['class_scores'], pre['quality'],
                                       full_pre_match['matched_pred'], gt_labels)
            for key in arrays:
                arrays[key].append(candidate[key])
            frame = dict(dataset_index=index, sample_idx=capture.record['sample_idx'],
                         valid_moderate_gt=int(moderate.sum()), matches=stage_matches,
                         pre_candidate_count=len(pre_scores))
            frames.append(frame); stream.write(json.dumps(frame, allow_nan=False) + '\n')
            if local == 0 or (local + 1) % 10 == 0:
                write_json(out / 'progress.json', dict(status='running', completed=len(frames),
                                                       expected=len(indices),
                                                       elapsed_seconds=time.monotonic() - started))
                print('[match-quality]', json.dumps(dict(completed=len(frames), expected=len(indices))), flush=True)
    after = tensor_digest(model.module.state_dict())
    if before != after:
        raise AssertionError('audit changed model state')
    packed = {key: np.concatenate(value) for key, value in arrays.items()}
    np.savez_compressed(out / 'candidate_quality.npz', **packed)
    report = dict(schema_version=1, status='complete', config=str(Path(args.config).resolve()),
                  checkpoint=str(Path(args.checkpoint).resolve()),
                  checkpoint_epoch=checkpoint.get('meta', {}).get('epoch'),
                  split='val', n_frames=len(frames), dataset_size=len(dataset),
                  shard_index=args.shard_index, num_shards=args.num_shards,
                  dataset_indices=indices, cuda_visible_devices=visible, gpu_id=args.gpu_id,
                  source_commit=os.environ.get('PRENMS_SOURCE_COMMIT'),
                  sources={str(Path(path).resolve()): sha256_file(path) for path in
                           (args.config, args.checkpoint, cfg.data.val.ann_file, __file__)},
                  scope='official one-to-one candidate-space matching plus score/quality correlation; not AP',
                  state_digest_before=before, state_digest_after=after,
                  elapsed_seconds=time.monotonic() - started, frames=frames,
                  aggregate_matches={stage: {key: int(sum(frame['matches'][stage][key]
                                                              for frame in frames))
                                             for key in ('valid_gt', 'tp', 'fn')}
                                     for stage in ('pre_nms', 'after_nms', 'post_nms')},
                  correlations=correlate_arrays(packed))
    write_json(out / 'report.json', report)
    write_json(out / 'progress.json', dict(status='complete', completed=len(frames), expected=len(indices)))
    print('[match-quality] COMPLETE', out / 'report.json', flush=True)


if __name__ == '__main__':
    main()
