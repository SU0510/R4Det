#!/usr/bin/env python3
"""Audit 3D candidate coverage before and after NMS.

This is a read-only, prediction-level diagnostic.  It mirrors the deployed
Anchor3DHead per-level ``nms_pre`` selection, then compares three candidate
sets against GT boxes:

  raw      : every decoded anchor before per-level nms_pre
  pre_nms  : candidates retained by nms_pre, before NMS
  post_nms : deployed final boxes after NMS

The report separates geometry-only coverage from argmax-class coverage.  GT
labels are used only for diagnosis; no score, threshold, or prediction is
changed.  It does not report AP and must not be used as a model result.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CLASS_NAMES = ('Pedestrian', 'Cyclist', 'Car', 'Truck')
STRICT_THRESHOLDS = {0: 0.25, 1: 0.25, 2: 0.50, 3: 0.50}
DEFAULT_THRESHOLDS = (0.25, 0.50)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def _stage_flags(iou, pred_labels, gt_labels, thresholds, strict_thresholds):
    """Return per-GT geometry and argmax-class coverage for one candidate set."""
    import torch

    n_pred, n_gt = iou.shape
    if n_gt == 0:
        empty = torch.empty(0, dtype=torch.float32)
        return dict(max_iou=empty, max_sem_iou=empty,
                    best_pred_label=torch.empty(0, dtype=torch.long),
                    best_pred_score=empty)
    if n_pred == 0:
        zeros = iou.new_zeros(n_gt)
        return dict(max_iou=zeros, max_sem_iou=zeros,
                    best_pred_label=torch.full((n_gt,), -1, dtype=torch.long),
                    best_pred_score=zeros)

    max_iou, best_idx = iou.max(dim=0)
    best_pred_label = pred_labels[best_idx]
    best_pred_score = torch.ones_like(max_iou)
    # ``pred_scores`` is not needed for the geometry argmax itself; the caller
    # replaces best_pred_score with the corresponding score vector below.
    max_sem = iou.new_zeros(n_gt)
    for gt_index in range(n_gt):
        same = pred_labels == gt_labels[gt_index]
        if same.any():
            max_sem[gt_index] = iou[same, gt_index].max()
    return dict(max_iou=max_iou, max_sem_iou=max_sem,
                best_pred_label=best_pred_label,
                best_pred_score=best_pred_score)


def summarize_iou_matrix(iou, pred_labels, pred_scores, gt_labels,
                         thresholds=DEFAULT_THRESHOLDS,
                         strict_thresholds=STRICT_THRESHOLDS):
    """Summarize one candidate set; kept tensor-only for unit testing."""
    import torch

    pred_labels = torch.as_tensor(pred_labels, dtype=torch.long)
    pred_scores = torch.as_tensor(pred_scores, dtype=torch.float32)
    gt_labels = torch.as_tensor(gt_labels, dtype=torch.long)
    iou = torch.as_tensor(iou, dtype=torch.float32)
    if iou.numel() == 0 and len(pred_labels) == 0:
        iou = torch.zeros((0, len(gt_labels)), dtype=torch.float32)
    if iou.ndim != 2 or iou.shape != (len(pred_labels), len(gt_labels)):
        raise ValueError('IoU matrix and label dimensions disagree')
    if pred_scores.shape != (len(pred_labels),):
        raise ValueError('pred_scores must have one value per candidate')

    if len(gt_labels):
        if len(pred_labels):
            max_iou, best = iou.max(dim=0)
            best_label = pred_labels[best]
            best_score = pred_scores[best]
        else:
            max_iou = torch.zeros(len(gt_labels))
            best_label = torch.full((len(gt_labels),), -1, dtype=torch.long)
            best_score = torch.zeros(len(gt_labels))
        max_sem = torch.zeros(len(gt_labels))
        for j, label in enumerate(gt_labels):
            same = pred_labels == label
            if same.any():
                max_sem[j] = iou[same, j].max()
    else:
        max_iou = torch.empty(0)
        max_sem = torch.empty(0)
        best_label = torch.empty(0, dtype=torch.long)
        best_score = torch.empty(0)

    def count(values, threshold, mask=None):
        if mask is None:
            mask = torch.ones(len(values), dtype=torch.bool)
        if not mask.any():
            return None
        return float((values[mask] >= threshold).float().mean())

    rows = []
    for j, label_tensor in enumerate(gt_labels):
        label = int(label_tensor)
        strict = float(strict_thresholds.get(label, 0.5))
        rows.append(dict(
            gt_index=j,
            label=label,
            max_iou=float(max_iou[j]),
            max_sem_iou=float(max_sem[j]),
            best_pred_label=int(best_label[j]),
            best_pred_score=float(best_score[j]),
            strict_threshold=strict,
            geometry_strict=bool(max_iou[j] >= strict),
            semantic_strict=bool(max_sem[j] >= strict),
        ))

    class_summary = {}
    for label, name in enumerate(CLASS_NAMES):
        mask = gt_labels == label
        if not mask.any():
            continue
        class_summary[name] = dict(
            count=int(mask.sum()),
            geometry={str(t): count(max_iou, t, mask) for t in thresholds},
            semantic={str(t): count(max_sem, t, mask) for t in thresholds},
            geometry_strict=count(max_iou, float(strict_thresholds.get(label, 0.5)), mask),
            semantic_strict=count(max_sem, float(strict_thresholds.get(label, 0.5)), mask),
        )

    return dict(
        count=int(len(gt_labels)),
        candidate_count=int(len(pred_labels)),
        gt_rows=rows,
        geometry_max_iou=[float(x) for x in max_iou],
        semantic_max_iou=[float(x) for x in max_sem],
        class_summary=class_summary,
    )


def pairwise_bottom_iou3d(prediction, target, chunk_size=2048):
    """Compute an NxM bottom-centre 3D IoU matrix on the current device."""
    import torch
    from mmcv.ops import box_iou_rotated

    prediction = torch.as_tensor(prediction, dtype=torch.float32)
    target = torch.as_tensor(target, dtype=torch.float32, device=prediction.device)
    if prediction.ndim != 2 or target.ndim != 2 or prediction.shape[1] < 7 or target.shape[1] < 7:
        raise ValueError('expected [N,7+] bottom-centre boxes')
    n, m = len(prediction), len(target)
    if not n or not m:
        return prediction.new_zeros((n, m))
    if chunk_size <= 0:
        raise ValueError('chunk_size must be positive')
    chunks = []
    for start in range(0, n, chunk_size):
        block = prediction[start:start + chunk_size]
        a = block[:, None, :7].expand(len(block), m, 7).reshape(-1, 7)
        b = target[None, :, :7].expand(len(block), m, 7).reshape(-1, 7)
        bev = box_iou_rotated(
            a[:, [0, 1, 3, 4, 6]].contiguous(),
            b[:, [0, 1, 3, 4, 6]].contiguous(),
            aligned=True, clockwise=True).reshape(len(block), m).clamp(0, 1)
        area_a = a[:, 3] * a[:, 4]
        area_b = b[:, 3] * b[:, 4]
        inter_area = bev.reshape(-1) * (area_a + area_b) / (1 + bev.reshape(-1))
        height = (torch.minimum(a[:, 2] + a[:, 5], b[:, 2] + b[:, 5]) -
                  torch.maximum(a[:, 2], b[:, 2])).clamp_min(0)
        inter = inter_area * height
        union = area_a * a[:, 5] + area_b * b[:, 5] - inter
        chunks.append((inter / union.clamp_min(torch.finfo(torch.float32).tiny)).reshape(len(block), m).clamp(0, 1))
    return torch.cat(chunks, dim=0)


def _decode_candidate_sets(head, cls_scores, bbox_preds, dir_preds, anchors, cfg):
    """Mirror Anchor3DHead.get_bboxes_single before calling NMS."""
    import torch

    raw_boxes, raw_scores, raw_labels = [], [], []
    pre_boxes, pre_scores, pre_labels = [], [], []
    per_level = []
    for level, (cls_score, bbox_pred, dir_pred, level_anchors) in enumerate(
            zip(cls_scores, bbox_preds, dir_preds, anchors)):
        cls_score = cls_score.permute(1, 2, 0).reshape(-1, head.num_classes)
        scores = cls_score.sigmoid() if head.use_sigmoid_cls else cls_score.softmax(-1)
        bbox_pred = bbox_pred.permute(1, 2, 0).reshape(-1, head.box_code_size)
        boxes = head.bbox_coder.decode(level_anchors, bbox_pred)
        labels = scores.argmax(dim=1)
        raw_boxes.append(boxes.detach().cpu())
        raw_scores.append(scores.max(dim=1).values.detach().cpu())
        raw_labels.append(labels.detach().cpu())
        n_total = len(scores)
        ids = torch.arange(n_total, device=scores.device)
        nms_pre = cfg.get('nms_pre', -1)
        if nms_pre > 0 and n_total > nms_pre:
            ids = scores.max(dim=1).values.topk(nms_pre).indices
        picked_boxes = boxes[ids]
        picked_scores = scores[ids]
        picked_labels = picked_scores.argmax(dim=1)
        pre_boxes.append(picked_boxes.detach().cpu())
        pre_scores.append(picked_scores.max(dim=1).values.detach().cpu())
        pre_labels.append(picked_labels.detach().cpu())
        per_level.append(dict(level=level, raw_count=n_total, pre_count=len(ids)))
    return dict(
        raw_boxes=torch.cat(raw_boxes) if raw_boxes else torch.empty((0, 7)),
        raw_scores=torch.cat(raw_scores) if raw_scores else torch.empty(0),
        raw_labels=torch.cat(raw_labels) if raw_labels else torch.empty(0, dtype=torch.long),
        pre_boxes=torch.cat(pre_boxes) if pre_boxes else torch.empty((0, 7)),
        pre_scores=torch.cat(pre_scores) if pre_scores else torch.empty(0),
        pre_labels=torch.cat(pre_labels) if pre_labels else torch.empty(0, dtype=torch.long),
        per_level=per_level,
    )


class Capture:
    def __init__(self, head):
        self.head = head
        self.record = None
        self._original = head.get_bboxes_single

    def __enter__(self):
        import torch
        head = self.head
        original = self._original

        def wrapped(cls_scores, bbox_preds, dir_cls_preds, mlvl_anchors,
                    input_meta, cfg=None, rescale=False, iou_scores=None):
            actual_cfg = head.test_cfg if cfg is None else cfg
            sets = _decode_candidate_sets(
                head, cls_scores, bbox_preds, dir_cls_preds, mlvl_anchors,
                actual_cfg)
            result = original(cls_scores, bbox_preds, dir_cls_preds,
                              mlvl_anchors, input_meta, cfg, rescale,
                              iou_scores=iou_scores)
            post_boxes, post_scores, post_labels = result[:3]
            self.record = dict(
                sample_idx=str(input_meta.get('sample_idx')),
                raw=sets,
                post_boxes=post_boxes.tensor.detach().float().cpu(),
                post_scores=post_scores.detach().float().cpu(),
                post_labels=post_labels.detach().long().cpu(),
            )
            return result

        head.get_bboxes_single = wrapped
        return self

    def __exit__(self, *exc):
        self.head.get_bboxes_single = self._original
        return False


def _stage_report(stage, candidate, gt_boxes, gt_labels, device, thresholds):
    import torch
    boxes = candidate['boxes']
    scores = candidate['scores']
    labels = candidate['labels']
    gt_boxes_device = gt_boxes.to(device=device, dtype=torch.float32)
    iou = pairwise_bottom_iou3d(boxes.to(device), gt_boxes_device).cpu()
    return summarize_iou_matrix(iou, labels, scores, gt_labels, thresholds)


def analyze_frame(record, gt_boxes, gt_labels, device, thresholds):
    import torch
    gt_boxes = torch.as_tensor(gt_boxes, dtype=torch.float32)
    gt_labels = torch.as_tensor(gt_labels, dtype=torch.long)
    stages = {
        'raw': dict(boxes=record['raw']['raw_boxes'], scores=record['raw']['raw_scores'],
                    labels=record['raw']['raw_labels']),
        'pre_nms': dict(boxes=record['raw']['pre_boxes'], scores=record['raw']['pre_scores'],
                        labels=record['raw']['pre_labels']),
        'post_nms': dict(boxes=record['post_boxes'], scores=record['post_scores'],
                         labels=record['post_labels']),
    }
    reports = {name: _stage_report(name, value, gt_boxes, gt_labels, device, thresholds)
               for name, value in stages.items()}
    rows = []
    for index, gt in enumerate(gt_labels):
        row = dict(gt_index=index, label=int(gt),
                   range_m=float(torch.linalg.vector_norm(gt_boxes[index, :2])))
        for name, report in reports.items():
            g = report['gt_rows'][index]
            for key in ('max_iou', 'max_sem_iou', 'best_pred_label',
                        'best_pred_score', 'strict_threshold',
                        'geometry_strict', 'semantic_strict'):
                row[f'{name}_{key}'] = g[key]
        rows.append(row)
    return dict(sample_idx=record['sample_idx'],
                candidate_counts=dict(raw=len(stages['raw']['boxes']),
                                      pre_nms=len(stages['pre_nms']['boxes']),
                                      post_nms=len(stages['post_nms']['boxes'])),
                per_level=record['raw']['per_level'], stages=reports,
                gt_rows=rows)


def aggregate(frame_reports):
    rows = [row for report in frame_reports for row in report['gt_rows']]
    out = dict(gt_count=len(rows), by_class={}, all={})
    for label, name in enumerate(CLASS_NAMES):
        subset = [r for r in rows if r['label'] == label]
        if not subset:
            continue
        out['by_class'][name] = dict(count=len(subset))
        for stage in ('raw', 'pre_nms', 'post_nms'):
            for kind in ('geometry', 'semantic'):
                values = [r[f'{stage}_{kind}_strict'] for r in subset]
                out['by_class'][name][f'{stage}_{kind}_strict_recall'] = sum(values) / len(values)
            out['by_class'][name][f'{stage}_mean_max_iou'] = sum(
                r[f'{stage}_max_iou'] for r in subset) / len(subset)
    for stage in ('raw', 'pre_nms', 'post_nms'):
        out['all'][f'{stage}_geometry_strict_recall'] = sum(
            r[f'{stage}_geometry_strict'] for r in rows) / len(rows) if rows else 0.0
        out['all'][f'{stage}_semantic_strict_recall'] = sum(
            r[f'{stage}_semantic_strict'] for r in rows) / len(rows) if rows else 0.0
    out['all']['raw_to_pre_geometry_strict_loss'] = sum(
        r['raw_geometry_strict'] and not r['pre_nms_geometry_strict'] for r in rows)
    out['all']['pre_to_post_geometry_strict_loss'] = sum(
        r['pre_nms_geometry_strict'] and not r['post_nms_geometry_strict'] for r in rows)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--gpu-id', type=int, default=0)
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--thresholds', type=float, nargs='+', default=list(DEFAULT_THRESHOLDS))
    args = parser.parse_args()
    if args.limit < 0 or args.workers < 0:
        parser.error('limit/workers must be nonnegative')
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if visible not in ('5', '6', '7'):
        parser.error('set CUDA_VISIBLE_DEVICES to exactly one of 5,6,7')

    import numpy as np
    import torch
    import training_old_version
    training_old_version.use_old_version()
    import mmcv
    from mmcv import Config
    from mmcv.parallel import MMDataParallel
    from mmcv.runner import load_checkpoint
    from mmdet3d.datasets import build_dataset, build_dataloader
    from mmdet3d.models import build_model
    try:
        from mmdet.utils import compat_cfg, setup_multi_processes
    except ImportError:
        from mmdet3d.utils import compat_cfg, setup_multi_processes

    torch.cuda.set_device(args.gpu_id)
    torch.manual_seed(0)
    np.random.seed(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=False, exist_ok=False)
    cfg = compat_cfg(Config.fromfile(args.config))
    setup_multi_processes(cfg)
    cfg.model.pretrained, cfg.model.train_cfg = None, None
    cfg.data.val.test_mode = True
    dataset = build_dataset(cfg.data.val)
    if args.limit:
        dataset.data_infos = dataset.data_infos[:args.limit]
    cfg.model.meta_info = dict(project_name=Path(args.config).stem,
                               figures_path=str(out_dir / 'figures'))
    (out_dir / 'figures').mkdir()
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    checkpoint = load_checkpoint(model, args.checkpoint, map_location='cpu')
    model.CLASSES = dataset.CLASSES
    model.eval()
    model = MMDataParallel(model, device_ids=[args.gpu_id]).cuda(args.gpu_id).eval()
    head = model.module.pts_bbox_head
    if head.iou_score_fusion or not head.use_sigmoid_cls:
        raise ValueError('audit currently requires original sigmoid scores without quality fusion')
    loader = build_dataloader(dataset, samples_per_gpu=1, workers_per_gpu=args.workers,
                              dist=False, shuffle=False, seed=0)
    reports = []
    with Capture(head) as capture:
        for index, data in enumerate(loader):
            with torch.no_grad():
                outputs = model(return_loss=False, rescale=True, **data)
            if len(outputs) != 1 or capture.record is None:
                raise AssertionError('audit requires batch size one and one head call')
            ann = dataset.get_ann_info(index)
            gt_boxes = ann['gt_bboxes_3d'].tensor.detach().cpu()
            gt_labels = ann['gt_labels_3d']
            reports.append(analyze_frame(capture.record, gt_boxes, gt_labels,
                                         torch.device(f'cuda:{args.gpu_id}'), args.thresholds))
            if (index + 1) % 100 == 0:
                print(f'[pre-nms] {index + 1}/{len(dataset)}', flush=True)
    report = dict(
        status='complete', config=str(Path(args.config).resolve()),
        checkpoint=str(Path(args.checkpoint).resolve()),
        split='val', n_frames=len(reports), cuda_visible_devices=visible,
        gpu_id=args.gpu_id, thresholds=args.thresholds,
        strict_thresholds=STRICT_THRESHOLDS, classes=list(CLASS_NAMES),
        checkpoint_epoch=checkpoint.get('meta', {}).get('epoch') if checkpoint else None,
        sources={str(Path(p).resolve()): sha256_file(p) for p in (
            args.config, args.checkpoint, cfg.data.val.ann_file, __file__)},
        aggregate=aggregate(reports), frames=reports,
    )
    (out_dir / 'report.json').write_text(json.dumps(report, indent=2, sort_keys=True))
    print('[pre-nms] wrote', out_dir / 'report.json')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
