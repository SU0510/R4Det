#!/usr/bin/env python3
"""Collect train/val candidate-local RSSM or GRU geometry-probe rows."""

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

from tools.audit_pre_nms_match_quality import moderate_flags  # noqa: E402
from tools.audit_pre_nms_recall import (  # noqa: E402
    CLASS_NAMES, sha256_file, tensor_digest, write_json)
from mmdet3d.models.dense_heads.iou3d_quality import (  # noqa: E402
    aligned_bottom_iou3d, finite_bottom_box_mask)


ARRAY_KEYS = (
    'split', 'dataset_index', 'gt_index', 'label', 'moderate', 'range_m',
    'raw_box', 'anchor_box', 'gt_box', 'class_score', 'base_iou',
    'anchor_id', 'cell_row', 'cell_col',
    'base_feat', 'rssm_h', 'rssm_z', 'innovation',
    'rssm_h_shift', 'rssm_z_shift', 'gru_prev',
)
STATE_PREFIX = 'rssm_'


def _index_select_rows(matrix, ids):
    if len(ids) == 0:
        return matrix.new_empty((0, matrix.shape[1]))
    return matrix[ids]


def _chunked_aligned_iou(boxes, gt_box, chunk_size=4096):
    import torch
    values = []
    target = gt_box[None, :7].expand(chunk_size, -1)
    for start in range(0, len(boxes), chunk_size):
        part = boxes[start:start + chunk_size, :7]
        target_part = target[:len(part)]
        values.append(aligned_bottom_iou3d(part.contiguous(), target_part))
    return torch.cat(values) if values else boxes.new_empty(0)


def _candidate_class_slots(head):
    import torch
    mapping = getattr(head, 'anchor_class_mapping', None)
    if mapping is None:
        raise ValueError('candidate probe requires anchor_class_mapping')
    num_rot = len(head.anchor_generator.rotations)
    if len(mapping) * num_rot != head.num_anchors:
        raise ValueError('anchor class mapping does not match num_anchors')
    return torch.tensor(
        [int(mapping[a // num_rot]) for a in range(head.num_anchors)],
        dtype=torch.long)


def _sample_map(feature, anchor_ids, num_anchors, height, width):
    if feature is None:
        return None
    if feature.dim() != 4 or feature.shape[0] != 1:
        raise ValueError('local source must be [1,C,H,W]')
    if tuple(feature.shape[-2:]) != (height, width):
        if tuple(feature.shape[-2:]) == (width, height):
            feature = feature.transpose(-2, -1)
        else:
            raise ValueError(
                'local source spatial mismatch: {} vs {}x{}'.format(
                    tuple(feature.shape[-2:]), height, width))
    cells = anchor_ids // num_anchors
    rows = cells // width
    cols = cells % width
    return feature[0, :, rows, cols].transpose(0, 1).detach().float().cpu()


def _capture_rows(state, cls_scores, bbox_preds, dir_preds, anchors,
                  input_meta, per_gt):
    import torch
    from mmdet3d.core import limit_period

    if len(cls_scores) != 1 or len(bbox_preds) != 1 or len(anchors) != 1:
        raise ValueError('candidate probe currently requires one feature level')
    head = state['head']
    cls = cls_scores[0].detach()
    reg = bbox_preds[0].detach()
    direction = None if dir_preds[0] is None else dir_preds[0].detach()
    anchor = anchors[0].detach().float()
    scores = cls.permute(1, 2, 0).reshape(-1, head.num_classes).sigmoid()
    offsets = reg.permute(1, 2, 0).reshape(-1, head.box_code_size)
    boxes = head.bbox_coder.decode(anchor, offsets)
    if direction is not None:
        dir_score = direction.permute(1, 2, 0).reshape(-1, 2).argmax(1)
        direction_part = limit_period(
            boxes[:, 6] - head.dir_offset, head.dir_limit_offset, np.pi)
        boxes[:, 6] = (
            direction_part + head.dir_offset + np.pi * dir_score.to(boxes.dtype))
    valid_box = finite_bottom_box_mask(boxes)

    gt_boxes = input_meta['gt_bboxes_3d'].tensor.detach().float()
    gt_labels = input_meta['gt_labels_3d'].detach().long()
    if len(gt_boxes) != len(gt_labels):
        raise ValueError('GT box/label count mismatch')

    height, width = cls.shape[-2:]
    if anchor.shape[0] != height * width * head.num_anchors:
        raise ValueError('anchor layout does not match head feature map')
    slot_class = _candidate_class_slots(head).to(scores.device)
    classes = slot_class.repeat(height * width)
    local_mask = (
        (torch.abs(anchor[:, 0, None] - gt_boxes[None, :, 0]) <= 12.0) &
        (torch.abs(anchor[:, 1, None] - gt_boxes[None, :, 1]) <= 12.0) &
        (torch.abs(anchor[:, 2, None] - gt_boxes[None, :, 2]) <= 4.0))
    class_mask = classes[:, None] == gt_labels[None, :]
    valid_mask = valid_box[:, None] & class_mask & local_mask

    selected_ids = []
    selected_gts = []
    selected_iou = []
    for gt_index, label in enumerate(gt_labels.tolist()):
        ids = torch.nonzero(valid_mask[:, gt_index], as_tuple=False).squeeze(1)
        if len(ids) == 0:
            continue
        iou = _chunked_aligned_iou(
            boxes[ids], gt_boxes[gt_index].to(boxes.device))
        keep_local = iou >= 0.02
        if not keep_local.any():
            continue
        ids = ids[keep_local]
        iou = iou[keep_local]
        take = min(per_gt, len(ids))
        top = iou.topk(take, largest=True, sorted=True).indices
        selected_ids.append(ids[top])
        selected_gts.append(torch.full_like(ids[top], gt_index))
        selected_iou.append(iou[top])
    if not selected_ids:
        return None

    ids = torch.cat(selected_ids)
    gt_indices = torch.cat(selected_gts)
    base_iou = torch.cat(selected_iou)
    raw_boxes = boxes[ids]
    anchor_boxes = anchor[ids]
    gt_boxes = gt_boxes[gt_indices]
    labels = gt_labels[gt_indices]
    class_scores = scores[ids, labels]

    def feature(name):
        value = state.get(name)
        if value is None:
            return None
        return _sample_map(
            value, ids, head.num_anchors, height, width)

    base_feat = feature('pre_feat')
    rssm_h = feature('rssm_h')
    rssm_z = feature('rssm_z')
    innovation = feature('innovation')
    rssm_h_shift = feature('rssm_h_shift')
    rssm_z_shift = feature('rssm_z_shift')
    gru_prev = feature('gru_prev')
    if base_feat is None:
        raise RuntimeError('pre-temporal candidate feature is missing')
    if state['arm'] == 'RSSM' and any(value is None for value in (
            rssm_h, rssm_z, innovation, rssm_h_shift, rssm_z_shift)):
        raise RuntimeError('RSSM candidate state is incomplete')
    if state['arm'] == 'GRU' and gru_prev is None:
        # No valid recurrent state for this frame. Drop the frame from the
        # paired P0/P2 probe rather than padding a fake zero state.
        return None
    return dict(
        gt_index=gt_indices.cpu().numpy().astype(np.int64),
        label=labels.cpu().numpy().astype(np.int64),
        range_m=torch.linalg.vector_norm(gt_boxes[:, :2], dim=1).cpu().numpy(),
        raw_box=raw_boxes.cpu().numpy().astype(np.float32),
        anchor_box=anchor_boxes.cpu().numpy().astype(np.float32),
        gt_box=gt_boxes.cpu().numpy().astype(np.float32),
        class_score=class_scores.cpu().numpy().astype(np.float32),
        base_iou=base_iou.cpu().numpy().astype(np.float32),
        anchor_id=ids.cpu().numpy().astype(np.int64),
        cell_row=(ids // head.num_anchors // width).cpu().numpy().astype(np.int32),
        cell_col=(ids // head.num_anchors % width).cpu().numpy().astype(np.int32),
        base_feat=None if base_feat is None else base_feat.numpy().astype(np.float16),
        rssm_h=None if rssm_h is None else rssm_h.numpy().astype(np.float16),
        rssm_z=None if rssm_z is None else rssm_z.numpy().astype(np.float16),
        innovation=None if innovation is None else innovation.numpy().astype(np.float16),
        rssm_h_shift=None if rssm_h_shift is None else rssm_h_shift.numpy().astype(np.float16),
        rssm_z_shift=None if rssm_z_shift is None else rssm_z_shift.numpy().astype(np.float16),
        gru_prev=None if gru_prev is None else gru_prev.numpy().astype(np.float16),
    )


def _empty_arrays():
    return {key: [] for key in ARRAY_KEYS}


def _append_rows(accumulator, split, dataset_index, moderate, rows):
    import torch
    if rows is None:
        return 0
    count = len(rows['label'])
    if count == 0:
        return 0
    gt_flags = np.asarray(moderate, dtype=bool)[rows['gt_index']]
    accumulator['split'].append(np.full(count, split, dtype=np.uint8))
    accumulator['dataset_index'].append(
        np.full(count, dataset_index, dtype=np.int64))
    for key in ARRAY_KEYS:
        if key in ('split', 'dataset_index', 'moderate'):
            continue
        value = rows.get(key)
        if value is None:
            accumulator[key].append(None)
        else:
            accumulator[key].append(value)
    accumulator['moderate'].append(gt_flags)
    return count


def _pack(accumulator):
    packed = {}
    for key in ARRAY_KEYS:
        values = accumulator[key]
        present = [value for value in values if value is not None]
        if key in ('base_feat', 'rssm_h', 'rssm_z', 'innovation',
                   'rssm_h_shift', 'rssm_z_shift', 'gru_prev'):
            packed[key] = (np.concatenate(present, axis=0) if present
                           else np.zeros((0, 0), dtype=np.float16))
        else:
            packed[key] = (np.concatenate(present, axis=0) if present
                           else np.zeros((0,), dtype=np.float32))
    return packed


def _build_dataset(cfg, split):
    from mmdet3d.datasets import build_dataset
    if split == 'val':
        cfg.data.val.test_mode = True
        dataset = build_dataset(cfg.data.val)
        return dataset, len(dataset)
    dataset_cfg = cfg.data.train.dataset
    dataset_cfg.test_mode = True
    dataset_cfg.pipeline = copy.deepcopy(cfg.data.val.pipeline)
    dataset = build_dataset(dataset_cfg)
    return dataset, len(dataset)


def _select_indices(dataset_size, split, fit_frames, shard_index, num_shards):
    if split == 'val':
        indices = list(range(dataset_size))
    else:
        if fit_frames <= 0 or fit_frames > dataset_size:
            raise ValueError('fit-frames must be in [1, dataset_size]')
        indices = np.linspace(
            0, dataset_size - 1, fit_frames, dtype=np.int64).tolist()
        if len(set(indices)) != len(indices):
            raise ValueError('fit frame selection contains duplicates')
    return indices[shard_index::num_shards]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', choices=('RSSM', 'GRU'), required=True)
    parser.add_argument('--split', choices=('train', 'val'), required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--gpu-id', type=int, required=True)
    parser.add_argument('--shard-index', type=int, default=0)
    parser.add_argument('--num-shards', type=int, default=1)
    parser.add_argument('--fit-frames', type=int, default=1000)
    parser.add_argument('--per-gt', type=int, default=16)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    if args.per_gt <= 0 or args.workers < 0:
        parser.error('per-gt > 0 and workers >= 0 required')
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if visible not in ('3', '5', '6', '7'):
        parser.error('exactly one physical project GPU3/5/6/7 required')

    import torch
    import training_old_version
    training_old_version.use_old_version()
    from mmcv import Config
    from mmcv.parallel import MMDataParallel
    from mmcv.runner import load_checkpoint
    from mmdet3d.datasets import build_dataloader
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
    out = Path(args.out_dir)
    out.mkdir(parents=False, exist_ok=False)
    started = time.monotonic()
    cfg = compat_cfg(Config.fromfile(args.config))
    setup_multi_processes(cfg)
    cfg.model.pretrained = None
    cfg.model.train_cfg = None
    dataset, dataset_size = _build_dataset(cfg, args.split)
    if tuple(dataset.CLASSES) != CLASS_NAMES:
        raise AssertionError('class order changed')
    indices = _select_indices(
        dataset_size, args.split, args.fit_frames,
        args.shard_index, args.num_shards)
    if not indices:
        raise ValueError('empty shard')
    cfg.model.meta_info = dict(
        project_name=Path(args.config).stem,
        figures_path=str(out / 'figures'))
    (out / 'figures').mkdir()
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    checkpoint = load_checkpoint(model, args.checkpoint, map_location='cpu')
    state_dict = checkpoint.get('state_dict', checkpoint)
    if state_dict and all(key.startswith('module.') for key in state_dict):
        state_dict = {key[7:]: value for key, value in state_dict.items()}
    actual = model.state_dict()
    missing = sorted(set(actual) - set(state_dict))
    unexpected = sorted(set(state_dict) - set(actual))
    allowed = {'cross_attention.offset_bounds', 'cross_attention.z_refs',
               'cross_attention._pos_enc'}
    if missing or set(unexpected) - allowed:
        raise AssertionError('checkpoint mismatch {} {}'.format(
            missing, unexpected))
    if any(not torch.equal(actual[key].cpu(), state_dict[key].cpu())
           for key in actual):
        raise AssertionError('loaded model differs from checkpoint state')
    model.CLASSES = dataset.CLASSES
    model = MMDataParallel(
        model.cuda(args.gpu_id).eval(), device_ids=[args.gpu_id]).eval()
    module = model.module
    fusion = module.temporal_fusion
    head = module.pts_bbox_head
    if fusion is None or head.__class__.__name__ != 'Anchor3DHead':
        raise ValueError('candidate probe requires temporal fusion + Anchor3DHead')
    if args.arm == 'RSSM' and not hasattr(fusion, 'prior_mu'):
        raise ValueError('RSSM arm requires prior_mu')
    if args.arm == 'GRU' and not hasattr(fusion, 'prev_feat'):
        raise ValueError('GRU arm requires prev_feat')

    capture = dict(
        enabled=True, capture_current=False, head=head, state=None,
        arm=args.arm)
    original_extract = module.extract_feat
    original_tf = fusion.forward
    original_bboxes = head.get_bboxes_single

    def extract_probe(*call_args, **call_kwargs):
        feat_or_dict = call_kwargs.get('feat_or_dict', 0)
        if len(call_args) >= 6:
            feat_or_dict = call_args[5]
        capture['capture_current'] = bool(feat_or_dict == 1)
        try:
            result = original_extract(*call_args, **call_kwargs)
        finally:
            capture['capture_current'] = False
        return result

    def fusion_probe(feat, *call_args, **call_kwargs):
        prev = getattr(fusion, 'prev_feat', None)
        result = original_tf(feat, *call_args, **call_kwargs)
        if capture['enabled'] and capture['capture_current']:
            capture['pre_feat'] = feat.detach()
            capture['gru_prev'] = None if prev is None else prev.detach()
            if args.arm == 'RSSM':
                h_t, z_t = result[3], result[4]
                with torch.no_grad():
                    innovation = fusion.encoder(feat.detach()) - fusion.prior_mu(h_t)
                capture['rssm_h'] = h_t.detach()
                capture['rssm_z'] = z_t.detach()
                capture['innovation'] = innovation.detach()
                capture['rssm_h_shift'] = torch.roll(
                    h_t.detach(), shifts=(h_t.shape[-2] // 2, h_t.shape[-1] // 2),
                    dims=(-2, -1))
                capture['rssm_z_shift'] = torch.roll(
                    z_t.detach(), shifts=(z_t.shape[-2] // 2, z_t.shape[-1] // 2),
                    dims=(-2, -1))
            else:
                capture['gru_prev'] = None if prev is None else prev.detach()
        return result

    def bboxes_probe(*call_args, **call_kwargs):
        result = original_bboxes(*call_args, **call_kwargs)
        if capture['enabled']:
            cls_scores, bbox_preds, dir_preds, anchors, input_meta = call_args[:5]
            capture['state'] = _capture_rows(
                capture, cls_scores, bbox_preds, dir_preds, anchors,
                input_meta, args.per_gt)
        return result

    module.extract_feat = extract_probe
    fusion.forward = fusion_probe
    head.get_bboxes_single = bboxes_probe
    before = tensor_digest(module.state_dict())
    loader = build_dataloader(
        torch.utils.data.Subset(dataset, indices), samples_per_gpu=1,
        workers_per_gpu=args.workers, dist=False, shuffle=False, seed=0)
    accumulator = _empty_arrays()
    parity_checks = 0
    candidate_rows = 0
    frame_rows = []
    for local_index, data in enumerate(loader):
        dataset_index = indices[local_index]
        capture['state'] = None
        with torch.no_grad():
            outputs = model(return_loss=False, rescale=True, **data)
        if capture['state'] is None:
            capture['state'] = dict(
                label=np.zeros(0, dtype=np.int64), gt_index=np.zeros(0, dtype=np.int64))
        if local_index == 0:
            reference_hash = tensor_digest(outputs)
            capture['enabled'] = False
            fusion.reset_state()
            with torch.random.fork_rng(devices=[args.gpu_id]), torch.no_grad():
                reference = model(
                    return_loss=False, rescale=True, **copy.deepcopy(data))
            if tensor_digest(reference) != reference_hash:
                raise AssertionError('probe wrapper changed deployed output')
            parity_checks += 1
            capture['enabled'] = True
            fusion.reset_state()
        ann = dataset.get_ann_info(dataset_index)
        labels = np.asarray(ann['gt_labels_3d'], dtype=np.int64)
        valid = (labels >= 0) & (labels < len(CLASS_NAMES))
        flags = moderate_flags(dataset.data_infos[dataset_index]['annos'])[valid]
        count = _append_rows(
            accumulator, 0 if args.split == 'train' else 1,
            dataset_index, flags, capture['state'])
        candidate_rows += count
        frame_rows.append(dict(dataset_index=dataset_index, candidates=count))
        if local_index == 0 or (local_index + 1) % 10 == 0:
            progress = dict(
                status='running', completed=len(frame_rows), expected=len(indices),
                candidate_rows=candidate_rows,
                elapsed_seconds=time.monotonic() - started,
                parity_checks=parity_checks)
            write_json(out / 'progress.json', progress)
            print('[candidate-probe]', json.dumps(progress), flush=True)
    after = tensor_digest(module.state_dict())
    if before != after:
        raise AssertionError('candidate probe changed model state')
    merged = _pack(accumulator)
    np.savez_compressed(out / 'rows.npz', **merged)
    report = dict(
        schema_version=1, status='complete', arm=args.arm, split=args.split,
        config=str(Path(args.config).resolve()),
        checkpoint=str(Path(args.checkpoint).resolve()),
        checkpoint_epoch=checkpoint.get('meta', {}).get('epoch'),
        dataset_size=dataset_size, fit_frames=args.fit_frames,
        shard_index=args.shard_index, num_shards=args.num_shards,
        dataset_indices=indices, n_frames=len(frame_rows),
        per_gt=args.per_gt, candidate_rows=candidate_rows,
        cuda_visible_devices=visible, gpu_id=args.gpu_id,
        state_digest_before=before, state_digest_after=after,
        parity_checks=parity_checks,
        elapsed_seconds=time.monotonic() - started,
        frames=frame_rows,
        sources={str(Path(path).resolve()): sha256_file(path) for path in
                 (args.config, args.checkpoint, __file__)},
    )
    write_json(out / 'report.json', report)
    write_json(out / 'progress.json', dict(
        status='complete', completed=len(frame_rows), expected=len(indices),
        candidate_rows=candidate_rows))
    print('[candidate-probe] COMPLETE', out / 'report.json', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
