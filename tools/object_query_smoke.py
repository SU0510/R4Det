#!/usr/bin/env python3
"""Two-batch smoke for the real ObjectQueryR4Det train path.

Fixed scope: train-split pairs [(0,64),(64,128)], B=2, one forward/backward
per batch, no optimizer step, no full AP, no benchmark. Index 64 appears in
both fixed pairs for engineering coverage only. Without ``--execute`` this
script only records a static safety preflight and never imports torch.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

INDICES = (0, 64, 128)
BATCHES = ((0, 64), (64, 128))
ALLOWED_GPUS = (5, 6, 7)
ALLOCATOR_FRACTION = 0.30
RESERVE_MIB = 2048
DEFAULT_CONFIG = 'me_rssm/configs/TJ4D-R4Det_object_query_rssm.py'
DEFAULT_OUT = '/data/lurui/work_dirs/object_query_architecture_v1_20261104'


def _gpu_snapshot(gpu):
    query = 'memory.total,memory.used,memory.free,utilization.gpu'
    text = subprocess.check_output(
        ['nvidia-smi', '--id={}'.format(gpu), '--query-gpu=' + query,
         '--format=csv,noheader,nounits'], text=True, stderr=subprocess.STDOUT)
    total, used, free, util = [int(item.strip()) for item in text.split(',')]
    return dict(physical_gpu=gpu, total_mib=total, used_mib=used,
                free_mib=free, utilization_percent=util)


def _snapshot_epoch(gpu):
    return {'at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            'gpu': _gpu_snapshot(gpu)}


def _safety_gate(gpu):
    if gpu not in ALLOWED_GPUS:
        raise RuntimeError('only physical GPUs 5/6/7 are permitted')
    before = _snapshot_epoch(gpu)
    gpu_state = before['gpu']
    allocator_budget = int(gpu_state['total_mib'] * ALLOCATOR_FRACTION)
    required_free = allocator_budget + RESERVE_MIB
    reasons = []
    if gpu_state['utilization_percent'] > 5:
        reasons.append('GPU utilization {}% > 5%'.format(
            gpu_state['utilization_percent']))
    if gpu_state['free_mib'] < required_free:
        reasons.append('free {} MiB < budget {} + reserve {} MiB'.format(
            gpu_state['free_mib'], allocator_budget, RESERVE_MIB))
    return before, dict(
        allocator_fraction=ALLOCATOR_FRACTION,
        allocator_budget_mib=allocator_budget,
        reserve_mib=RESERVE_MIB,
        required_free_mib=required_free,
        passed=not reasons, reasons=reasons,
        cuda_visible_devices=str(gpu), logical_device='cuda:0')


def _write(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True))
    return str(path)


def _unwrap(value):
    """Unwrap only mmcv DataContainer; leave tensors/ndarrays untouched."""
    from mmcv.parallel import DataContainer
    while isinstance(value, DataContainer):
        value = value.data
    return value


def _extract_batch(batch):
    img = _unwrap(batch['img'])
    if isinstance(img, (list, tuple)):
        if len(img) != 1:
            raise ValueError('scattered img wrapper is ambiguous')
        img = img[0]
    points = _unwrap(batch['points'])
    img_metas = _unwrap(batch['img_metas'])
    gt_boxes = _unwrap(batch['gt_bboxes_3d'])
    gt_labels = _unwrap(batch['gt_labels_3d'])
    return img, points, img_metas, gt_boxes, gt_labels


def _checkpoint_state(path):
    import torch
    payload = torch.load(path, map_location='cpu')
    if isinstance(payload, dict) and 'state_dict' in payload:
        payload = payload['state_dict']
    if not isinstance(payload, dict):
        raise TypeError('checkpoint has no state_dict mapping')
    state = {}
    for raw_key, value in payload.items():
        key = str(raw_key)
        while key.startswith('module.'):
            key = key[len('module.'):]
        state[key] = value
    return state


def _verify_frontend_load(model, checkpoint):
    import torch
    report = dict(getattr(model, 'frontend_load_report', {}) or {})
    loaded = list(report.get('loaded', []))
    skipped = list(report.get('skipped', []))
    if not loaded:
        raise RuntimeError('frontend checkpoint load report is empty')
    forbidden_loaded = [key for key in loaded if (
        key.startswith('pts_bbox_head.') or key.startswith('temporal_fusion.')
        or 'rssm' in key.lower() or 'box_query_reader' in key.lower())]
    if forbidden_loaded:
        raise RuntimeError('legacy head/RSSM tensors were loaded: {}'.format(
            forbidden_loaded[:8]))
    source = _checkpoint_state(checkpoint)
    target = model.state_dict()
    mismatches = []
    for key in loaded:
        if key not in source or key not in target:
            mismatches.append(key)
        elif not torch.equal(target[key].detach().cpu(), source[key].cpu()):
            mismatches.append(key)
    if mismatches:
        raise RuntimeError('frontend tensors differ after init/load: {}'.format(
            mismatches[:8]))
    return dict(
        checkpoint=str(checkpoint), loaded_count=len(loaded),
        skipped_count=len(skipped), verified_shared_tensors=len(loaded),
        mismatches=mismatches,
        loaded_examples=loaded[:8], skipped_examples=skipped[:8],
        legacy_head_or_rssm_loaded=forbidden_loaded)


def _grad_report(model):
    def group():
        return dict(total=0, trainable=0, with_grad=0, nonzero=0,
                    finite=True, norm=0.0)

    groups = {name: group() for name in (
        'query', 'state', 'aggregation', 'camera', 'radar', 'fusion',
        'depth', 'frontend_other')}
    import torch
    for name, parameter in model.named_parameters():
        lower = name.lower()
        if name.startswith('pts_bbox_head.state_module.'):
            key = 'state'
        elif name.startswith('pts_bbox_head.aggregation.'):
            key = 'aggregation'
        elif name.startswith('pts_bbox_head.'):
            key = 'query'
        elif 'depth_net' in lower:
            key = 'depth'
        elif any(token in lower for token in (
                'img_backbone', 'img_neck', 'img_view_transformer', 'camera')):
            key = 'camera'
        elif any(token in lower for token in (
                'rcfusion', 'cross_attention', 'paintbevfusion',
                'adaptive_collapse_conv', 'backward_projection', 'fusion')):
            key = 'fusion'
        elif any(token in lower for token in (
                'pts_voxel_encoder', 'pts_middle_encoder', 'pts_backbone',
                'pts_neck', 'radar', 'pillar')):
            key = 'radar'
        else:
            key = 'frontend_other'
        item = groups[key]
        item['total'] += 1
        if not parameter.requires_grad:
            continue
        item['trainable'] += 1
        if parameter.grad is None:
            continue
        item['with_grad'] += 1
        finite = bool(torch.isfinite(parameter.grad).all())
        item['finite'] = item['finite'] and finite
        norm = float(parameter.grad.norm())
        item['norm'] += norm
        if norm > 0:
            item['nonzero'] += 1
    return groups


def _native_output(head, prediction, img_metas):
    from mmdet3d.core import bbox3d2result
    bbox_list = head.get_bboxes(prediction, img_metas, rescale=False)
    results = [{'pts_bbox': bbox3d2result(boxes, scores, labels)}
               for boxes, scores, labels in bbox_list]
    for result in results:
        native = result['pts_bbox']
        for key in ('boxes_3d', 'scores_3d', 'labels_3d'):
            if key not in native:
                raise KeyError('native pts_bbox output missing ' + key)
        if native['boxes_3d'].tensor.shape[-1] != 7:
            raise ValueError('native boxes_3d is not 7D LiDAR boxes')
    return dict(
        result_count=len(results),
        boxes=[list(item['pts_bbox']['boxes_3d'].tensor.shape)
               for item in results],
        scores=[list(item['pts_bbox']['scores_3d'].shape)
                for item in results],
        labels=[list(item['pts_bbox']['labels_3d'].shape)
                for item in results])


def _run(args, report, report_path, before):
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    os.environ.setdefault('NUMBA_CUDA_FORCE_PTX_VERSION', '82')
    import numpy as np
    import torch
    from mmcv import Config
    from mmcv.parallel import collate, scatter
    from mmdet3d.datasets import build_dataset
    from mmdet3d.models import build_detector
    import me_rssm.object_query.detector as detector_module

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.cuda.set_per_process_memory_fraction(ALLOCATOR_FRACTION, 0)
    torch.cuda.reset_peak_memory_stats(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    report['torch'] = dict(cuda_initialized=True,
                           logical_device=torch.cuda.current_device(),
                           allocator_fraction=ALLOCATOR_FRACTION)

    cfg = Config.fromfile(args.config)
    checkpoint = Path(cfg.model.get('frontend_checkpoint'))
    if not checkpoint.is_file():
        raise FileNotFoundError('frontend checkpoint missing: ' + str(checkpoint))
    cfg.model.meta_info = dict(
        figures_path=str(Path(args.out_dir) / 'figures'),
        project_name='object_query_smoke')
    model = build_detector(
        cfg.model, train_cfg=cfg.get('train_cfg'), test_cfg=cfg.get('test_cfg'))
    # Standard ordering: normal initialization completes, then the frontend
    # load report is accepted. No optimizer is constructed.
    model.init_weights()
    if not isinstance(model, detector_module.ObjectQueryR4Det):
        raise TypeError('config did not build ObjectQueryR4Det')
    if model.temporal_fusion is not None:
        raise RuntimeError('temporal_fusion must be None')
    if model.pts_bbox_head.__class__.__name__ != 'ObjectQueryHead':
        raise TypeError('pts_bbox_head is not ObjectQueryHead')
    if model.seq_len != 3:
        raise ValueError('smoke requires seq_len=3')
    report['checkpoint'] = _verify_frontend_load(model, checkpoint)
    report['model'] = dict(
        detector=model.__class__.__name__,
        head=model.pts_bbox_head.__class__.__name__,
        state_mode=model.pts_bbox_head.state_mode,
        seq_len=model.seq_len,
        temporal_fusion=None,
        old_candidates=[name for name, _ in model.named_modules()
                        if any(token in name.lower() for token in (
                            'anchor3dhead', 'box_query_reader',
                            'candidate_refiner', 'dense_rssm'))],
    )
    if report['model']['old_candidates']:
        raise RuntimeError('legacy candidate modules are present')

    dataset = build_dataset(cfg.data.train)
    if len(dataset) <= max(INDICES):
        raise ValueError('train split does not contain fixed indices')
    model = model.to('cuda').train()
    for parameter in model.parameters():
        parameter.grad = None

    sample_reports = []
    native_reports = []
    total_loss = 0.0
    total_head_calls = 0
    for batch_indices in BATCHES:
        samples = [dataset[index] for index in batch_indices]
        batch = scatter(collate(samples, samples_per_gpu=2), [0])[0]
        img, points, img_metas, gt_boxes, gt_labels = _extract_batch(batch)
        if not torch.is_tensor(img) or img.shape[0] != 2:
            raise ValueError('scattered img batch is not B=2')
        if len(points) != 2 or len(img_metas) != 2:
            raise ValueError('scattered sequence batch is not B=2')
        valid_matrix = [
            [bool(meta[t]['is_prev_frame_valid']) for meta in img_metas]
            for t in range(model.seq_len)]
        batch_report = dict(
            indices=list(batch_indices),
            repeated_index=64 if batch_indices == (64, 128) else None,
            img_shape=list(img.shape),
            points_frames=[[list(frame.shape) for frame in sequence]
                           for sequence in points],
            invalid_mask=valid_matrix,
            gt_boxes_frames=[len(sequence) for sequence in gt_boxes],
        )

        gt_boxes = [[box.to('cuda') for box in sequence]
                    for sequence in gt_boxes]
        gt_labels = [[label.to('cuda') for label in sequence]
                     for sequence in gt_labels]
        captured = []
        head = model.pts_bbox_head
        original_forward_frame = head.forward_frame
        had_instance_override = 'forward_frame' in head.__dict__
        instance_override = head.__dict__.get('forward_frame')

        def capture_forward_frame(*call_args, **call_kwargs):
            output = original_forward_frame(*call_args, **call_kwargs)
            captured.append(output)
            return output

        head.forward_frame = capture_forward_frame
        try:
            losses = model.forward_train(
                points=points, img=img, img_metas=img_metas,
                gt_bboxes_3d=gt_boxes, gt_labels_3d=gt_labels,
                my_gt_depth=_unwrap(batch.get('my_gt_depth')))
        finally:
            if had_instance_override:
                head.forward_frame = instance_override
            else:
                del head.forward_frame
        if not captured:
            raise RuntimeError('ObjectQueryHead.forward_frame was not called')
        for name, value in losses.items():
            if not torch.is_tensor(value) or value.numel() != 1:
                raise TypeError('loss {} is not scalar'.format(name))
            if not bool(torch.isfinite(value).all()):
                raise FloatingPointError('non-finite loss: ' + name)
        batch_report['head_calls'] = len(captured)
        batch_report['losses'] = {
            name: float(value.detach().cpu()) for name, value in losses.items()}
        batch_report['native_output'] = _native_output(
            head, captured[-1], [sequence[-1] for sequence in img_metas])
        batch_loss = sum(losses.values())
        batch_loss.backward()
        total_loss += float(batch_loss.detach().cpu())
        total_head_calls += len(captured)
        sample_reports.append(batch_report)
        native_reports.append(batch_report['native_output'])
        del captured, losses, batch_loss, batch, samples

    grads = _grad_report(model)
    report['data'] = dict(
        split='train', indices=list(INDICES), batches=[list(pair) for pair in BATCHES],
        run_batch_size=2, repeated_index_64=True,
        samples=sample_reports, native_outputs=native_reports)
    report['forward'] = dict(
        head_calls=total_head_calls,
        losses_sum=total_loss,
        per_batch=[{'indices': item['indices'],
                    'head_calls': item['head_calls'],
                    'losses': item['losses']} for item in sample_reports],
    )
    report['native_output'] = native_reports
    report['backward'] = dict(total_loss=total_loss, groups=grads)
    for group in grads.values():
        if not group['finite']:
            raise FloatingPointError('non-finite parameter gradient')
    for key in ('query', 'state', 'aggregation', 'camera', 'radar', 'fusion',
                'depth'):
        group = grads[key]
        if group['trainable'] == 0:
            raise RuntimeError('{} gradient group is absent'.format(key))
        if group['nonzero'] == 0:
            raise RuntimeError('{} parameters received no nonzero gradient'.format(
                key))

    torch.cuda.synchronize(0)
    after = _snapshot_epoch(args.gpu)
    report['gpu'] = dict(
        before=before,
        after=after,
        budget_mib=report['safety']['allocator_budget_mib'],
        reserve_mib=RESERVE_MIB,
        peak_allocated_mib=torch.cuda.max_memory_allocated(0) / (2 ** 20),
        peak_reserved_mib=torch.cuda.max_memory_reserved(0) / (2 ** 20),
        peak_over_budget=bool(
            torch.cuda.max_memory_reserved(0) / (2 ** 20)
            > report['safety']['allocator_budget_mib']),
    )
    if report['gpu']['peak_over_budget']:
        raise RuntimeError('peak reserved memory exceeded fixed allocator budget')
    report['scope'].update(forward_backward_done=True)
    report['status'] = 'passed'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=DEFAULT_CONFIG)
    parser.add_argument('--gpu', type=int, required=True,
                        help='physical GPU; only 5, 6, or 7')
    parser.add_argument('--out-dir', default=DEFAULT_OUT)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--execute', action='store_true',
                        help='perform the one forward/backward; omit for preflight')
    args = parser.parse_args()

    stamp = time.strftime('%Y%m%dT%H%M%S', time.gmtime()) + \
        '_gpu{}'.format(args.gpu)
    report_path = Path(args.out_dir) / 'smoke' / stamp / 'report.json'
    report = dict(
        script=str(Path(__file__).resolve()),
        created_at=stamp,
        status='not_run',
        scope=dict(indices=list(INDICES), batches=[list(pair) for pair in BATCHES],
                   run_batch_size=2, repeated_index_64=True,
                   optimizer_steps=0, full_ap='not_run', benchmark='not_run',
                   forward_backward_done=False),
        config=str(Path(args.config).resolve()),
        execute=bool(args.execute),
    )
    try:
        if not Path(args.config).is_file():
            raise FileNotFoundError('config missing: ' + args.config)
        before, safety = _safety_gate(args.gpu)
        report.update(safety=safety, gpu=dict(before=before, after=None))
        if not safety['passed']:
            report['status'] = 'not_run_gpu_gate'
            _write(report_path, report)
            print(json.dumps({'status': report['status'],
                              'report': str(report_path), 'safety': safety}, indent=2))
            return 3
        if not args.execute:
            report['status'] = 'not_run_preflight_only'
            _write(report_path, report)
            print(json.dumps({'status': report['status'],
                              'report': str(report_path), 'safety': safety}, indent=2))
            return 0
        _run(args, report, report_path, before)
        _write(report_path, report)
        print(json.dumps({'status': report['status'],
                          'report': str(report_path),
                          'losses': report.get('forward', {}).get('per_batch'),
                          'grad_groups': report.get('backward', {}).get('groups'),
                          'gpu': report.get('gpu')}, indent=2))
        return 0
    except Exception as exc:
        is_oom = exc.__class__.__name__ == 'OutOfMemoryError' or \
            'out of memory' in str(exc).lower()
        report['status'] = 'oom_stopped' if is_oom else 'failed'
        report['error'] = '{}: {}'.format(exc.__class__.__name__, exc)
        report['traceback'] = traceback.format_exc()
        try:
            import torch
            if torch.cuda.is_initialized():
                torch.cuda.synchronize(0)
                report['gpu_peak_on_error'] = dict(
                    allocated_mib=torch.cuda.max_memory_allocated(0) / (2 ** 20),
                    reserved_mib=torch.cuda.max_memory_reserved(0) / (2 ** 20))
                report.setdefault('gpu', {})['after_error'] = _snapshot_epoch(args.gpu)
        except Exception as snapshot_exc:
            report['snapshot_error'] = str(snapshot_exc)
        _write(report_path, report)
        print(json.dumps({'status': report['status'], 'report': str(report_path),
                          'error': report['error']}, indent=2))
        return 2 if is_oom else 1


if __name__ == '__main__':
    raise SystemExit(main())
