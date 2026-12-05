#!/usr/bin/env python3
"""Safety-gated two-batch smoke for the real object-BEV detector path.

The run is deliberately small: train-split pairs ``[(0, 64), (64, 128)]`` at
B=2 and three frames.  It first performs one checked forward/backward, then may
run at most 10 optimizer steps over the real object bank and writer.  There is
no AP and no formal training.  Without ``--execute`` this file only performs a
GPU safety preflight and never imports torch.

The auxiliary writer is checked at its exact zero initialisation.  The CPU
integration test covers the dense-only zero-bank-gradient contract and proves a
non-zero writer can carry a pure dense-consumer loss into historical query
state.  This GPU smoke verifies one finite real backward and bounded updates.
"""

from __future__ import annotations

import argparse
import json
import math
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
DEFAULT_ALLOWED_GPUS = (5, 6, 7)
GPU4_EXPLICIT_EXCEPTION = 4
ALLOCATOR_FRACTION = 0.30
RESERVE_MIB = 2048
DEFAULT_CONFIG = 'me_rssm/configs/TJ4D-R4Det_object_bev_rssm.py'
DEFAULT_OUT = '/data/lurui/work_dirs/object_bev_architecture_v1_20261104'
DECODED_KEYS = {'occupancy_logits', 'value', 'value_x', 'value_y'}


def _gpu_snapshot(gpu):
    query = 'memory.total,memory.used,memory.free,utilization.gpu'
    text = subprocess.check_output(
        ['nvidia-smi', '--id={}'.format(gpu), '--query-gpu=' + query,
         '--format=csv,noheader,nounits'],
        text=True, stderr=subprocess.STDOUT)
    total, used, free, util = [int(item.strip()) for item in text.split(',')]
    return dict(
        physical_gpu=gpu,
        total_mib=total,
        used_mib=used,
        free_mib=free,
        utilization_percent=util,
    )


def _snapshot_epoch(gpu):
    return {
        'at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'gpu': _gpu_snapshot(gpu),
    }


def _safety_gate(gpu, allow_gpu4=False):
    allowed = DEFAULT_ALLOWED_GPUS
    if allow_gpu4:
        allowed = (GPU4_EXPLICIT_EXCEPTION,) + DEFAULT_ALLOWED_GPUS
    if gpu not in allowed:
        raise RuntimeError(
            'physical GPU {} is not permitted by this invocation'.format(gpu))
    before = _snapshot_epoch(gpu)
    state = before['gpu']
    allocator_budget = int(state['total_mib'] * ALLOCATOR_FRACTION)
    required_free = allocator_budget + RESERVE_MIB
    reasons = []
    if state['utilization_percent'] > 5:
        reasons.append('GPU utilization {}% > 5%'.format(
            state['utilization_percent']))
    if state['free_mib'] < required_free:
        reasons.append('free {} MiB < budget {} + reserve {} MiB'.format(
            state['free_mib'], allocator_budget, RESERVE_MIB))
    return before, dict(
        allocator_fraction=ALLOCATOR_FRACTION,
        allocator_budget_mib=allocator_budget,
        reserve_mib=RESERVE_MIB,
        required_free_mib=required_free,
        passed=not reasons,
        reasons=reasons,
        gpu4_explicit_exception=bool(gpu == GPU4_EXPLICIT_EXCEPTION),
        allowed_gpus=list(allowed),
        cuda_visible_devices=str(gpu),
        logical_device='cuda:0',
    )


def _report_path(out_dir, gpu):
    """Create a fresh timestamp_gpu report directory without overwriting."""
    stamp = time.strftime('%Y%m%dT%H%M%S', time.gmtime())
    parent = Path(out_dir) / 'smoke'
    parent.mkdir(parents=True, exist_ok=True)
    for suffix in range(1000):
        name = '{}_gpu{}'.format(stamp, gpu)
        if suffix:
            name += '_{:03d}'.format(suffix)
        directory = parent / name
        try:
            directory.mkdir()
        except FileExistsError:
            continue
        return directory / 'report.json'
    raise RuntimeError('could not allocate a unique smoke report directory')


def _write(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
        handle.write('\n')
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
    return (
        img,
        _unwrap(batch['points']),
        _unwrap(batch['img_metas']),
        _unwrap(batch['gt_bboxes_3d']),
        _unwrap(batch['gt_labels_3d']),
    )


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


def _verify_checkpoint(model, checkpoint, prefixes):
    """Verify every frontend and original dense-head tensor bit-exactly."""
    import torch

    source = _checkpoint_state(checkpoint)
    target = model.state_dict()

    def selected(key):
        return any(key.startswith(prefix) for prefix in prefixes)

    required = sorted(key for key in target if selected(key))
    missing = [key for key in required if key not in source]
    shape_mismatch = [
        key for key in required if key in source and (
            not torch.is_tensor(source[key])
            or tuple(source[key].shape) != tuple(target[key].shape))
    ]
    value_mismatch = []
    for key in required:
        if key in missing or key in shape_mismatch:
            continue
        if not torch.equal(
                target[key].detach().cpu(), source[key].detach().cpu()):
            value_mismatch.append(key)
    if missing or shape_mismatch or value_mismatch:
        raise RuntimeError(
            'checkpoint mismatch: missing={}, shape={}, value={}'.format(
                missing[:8], shape_mismatch[:8], value_mismatch[:8]))

    dense_head = [key for key in required if key.startswith('pts_bbox_head.')]
    if not dense_head:
        raise RuntimeError('checkpoint verification found no dense-head tensors')
    report = dict(
        checkpoint=str(checkpoint),
        required_count=len(required),
        frontend_count=len(required) - len(dense_head),
        dense_head_count=len(dense_head),
        missing=missing,
        shape_mismatch=shape_mismatch,
        value_mismatch=value_mismatch,
        zero_mismatch=not (missing or shape_mismatch or value_mismatch),
        examples=required[:8],
    )
    loader_report = getattr(model, 'frontend_load_report', None)
    if loader_report:
        report['loader_report'] = {
            key: loader_report[key] for key in loader_report
            if key in ('loaded', 'skipped', 'checkpoint')}
        report['loader_loaded_count'] = len(loader_report.get('loaded', []))
    return report


def _find_first_named_module(module, class_name):
    for name, child in module.named_modules():
        if type(child).__name__ == class_name:
            return name, child
    raise RuntimeError('module class not found: ' + class_name)


def _module_contract(model):
    from me_rssm.object_bev.bank import ObjectBEVQueryBank
    from me_rssm.object_bev.geometry import (
        ObjectBEVWriter,
        ObjectLocalDecoder,
    )
    from me_rssm.object_bev.state import ObjectBEVRSSM

    bank_name, bank = _find_first_named_module(model, 'ObjectBEVQueryBank')
    writer_name, writer = _find_first_named_module(model, 'ObjectBEVWriter')
    if type(bank) is not ObjectBEVQueryBank:
        raise TypeError(
            'bank is a same-name fallback, not me_rssm.object_bev.bank: {}'
            .format(type(bank).__module__))
    if type(writer) is not ObjectBEVWriter:
        raise TypeError(
            'writer is a same-name fallback, not me_rssm.object_bev.geometry: {}'
            .format(type(writer).__module__))
    if type(bank.state_module) is not ObjectBEVRSSM:
        raise TypeError('bank.state_module is not me_rssm.object_bev.state')
    if type(bank.local_decoder) is not ObjectLocalDecoder:
        raise TypeError('bank.local_decoder is not ObjectLocalDecoder(128,16,7)')
    if (bank.local_decoder.feature_dim, bank.local_decoder.rank,
            bank.local_decoder.resolution) != (128, 16, 7):
        raise ValueError('local decoder must be ObjectLocalDecoder(128,16,7)')
    if writer.projection.bias is not None:
        raise ValueError('writer projection must be bias-free')
    if not bool((writer.projection.weight == 0).all()):
        raise ValueError('new writer projection must be zero-initialised')

    dense_head_name, dense_head = _find_first_named_module(
        model, 'Anchor3DHead')
    return bank, writer, dict(
        bank_name=bank_name,
        bank_class=type(bank).__module__ + '.' + type(bank).__name__,
        state_class=type(bank.state_module).__module__ + '.' +
        type(bank.state_module).__name__,
        decoder_class=type(bank.local_decoder).__module__ + '.' +
        type(bank.local_decoder).__name__,
        decoder_shape=[bank.local_decoder.feature_dim,
                       bank.local_decoder.rank,
                       bank.local_decoder.resolution],
        writer_name=writer_name,
        writer_class=type(writer).__module__ + '.' + type(writer).__name__,
        writer_projection_zero=True,
        dense_head_name=dense_head_name,
        dense_head_class=type(dense_head).__module__ + '.' +
        type(dense_head).__name__,
    )


def _capture_bank(bank):
    calls = []
    original = bank.forward_frame
    instance_override = bank.__dict__.get('forward_frame')

    def _wrapped(*args, **kwargs):
        output = original(*args, **kwargs)
        calls.append(output)
        return output

    bank.forward_frame = _wrapped
    return calls, lambda: (
        setattr(bank, 'forward_frame', instance_override)
        if instance_override is not None
        else delattr(bank, 'forward_frame'))


def _capture_writer(writer):
    calls = []
    original = writer.forward

    def _wrapped(*args, **kwargs):
        output = original(*args, **kwargs)
        calls.append(dict(args=args, kwargs=kwargs, output=output))
        return output

    writer.forward = _wrapped
    return calls, lambda: delattr(writer, 'forward')


def _prediction_report(prediction):
    import torch

    required = (
        'decoded', 'prior_decoded', 'final_features', 'prior_features',
        'prior_anchors', 'history_mask', 'query_valid_mask', 'kl_raw')
    missing = [key for key in required if key not in prediction]
    if missing:
        raise KeyError('bank prediction missing fields: {}'.format(missing))
    for key in ('decoded', 'prior_decoded'):
        decoded = prediction[key]
        if not isinstance(decoded, dict) or set(decoded) != DECODED_KEYS:
            raise TypeError(
                '{} must be an occupancy/value dict, got {}'.format(
                    key, type(decoded).__name__))
        for name, value in decoded.items():
            if not torch.is_tensor(value) or not bool(torch.isfinite(value).all()):
                raise FloatingPointError('{}.{} is not finite'.format(key, name))

    def _scalar_mean(name):
        value = prediction.get(name)
        return None if value is None else float(value.detach().float().mean())

    report = dict(
        decoded_shapes={
            key: list(value.shape)
            for key, value in prediction['decoded'].items()},
        prior_decoded_shapes={
            key: list(value.shape)
            for key, value in prediction['prior_decoded'].items()},
        final_features_shape=list(prediction['final_features'].shape),
        prior_features_shape=list(prediction['prior_features'].shape),
        prior_anchor_abs_mean=float(
            prediction['prior_anchors'].detach().abs().mean()),
        raw_kl_mean=_scalar_mean('kl_raw'),
        raw_kl_max=float(prediction['kl_raw'].detach().max()),
        dyn_kl_mean=_scalar_mean('kl_dyn'),
        rep_kl_mean=_scalar_mean('kl_rep'),
        free_nats_fraction=_scalar_mean('free_nats_fraction'),
        posterior_std_mean=_scalar_mean('posterior_std_mean'),
        history_query_count=int(prediction['history_mask'].sum()),
        valid_query_count=int(prediction['query_valid_mask'].sum()),
    )
    return report


def _writer_report(call):
    import torch

    args = call['args']
    kwargs = call['kwargs']
    if len(args) >= 3:
        decoded = args[2]
    else:
        decoded = kwargs['decoded']
    if not isinstance(decoded, dict) or set(decoded) != DECODED_KEYS:
        raise TypeError('writer decoded input is not the fixed local-field dict')
    corrected, diagnostics = call['output']
    residual = diagnostics['residual']
    if not bool(torch.isfinite(corrected).all()):
        raise FloatingPointError('corrected BEV is not finite')
    report = dict(
        corrected_shape=list(corrected.shape),
        support_fraction=float(diagnostics['support_fraction']),
        write_l1=float(diagnostics['write_l1']),
        residual_abs_mean=float(residual.detach().abs().mean()),
        residual_abs_max=float(residual.detach().abs().max()),
        residual_nonzero=int(torch.count_nonzero(residual.detach())),
        residual_abs_sum=float(residual.detach().abs().sum()),
    )
    for key in ('active_queries', 'raw_residual_l1', 'raw_residual_abs_mean'):
        if key in diagnostics:
            report[key] = float(diagnostics[key].detach())
    return report


def _group_report(model):
    import torch
    from me_rssm.object_query.detector import _FRONTEND_PREFIXES

    names = (
        'frontend', 'dense_head', 'bank_state', 'bank_geometry',
        'bank_other', 'writer', 'frontend_other')
    groups = {
        name: dict(total=0, trainable=0, with_grad=0, nonzero=0,
                   finite=True, norm=0.0)
        for name in names}
    for name, parameter in model.named_parameters():
        if name.startswith('object_bev_bank.state_module.'):
            group_name = 'bank_state'
        elif name.startswith(('object_bev_bank.local_decoder.',
                              'object_bev_bank.decoder.')):
            group_name = 'bank_geometry'
        elif name.startswith('object_bev_bank.'):
            group_name = 'bank_other'
        elif name.startswith('object_bev_writer.'):
            group_name = 'writer'
        elif name.startswith('pts_bbox_head.'):
            group_name = 'dense_head'
        elif name.startswith(_FRONTEND_PREFIXES) or name.startswith('RCFusion.'):
            group_name = 'frontend'
        else:
            group_name = 'frontend_other'
        group = groups[group_name]
        group['total'] += 1
        if not parameter.requires_grad:
            continue
        group['trainable'] += 1
        if parameter.grad is None:
            continue
        group['with_grad'] += 1
        finite = bool(torch.isfinite(parameter.grad).all())
        group['finite'] = group['finite'] and finite
        norm = float(parameter.grad.detach().norm())
        group['norm'] += norm
        if norm > 0.0:
            group['nonzero'] += 1
    return groups


def _iter_tensors(value):
    import torch

    if torch.is_tensor(value):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _iter_tensors(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _iter_tensors(item)


def _tensor_tree_summary(value):
    import torch

    tensors = list(_iter_tensors(value))
    for tensor in tensors:
        if not bool(torch.isfinite(tensor).all()):
            raise FloatingPointError('non-finite native dense-head output')
    return dict(
        tensor_count=len(tensors),
        shapes=[list(tensor.shape) for tensor in tensors[:24]],
        truncated=max(0, len(tensors) - 24),
    )


def _retain_history_state_grads(predictions):
    import torch

    tracked = []
    for frame_index, prediction in enumerate(predictions[:-1]):
        state = prediction.get('state')
        if not isinstance(state, dict):
            continue
        for key in ('h', 'z', 'feature', 'anchor', 'confidence'):
            value = state.get(key)
            if torch.is_tensor(value) and value.requires_grad:
                value.retain_grad()
                tracked.append((frame_index, key, value))
    return tracked


def _history_state_grad_report(tracked):
    import torch

    items = []
    for frame_index, key, value in tracked:
        grad = value.grad
        items.append(dict(
            frame=frame_index,
            key=key,
            present=grad is not None,
            finite=bool(grad is not None and torch.isfinite(grad).all()),
            norm=0.0 if grad is None else float(grad.detach().norm()),
        ))
    nonzero = sum(1 for item in items if item['present'] and item['norm'] > 0)
    return dict(items=items, nonzero=nonzero)


def _assert_finite_losses(losses):
    import torch

    if not losses:
        raise RuntimeError('forward_train returned no losses')
    result = {}
    for name, value in losses.items():
        # Match MMDetection _parse_losses: a tensor is reduced with mean(), and
        # a list of per-level tensors is reduced to the sum of their means.
        values = value if isinstance(value, (list, tuple)) else [value]
        if not values:
            raise TypeError('loss {} is an empty sequence'.format(name))
        reduced = []
        for item in values:
            if not torch.is_tensor(item):
                raise TypeError('loss {} contains a non-tensor'.format(name))
            if not bool(torch.isfinite(item).all()):
                raise FloatingPointError('non-finite loss: ' + name)
            if item.is_floating_point():
                reduced.append(item.mean())
            else:
                reduced.append(item.float().mean())
        result[name] = sum(reduced)
    return result


def _training_loss_names(losses):
    """Mirror MMDetection train_step: only names containing ``loss`` train."""
    return sorted(name for name in losses if 'loss' in name)


def _run(args, report):
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    os.environ.setdefault('NUMBA_CUDA_FORCE_PTX_VERSION', '82')
    os.environ.setdefault(
        'PYTORCH_CUDA_ALLOC_CONF', 'max_split_size_mb:128')
    run_start = time.perf_counter()

    import numpy as np
    import torch
    from mmcv import Config
    from mmcv.parallel import collate, scatter
    from mmdet3d.datasets import build_dataset
    from mmdet3d.models import build_detector
    import me_rssm.object_bev.detector as detector_module
    from me_rssm.object_bev.bank import ObjectBEVQueryBank
    from me_rssm.object_bev.geometry import ObjectBEVWriter
    from me_rssm.object_bev.state import ObjectBEVRSSM

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.cuda.set_per_process_memory_fraction(ALLOCATOR_FRACTION, 0)
    torch.cuda.reset_peak_memory_stats(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    report['torch'] = dict(
        cuda_initialized=True,
        logical_device=torch.cuda.current_device(),
        allocator_fraction=ALLOCATOR_FRACTION,
    )

    build_start = time.perf_counter()
    cfg = Config.fromfile(args.config)
    checkpoint = Path(cfg.model.get('frontend_checkpoint', ''))
    if not checkpoint.is_file():
        raise FileNotFoundError('frontend checkpoint missing: ' + str(checkpoint))
    cfg.model.meta_info = dict(
        figures_path=str(Path(args.out_dir) / 'figures'),
        project_name='object_bev_smoke')
    model = build_detector(
        cfg.model, train_cfg=cfg.get('train_cfg'),
        test_cfg=cfg.get('test_cfg'))
    model.init_weights()
    if not isinstance(model, detector_module.ObjectBEVR4Det):
        raise TypeError('config did not build ObjectBEVR4Det')
    if model.temporal_fusion is not None:
        raise RuntimeError('temporal_fusion must be None')
    if model.pts_bbox_head.__class__.__name__ != 'Anchor3DHead':
        raise TypeError('original Anchor3DHead was not preserved')
    if model.seq_len != 3:
        raise ValueError('smoke requires seq_len=3')

    bank, writer, contract = _module_contract(model)
    if type(bank) is not ObjectBEVQueryBank or type(writer) is not ObjectBEVWriter:
        raise TypeError('real bank/writer identity changed during validation')
    if type(bank.state_module) is not ObjectBEVRSSM:
        raise TypeError('real ObjectBEVRSSM identity changed during validation')
    report['model'] = dict(
        detector=type(model).__module__ + '.' + type(model).__name__,
        head=type(model.pts_bbox_head).__module__ + '.' +
        type(model.pts_bbox_head).__name__,
        temporal_fusion=None,
        seq_len=model.seq_len,
        state_mode=bank.state_mode,
        **contract)
    report['checkpoint'] = _verify_checkpoint(
        model, checkpoint, detector_module._CHECKPOINT_PREFIXES)
    report['timing'] = dict(
        model_construction_seconds=time.perf_counter() - build_start)

    dataset_start = time.perf_counter()
    dataset = build_dataset(cfg.data.train)
    if len(dataset) <= max(INDICES):
        raise ValueError('train split does not contain fixed indices')
    model = model.to('cuda').train()
    for parameter in model.parameters():
        parameter.grad = None
    torch.cuda.synchronize(0)
    report['timing']['dataset_and_to_cuda_seconds'] = (
        time.perf_counter() - dataset_start)

    head_calls = [0]
    head_outputs = []
    head_output_errors = []

    def _capture_head_output(module, inputs, output):
        del module, inputs
        head_calls[0] += 1
        try:
            head_outputs.append(_tensor_tree_summary(output))
        except Exception as exc:
            head_output_errors.append('{}: {}'.format(
                type(exc).__name__, exc))

    head_handle = model.pts_bbox_head.register_forward_hook(
        _capture_head_output)

    def _load_batch(batch_indices):
        samples = [dataset[index] for index in batch_indices]
        batch = scatter(collate(samples, samples_per_gpu=2), [0])[0]
        img, points, img_metas, gt_boxes, gt_labels = _extract_batch(batch)
        if not torch.is_tensor(img) or img.shape[0] != 2:
            raise ValueError('scattered img batch is not B=2')
        if len(points) != 2 or len(img_metas) != 2:
            raise ValueError('scattered sequence batch is not B=2')
        if not bool(torch.isfinite(img).all()):
            raise FloatingPointError('non-finite B=2 image batch')
        gt_boxes = [[box.to('cuda') for box in sequence]
                    for sequence in gt_boxes]
        gt_labels = [[label.to('cuda') for label in sequence]
                     for sequence in gt_labels]
        return (batch, img, points, img_metas, gt_boxes, gt_labels)

    initial_start = time.perf_counter()
    per_batch = []
    total_loss_value = 0.0
    try:
        initial_batches = BATCHES[:1] if args.optimizer_steps else BATCHES
        for batch_indices in initial_batches:
            samples = [dataset[index] for index in batch_indices]
            batch = scatter(collate(samples, samples_per_gpu=2), [0])[0]
            img, points, img_metas, gt_boxes, gt_labels = _extract_batch(batch)
            if not torch.is_tensor(img) or img.shape[0] != 2:
                raise ValueError('scattered img batch is not B=2')
            if len(points) != 2 or len(img_metas) != 2:
                raise ValueError('scattered sequence batch is not B=2')
            if not torch.isfinite(img).all():
                raise FloatingPointError('non-finite B=2 image batch')

            gt_boxes = [[box.to('cuda') for box in sequence]
                        for sequence in gt_boxes]
            gt_labels = [[label.to('cuda') for label in sequence]
                         for sequence in gt_labels]
            bank_calls, stop_bank_capture = _capture_bank(bank)
            writer_calls, stop_writer_capture = _capture_writer(writer)
            head_calls[0] = 0
            del head_outputs[:]
            del head_output_errors[:]
            try:
                losses = model.forward_train(
                    points=points, img=img, img_metas=img_metas,
                    gt_bboxes_3d=gt_boxes, gt_labels_3d=gt_labels,
                    my_gt_depth=_unwrap(batch.get('my_gt_depth')))
            finally:
                stop_bank_capture()
                stop_writer_capture()

            if head_output_errors:
                raise FloatingPointError(head_output_errors[0])
            if not head_outputs:
                raise RuntimeError('native dense head produced no tensor output')

            losses = _assert_finite_losses(losses)
            if head_calls[0] <= 0:
                raise RuntimeError('native Anchor3DHead was not called')
            if not bank_calls:
                raise RuntimeError('real ObjectBEVQueryBank was not called')
            if not writer_calls:
                raise RuntimeError('real ObjectBEVWriter was not called')

            prediction_reports = [_prediction_report(item)
                                  for item in bank_calls]
            writer_reports = [_writer_report(item) for item in writer_calls]
            if any(item['write_l1'] != 0.0
                   or item['residual_nonzero'] != 0
                   for item in writer_reports):
                raise RuntimeError(
                    'zero-initialised writer produced a non-zero residual')

            training_names = _training_loss_names(losses)
            aux_names = sorted(
                name for name in training_names
                if name.startswith('object_bev.'))
            dense_names = sorted(
                name for name in training_names
                if not name.startswith('object_bev.'))
            if not aux_names or not dense_names:
                raise RuntimeError('both auxiliary and dense losses are required')
            if not any('loss_prior_' in name for name in aux_names):
                raise RuntimeError('missing explicit prior auxiliary loss')
            if not any('loss_posterior_' in name for name in aux_names):
                raise RuntimeError('missing explicit posterior auxiliary loss')
            if not any('loss_kl' in name for name in aux_names):
                raise RuntimeError('missing explicit KL auxiliary loss')

            required_metrics = (
                'object_bev.kl_raw',
                'object_bev.write_l1',
                'object_bev.support_fraction',
            )
            missing_metrics = [
                name for name in required_metrics if name not in losses]
            if missing_metrics:
                raise RuntimeError(
                    'missing real object-BEV metrics: {}'.format(
                        missing_metrics))
            object_bev_metrics = {
                name: float(value.detach().cpu())
                for name, value in losses.items()
                if name.startswith('object_bev.') and 'loss' not in name}
            if not object_bev_metrics['object_bev.support_fraction'] > 0.0:
                raise RuntimeError(
                    'writer support_fraction is zero on real anchors')
            if bank.state_mode == 'rssm' and not (
                    object_bev_metrics['object_bev.kl_raw'] > 0.0):
                raise RuntimeError(
                    'RSSM raw KL is zero, unexpected for real posterior')
            current_writer = writer_reports[-1]
            if not math.isclose(
                    object_bev_metrics['object_bev.write_l1'],
                    current_writer['write_l1'], rel_tol=0.0, abs_tol=1e-12):
                raise RuntimeError(
                    'reported write_l1 does not match captured writer output')
            if not math.isclose(
                    object_bev_metrics['object_bev.support_fraction'],
                    current_writer['support_fraction'],
                    rel_tol=0.0, abs_tol=1e-12):
                raise RuntimeError(
                    'reported support_fraction does not match writer output')

            total_loss = sum(losses[name] for name in training_names)
            dense_loss = sum(losses[name] for name in dense_names)
            tracked_history = _retain_history_state_grads(bank_calls)

            torch.cuda.empty_cache()
            total_loss.backward()
            total_grads = _group_report(model)
            for group_name in ('frontend', 'dense_head', 'bank_state',
                               'bank_geometry', 'writer'):
                group = total_grads[group_name]
                if not group['finite']:
                    raise FloatingPointError(
                        'non-finite gradients in ' + group_name)
                if group['nonzero'] == 0:
                    raise RuntimeError(
                        'total loss gave no non-zero gradient in ' + group_name)
            bptt_grads = _history_state_grad_report(tracked_history)
            if bptt_grads['nonzero'] == 0:
                raise RuntimeError(
                    'total loss did not reach historical query state')
            for item in bptt_grads['items']:
                if item['present'] and not item['finite']:
                    raise FloatingPointError(
                        'non-finite historical state gradient')
            model.zero_grad(set_to_none=True)

            batch_report = dict(
                indices=list(batch_indices),
                run_batch_size=2,
                img_shape=list(img.shape),
                points_frames=[[list(frame.shape) for frame in sequence]
                               for sequence in points],
                gt_boxes_frames=[len(sequence) for sequence in gt_boxes],
                native_dense_head_calls=head_calls[0],
                bank_forward_calls=len(bank_calls),
                writer_forward_calls=len(writer_calls),
                losses={name: float(value.detach().cpu())
                        for name, value in losses.items()},
                training_loss_names=training_names,
                aux_loss_names=aux_names,
                dense_loss_names=dense_names,
                prior_posterior_losses={
                    name: float(losses[name].detach().cpu())
                    for name in aux_names
                    if 'loss_prior_' in name or 'loss_posterior_' in name},
                kl_loss=float(losses['object_bev.loss_kl'].detach().cpu()),
                object_bev_metrics=object_bev_metrics,
                predictions=prediction_reports,
                writer=writer_reports,
                native_dense_head_outputs=head_outputs[:],
                total_grads=total_grads,
                dense_loss=float(dense_loss.detach().cpu()),
                query_bptt_grads=bptt_grads,
                backward_calls=1,
            )
            total_loss_value += float(total_loss.detach().cpu())
            per_batch.append(batch_report)
            model.zero_grad(set_to_none=True)
            del bank_calls, writer_calls, prediction_reports, writer_reports
            del tracked_history, bptt_grads, total_loss, dense_loss

        torch.cuda.synchronize(0)
        report['timing']['initial_check_seconds'] = (
            time.perf_counter() - initial_start)

        optimizer_report = None
        if args.optimizer_steps:
            selected_named = [
                (name, parameter) for name, parameter in model.named_parameters()
                if parameter.requires_grad and (
                    name.startswith('object_bev_bank.')
                    or name.startswith('object_bev_writer.'))]
            if not selected_named:
                raise RuntimeError('no trainable bank/writer parameters')
            optimizer = torch.optim.AdamW(
                [parameter for _, parameter in selected_named],
                lr=1e-3, weight_decay=0.0)
            optimizer.zero_grad(set_to_none=True)
            step_reports = []
            first_step_writer_delta = None
            torch.cuda.synchronize(0)
            optimizer_start = time.perf_counter()
            for step_index in range(1, args.optimizer_steps + 1):
                batch_indices = BATCHES[(step_index - 1) % len(BATCHES)]
                (batch, img, points, img_metas,
                 gt_boxes, gt_labels) = _load_batch(batch_indices)
                bank_calls, stop_bank_capture = _capture_bank(bank)
                writer_calls, stop_writer_capture = _capture_writer(writer)
                head_calls[0] = 0
                del head_outputs[:]
                del head_output_errors[:]
                try:
                    losses = model.forward_train(
                        points=points, img=img, img_metas=img_metas,
                        gt_bboxes_3d=gt_boxes, gt_labels_3d=gt_labels,
                        my_gt_depth=_unwrap(batch.get('my_gt_depth')))
                finally:
                    stop_bank_capture()
                    stop_writer_capture()
                if head_output_errors:
                    raise FloatingPointError(head_output_errors[0])
                if not head_outputs:
                    raise RuntimeError(
                        'native dense head produced no optimizer-step output')
                losses = _assert_finite_losses(losses)
                training_names = _training_loss_names(losses)
                aux_names = [name for name in training_names
                             if name.startswith('object_bev.')]
                dense_names = [name for name in training_names
                               if not name.startswith('object_bev.')]
                if not aux_names or not dense_names:
                    raise RuntimeError('optimizer step lacks dense/aux loss')
                total_loss = sum(losses[name] for name in training_names)
                aux_loss = sum(losses[name] for name in aux_names)
                dense_loss = sum(losses[name] for name in dense_names)
                writer_probe = _writer_report(writer_calls[-1])
                before_projection = writer.projection.weight.detach().clone()

                torch.cuda.empty_cache()
                total_loss.backward()
                grads = _group_report(model)
                for group_name in ('bank_state', 'bank_geometry', 'writer'):
                    group = grads[group_name]
                    if not group['finite'] or group['nonzero'] == 0:
                        raise RuntimeError(
                            'optimizer step {} missing finite {} gradient: {}'
                            .format(step_index, group_name, group))
                selected_grad_sq = 0.0
                missing_grad = []
                grad_tensor_count = 0
                for name, parameter in selected_named:
                    if parameter.grad is None:
                        missing_grad.append(name)
                        continue
                    if not bool(torch.isfinite(parameter.grad).all()):
                        raise FloatingPointError(
                            'non-finite optimizer gradient: ' + name)
                    grad_tensor_count += 1
                    selected_grad_sq += float(parameter.grad.detach().norm()) ** 2
                if grad_tensor_count == 0:
                    raise RuntimeError('optimizer step produced no gradients')
                grad_norm = math.sqrt(selected_grad_sq)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

                nonfinite_parameters = [
                    name for name, parameter in selected_named
                    if not bool(torch.isfinite(parameter).all())]
                if nonfinite_parameters:
                    raise FloatingPointError(
                        'optimizer produced non-finite parameters: {}'.format(
                            nonfinite_parameters[:8]))
                writer_delta = float((
                    writer.projection.weight.detach()
                    - before_projection).norm())
                if first_step_writer_delta is None:
                    first_step_writer_delta = writer_delta
                if writer_delta == 0.0:
                    raise RuntimeError('optimizer did not update writer projection')
                step_reports.append(dict(
                    step=step_index,
                    indices=list(batch_indices),
                    total_loss=float(total_loss.detach().cpu()),
                    dense_loss=float(dense_loss.detach().cpu()),
                    aux_loss=float(aux_loss.detach().cpu()),
                    grad_norm=grad_norm,
                    writer_delta_norm=writer_delta,
                    writer_projection_norm=float(
                        writer.projection.weight.detach().norm()),
                    writer_write_l1=writer_probe['write_l1'],
                    writer_residual_nonzero=writer_probe['residual_nonzero'],
                    native_dense_head_calls=head_calls[0],
                    native_dense_head_outputs=head_outputs[:],
                    bank_forward_calls=len(bank_calls),
                    writer_forward_calls=len(writer_calls),
                    all_parameters_finite=True,
                    all_gradients_finite=True,
                    parameters_with_grad=grad_tensor_count,
                    parameters_without_grad=len(missing_grad),
                ))
                del bank_calls, writer_calls, losses, total_loss
                del aux_loss, dense_loss, grads

            # A no-grad final forward proves the learned writer emits a real,
            # finite residual after the optimizer steps; it is not a training step.
            (batch, img, points, img_metas,
             gt_boxes, gt_labels) = _load_batch(BATCHES[0])
            bank_calls, stop_bank_capture = _capture_bank(bank)
            writer_calls, stop_writer_capture = _capture_writer(writer)
            head_calls[0] = 0
            del head_outputs[:]
            del head_output_errors[:]
            try:
                with torch.no_grad():
                    verify_losses = model.forward_train(
                        points=points, img=img, img_metas=img_metas,
                        gt_bboxes_3d=gt_boxes, gt_labels_3d=gt_labels,
                        my_gt_depth=_unwrap(batch.get('my_gt_depth')))
            finally:
                stop_bank_capture()
                stop_writer_capture()
            if head_output_errors:
                raise FloatingPointError(head_output_errors[0])
            verify_losses = _assert_finite_losses(verify_losses)
            verify_writer = _writer_report(writer_calls[-1])
            if verify_writer['write_l1'] <= 0.0 or \
                    verify_writer['residual_nonzero'] == 0:
                raise RuntimeError(
                    'updated writer still produced a zero residual')
            torch.cuda.synchronize(0)
            optimizer_report = dict(
                requested_steps=args.optimizer_steps,
                executed_steps=len(step_reports),
                optimizer='AdamW',
                learning_rate=1e-3,
                parameter_scope='object_bev_bank+object_bev_writer',
                parameter_tensor_count=len(selected_named),
                first_step_writer_delta_norm=first_step_writer_delta,
                steps=step_reports,
                elapsed_seconds=time.perf_counter() - optimizer_start,
                final_verification=dict(
                    indices=list(BATCHES[0]),
                    writer=verify_writer,
                    native_dense_head_calls=head_calls[0],
                    native_dense_head_outputs=head_outputs[:],
                    losses={name: float(value.detach().cpu())
                            for name, value in verify_losses.items()},
                    finite=True,
                ),
            )
            model.zero_grad(set_to_none=True)
        report['optimizer'] = optimizer_report
    finally:
        head_handle.remove()

    torch.cuda.synchronize(0)
    after = _snapshot_epoch(args.gpu)
    peak_allocated = torch.cuda.max_memory_allocated(0) / (2 ** 20)
    peak_reserved = torch.cuda.max_memory_reserved(0) / (2 ** 20)
    report['forward'] = dict(per_batch=per_batch,
                             total_loss=total_loss_value)
    report['timing']['total_seconds'] = time.perf_counter() - run_start
    report['gpu'] = dict(
        before=report['gpu']['before'],
        after=after,
        budget_mib=report['safety']['allocator_budget_mib'],
        reserve_mib=RESERVE_MIB,
        peak_allocated_mib=peak_allocated,
        peak_reserved_mib=peak_reserved,
        peak_over_budget=bool(
            peak_reserved > report['safety']['allocator_budget_mib']),
    )
    if report['gpu']['peak_over_budget']:
        raise RuntimeError('peak reserved memory exceeded fixed allocator budget')
    report['scope'].update(
        forward_backward_done=True,
        optimizer_steps_executed=(
            report.get('optimizer') or {}).get('executed_steps', 0),
    )
    report['status'] = 'passed'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=DEFAULT_CONFIG)
    parser.add_argument('--gpu', type=int, required=True,
                        help='physical GPU; default allowlist 5, 6, or 7')
    parser.add_argument('--allow-gpu4', action='store_true',
                        help='explicitly add physical GPU4 to this invocation')
    parser.add_argument('--out-dir', default=DEFAULT_OUT)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--optimizer-steps', type=int, default=0,
                        help='optional bank/writer AdamW steps; range 0..10')
    parser.add_argument('--execute', action='store_true',
                        help='perform the one forward/backward; omit for preflight')
    args = parser.parse_args()
    if not 0 <= args.optimizer_steps <= 10:
        parser.error('--optimizer-steps must be in [0, 10]')
    if args.gpu == GPU4_EXPLICIT_EXCEPTION and not args.allow_gpu4:
        parser.error('GPU4 requires the explicit --allow-gpu4 flag')

    report_path = _report_path(args.out_dir, args.gpu)
    report = dict(
        script=str(Path(__file__).resolve()),
        created_at=report_path.parent.name,
        status='not_run',
        config=str(Path(args.config).resolve()),
        execute=bool(args.execute),
        scope=dict(
            indices=list(INDICES),
            batches=[list(pair) for pair in BATCHES],
            run_batch_size=2,
            repeated_index_64=True,
            optimizer_steps=args.optimizer_steps,
            full_ap='not_run',
            benchmark='not_run',
            formal_training=False,
            forward_backward_done=False,
            ap_claim=False,
        ),
        gpu4_explicitly_allowed=bool(args.allow_gpu4),
    )
    try:
        if not Path(args.config).is_file():
            raise FileNotFoundError('config missing: ' + args.config)
        before, safety = _safety_gate(
            args.gpu, allow_gpu4=args.allow_gpu4)
        report.update(safety=safety, gpu=dict(before=before, after=None))
        if not safety['passed']:
            report['status'] = 'not_run_gpu_gate'
            _write(report_path, report)
            print(json.dumps({
                'status': report['status'],
                'report': str(report_path),
                'safety': safety,
            }, indent=2))
            return 3
        if not args.execute:
            report['status'] = 'not_run_preflight_only'
            _write(report_path, report)
            print(json.dumps({
                'status': report['status'],
                'report': str(report_path),
                'safety': safety,
            }, indent=2))
            return 0
        _run(args, report)
        _write(report_path, report)
        print(json.dumps({
            'status': report['status'],
            'report': str(report_path),
            'losses': [
                {'indices': item['indices'], 'losses': item['losses']}
                for item in report.get('forward', {}).get('per_batch', [])
            ],
            'grad_groups': [
                item['total_grads']
                for item in report.get('forward', {}).get('per_batch', [])
            ],
            'optimizer': {
                key: value for key, value in
                (report.get('optimizer') or {}).items()
                if key in ('requested_steps', 'executed_steps',
                           'parameter_tensor_count', 'elapsed_seconds')},
            'gpu': report.get('gpu'),
        }, indent=2))
        return 0
    except Exception as exc:
        is_oom = (exc.__class__.__name__ == 'OutOfMemoryError'
                  or 'out of memory' in str(exc).lower())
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
                report.setdefault('gpu', {})['after_error'] = _snapshot_epoch(
                    args.gpu)
        except Exception as snapshot_exc:
            report['snapshot_error'] = str(snapshot_exc)
        if not report_path.exists():
            _write(report_path, report)
        print(json.dumps({
            'status': report['status'],
            'report': str(report_path),
            'error': report['error'],
        }, indent=2))
        return 2 if is_oom else 1


if __name__ == '__main__':
    raise SystemExit(main())
