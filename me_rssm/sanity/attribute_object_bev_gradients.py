#!/usr/bin/env python3
"""Attribute ObjectBEV training gradients by loss family and module.

The probe is read-only: it loads fixed checkpoints, materialises two fixed
B2/N3 training batches once, and performs backward passes without stepping an
optimizer.  It reports both the raw gradient of each microbatch and the exact
GradientCumulativeOptimizerHook pair contribution

    g_ga2 = 0.5 * g(microbatch_1) + 0.5 * g(microbatch_2)

before clipping.  No AMP is used by the training recipe, so there is no
loss-scaling/unscale step.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


LOSS_GROUPS = (
    'main_dense_head',
    'main_aux',
    'query_final',
    'query_d0',
    'query_d1',
    'prior_supervision',
    'kl',
    'recon_occupancy_proxy',
)
MODULE_GROUPS = (
    'state',
    'bank_other',
    'writer',
    'dense_head',
    'frontend',
    'frontend_rangeview',
    'frontend_other',
)
TRACKED_PARAMS = (
    'object_bev_bank.prior_box_head.weight',
    'object_bev_bank.init_anchors',
    'object_bev_bank.state_module.posterior_feature.weight',
    'object_bev_writer.projection.weight',
)
ALLOWED_VISIBLE_GPUS = {'4', '5', '6', '7'}


def loss_group(key):
    """Map one forward_train loss key to its prescribed attribution bucket."""
    if not key.startswith('object_bev.'):
        if key.startswith(('loss_cls', 'loss_bbox', 'loss_dir', 'loss_iou')):
            return 'main_dense_head'
        return 'main_aux'
    if key == 'object_bev.loss_kl':
        return 'kl'
    if key.startswith('object_bev.loss_prior_'):
        return 'prior_supervision'
    if key == 'object_bev.loss_posterior_occupancy':
        return 'recon_occupancy_proxy'
    if key.startswith('object_bev.d0.'):
        return 'query_d0'
    if key.startswith('object_bev.d1.'):
        return 'query_d1'
    return 'query_final'


def module_groups_for(name):
    """Return every aggregate module bucket containing a parameter."""
    if name.startswith('object_bev_bank.state_module.'):
        return ('state',)
    if name.startswith('object_bev_bank.'):
        return ('bank_other',)
    if name.startswith('object_bev_writer.'):
        return ('writer',)
    if name.startswith('pts_bbox_head.'):
        return ('dense_head',)
    if name.startswith('rangeview_foreground.'):
        return ('frontend', 'frontend_rangeview')
    return ('frontend', 'frontend_other')


def flatten_losses(losses, prefix=''):
    """Flatten runner-style list/tuple losses to differentiable scalars."""
    flat = {}
    for key, value in losses.items():
        name = prefix + key
        if torch.is_tensor(value):
            if value.requires_grad and value.numel() == 1:
                flat[name] = value.reshape(())
        elif isinstance(value, (list, tuple)):
            for index, item in enumerate(value):
                child = '{}[{}]'.format(name, index)
                if torch.is_tensor(item):
                    if item.requires_grad and item.numel() == 1:
                        flat[child] = item.reshape(())
                elif isinstance(item, (list, tuple)):
                    flat.update(flatten_losses(
                        {'': item}, prefix=child))
    return flat


def classify_losses(flat_losses):
    grouped = {group: [] for group in LOSS_GROUPS}
    for key in flat_losses:
        grouped[loss_group(key)].append(key)
    return grouped


def loss_sum(losses, keys):
    if not keys:
        return None
    return sum(losses[key] for key in keys)


def _parameter_buckets(model):
    buckets = {group: [] for group in MODULE_GROUPS}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        for group in module_groups_for(name):
            buckets[group].append((name, parameter))
    return buckets


def _gradient_snapshot(model, buckets, tracked_names=()):
    """Read already-populated grads and aggregate without changing tensors."""
    param_stats = {}
    nonfinite = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        grad = parameter.grad
        if grad is None:
            continue
        finite = bool(torch.isfinite(grad).all().item())
        norm = float(grad.detach().norm(2).item())
        param_stats[name] = {'norm': norm, 'finite': finite}
        if not finite:
            nonfinite.append(name)

    result = {}
    for group, entries in buckets.items():
        squared = 0.0
        count = 0
        maximum = {'name': None, 'norm': 0.0}
        finite = True
        for name, _ in entries:
            item = param_stats.get(name)
            if item is None:
                continue
            squared += item['norm'] * item['norm']
            count += 1
            finite = finite and item['finite']
            if item['norm'] > maximum['norm']:
                maximum = {'name': name, 'norm': item['norm']}
        result[group] = {
            'norm': math.sqrt(squared),
            'max_param': maximum,
            'grad_tensor_count': count,
            'finite': finite,
        }
    tracked = {}
    for name in tracked_names:
        item = param_stats.get(name)
        tracked[name] = item['norm'] if item is not None else 0.0
    return {
        'modules': result,
        'tracked_params': tracked,
        'nonfinite_param_count': len(nonfinite),
        'nonfinite_params': nonfinite[:20],
    }


def _backward_stats(model, buckets, scalar, tracked_names=()):
    model.zero_grad(set_to_none=True)
    if scalar is None:
        return None
    if not torch.isfinite(scalar.detach()).all():
        raise RuntimeError('non-finite grouped loss before backward')
    torch.autograd.backward(scalar, retain_graph=True)
    return _gradient_snapshot(model, buckets, tracked_names)


def _loss_values(losses):
    result = {}
    for key, value in losses.items():
        tensors = []

        def visit(item):
            if torch.is_tensor(item) and item.numel() == 1:
                tensors.append(item)
            elif isinstance(item, (list, tuple)):
                for child in item:
                    visit(child)

        visit(value)
        if tensors:
            result[key] = float(sum(
                item.detach().cpu() for item in tensors))
    return result


def _batch_sample_ids(data, expected):
    try:
        metas = data['img_metas'].data[0]
        result = [
            int(sequence[-1]['sample_idx'])
            for sequence in metas
        ]
        if len(result) == expected:
            return result
    except Exception:
        pass
    return None


def _materialize_batches(cfg, indices, seed):
    from mmdet.apis import set_random_seed
    from mmdet3d.datasets import build_dataloader, build_dataset
    from torch.utils.data import Subset

    set_random_seed(seed, deterministic=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    train_cfg = copy.deepcopy(cfg.data.train)
    if train_cfg.get('type') == 'RepeatDataset':
        train_cfg = copy.deepcopy(train_cfg.dataset)
    dataset = build_dataset(train_cfg)
    flat = [index for pair in indices for index in pair]
    subset = Subset(dataset, flat)
    loader = build_dataloader(
        subset,
        samples_per_gpu=len(indices[0]),
        workers_per_gpu=0,
        dist=False,
        shuffle=False,
        seed=seed,
    )
    batches = list(loader)
    if len(batches) != len(indices):
        raise RuntimeError(
            'materialized {} batches, expected {}'.format(
                len(batches), len(indices)))
    return dataset, batches


def _build_model(cfg, dataset, checkpoint_path, device):
    from mmcv.utils import import_modules_from_strings
    from mmdet3d.models import build_model

    if cfg.get('custom_imports'):
        import_modules_from_strings(**cfg.custom_imports)
    model = build_model(
        cfg.model,
        train_cfg=cfg.get('train_cfg'),
        test_cfg=cfg.get('test_cfg'))
    model.CLASSES = dataset.CLASSES
    model.init_weights()
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    missing, unexpected = model.load_state_dict(
        checkpoint['state_dict'], strict=False)
    if missing:
        raise RuntimeError(
            'checkpoint is missing model keys: {}'.format(missing[:10]))
    model.cuda(device)
    model.train()
    return model, checkpoint, {
        'missing_keys': list(missing),
        'unexpected_keys': list(unexpected),
    }


def _state_dict_load(model, checkpoint):
    result = model.load_state_dict(checkpoint['state_dict'], strict=False)
    if result.missing_keys:
        raise RuntimeError(
            'checkpoint reset is missing model keys: {}'.format(
                result.missing_keys[:10]))
    return {
        'missing_keys': list(result.missing_keys),
        'unexpected_keys': list(result.unexpected_keys),
    }


def probe_checkpoint(model, batches, indices, checkpoint_name, max_norm):
    from mmcv.parallel import scatter

    device = next(model.parameters()).device
    target_gpu = device.index if device.index is not None else 0
    buckets = _parameter_buckets(model)
    started = time.time()
    torch.cuda.reset_peak_memory_stats(device)
    scattered = [scatter(data, [target_gpu])[0] for data in batches]
    losses = [model(return_loss=True, **data) for data in scattered]
    flat_losses = [flatten_losses(item) for item in losses]

    grouped_keys = classify_losses(flat_losses[0])
    grouped_key_sets = {
        group: sorted(keys) for group, keys in grouped_keys.items()}
    for other in flat_losses[1:]:
        other_sets = {
            group: sorted(keys)
            for group, keys in classify_losses(other).items()}
        if other_sets != grouped_key_sets:
            raise RuntimeError('loss keys differ across fixed microbatches')
    all_keys = sorted(key for keys in grouped_keys.values() for key in keys)

    groups = {
        'total': all_keys,
        'main_detection': grouped_keys['main_dense_head'] +
        grouped_keys['main_aux'],
        'query_cls_box': grouped_keys['query_final'] +
        grouped_keys['query_d0'] + grouped_keys['query_d1'],
    }
    groups.update(grouped_keys)
    result = {
        'checkpoint': str(checkpoint_name),
        'microbatch_indices': indices,
        'microbatch_sample_ids': [
            _batch_sample_ids(data, len(indices[index]))
            for index, data in enumerate(batches)
        ],
        'loss_values': [_loss_values(item) for item in losses],
        'flat_loss_values': [
            {key: float(value.detach().cpu()) for key, value in item.items()}
            for item in flat_losses],
        'loss_groups': groups,
        'modules': list(MODULE_GROUPS),
        'ga2_definition': '0.5*g(microbatch_1)+0.5*g(microbatch_2)',
        'microbatch_training_scale': 0.5,
        'amp': False,
        'grad_is_pre_clip': True,
        'clip_max_norm': max_norm,
        'detector_flags': {
            'use_box3d_supervision': bool(model.use_box3d_supervision),
            'ped_center_head': type(model.ped_center_head).__name__
            if model.ped_center_head is not None else None,
            'pts_bbox_head': type(model.pts_bbox_head).__name__,
            'pts_bbox_head_param_count': sum(
                1 for _ in model.pts_bbox_head.parameters()),
            'pts_bbox_head_requires_grad_count': sum(
                1 for p in model.pts_bbox_head.parameters()
                if p.requires_grad),
            'writer_param_count': sum(
                1 for _ in model.object_bev_writer.parameters()),
            'writer_requires_grad_count': sum(
                1 for p in model.object_bev_writer.parameters()
                if p.requires_grad),
        },
        'gradients': {},
    }

    for group, keys in groups.items():
        scalar_1 = loss_sum(flat_losses[0], keys)
        scalar_2 = loss_sum(flat_losses[1], keys)
        ga2_scalar = 0.5 * scalar_1 + 0.5 * scalar_2
        result['gradients'][group] = {
            'keys': keys,
            'micro1': _backward_stats(
                model, buckets, scalar_1, TRACKED_PARAMS),
            'micro2': _backward_stats(
                model, buckets, scalar_2, TRACKED_PARAMS),
            'ga2': _backward_stats(
                model, buckets, ga2_scalar, TRACKED_PARAMS),
        }

    result['peak_allocated_mib'] = float(
        torch.cuda.max_memory_allocated(device) / (1024.0 ** 2))
    result['elapsed_seconds'] = time.time() - started
    # Backward is global rather than additive across module buckets; use the
    # parameter-level snapshot again for an exact total norm.
    model.zero_grad(set_to_none=True)
    torch.autograd.backward(
        0.5 * loss_sum(flat_losses[0], all_keys) +
        0.5 * loss_sum(flat_losses[1], all_keys),
        retain_graph=True)
    all_grads = [
        param.grad.detach().norm(2).item()
        for param in model.parameters()
        if param.requires_grad and param.grad is not None
    ]
    result['ga2_total_grad_norm'] = math.sqrt(
        sum(value * value for value in all_grads))
    result['clip_scale'] = min(1.0, max_norm / result['ga2_total_grad_norm'])
    model.zero_grad(set_to_none=True)
    del losses, flat_losses, scattered
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', action='append', required=True,
                        help='repeat; evaluated in the supplied order')
    parser.add_argument('--out', required=True)
    parser.add_argument('--gpu', type=int, default=0,
                        help='logical device after CUDA_VISIBLE_DEVICES')
    parser.add_argument('--indices', default='0,1,64,65',
                        help='comma-separated two B2 microbatch index pairs')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()

    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if visible not in ALLOWED_VISIBLE_GPUS:
        raise RuntimeError(
            'probe requires CUDA_VISIBLE_DEVICES in {}; got {!r}'.format(
                sorted(ALLOWED_VISIBLE_GPUS), visible))
    if torch.cuda.device_count() <= args.gpu:
        raise RuntimeError('logical GPU {} unavailable'.format(args.gpu))

    from mmcv import Config
    output_path = Path(args.out)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    (output_path.parent / 'figures').mkdir(exist_ok=True)
    cfg = Config.fromfile(args.config)
    cfg.model.meta_info = {
        'figures_path': str(Path(args.out).parent / 'figures'),
        'project_name': 'TJ4D',
    }
    values = [int(item) for item in args.indices.split(',') if item]
    if len(values) != 4:
        raise ValueError('--indices must contain exactly four dataset indices')
    indices = [values[:2], values[2:]]
    dataset, batches = _materialize_batches(cfg, indices, args.seed)

    output = {
        'status': 'running',
        'config': str(Path(args.config).resolve()),
        'checkpoints': [str(Path(p).resolve()) for p in args.checkpoint],
        'dataset_size': len(dataset),
        'indices': indices,
        'seed': args.seed,
        'batch_size': len(indices[0]),
        'seq_len': int(cfg.model.seq_len),
        'probes': [],
    }
    for checkpoint_path in args.checkpoint:
        model, checkpoint, load_report = _build_model(
            cfg, dataset, checkpoint_path, args.gpu)
        reset_report = _state_dict_load(model, checkpoint)
        probe = probe_checkpoint(
            model, batches, indices, checkpoint_path,
            float(cfg.optimizer_config.grad_clip.max_norm))
        probe['checkpoint_meta'] = checkpoint.get('meta')
        probe['load_report'] = load_report
        probe['reset_report'] = reset_report
        output['probes'].append(probe)
        del model, checkpoint
        torch.cuda.empty_cache()

    output['status'] = 'completed'
    with output_path.open('w') as handle:
        json.dump(output, handle, indent=2, sort_keys=True)
    print(json.dumps({
        'status': output['status'],
        'out': str(output_path.resolve()),
        'checkpoints': output['checkpoints'],
    }, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
