#!/usr/bin/env python3
"""Export a persistent frozen-producer detection-head cache on GPU 4.

The exported unit is the current-frame tensor consumed by ``pts_bbox_head``
(``[C,y,x]``), post-pipeline current-frame GT, and provenance.  The producer is
never trained.  Augmentation randomness is tied to ``seed + source_index`` so
the cache is reproducible and resumable.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import training_old_version
training_old_version.use_old_version()

from tools import dense_head_cache as cache_contract


LEGACY_SOURCE_LOSS_CONSTANTS = {
    'rangeview_foreground.ce_loss.pos_weight': 2.13,
    'proposal_layer_former.ce_loss.pos_weight': 2.13,
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--config', default=str(ROOT / (
            'configs/r4det/'
            'TJ4D-R4Det_dense_head_c0_control_20261020.py')))
    parser.add_argument(
        '--checkpoint', default=(
            '/data/lurui/work_dirs/'
            'gpmsf_formal24e_armA_dense_bptt1_seed0/epoch_16.pth'))
    parser.add_argument('--out', required=True)
    parser.add_argument('--gpu', type=int, default=4)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--min-free-gib', type=float, default=8.0)
    parser.add_argument('--progress-every', type=int, default=25)
    parser.add_argument('--head-replay-probe-frames', type=int, default=8)
    parser.add_argument(
        '--quant-mode', choices=tuple(cache_contract.QUANT_MODES),
        default='uint8_sparse')
    parser.add_argument('--allow-dirty', action='store_true')
    return parser.parse_args()


def source_file_hashes():
    return cache_contract.dataflow_file_hashes()


def read_progress(path):
    entries = {}
    if not path.exists():
        return entries
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError as error:
            raise RuntimeError(
                f'malformed cache progress line {line_number}: {error}')
        entries[int(entry['index'])] = entry
    return entries


def append_progress(path, entry):
    with path.open('a') as stream:
        stream.write(json.dumps(entry, sort_keys=True) + '\n')
        stream.flush()
        os.fsync(stream.fileno())


def validate_legacy_source_loss_constants(state):
    """Consume only the two old BCE buffers after exact value validation."""
    import torch

    expected = torch.tensor([2.13], dtype=torch.float32)
    for key, value in LEGACY_SOURCE_LOSS_CONSTANTS.items():
        if key not in state:
            raise RuntimeError(f'missing legacy source loss constant: {key}')
        current = state[key]
        if (not torch.is_tensor(current) or tuple(current.shape) != (1,) or
                not torch.equal(current.detach().cpu().float(), expected)):
            raise RuntimeError(
                f'legacy source loss constant changed: {key}={current!r}')
        del state[key]


def flatten_tensors(value):
    if isinstance(value, torch.Tensor):
        return [value]
    if isinstance(value, (list, tuple)):
        result = []
        for item in value:
            result.extend(flatten_tensors(item))
        return result
    return []


def head_replay_metrics(head, original, replay):
    """Compare frozen source-head outputs on original and int8-replayed BEV."""
    import torch

    with torch.no_grad():
        outputs_a = head([original.unsqueeze(0)])
        outputs_b = head([replay.unsqueeze(0)])
    tensors_a = flatten_tensors(outputs_a)
    tensors_b = flatten_tensors(outputs_b)
    if len(tensors_a) != len(tensors_b):
        raise RuntimeError('source head replay output structure mismatch')
    absolute = []
    for left, right in zip(tensors_a, tensors_b):
        if left.shape != right.shape:
            raise RuntimeError('source head replay output shape mismatch')
        absolute.append((left.float() - right.float()).abs())
    all_error = torch.cat([value.flatten() for value in absolute])
    cls_a, cls_b = outputs_a[0][0], outputs_b[0][0]
    bbox_a, bbox_b = outputs_a[1][0], outputs_b[1][0]
    metrics = dict(
        output_max_abs_error=float(all_error.max()),
        output_mean_abs_error=float(all_error.mean()),
        cls_top1_agreement=float(
            (cls_a.argmax(dim=1) == cls_b.argmax(dim=1)).float().mean()),
        cls_mean_abs_error=float((cls_a - cls_b).abs().mean()),
        bbox_mean_abs_error=float((bbox_a - bbox_b).abs().mean()))
    if outputs_a[2] is not None:
        dir_a, dir_b = outputs_a[2][0], outputs_b[2][0]
        metrics['dir_top1_agreement'] = float(
            (dir_a.argmax(dim=1) == dir_b.argmax(dim=1)).float().mean())
    return metrics


def build_source_model(config_path, checkpoint_path):
    import logging
    from mmcv import Config
    from mmcv.utils import get_logger
    from mmdet3d.models import build_model

    cfg = Config.fromfile(str(config_path))
    cfg.model.pretrained = None
    get_logger('mmcv', log_level=logging.ERROR)
    before = logging.root.manager.disable
    logging.disable(logging.INFO)
    try:
        model = build_model(
            cfg.model, train_cfg=cfg.get('train_cfg'),
            test_cfg=cfg.get('test_cfg'))
    finally:
        logging.disable(before)

    checkpoint = cache_contract.torch.load(
        str(checkpoint_path), map_location='cpu')
    if 'state_dict' not in checkpoint:
        raise ValueError('source checkpoint has no state_dict')
    state = {}
    for key, value in checkpoint['state_dict'].items():
        key = key[7:] if key.startswith('module.') else key
        state[key] = value

    validate_legacy_source_loss_constants(state)

    # These legacy geometry constants are non-persistent in the current model.
    for key in (
            'cross_attention.offset_bounds',
            'cross_attention.z_refs',
            'cross_attention._pos_enc'):
        if key not in state:
            continue
        value = model
        for field in key.split('.'):
            value = getattr(value, field)
        if not cache_contract.torch.equal(state[key].cpu(), value.cpu()):
            raise RuntimeError('source geometry constant changed: ' + key)
        del state[key]

    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected:
        raise RuntimeError(f'unexpected source checkpoint keys: {unexpected[:8]}')
    if missing:
        raise RuntimeError(f'missing source checkpoint keys: {missing[:8]}')
    actual_digest = cache_contract.tensor_state_digest(model.state_dict())
    expected_digest = cache_contract.tensor_state_digest(state)
    if actual_digest != expected_digest:
        raise RuntimeError(
            'loaded source state digest differs from checkpoint: '
            f'{actual_digest} vs {expected_digest}')
    model.eval()
    return model, cfg, actual_digest


def build_train_dataset(config_path):
    from mmcv import Config
    from mmdet3d.datasets import build_dataset

    cfg = Config.fromfile(str(config_path))
    spec = copy.deepcopy(cfg.data.train)
    if spec.get('type') == 'RepeatDataset':
        spec = copy.deepcopy(spec.dataset)
    spec['test_mode'] = False
    spec.pop('samples_per_gpu', None)
    dataset = build_dataset(spec)
    ann_path = Path(dataset.ann_file)
    if not ann_path.is_absolute():
        ann_path = ROOT / ann_path
    if not ann_path.exists():
        raise FileNotFoundError(ann_path)
    return dataset, cache_contract.sha256_file(ann_path)


def main():
    args = parse_args()
    gpu = cache_contract.require_gpu(args.gpu)
    git_dirty = bool(cache_contract.git_value('status', '--porcelain'))
    if git_dirty and not args.allow_dirty:
        raise RuntimeError('formal cache export requires a clean git tree')
    import torch
    from mmcv.parallel import collate, scatter

    config_path = Path(args.config).resolve()
    checkpoint_path = Path(args.checkpoint).resolve()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / 'manifest.json'
    if manifest_path.exists():
        raise RuntimeError('completed cache already exists; no overwrite')
    dataflow_hashes = cache_contract.dataflow_file_hashes()
    cache_contract.verify_dataflow_manifest(dict(
        dataflow_base_commit=cache_contract.DATAFLOW_BASE_COMMIT,
        dataflow_file_sha256=dataflow_hashes))
    free = shutil.disk_usage(out).free
    if free < args.min_free_gib * 2 ** 30:
        raise RuntimeError('destination is already below the disk reserve')

    model, cfg, source_digest = build_source_model(
        config_path, checkpoint_path)
    dataset, ann_sha256 = build_train_dataset(config_path)
    dataset_count = len(dataset)
    if dataset_count <= 0:
        raise RuntimeError('empty training dataset')
    selected = list(range(dataset_count))
    if args.limit:
        selected = selected[:args.limit]
    if not selected:
        raise RuntimeError('no frames selected')

    provenance = dict(
        version=1,
        status='partial',
        started_at=cache_contract.utc_now(),
        source_config=str(config_path),
        source_config_sha256=cache_contract.sha256_file(config_path),
        source_checkpoint=str(checkpoint_path),
        source_checkpoint_sha256=cache_contract.sha256_file(checkpoint_path),
        source_parameter_sha256=source_digest,
        source_commit=cache_contract.git_value('rev-parse', 'HEAD'),
        source_tree=cache_contract.git_value('rev-parse', 'HEAD^{tree}'),
        branch=cache_contract.git_value('rev-parse', '--abbrev-ref', 'HEAD'),
        source_git_dirty=git_dirty,
        dataflow_base_commit=cache_contract.DATAFLOW_BASE_COMMIT,
        dataflow_file_sha256=source_file_hashes(),
        dataset_ann_file=str(Path(dataset.ann_file).resolve()),
        dataset_ann_sha256=ann_sha256,
        dataset_count=dataset_count,
        requested_indices=selected,
        augmentation_seed_rule='set_deterministic_seed(seed + source_index)',
        seed=args.seed,
        legacy_box3d=training_old_version.get_old_version(),
        quantisation=cache_contract.QUANT_MODES[args.quant_mode],
        quant_mode=args.quant_mode,
        gpu=gpu,
    )
    provenance_path = out / 'provenance.json'
    if provenance_path.exists():
        old = cache_contract.read_json(provenance_path)
        keys = (
            'source_config_sha256', 'source_checkpoint_sha256',
            'source_parameter_sha256', 'source_commit', 'source_tree',
            'source_git_dirty', 'dataset_ann_sha256',
            'dataflow_base_commit', 'dataflow_file_sha256',
            'requested_indices', 'seed', 'legacy_box3d', 'quantisation',
            'quant_mode')
        if any(old.get(key) != provenance.get(key) for key in keys):
            raise RuntimeError('existing partial cache provenance mismatch')
        provenance = old
    else:
        cache_contract.write_json(provenance_path, provenance)

    progress_path = out / 'index.jsonl'
    entries = read_progress(progress_path)
    for index, entry in list(entries.items()):
        path = out / entry['path']
        if not path.exists():
            entries.pop(index)
            continue
        if cache_contract.sha256_file(path) != entry['sha256']:
            raise RuntimeError(f'partial cache file changed: {path}')

    model = model.to('cuda')
    started = time.time()
    completed = 0
    for order, index in enumerate(selected):
        if index in entries:
            continue
        cache_contract.set_deterministic_seed(args.seed + index)
        data = scatter(collate([dataset[index]], samples_per_gpu=1), [0])[0]
        with torch.no_grad():
            _, observation = model.simple_test(
                data['points'], data['img_metas'], data['img'],
                return_box_query_inputs=True)
        bev = observation['bev'][0]
        gt_boxes = data['gt_bboxes_3d'][0][-1].tensor.detach().cpu().float()
        gt_labels = data['gt_labels_3d'][0][-1].detach().cpu().long()
        if gt_boxes.shape[0] != gt_labels.shape[0]:
            raise RuntimeError('pipeline GT box/label count mismatch')
        if not torch.isfinite(gt_boxes).all():
            raise RuntimeError('pipeline GT contains non-finite coordinates')
        if args.quant_mode == 'uint8_sparse':
            (q, scale, lower, outlier_index, outlier_value,
             quant_error) = cache_contract.quantize_bev_robust_sparse(bev)
            replay = cache_contract.dequantize_bev_robust_sparse(
                q, scale, lower, outlier_index, outlier_value).to('cuda')
            arrays = dict(
                bev_q=q, bev_scale=scale, bev_lower=lower,
                bev_outlier_index=outlier_index,
                bev_outlier_value=outlier_value)
        else:
            bits = 8 if args.quant_mode == 'uint8' else 16
            q, scale, minimum, quant_error = cache_contract.quantize_bev(
                bev, bits=bits)
            replay = cache_contract.dequantize_bev(
                q, scale, minimum).to('cuda')
            arrays = dict(
                bev_q=q, bev_scale=scale, bev_minimum=minimum)
        replay_metrics = None
        prior_probe_count = sum(
            'head_replay_metrics' in item for item in entries.values())
        if prior_probe_count < args.head_replay_probe_frames:
            replay_metrics = head_replay_metrics(
                model.pts_bbox_head, bev.detach(), replay)
        sample_id = int(dataset.data_infos[index]['image']['image_idx'])
        path = out / f'{index:06d}.npz'
        temporary = path.with_name(path.name + '.tmp')
        arrays.update(
            gt_boxes=gt_boxes.numpy(), gt_labels=gt_labels.numpy(),
            index=np.asarray(index, dtype='int64'),
            sample_id=np.asarray(sample_id, dtype='int64'))
        with temporary.open('wb') as stream:
            np.savez_compressed(stream, **arrays)
        os.replace(temporary, path)
        entry = dict(
            index=index, sample_id=sample_id, path=path.name,
            sha256=cache_contract.sha256_file(path),
            bytes=path.stat().st_size, gt_count=int(gt_labels.numel()),
            source_dtype=str(bev.dtype), stored_dtype=str(q.dtype),
            quant_error=quant_error)
        if replay_metrics is not None:
            entry['head_replay_metrics'] = replay_metrics
        append_progress(progress_path, entry)
        entries[index] = entry
        completed += 1
        if completed == 1 or completed % args.progress_every == 0:
            elapsed = time.time() - started
            rate = completed / max(elapsed, 1e-9)
            remaining = len(selected) - len(entries)
            print(
                f'export {len(entries)}/{len(selected)} index={index} '
                f'rate={rate:.2f} frame/s eta={remaining / max(rate, 1e-9):.0f}s '
                f'free={shutil.disk_usage(out).free / 2**30:.1f}GiB',
                flush=True)
        torch.cuda.empty_cache()

    if set(entries) != set(selected):
        raise RuntimeError('partial cache does not cover the requested indices')
    ordered_entries = [entries[index] for index in selected]
    errors = [entry['quant_error'] for entry in ordered_entries]
    mean_abs = sum(item['mean_abs_error'] for item in errors) / len(errors)
    rmse = math.sqrt(
        sum(item['rmse'] ** 2 for item in errors) / len(errors))
    replay_rows = [
        entry['head_replay_metrics'] for entry in ordered_entries
        if 'head_replay_metrics' in entry
    ]
    source_dtypes = sorted({
        entry['source_dtype'] for entry in ordered_entries
    })
    if len(source_dtypes) != 1:
        raise RuntimeError(f'mixed source BEV dtypes: {source_dtypes}')
    stored_dtypes = sorted({
        entry['stored_dtype'] for entry in ordered_entries
    })
    if len(stored_dtypes) != 1:
        raise RuntimeError(f'mixed stored BEV dtypes: {stored_dtypes}')
    replay_summary = None
    if replay_rows:
        replay_summary = dict(
            frames=len(replay_rows),
            output_max_abs_error=max(
                row['output_max_abs_error'] for row in replay_rows),
            output_mean_abs_error=sum(
                row['output_mean_abs_error'] for row in replay_rows) /
            len(replay_rows),
            cls_mean_abs_error=sum(
                row['cls_mean_abs_error'] for row in replay_rows) /
            len(replay_rows),
            bbox_mean_abs_error=sum(
                row['bbox_mean_abs_error'] for row in replay_rows) /
            len(replay_rows),
            cls_top1_agreement_min=min(
                row['cls_top1_agreement'] for row in replay_rows),
            cls_top1_agreement_mean=sum(
                row['cls_top1_agreement'] for row in replay_rows) /
            len(replay_rows))
        dir_rows = [
            row['dir_top1_agreement'] for row in replay_rows
            if 'dir_top1_agreement' in row
        ]
        if dir_rows:
            replay_summary['dir_top1_agreement_min'] = min(dir_rows)
            replay_summary['dir_top1_agreement_mean'] = (
                sum(dir_rows) / len(dir_rows))
    quantization = dict(
        scheme=cache_contract.QUANT_MODES[args.quant_mode],
        bits=8 if args.quant_mode != 'uint16' else 16,
        bev_shape=list(cache_contract.BEV_SHAPE),
        source_dtype=source_dtypes[0],
        stored_dtype=stored_dtypes[0],
        per_channel_scale_and_minimum=True,
        mean_abs_error=mean_abs,
        rmse=rmse,
        max_abs_error=max(item['max_abs_error'] for item in errors))
    if args.quant_mode == 'uint8_sparse':
        quantization.update(
            robust_lower_quantile=cache_contract.ROBUST_LOWER_QUANTILE,
            robust_upper_quantile=cache_contract.ROBUST_UPPER_QUANTILE,
            outlier_dtype='float32',
            outlier_index_dtype='int32',
            mean_outlier_count=sum(
                item['outlier_count'] for item in errors) / len(errors),
            mean_outlier_fraction=sum(
                item['outlier_fraction'] for item in errors) / len(errors))
    manifest = dict(
        version=1,
        completed_at=cache_contract.utc_now(),
        split='train',
        full_dataset=selected == list(range(dataset_count)),
        dataset_count=dataset_count,
        count=len(selected),
        indices=selected,
        classes=list(dataset.CLASSES),
        files=ordered_entries,
        source_config=provenance['source_config'],
        source_config_sha256=provenance['source_config_sha256'],
        source_checkpoint=provenance['source_checkpoint'],
        source_checkpoint_sha256=provenance['source_checkpoint_sha256'],
        source_parameter_sha256=provenance['source_parameter_sha256'],
        source_commit=provenance['source_commit'],
        source_tree=provenance['source_tree'],
        branch=provenance['branch'],
        source_git_dirty=provenance['source_git_dirty'],
        dataflow_base_commit=provenance['dataflow_base_commit'],
        dataflow_file_sha256=provenance['dataflow_file_sha256'],
        dataset_ann_file=provenance['dataset_ann_file'],
        dataset_ann_sha256=provenance['dataset_ann_sha256'],
        seed=provenance['seed'],
        augmentation_seed_rule=provenance['augmentation_seed_rule'],
        legacy_box3d=provenance['legacy_box3d'],
        pipeline_gt_coordinates_verified=True,
        quantization=quantization,
        head_replay_probe=replay_summary,
        gpu=gpu,
        runtime_seconds=time.time() - started,
        bytes=sum(entry['bytes'] for entry in ordered_entries),
    )
    cache_contract.write_json(manifest_path, manifest)
    provenance['status'] = 'completed'
    provenance['completed_at'] = manifest['completed_at']
    cache_contract.write_json(provenance_path, provenance)
    print(json.dumps({
        key: manifest[key] for key in (
            'count', 'dataset_count', 'full_dataset', 'bytes',
            'quantization', 'runtime_seconds')}, indent=2))


if __name__ == '__main__':
    main()
