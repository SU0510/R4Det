#!/usr/bin/env python3
"""Train matched fresh C0/G dense heads from a persistent BEV cache on GPU 4.

Both heads see the same cached tensor, the same GT, and the same index order in
one process.  They are initialised from the same reset RNG seed and their
initial state digests must match before any optimiser step.  No producer or old
dense-head parameter is loaded into either training arm.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import training_old_version
training_old_version.use_old_version()

import torch

from tools import dense_head_cache as cache_contract


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache-dir', required=True)
    parser.add_argument(
        '--c0-config', default=str(ROOT / (
            'configs/r4det/'
            'TJ4D-R4Det_dense_head_c0_control_20261020.py')))
    parser.add_argument(
        '--g-config', default=str(ROOT / (
            'configs/r4det/'
            'TJ4D-R4Det_dense_head_g_legacy_geomfix_20261021.py')))
    parser.add_argument(
        '--source-checkpoint', default=(
            '/data/lurui/work_dirs/'
            'gpmsf_formal24e_armA_dense_bptt1_seed0/epoch_16.pth'))
    parser.add_argument('--work-dir', required=True)
    parser.add_argument('--gpu', type=int, default=4)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=4)
    parser.add_argument('--accumulate', type=int, default=4)
    parser.add_argument('--lr', type=float, default=1.5e-4)
    parser.add_argument('--weight-decay', type=float, default=0.01)
    parser.add_argument('--num-workers', type=int, default=2)
    parser.add_argument('--max-steps', type=int, default=0)
    parser.add_argument('--smoke-report')
    parser.add_argument('--allow-partial-cache', action='store_true')
    parser.add_argument('--verify-cache-hashes', action='store_true')
    parser.add_argument('--resume', action='store_true')
    return parser.parse_args()


def build_config_head(config_path, train_cfg, test_cfg):
    """Build the configured head, not the source model or its weights."""
    from mmcv import Config
    from mmdet3d.models.builder import build_head

    cfg = Config.fromfile(str(config_path))
    head_cfg = copy.deepcopy(dict(cfg.model.pts_bbox_head))
    head_cfg['train_cfg'] = copy.deepcopy(train_cfg)
    head_cfg['test_cfg'] = copy.deepcopy(test_cfg)
    head = build_head(head_cfg)
    return head, cfg


def initialise_from_seed(head, seed):
    cache_contract.set_deterministic_seed(seed)
    head.init_weights()
    return cache_contract.head_state_digest(head)


def checkpoint_head_digest(checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    state = {}
    for key, value in checkpoint['state_dict'].items():
        key = key[7:] if key.startswith('module.') else key
        if key.startswith('pts_bbox_head.'):
            state[key[len('pts_bbox_head.'):]] = value
    if not state:
        raise RuntimeError('source checkpoint has no pts_bbox_head state')
    return cache_contract.tensor_state_digest(state)


def boxes_for_loss(tensor, device):
    from mmdet3d.core.bbox import LiDARInstance3DBoxes
    return LiDARInstance3DBoxes(tensor.to(device), box_dim=7)


def run_epoch(heads, optimizers, schedulers, loader, device, epoch,
              accumulate, log_every=10):
    totals = {name: 0.0 for name in heads}
    counts = {name: 0 for name in heads}
    logs = {name: {} for name in heads}
    grad_norms = {name: [] for name in heads}
    started = time.time()
    for name in heads:
        heads[name].train()
        optimizers[name].zero_grad(set_to_none=True)

    for step, sample in enumerate(loader, 1):
        bev = sample['bev'].unsqueeze(0).to(device, non_blocking=True)
        gt_boxes = [boxes_for_loss(sample['gt_boxes'], device)]
        gt_labels = [sample['gt_labels'].to(device, non_blocking=True)]
        metas = [dict(box_type_3d=gt_boxes[0].__class__)]
        for name in heads:
            head = heads[name]
            outputs = head([bev])
            losses = head.loss(
                outputs[0], outputs[1], outputs[2], gt_boxes, gt_labels, metas)
            if losses is None:
                raise RuntimeError(f'{name} produced no loss at step {step}')
            total, current_logs = cache_contract.sum_detection_losses(losses)
            (total / accumulate).backward()
            totals[name] += float(total.detach().cpu())
            counts[name] += 1
            for key, value in current_logs.items():
                logs[name][key] = logs[name].get(key, 0.0) + value
        if step % accumulate == 0:
            for name in heads:
                norm = torch.nn.utils.clip_grad_norm_(
                    heads[name].parameters(), 35.0)
                if not math.isfinite(float(norm)):
                    raise RuntimeError(f'non-finite {name} gradient norm')
                grad_norms[name].append(float(norm))
                optimizers[name].step()
                schedulers[name].step()
                optimizers[name].zero_grad(set_to_none=True)
        if step % log_every == 0 or step == len(loader):
            elapsed = time.time() - started
            summary = ' '.join(
                f'{name}_loss={totals[name] / max(counts[name], 1):.5f}'
                for name in heads)
            print(
                f'epoch={epoch} step={step}/{len(loader)} '
                f'{summary} s/step={elapsed / step:.4f}', flush=True)
        del bev, gt_boxes, gt_labels, sample
    # Apply a partial final accumulation window exactly once.
    if len(loader) % accumulate:
        for name in heads:
            norm = torch.nn.utils.clip_grad_norm_(
                heads[name].parameters(), 35.0)
            if not math.isfinite(float(norm)):
                raise RuntimeError(f'non-finite {name} gradient norm')
            grad_norms[name].append(float(norm))
            optimizers[name].step()
            schedulers[name].step()
            optimizers[name].zero_grad(set_to_none=True)

    rows = {}
    for name in heads:
        rows[name] = dict(
            mean_loss=totals[name] / max(counts[name], 1),
            mean_losses={
                key: value / max(counts[name], 1)
                for key, value in logs[name].items()},
            mean_grad_norm=(
                sum(grad_norms[name]) / len(grad_norms[name])
                if grad_norms[name] else None),
            max_grad_norm=max(grad_norms[name]) if grad_norms[name] else None,
            samples=counts[name])
    return rows


def main():
    args = parse_args()
    gpu = cache_contract.require_gpu(args.gpu)
    import torch
    from torch.utils.data import DataLoader

    cache_dir = Path(args.cache_dir).resolve()
    work_dir = Path(args.work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    dataset = cache_contract.CachedHeadDataset(
        cache_dir, verify_hashes=args.verify_cache_hashes,
        allow_partial=args.allow_partial_cache, verify_dataflow=True)
    dataflow_hashes = cache_contract.verify_dataflow_manifest(
        dataset.manifest)
    source_checkpoint = Path(args.source_checkpoint).resolve()
    if not source_checkpoint.exists():
        raise FileNotFoundError(source_checkpoint)
    source_sha = cache_contract.sha256_file(source_checkpoint)
    if source_sha != dataset.manifest['source_checkpoint_sha256']:
        raise RuntimeError(
            'cache was not produced from the requested source checkpoint')

    from mmcv import Config

    c0_cfg_for_protocol = Config.fromfile(
        str(Path(args.c0_config).resolve()))
    train_cfg = c0_cfg_for_protocol.model.train_cfg.pts
    test_cfg = c0_cfg_for_protocol.model.test_cfg.pts

    c0, c0_cfg = build_config_head(args.c0_config, train_cfg, test_cfg)
    g, g_cfg = build_config_head(args.g_config, train_cfg, test_cfg)
    c0_digest = initialise_from_seed(c0, args.seed)
    g_digest = initialise_from_seed(g, args.seed)
    if c0_digest != g_digest:
        raise RuntimeError(
            f'fresh C0/G initial parameters differ: {c0_digest} vs {g_digest}')
    source_head_digest = checkpoint_head_digest(source_checkpoint)
    if c0_digest == source_head_digest:
        raise RuntimeError('fresh C0 accidentally reused source head weights')
    c0 = c0.to('cuda')
    g = g.to('cuda')
    heads = dict(C0=c0, G=g)
    optimizers = {
        name: torch.optim.AdamW(
            head.parameters(), lr=args.lr,
            betas=(0.95, 0.99), weight_decay=args.weight_decay)
        for name, head in heads.items()
    }
    updates_per_epoch = math.ceil(len(dataset) / args.accumulate)
    planned = max(1, args.epochs * updates_per_epoch)
    schedulers = {
        name: torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=planned, eta_min=args.lr * 1e-5)
        for name, optimizer in optimizers.items()
    }

    start_epoch = 1
    combined_latest = work_dir / 'latest_combined.pth'
    resume_payload = None
    if args.resume:
        if not combined_latest.exists():
            raise FileNotFoundError(combined_latest)
        resume = torch.load(combined_latest, map_location='cpu')
        resume_payload = resume
        c0.load_state_dict(resume['heads']['C0'])
        g.load_state_dict(resume['heads']['G'])
        for name in heads:
            optimizers[name].load_state_dict(resume['optimizers'][name])
            schedulers[name].load_state_dict(resume['schedulers'][name])
        start_epoch = int(resume.get('next_epoch', resume['epoch'] + 1))
        print(f'resumed after epoch {resume["epoch"]}', flush=True)
    elif combined_latest.exists():
        raise RuntimeError('work-dir already has a run; pass --resume or use a new dir')

    protocol = dict(
        started_at=cache_contract.utc_now(),
        gpu=gpu,
        cache_dir=str(cache_dir),
        cache_manifest_sha256=cache_contract.sha256_file(
            cache_dir / 'manifest.json'),
        cache_source_parameter_sha256=dataset.manifest[
            'source_parameter_sha256'],
        cache_source_commit=dataset.manifest.get('source_commit'),
        source_checkpoint=str(source_checkpoint),
        source_checkpoint_sha256=source_sha,
        source_head_parameter_sha256=source_head_digest,
        implementation_commit=cache_contract.git_value('rev-parse', 'HEAD'),
        implementation_tree=cache_contract.git_value('rev-parse', 'HEAD^{tree}'),
        branch=cache_contract.git_value('rev-parse', '--abbrev-ref', 'HEAD'),
        dataflow_base_commit=cache_contract.DATAFLOW_BASE_COMMIT,
        dataflow_file_sha256=dataflow_hashes,
        c0_config=str(Path(args.c0_config).resolve()),
        c0_config_sha256=cache_contract.sha256_file(
            Path(args.c0_config).resolve()),
        g_config=str(Path(args.g_config).resolve()),
        g_config_sha256=cache_contract.sha256_file(
            Path(args.g_config).resolve()),
        init_seed=args.seed,
        initial_head_parameter_sha256=c0_digest,
        initial_head_digests={'C0': c0_digest, 'G': g_digest},
        initial_differs_from_source_head=True,
        epochs=args.epochs,
        accumulate=args.accumulate,
        effective_batch=args.accumulate,
        lr=args.lr,
        weight_decay=args.weight_decay,
        dataset_count=len(dataset),
        cache_indices=dataset.manifest['indices'],
        cache_quantization=dataset.manifest['quantization'],
        cache_full_dataset=dataset.manifest['full_dataset'],
        no_producer_forward=True,
        no_source_head_weights=True,
        same_head_initialisation=True,
    )
    curve = []
    generator = torch.Generator()
    generator.manual_seed(args.seed)
    if resume_payload is not None:
        old_protocol = resume_payload['protocol']
        invariant_keys = (
            'cache_manifest_sha256', 'cache_source_parameter_sha256',
            'source_checkpoint_sha256', 'source_head_parameter_sha256',
            'dataflow_base_commit', 'dataflow_file_sha256',
            'c0_config_sha256', 'g_config_sha256', 'init_seed',
            'initial_head_parameter_sha256', 'initial_head_digests',
            'epochs', 'accumulate', 'lr', 'weight_decay',
            'dataset_count', 'cache_indices', 'cache_quantization',
            'cache_full_dataset')
        mismatch = [
            key for key in invariant_keys
            if old_protocol.get(key) != protocol.get(key)
        ]
        if mismatch:
            raise RuntimeError(
                'resume protocol mismatch: ' + ', '.join(mismatch))
        resumed_implementation_commit = protocol['implementation_commit']
        resumed_implementation_tree = protocol['implementation_tree']
        protocol = old_protocol
        history = list(protocol.get('resume_history', []))
        history.append(dict(
            resumed_at=cache_contract.utc_now(),
            implementation_commit=resumed_implementation_commit,
            implementation_tree=resumed_implementation_tree))
        protocol['resume_history'] = history
        curve = list(resume_payload.get('curve', []))
        if 'generator_state' in resume_payload:
            generator.set_state(resume_payload['generator_state'])
    cache_contract.write_json(work_dir / 'run_protocol.json', protocol)

    smoke = dict(
        passed=False, initial_head_digests=protocol['initial_head_digests'],
        source_head_parameter_sha256=source_head_digest,
        gpu=gpu, cache_manifest_sha256=protocol['cache_manifest_sha256'])
    step_budget = args.max_steps
    smoke_started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(start_epoch, args.epochs + 1):
        permutation = torch.randperm(len(dataset), generator=generator).tolist()
        loader = DataLoader(
            dataset, batch_size=1, sampler=permutation,
            num_workers=args.num_workers, pin_memory=True,
            persistent_workers=False,
            collate_fn=lambda samples: samples[0])
        if step_budget:
            from itertools import islice
            loader = islice(loader, step_budget)
            # ``run_epoch`` needs a length; expose the bounded count.
            class _Bounded:
                def __init__(self, iterator, length):
                    self.iterator = iterator
                    self.length = length
                def __len__(self):
                    return self.length
                def __iter__(self):
                    return self.iterator
            loader = _Bounded(loader, min(step_budget, len(dataset)))
        row = run_epoch(
            heads, optimizers, schedulers, loader, 'cuda', epoch,
            args.accumulate)
        row['epoch'] = epoch
        curve.append(row)
        print(json.dumps(row, indent=2), flush=True)
        if step_budget:
            smoke.update(
                passed=True, seconds=time.monotonic() - smoke_started,
                steps=min(step_budget, len(dataset)), curve=row,
                peak_cuda_mib=torch.cuda.max_memory_allocated() / 2**20)
            if args.smoke_report:
                cache_contract.write_json(args.smoke_report, smoke)
            print(json.dumps(smoke, indent=2))
            return

        combined = dict(
            epoch=epoch,
            next_epoch=epoch + 1,
            generator_state=generator.get_state(),
            heads={name: head.state_dict() for name, head in heads.items()},
            optimizers={name: opt.state_dict()
                        for name, opt in optimizers.items()},
            schedulers={name: sch.state_dict()
                        for name, sch in schedulers.items()},
            protocol=protocol,
            curve=curve)
        torch.save(combined, combined_latest)
        merged = {}
        for name, head in heads.items():
            merged[name] = cache_contract.merge_head_checkpoint(
                source_checkpoint, head.state_dict(),
                work_dir / f'merged_{name.lower()}_epoch_{epoch}.pth',
                provenance=dict(
                    arm=name, epoch=epoch,
                    source_checkpoint_sha256=source_sha,
                    cache_manifest_sha256=protocol['cache_manifest_sha256'],
                    initial_parameter_sha256=c0_digest,
                    trained_head_parameter_sha256=
                    cache_contract.head_state_digest(head),
                    zero_source_head_weights=True))
        row['merged_checkpoints'] = merged
        cache_contract.write_json(work_dir / 'train_curve.json', curve)
        cache_contract.write_json(work_dir / 'run_protocol.json', protocol)

    protocol['completed_at'] = cache_contract.utc_now()
    protocol['final_epoch'] = args.epochs
    cache_contract.write_json(work_dir / 'run_protocol.json', protocol)
    print('training complete', flush=True)


if __name__ == '__main__':
    main()
