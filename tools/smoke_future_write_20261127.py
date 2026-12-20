import argparse
import hashlib
import json
import os
import random
import sys
import time
from unittest.mock import patch

ROOT = '/data/lurui/source/r4det_laca_sgcb_20261105'
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
os.environ['PYTHONPATH'] = ROOT + os.pathsep + os.environ.get('PYTHONPATH', '')

import numpy as np
import torch
from mmcv import Config
from mmcv.parallel import MMDataParallel, scatter
from mmcv.runner import load_checkpoint
from mmdet.utils import compat_cfg, setup_multi_processes
from mmdet3d.datasets import build_dataloader, build_dataset
from mmdet3d.models import build_model


BASE_CONFIG = ('configs/r4det/'
               'TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb.py')
ARM_CONFIG = ('configs/r4det/'
              'TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_future_write.py')


def reset_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def scalar(value):
    if isinstance(value, (list, tuple)):
        value = sum(value)
    if torch.is_tensor(value):
        return float(value.detach().cpu())
    return float(value)


def move_to_cpu(value):
    if torch.is_tensor(value):
        return value.cpu()
    if isinstance(value, dict):
        return type(value)((key, move_to_cpu(item))
                           for key, item in value.items())
    if isinstance(value, list):
        return [move_to_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(move_to_cpu(item) for item in value)
    return value


def bn_digest(module):
    digest = hashlib.sha256()
    for name, value in module.named_buffers():
        if ('running_mean' in name or 'running_var' in name
                or 'num_batches_tracked' in name):
            digest.update(name.encode())
            digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def grad_sums(module, names):
    named = dict(module.named_parameters())
    result = {}
    for name in names:
        if name not in named:
            continue
        grad = named[name].grad
        result[name] = None if grad is None else float(grad.abs().sum().cpu())
    return result


def build_runner(config_path, checkpoint, work_dir, seed, device='cuda',
                 batch_size=None):
    cfg = Config.fromfile(config_path)
    cfg = compat_cfg(cfg)
    setup_multi_processes(cfg)
    cfg.model.pretrained = None
    os.makedirs(os.path.join(work_dir, 'figures_path'), exist_ok=True)
    cfg.model.update(meta_info=dict(
        figures_path=os.path.join(work_dir, 'figures_path'),
        project_name='TJ4D_future_write_smoke'))
    cfg.gpu_ids = [0]
    cfg.data.train.test_mode = False
    if batch_size is not None:
        cfg.data.samples_per_gpu = batch_size
    reset_seed(seed)
    dataset = build_dataset(cfg.data.train)
    loader = build_dataloader(
        dataset, samples_per_gpu=cfg.data.samples_per_gpu,
        workers_per_gpu=0, dist=False, shuffle=False)
    reset_seed(seed)
    model = build_model(cfg.model, train_cfg=cfg.get('train_cfg'),
                        test_cfg=cfg.get('test_cfg'))
    load_checkpoint(model, checkpoint, map_location='cpu', strict=False)
    if device == 'cpu':
        model = model.cpu()
    else:
        model = MMDataParallel(model, device_ids=[0])
    model.train()
    return loader, model


def run_one(config_path, checkpoint, work_dir, seed, device='cuda',
            batch_size=None, batch_data=None):
    loader, model = build_runner(
        config_path, checkpoint, work_dir, seed, device, batch_size)
    reset_seed(seed)
    data = batch_data if batch_data is not None else next(iter(loader))
    if device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    start = time.time()
    reset_seed(seed)
    if device == 'cpu':
        data = move_to_cpu(scatter(data, [-1])[0])
        with patch('torch.cuda.is_available', return_value=False):
            losses = model(return_loss=True, **data)
    else:
        losses = model(return_loss=True, **data)
    # Exercise the REAL runner parse path (train_step -> _parse_losses_fused):
    # raw forward_train output is pre-parse, so dtype/shape defects that only
    # the runner hits (e.g. int64 stats, 2026-11-29 launch incident) were
    # invisible to this gate suite until the formal launch. (§253.5)
    from mmdet3d.models.detectors.base import Base3DDetector
    from math import isfinite as _isfinite
    try:
        _, parse_log_vars, _ = Base3DDetector._parse_losses_fused(losses)
        parse_ok = all(_isfinite(v) for v in parse_log_vars.values())
        parse_error = ''
    except Exception as exc:  # noqa: BLE001
        parse_ok = False
        parse_error = str(exc)[:200]
    total = 0.0
    for key, value in losses.items():
        if isinstance(value, (list, tuple)):
            value = sum(value)
        if torch.is_tensor(value) and value.requires_grad:
            total = total + value
    forward_sec = time.time() - start
    module = model.module if hasattr(model, 'module') else model
    fusion = module.temporal_fusion
    bn_forward = bn_digest(fusion)
    # Tolerance-mode BN stats (2026-11-29): exact digests across two
    # separately-built models are unsatisfiable on this stack (atomic-op
    # run-to-run drift ~1e-7, see §253.4/§253.5); the parity gate therefore
    # compares per-buffer magnitudes with a relative tolerance instead.
    bn_tolerant = {}
    for name, value in fusion.named_buffers():
        if ('running_mean' in name or 'running_var' in name
                or 'num_batches_tracked' in name):
            f = value.detach().float()
            bn_tolerant[name] = (float(f.sum()), float(f.abs().sum()))
    tracked_names = (
        'future_write_head.net.0.weight',
        'future_write_head.net.3.weight',
        'encoder.0.conv.weight',
        'posterior_mu.weight',
        'transition.update_conv.weight',
        'align_h_offset_mask.weight',
    )
    future_only_grads = {}
    future_loss = losses.get('loss_rssm_future_write')
    if future_loss is not None:
        future_loss.backward(retain_graph=True)
        future_only_grads = grad_sums(fusion, tracked_names)
        bn_after_future = bn_digest(fusion)
        model.zero_grad(set_to_none=True)
    else:
        bn_after_future = bn_forward
    total.backward()
    total_grads = grad_sums(fusion, tracked_names)
    bn_backward = bn_digest(fusion)
    bn_tolerant_backward = {
        name: (float(value.detach().float().sum()),
               float(value.detach().float().abs().sum()))
        for name, value in fusion.named_buffers()
        if ('running_mean' in name or 'running_var' in name
            or 'num_batches_tracked' in name)}
    report = dict(
        config=config_path,
        losses={key: scalar(value) for key, value in losses.items()},
        total=float(total.detach().cpu()),
        forward_sec=forward_sec,
        max_memory_allocated=(torch.cuda.max_memory_allocated()
                              if device == 'cuda' else 0),
        max_memory_reserved=(torch.cuda.max_memory_reserved()
                             if device == 'cuda' else 0),
        grad_sums=total_grads,
        future_only_grads=future_only_grads,
        bn_forward=bn_forward,
        bn_after_future=bn_after_future,
        bn_backward=bn_backward,
        bn_tolerant=bn_tolerant,
        bn_tolerant_backward=bn_tolerant_backward,
        parse_ok=parse_ok,
        parse_error=parse_error,
        state_requires_grad=bool(fusion.h_state.requires_grad),
        pending_future_write_cleared=(
            fusion.pending_future_write_loss is None
            if hasattr(fusion, 'pending_future_write_loss') else True),
    )
    del model, loader, data, losses, total
    torch.cuda.empty_cache()
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--base-config', default=BASE_CONFIG)
    parser.add_argument('--arm-config', default=ARM_CONFIG)
    parser.add_argument('--work-dir', default='/tmp/future_write_smoke')
    parser.add_argument('--out', default='/tmp/future_write_smoke/report.json')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--batch-size', type=int, default=None)
    parser.add_argument('--require-signal', action='store_true')
    parser.add_argument('--signal-scan-batches', type=int, default=0,
                        help='opt-in: scan up to N real batches through the '
                             'ARM model and use the first batch whose '
                             'future-write targets contain BOTH positive and '
                             'negative labels (consecutive TJ4D frames are '
                             'almost all-persistent, so the loader-head batch '
                             'is usually all-positive and the prereg '
                             'zero-contribution rule yields a zero loss). '
                             'Default 0 keeps the historical single '
                             'loader-head batch behavior byte-identical.')
    args = parser.parse_args()
    os.makedirs(args.work_dir, exist_ok=True)

    batch_data = None
    scanned = 0
    if args.signal_scan_batches > 0:
        scan_loader, scan_model = build_runner(
            args.arm_config, args.checkpoint,
            os.path.join(args.work_dir, 'scan'), args.seed,
            args.device, args.batch_size)
        scan_keys = ('stat_future_write_pos', 'stat_future_write_neg')
        for scan_i, scan_batch in enumerate(scan_loader):
            scanned = scan_i + 1
            with torch.no_grad():
                scan_losses = scan_model(return_loss=True, **scan_batch)
            pos = scan_losses.get(scan_keys[0])
            neg = scan_losses.get(scan_keys[1])
            pos_v = float(pos) if torch.is_tensor(pos) else None
            neg_v = float(neg) if torch.is_tensor(neg) else None
            print(f'[signal-scan] batch {scan_i}: pos={pos_v} neg={neg_v}',
                  flush=True)
            if pos_v is not None and neg_v is not None and pos_v > 0 and neg_v > 0:
                batch_data = scan_batch
                print(f'[signal-scan] signal batch found at loader index '
                      f'{scan_i} (pos={pos_v}, neg={neg_v})', flush=True)
                break
        del scan_model, scan_loader
        torch.cuda.empty_cache()
        if batch_data is None:
            print(f'[signal-scan] FAIL: no both-class batch in first '
                  f'{scanned} batches', flush=True)

    base = run_one(args.base_config, args.checkpoint,
                   os.path.join(args.work_dir, 'base'), args.seed,
                   args.device, args.batch_size, batch_data=batch_data)
    arm = run_one(args.arm_config, args.checkpoint,
                  os.path.join(args.work_dir, 'arm'), args.seed,
                  args.device, args.batch_size, batch_data=batch_data)

    common = sorted(set(base['losses']) & set(arm['losses']))
    parity = {}
    for key in common:
        a, b = base['losses'][key], arm['losses'][key]
        parity[key] = dict(base=a, arm=b, abs_diff=abs(a - b),
                           ok=abs(a - b) <= 1e-4 * max(1.0, abs(a), abs(b)))
    signal = {
        key: arm['losses'].get(key) for key in (
            'loss_rssm_future_write',
            'stat_future_write_pos',
            'stat_future_write_neg',
            'stat_future_write_candidates',
            'stat_future_write_radar_zero',
            'stat_future_write_pos_weight',
        )
    }
    required_grads = (
        'future_write_head.net.0.weight',
        'future_write_head.net.3.weight',
        'encoder.0.conv.weight',
        'posterior_mu.weight',
        'transition.update_conv.weight',
        'align_h_offset_mask.weight',
    )
    grad_ok = all(
        arm['future_only_grads'].get(name) is not None
        and arm['future_only_grads'][name] > 0 for name in required_grads)
    parity_ok = all(item['ok'] for item in parity.values())
    # Tolerance-based BN forward parity: cross-process exact digest equality
    # is unreachable on this stack (run-to-run atomic drift, §253.5); accept
    # per-buffer relative difference up to 1e-5 on the magnitude sums.
    BN_TOL = 1e-5
    bn_diffs = {}
    bn_parity_ok = True
    for name in sorted(set(base['bn_tolerant']) | set(arm['bn_tolerant'])):
        ba = base['bn_tolerant'].get(name)
        bb = arm['bn_tolerant'].get(name)
        if ba is None or bb is None:
            bn_diffs[name] = 'missing'
            bn_parity_ok = False
            continue
        rel = max(abs(ba[0] - bb[0]) / max(1.0, abs(ba[0]), abs(bb[0])),
                  abs(ba[1] - bb[1]) / max(1.0, abs(ba[1]), abs(bb[1])))
        bn_diffs[name] = round(rel, 9)
        if rel > BN_TOL:
            bn_parity_ok = False
    bn_checkpoint_ok = (
        arm['bn_forward'] == arm['bn_after_future'] == arm['bn_backward'])
    signal_ok = (
        signal['stat_future_write_pos'] is not None
        and signal['stat_future_write_pos'] > 0
        and signal['stat_future_write_neg'] is not None
        and signal['stat_future_write_neg'] > 0)
    report = dict(
        base=base,
        arm=arm,
        common_loss_parity=parity,
        future_write_signal=signal,
        bn_tolerant_diffs=bn_diffs,
        signal_scan_batches=scanned,
        signal_batch_found=batch_data is not None,
        checks=dict(
            common_loss_parity=parity_ok,
            bn_forward_parity=bn_parity_ok,
            bn_checkpoint_preserved=bn_checkpoint_ok,
            future_gradients=grad_ok,
            target_has_both_classes=signal_ok,
            state_detached=not arm['state_requires_grad'],
            pending_cleared=arm['pending_future_write_cleared'],
            finite=all(np.isfinite(v) for v in arm['losses'].values()),
            parse_ok=arm.get('parse_ok', True),
        ),
        parse_error=str(arm.get('parse_error', '')),
    )
    with open(args.out, 'w') as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
    print(json.dumps(report['checks'], indent=2, sort_keys=True))
    print('future_write_signal', json.dumps(signal, sort_keys=True))
    print('memory_bytes', base['max_memory_allocated'],
          arm['max_memory_allocated'])
    print('report', args.out)
    ok = all(report['checks'].values())
    if args.require_signal:
        ok = ok and signal_ok
    if not ok:
        raise SystemExit(2)
    print('SMOKE_OK')


if __name__ == '__main__':
    main()
