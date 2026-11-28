"""One-batch SCQR-E GPU smoke: train routing plus real val modes."""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import training_old_version  # noqa: E402
training_old_version.use_old_version()

import torch  # noqa: E402
from mmcv import Config  # noqa: E402
from mmcv.parallel import MMDataParallel  # noqa: E402
from mmcv.runner import build_optimizer, load_checkpoint  # noqa: E402
from mmdet.utils import compat_cfg, setup_multi_processes  # noqa: E402
from mmdet3d.datasets import build_dataloader, build_dataset  # noqa: E402
from mmdet3d.models import build_model  # noqa: E402


def _scalar_losses(losses):
    total = None
    for name, value in losses.items():
        if not name.startswith('loss') or not torch.is_tensor(value):
            continue
        if value.numel() != 1:
            value = value.sum()
        if not torch.isfinite(value):
            raise AssertionError(f'non-finite loss: {name}={float(value.detach())}')
        total = value if total is None else total + value
    if total is None:
        raise AssertionError('no scalar losses returned')
    return total


def _grad_sum(parameters):
    values = [p.grad.detach().abs().sum() for p in parameters
              if p.grad is not None]
    return float(sum(values)) if values else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--config',
        default=str(ROOT / 'configs/r4det/'
                    'TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_'
                    'sgcb_scqr_e_18e.py'))
    parser.add_argument(
        '--out',
        default='/data/lurui/work_dirs/scqr_e_v1_smoke_gpu5_20261127/smoke.json')
    args = parser.parse_args()

    os.chdir(ROOT)
    cfg = compat_cfg(Config.fromfile(args.config))
    setup_multi_processes(cfg)
    cfg.model.pretrained = None
    out_dir = Path(args.out).resolve().parent
    figures_dir = out_dir / 'figures_path'
    figures_dir.mkdir(parents=True, exist_ok=True)
    cfg.model.meta_info = dict(
        figures_path=str(figures_dir), project_name='TJ4D_SCQR_E_smoke')

    dataset = build_dataset(cfg.data.train)
    batch_size = cfg.data.get(
        'samples_per_gpu',
        cfg.data.get('train_dataloader', {}).get('samples_per_gpu', 2))
    loader = build_dataloader(
        dataset, samples_per_gpu=batch_size,
        workers_per_gpu=0, dist=False, shuffle=False)
    batch = next(iter(loader))
    print(f'SMOKE train dataset={len(dataset)} batch={batch_size}', flush=True)

    model = build_model(
        cfg.model, train_cfg=cfg.get('train_cfg'), test_cfg=cfg.get('test_cfg'))
    checkpoint = cfg.get('load_from')
    if not checkpoint:
        raise AssertionError('SCQR-E smoke requires the formal load_from checkpoint')
    load_checkpoint(model, checkpoint, map_location='cpu', strict=False, logger=None)
    optimizer = build_optimizer(model, cfg.optimizer)
    model = MMDataParallel(model.cuda().train(), device_ids=[0])
    optimizer.zero_grad()

    started = time.time()
    losses = model(return_loss=True, **batch)
    total = _scalar_losses(losses)
    head = model.module.pts_bbox_head
    base_params = (head.quality.out.weight, head.quality.out.bias)
    state_params = (head.state_quality.out.weight,)
    base_grad = torch.autograd.grad(
        losses['loss_sgcb_q_base'], base_params,
        retain_graph=True, allow_unused=True)
    state_from_base = torch.autograd.grad(
        losses['loss_sgcb_q_base'], state_params,
        retain_graph=True, allow_unused=True)
    state_grad = torch.autograd.grad(
        losses['loss_sgcb_q_state'], state_params,
        retain_graph=True, allow_unused=True)
    base_from_state = torch.autograd.grad(
        losses['loss_sgcb_q_state'], base_params,
        retain_graph=True, allow_unused=True)
    if any(value is None or float(value.abs().sum()) == 0.0
           for value in base_grad):
        raise AssertionError('base QFL did not reach every base output parameter')
    if any(value is not None and float(value.abs().sum()) != 0.0
           for value in state_from_base):
        raise AssertionError('base QFL leaked into state adapter')
    if any(value is None or float(value.abs().sum()) == 0.0
           for value in state_grad):
        raise AssertionError('state QFL did not reach state output')
    if any(value is not None and float(value.abs().sum()) != 0.0
           for value in base_from_state):
        raise AssertionError('state QFL leaked into base quality')

    ctx = head.sgcb_ctx
    state_inputs = []
    for key in ('h_cur', 'z_cur'):
        value = ctx.get(key)
        if value is not None and value.requires_grad:
            state_inputs.append(value)
    if state_inputs:
        leaked = torch.autograd.grad(
            losses['loss_sgcb_q_state'], state_inputs,
            retain_graph=True, allow_unused=True)
        if any(value is not None and float(value.abs().sum()) != 0.0
               for value in leaked):
            raise AssertionError('state QFL leaked into RSSM h/z')

    total.backward()
    if _grad_sum(base_params) == 0.0 or _grad_sum(state_params) == 0.0:
        raise AssertionError('quality gradients missing after total backward')
    optimizer.step()
    torch.cuda.synchronize()
    train_seconds = time.time() - started
    metrics = dict(head._basq_last_metrics)
    if not metrics or metrics.get('candidates', 0) <= 0:
        raise AssertionError('SCQR-E candidate metrics missing')
    for key in ('base_delta_absmax', 'base_delta_rms',
                'state_delta_absmax', 'state_delta_rms'):
        if key not in metrics or not math.isfinite(float(metrics[key])):
            raise AssertionError(f'SCQR-E delta metric missing: {key}')
    if float(metrics['base_delta_absmax']) > 4.0 + 1e-5:
        raise AssertionError('base quality delta exceeded configured clamp')
    if float(metrics['state_delta_absmax']) > 4.0 + 1e-5:
        raise AssertionError('state quality delta exceeded configured clamp')

    model.eval()
    val_cfg = cfg.data.val.copy()
    val_cfg.pop('samples_per_gpu', None)
    val_cfg.pop('workers_per_gpu', None)
    val_dataset = build_dataset(val_cfg)
    val_loader = build_dataloader(
        val_dataset, samples_per_gpu=1, workers_per_gpu=0,
        dist=False, shuffle=False)
    mode_results = {}
    for mode in ('qoff', 'qonly', 'real'):
        head.quality_mode = mode
        val_batch = next(iter(val_loader))
        with torch.no_grad():
            results = model(return_loss=False, rescale=True, **val_batch)
        counts = []
        for result in results:
            scores = result['pts_bbox']['scores_3d']
            if not torch.isfinite(scores).all():
                raise AssertionError(f'non-finite scores in {mode} mode')
            counts.append(int(scores.numel()))
        mode_results[mode] = counts
        print(f'SMOKE val mode={mode} scores={counts}', flush=True)

    peak_allocated = torch.cuda.max_memory_allocated() / 2 ** 30
    peak_reserved = torch.cuda.max_memory_reserved() / 2 ** 30
    evidence = dict(
        status='PASS',
        config=str(Path(args.config).resolve()),
        checkpoint=str(Path(checkpoint).resolve()),
        cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
        device=torch.cuda.get_device_name(0),
        train_seconds=train_seconds,
        losses={name: float(value.detach()) for name, value in losses.items()
                if torch.is_tensor(value) and value.numel() == 1},
        base_output_grad_sum=_grad_sum(base_params),
        state_output_grad_sum=_grad_sum(state_params),
        metrics=metrics,
        val_mode_score_counts=mode_results,
        peak_allocated_gib=peak_allocated,
        peak_reserved_gib=peak_reserved)
    Path(args.out).write_text(json.dumps(evidence, indent=2, sort_keys=True) + '\n')
    print(f'SMOKE peak_allocated={peak_allocated:.2f}GiB '
          f'peak_reserved={peak_reserved:.2f}GiB', flush=True)
    print(f'SMOKE evidence={args.out}', flush=True)
    print('SMOKE_OK', flush=True)


if __name__ == '__main__':
    main()
