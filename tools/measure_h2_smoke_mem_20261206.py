#!/usr/bin/env python3
"""Peak-GPU-memory probe for the fwv1-h2 smoke (2026-12-06).

Runs 3 real train_steps of ONE config (non-distributed, real dataloader) and
reports torch.cuda.max_memory_allocated / reserved.  Run it for the BASE
(laca_sgcb) and the ARM (h2) in separate processes; the write package's
marginal memory = arm_peak - base_peak.

Usage:
  CUDA_VISIBLE_DEVICES=<uuid> python tools/measure_h2_smoke_mem_20261206.py \
      --config <config> --out <json>
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import training_old_version  # noqa: E402
training_old_version.use_old_version()

import numpy as np  # noqa: E402
import torch  # noqa: E402
from mmcv import Config  # noqa: E402
from mmcv.utils import import_modules_from_strings  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--out', default=None)
    p.add_argument('--steps', type=int, default=3)
    return p.parse_args()


def _unwrap(x):
    return x.data[0] if hasattr(x, 'data') else x


def main():
    args = parse_args()
    torch.manual_seed(0)
    np.random.seed(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    cfg = Config.fromfile(args.config)
    import_modules_from_strings(**cfg.custom_imports)
    cfg.model.pretrained = None
    cfg.model['meta_info'] = {'figures_path': '/tmp/r4det_h2_mem_fig',
                              'project_name': 'TJ4D'}

    from mmdet3d.datasets import build_dataset, build_dataloader
    dataset = build_dataset(cfg.data.train)
    loader = build_dataloader(
        dataset, samples_per_gpu=cfg.data.samples_per_gpu,
        workers_per_gpu=0, dist=False, shuffle=False)

    from mmdet3d.models import build_model
    from mmcv.parallel import MMDataParallel
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    wrapper = MMDataParallel(model.cuda(), device_ids=[0])
    wrapper.train()

    torch.cuda.reset_peak_memory_stats()
    it = iter(loader)
    steps = []
    for step in range(args.steps):
        data = next(it)
        metas = _unwrap(data['img_metas'])
        hist = any(bool(m[1]['is_prev_frame_valid']) for m in metas)
        if not hist:
            continue
        outputs = wrapper.train_step(data, optimizer=None)
        outputs['loss'].backward()
        wrapper.module.zero_grad(set_to_none=True)
        peak = torch.cuda.max_memory_allocated() / 1024 / 1024
        reserved = torch.cuda.max_memory_reserved() / 1024 / 1024
        steps.append(dict(step=step, loss=float(outputs['loss']),
                          peak_mib=peak, reserved_mib=reserved))
        print(f'[mem] step {step}: loss={steps[-1]["loss"]:.4f} '
              f'peak={peak:.1f} MiB reserved={reserved:.1f} MiB', flush=True)
    result = dict(
        config=args.config,
        steps=steps,
        peak_mib=max(s['peak_mib'] for s in steps),
        reserved_mib=max(s['reserved_mib'] for s in steps),
        finished_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
    print(f'[mem] PEAK {result["peak_mib"]:.1f} MiB '
          f'(reserved {result["reserved_mib"]:.1f} MiB)')
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, 'w') as f:
            json.dump(result, f, indent=2)
        print(f'[mem] evidence -> {args.out}')


if __name__ == '__main__':
    main()
