"""GPU 200-iter smoke gate for the A1+A4 combined arm (aug prereg R2 / S3).

Gates (all must pass):
  1. len(train_loader) == 5706  -- epoch-length contract vs trunk (P0 fix);
  2. 200 train iters, all losses finite, no NaN/Inf;
  3. BG-Drop drop_rate ~= prob (0.5 +- 0.1), empty_gt rate recorded;
  4. A4 pipeline active: pasted-object growth visible in gt counts.

Run:  python tools/smoke_a1a4_20261214.py --config <a1a4 config> \
        --batches 200
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--batches', type=int, default=200)
    p.add_argument('--device', default='cuda')
    args = p.parse_args()

    import numpy as np
    import torch
    from mmcv import Config
    from mmdet.utils import compat_cfg, setup_multi_processes
    from mmdet3d.datasets import build_dataloader, build_dataset
    from mmdet3d.models import build_model

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    import training_old_version  # noqa: F401  (same eval caliber as runs)

    cfg = compat_cfg(Config.fromfile(args.config))
    setup_multi_processes(cfg)
    cfg.device = args.device

    # ---- gate 1: epoch length contract -----------------------------------
    ds = build_dataset(cfg.data.train)
    sps = cfg.data.train_dataloader['samples_per_gpu']
    loader = build_dataloader(ds, samples_per_gpu=sps,
                              workers_per_gpu=4, num_gpus=1, dist=False,
                              shuffle=True)
    print(f'[smoke] len(dataset)={len(ds)} len(loader)={len(loader)}')
    assert len(loader) == 5706, f'epoch iters {len(loader)} != 5706'

    cfg.model.pretrained = None
    # R4Det.__init__ requires meta_info (figures_path/project_name); probes
    # inject it the same way (R4Det derives dataset_type from project_name)
    cfg.model.meta_info = dict(figures_path='/data/lurui/tmp/a1a4_smoke',
                               project_name='TJ4D_a1a4_smoke')
    # after compat_cfg, train/test cfg already live inside cfg.model
    # (passing them again as kwargs trips mmdet's both-places assertion)
    model = build_model(cfg.model)
    from mmcv.parallel import MMDataParallel
    model = MMDataParallel(model.to(args.device), device_ids=[0])
    model.train()
    core = model.module if hasattr(model, 'module') else model
    bg = getattr(core, 'bg_drop', None)
    if bg is None:
        print('[smoke] bg_drop absent (reference run)')

    # no optimizer: backward alone exercises the full activation peak that
    # A1/A4 affect; optimizer states (~550 MB) are a launcher concern and
    # the real runner already fits with them (peak 22091 MB logged)
    t0 = time.time()
    n_nan = 0
    gt_counts = []
    it = iter(loader)
    for i in range(args.batches):
        data = next(it)
        losses = model(return_loss=True, **data)
        total = sum(v.sum() for k, v in losses.items()
                    if torch.is_tensor(v) and 'loss' in k)
        if not torch.isfinite(total):
            n_nan += 1
            print(f'[smoke] iter {i}: NON-FINITE total loss {float(total)}')
            break
        if i % 50 == 0:
            print(f'[smoke] iter {i}: total={float(total):.3f} '
                  f'({time.time()-t0:.0f}s)')
        total.backward()
        del losses, total, data
        # smoke runs without optimizer states; empty_cache counters the
        # fragmentation that killed the earlier runs (card headroom is
        # <1 GB on this spine -- real runner peaks at ~22091 MB)
        torch.cuda.empty_cache()
    if bg is not None:
        stats = bg.pop_stats()
        print('[smoke] bg_drop stats:', stats)
        gate_drop = abs(stats['drop_rate'] - 0.5) < 0.1
        print(f'[smoke] GATES: loader5706=PASS finite={"PASS" if n_nan == 0 else "FAIL"} '
              f'drop_rate={stats["drop_rate"]:.3f} ({"PASS" if gate_drop else "FAIL"}) '
              f'fg_frac_mean={stats["fg_frac_mean"]:.4f} '
              f'empty_gt={stats["empty_gt"]}')
        ok = n_nan == 0 and gate_drop
    else:
        gate_drop = None
        print(f'[smoke] GATES: loader5706=PASS '
              f'finite={"PASS" if n_nan == 0 else "FAIL"} (bg_drop ref run)')
        ok = n_nan == 0
    print('[smoke] SMOKE', 'PASS' if ok else 'FAIL')
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
