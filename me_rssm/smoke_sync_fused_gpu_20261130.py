"""GPU smoke (50 iters): fused single-sync parse vs upstream mmdet parse.

Contract under test (bit-equality, on real CUDA):
  T1 per-iter: loss tensor bit-equal, every log_vars float bit-equal
  T2 final:    all parameter tensors bit-equal after 50 fwd/bwd/step
  T3 speed:    wall-clock per iter (both arms, same prefetched batches,
               first 10 iters excluded from the timing average)

Both arms run in one process on the SAME 50 prefetched batches:
  - arm U: upstream mmdet BaseDetector._parse_losses (per-key .item())
           patched onto Base3DDetector.train_step
  - arm F: this tree's Base3DDetector.train_step -> _parse_losses_fused
No optimizer hook involved: plain SGD(lr=1e-4), zero_grad/backward/step
per iter, deterministic seeds, cudnn deterministic.

Run (GPU6):
  cd /data/lurui/source/r4det_laca_sgcb_20261105 && \
  CUDA_VISIBLE_DEVICES=GPU-31dee648-2a5f-3d6e-72a8-4a58361751d2 TMPDIR=/tmp \
  PYTHONPATH=/data/lurui/source/r4det_laca_sgcb_20261105 \
  /home/lurui/envs/miniforge3/envs/r4det/bin/python \
  me_rssm/smoke_sync_fused_gpu_20261130.py \
  --out /data/lurui/work_dirs/sync_smoke_20261130/result.json
"""

import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch

sys.path.insert(0, '.')

CONFIG = 'configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb.py'
N_BATCH = 50
SKIP_TIMING = 10  # first iters excluded from timing (cudnn autotune warmup)


def set_deterministic(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    # NOTE: no torch.use_deterministic_algorithms() — the real training
    # entry (--deterministic) only sets cudnn/cublas determinism. Enabling
    # it here reroutes index_put_ to the deterministic CUDA kernel, which
    # asserts on the scalar broadcast in anchor_head._get_targets_single
    # (bbox_weights[pos_inds, :] = 1.0, 108 vs 27) — an artifact of this
    # flag, not of the model (attempt D, 2026-11-30).


def build_batches(cfg, n):
    from mmcv.parallel import collate
    from mmdet3d.datasets import build_dataset
    ds = build_dataset(cfg.data.train)
    # Fully in-process batching. Attempts 1/2 (2026-11-30) died in the
    # DataLoader machinery: multiprocess workers died under host memory
    # pressure (ancdata fd pass), and mmseg's factory forces
    # persistent_workers=True which is incompatible with num_workers=0.
    # Sequential __getitem__ + mmcv collate reproduces the training batch
    # layout exactly (order is irrelevant: both arms share one prefetch).
    spg = cfg.data.samples_per_gpu
    batches = [
        collate([ds[i] for i in range(b, b + spg)], samples_per_gpu=spg)
        for b in range(0, n * spg, spg)]
    assert len(batches) == n, f'only {len(batches)} batches'
    return batches


def build_model(cfg):
    from mmcv.runner import load_checkpoint
    from mmcv.parallel import MMDataParallel
    from mmdet3d.models import build_model
    # R4Det.__init__ requires meta_info (figures_path, project_name); the
    # runtime entry injects it from cfg.work_dir (train_vod.py:172-174).
    figures = '/data/lurui/work_dirs/sync_smoke_20261130/figures_path'
    os.makedirs(figures, exist_ok=True)
    cfg.model.update(meta_info=dict(
        figures_path=figures, project_name='tj4d_r4det'))
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    model = build_model(
        cfg.model, train_cfg=cfg.get('train_cfg'),
        test_cfg=cfg.get('test_cfg'))
    model.init_weights()
    if cfg.get('load_from'):
        load_checkpoint(model, cfg.load_from, map_location='cpu')
    return MMDataParallel(model.cuda(), device_ids=[0])


def _ffloat(v):
    """JSON-safe exact float record (round-trippable)."""
    return repr(float(v))


def run_arm(mode, train_step_fn, batches):
    cfg = run_arm.cfg
    set_deterministic(0)
    model = build_model(cfg)
    opt = torch.optim.SGD(model.parameters(), lr=1e-4, momentum=0.0)
    records = []
    for i, batch in enumerate(batches):
        torch.cuda.synchronize()
        tic = time.perf_counter()
        out = train_step_fn(model, batch, opt)
        opt.zero_grad()
        out['loss'].backward()
        opt.step()
        torch.cuda.synchronize()
        dt = time.perf_counter() - tic
        records.append(dict(
            iter=i,
            loss=_ffloat(out['loss'].item()),
            loss_finite=out.get('loss_finite', None),
            log_vars={k: _ffloat(v) for k, v in out['log_vars'].items()},
            sec=dt))
    weights = {n: p.detach().cpu().clone()
               for n, p in model.named_parameters()}
    del model, opt
    torch.cuda.empty_cache()
    return records, weights


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    from mmcv import Config
    from mmcv.utils import import_modules_from_strings
    from mmdet.models.detectors import BaseDetector
    from mmdet3d.models.detectors.base import Base3DDetector

    cfg = Config.fromfile(CONFIG)
    if 'custom_imports' in cfg:
        import_modules_from_strings(**cfg.custom_imports)
    set_deterministic(0)
    run_arm.cfg = cfg

    print(f'[smoke] building dataset + prefetching {N_BATCH} batches...',
          flush=True)
    t0 = time.perf_counter()
    batches = build_batches(cfg, N_BATCH)
    print(f'[smoke] batches ready in {time.perf_counter()-t0:.0f}s',
          flush=True)

    def upstream_train_step(self, data, optimizer):
        losses = self(**data)
        module = self.module if hasattr(self, 'module') else self
        loss, log_vars = module._parse_losses(losses)
        return dict(loss=loss, log_vars=log_vars,
                    num_samples=len(data['img_metas']))

    results = {}

    def fused_train_step(model, data, optimizer):
        # wrapper's train_step scatters DataContainers, then dispatches to
        # Base3DDetector.train_step (the fused single-sync implementation)
        return model.train_step(data, optimizer)

    import os as _os
    arms = (('U1', upstream_train_step), ('U2', upstream_train_step)) \
        if _os.environ.get('SMOKE_UVU') else \
        (('U_upstream', upstream_train_step),
         ('F_fused', fused_train_step))
    for tag, fn in arms:
        print(f'[smoke] arm {tag}: 50 iters...', flush=True)
        t0 = time.perf_counter()
        recs, weights = run_arm(tag, fn, batches)
        wall = time.perf_counter() - t0
        timed = [r['sec'] for r in recs[SKIP_TIMING:]]
        results[tag] = dict(
            records=recs, wall=wall,
            sec_per_iter_mean=sum(timed) / len(timed),
            sec_per_iter_min=min(timed), sec_per_iter_max=max(timed))
        results[tag + '_weights'] = {k: v for k, v in weights.items()}
        print(f'[smoke] arm {tag}: wall {wall:.0f}s, '
              f'{results[tag]["sec_per_iter_mean"]:.3f}s/iter '
              f'(iters {SKIP_TIMING}..{N_BATCH-1})', flush=True)

    # ---- T1/T2 comparisons ----
    arms_ = [k for k in results if not k.endswith('_weights')]
    ka, kb = arms_[0], arms_[1]
    u, f = results[ka]['records'], results[kb]['records']
    t1_fail = []
    for ru, rf in zip(u, f):
        if repr(ru['loss']) != repr(rf['loss']):
            t1_fail.append(f"iter{ru['iter']}: loss "
                           f"{ru['loss']} != {rf['loss']}")
        for k in ru['log_vars']:
            if ru['log_vars'][k] != rf['log_vars'].get(k):
                t1_fail.append(f"iter{ru['iter']}: {k} "
                               f"{ru['log_vars'][k]} != "
                               f"{rf['log_vars'].get(k)}")
    t2_fail = []
    uw, fw = results[ka+'_weights'], results[kb+'_weights']
    for n in uw:
        if not torch.equal(uw[n], fw[n]):
            d = (uw[n] - fw[n]).abs().max().item()
            t2_fail.append(f'{n}: max|diff|={d:.3e}')
    timings = {t: results[t] for t in (ka, kb)}
    for k in (ka+'_weights', kb+'_weights'):
        results.pop(k)

    verdict = dict(
        n_iters=N_BATCH, config=CONFIG,
        keys_U=len(u[0]['log_vars']), keys_F=len(f[0]['log_vars']),
        t1_bit_equal=not t1_fail, t1_failures=t1_fail[:20],
        t2_weights_bit_equal=not t2_fail, t2_failures=t2_fail[:20],
        timing=timings,
        speedup_pct=100.0 * (1 - results[kb]['sec_per_iter_mean'] /
                             results[ka]['sec_per_iter_mean']))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as fh:
        json.dump(verdict, fh, indent=2)
    print(json.dumps({k: v for k, v in verdict.items()
                      if k not in ('timing',)}, indent=2), flush=True)
    ok = verdict['t1_bit_equal'] and verdict['t2_weights_bit_equal']
    print(f"\n[smoke] {'ALL PASS' if ok else 'FAIL'} "
          f"(speedup {verdict['speedup_pct']:.1f}%)", flush=True)
    sys.exit(0 if ok else 1)


run_arm.cfg = None

if __name__ == '__main__':
    main()
