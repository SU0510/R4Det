#!/usr/bin/env python
"""EMA/BN-fix standing-policy acceptance suite (S322, 2026-12-16).

Zero-training, GPU6 single-card, bs=1 eval caliber (S323-verified).  Reuses
the E3-verified BN recalibration block (full train mode + forward_train,
train set, no val leakage) from bnfix_retest_20261214/bnfix_retest.py.

Modes:
  mem-probe : run --mem-probe-batches recal batches at --recal-bs, report
              peak CUDA memory.  Gate: peak + 2GB < 24.5GB before any bs=4
              eval pass is allowed (recal OOM would burn a full epoch).
  eval      : one (recal_batches x recal_bs, window) configuration ->
              recal under EMA weights -> full val (bs=1) -> metrics json.

Windows (recal sample set):
  fixedK : rng(K).permutation(5706)[:batches*bs], shuffle=False
           -- the S322 deterministic-recal semantics; fixed0 is the template
           default.  fixed0@300x2 vs fixed0@150x4 use the SAME 600 frames in
           the SAME order (only batch grouping differs) -> clean bs-effect.
  shuffle0: seeded shuffle loader (legacy behavior, for reference).
"""
import os
os.environ['OMP_NUM_THREADS'] = '4'   # before torch/numpy

import argparse
parser = argparse.ArgumentParser()
parser.add_argument('--snap', required=True)
parser.add_argument('--config', required=True)
parser.add_argument('--ckpt', required=True)
parser.add_argument('--mode', choices=('mem-probe', 'eval'), required=True)
parser.add_argument('--weights', choices=('ema', 'raw'), default='ema')
parser.add_argument('--recal-bs', type=int, default=2)
parser.add_argument('--recal-batches', type=int, default=300)
parser.add_argument('--window', default='fixed0',
                    help='fixed<int> | shuffle0')
parser.add_argument('--mem-probe-batches', type=int, default=20)
parser.add_argument('--out', required=True)
parser.add_argument('--tag', required=True)
args = parser.parse_args()

import sys
sys.path.insert(0, args.snap)

import training_old_version  # noqa: E402
training_old_version.use_old_version()
assert training_old_version.get_old_version() is True

import json  # noqa: E402
import random  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

SEED = 0
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

cvd = os.environ.get('CUDA_VISIBLE_DEVICES', '')
assert cvd.startswith('GPU-') and ',' not in cvd, cvd

from mmcv import Config  # noqa: E402
from mmcv.parallel import MMDataParallel  # noqa: E402
from mmdet3d.apis import single_gpu_test  # noqa: E402
from mmdet3d.datasets import build_dataloader, build_dataset  # noqa: E402
from mmdet3d.models import build_model  # noqa: E402

K = 'pts_bbox/KITTI/'


def sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()


def load_ema_weights(model, ckpt_path, weights='ema'):
    """weights='ema': top-level = EMA params (in-run eval state).
    weights='raw': restore raw params from ema_* buffers (mmcv EMAHook naming
    ema_<param with dots->underscores>) -- the S314-prereg same-run raw side;
    BN stats are recal'd under these weights afterwards (S322 raw-eval rule)."""
    ck = torch.load(ckpt_path, map_location='cpu')
    sd = ck['state_dict'] if 'state_dict' in ck else ck
    if weights == 'raw':
        model_sd = model.state_dict()
        base_sd, no_src = {}, []
        for k in model_sd:
            src = 'ema_' + k.replace('.', '_')
            if src in sd:
                base_sd[k] = sd[src]
            elif k in sd and not k.startswith('ema_'):
                base_sd[k] = sd[k]
            else:
                no_src.append(k)
        assert not no_src, f'raw restore missing {no_src[:5]}'
        n_from_ema = sum(1 for k in base_sd
                         if ('ema_' + k.replace('.', '_')) in sd)
        print(f'[load] raw restore: {n_from_ema}/{len(base_sd)} params from '
              f'ema_* buffers', flush=True)
    else:
        base_sd = {k: v for k, v in sd.items() if not k.startswith('ema_')}
    model_sd = model.state_dict()
    unexpected = [k for k in base_sd if k not in model_sd]
    for k in unexpected:
        assert k.endswith('_kpt_units'), f'unexpected key: {k}'
    for k in unexpected:
        del base_sd[k]
    missing = [k for k in model_sd if k not in base_sd]
    assert not missing, missing[:5]
    model.load_state_dict(base_sd, strict=True)


def build_recal_loader(cfg, bs, batches, window):
    """Deterministic fixed-window loader (S322 hook semantics) or legacy shuffle."""
    train_ds = build_dataset(cfg.data.train.dataset)  # RepeatDataset inner
    assert len(train_ds) == 5706, len(train_ds)
    if window.startswith('fixed'):
        seed = int(window[len('fixed'):])
        from torch.utils.data import Subset
        g = np.random.default_rng(seed)
        take = g.permutation(len(train_ds))[:bs * batches]
        subset = Subset(train_ds, take.tolist())
        return build_dataloader(subset, samples_per_gpu=bs, workers_per_gpu=4,
                                dist=False, shuffle=False), len(subset)
    elif window == 'shuffle0':
        torch.manual_seed(SEED)
        loader = build_dataloader(train_ds, samples_per_gpu=bs,
                                  workers_per_gpu=4, dist=False, shuffle=True)
        return loader, batches * bs
    raise ValueError(window)


def recal(model, cfg, loader, n_max):
    model.train()
    n, loss_hist = 0, []
    t0 = time.monotonic()
    for i, data in enumerate(loader):
        if i >= n_max:
            break
        with torch.no_grad():
            losses = model(return_loss=True, **data)
        loss = sum(v for k, v in losses.items() if 'loss' in k
                   and torch.is_tensor(v))
        assert torch.isfinite(loss), f'non-finite recal loss at batch {i}'
        loss_hist.append(float(loss))
        n += 1
        if n % 50 == 0:
            print(f'[recal] {n}/{n_max} loss={loss_hist[-1]:.4f}', flush=True)
    model.eval()
    return dict(batches=n, loss_first=round(loss_hist[0], 4),
                loss_last=round(loss_hist[-1], 4),
                minutes=round((time.monotonic() - t0) / 60, 2))


def main():
    torch.cuda.reset_peak_memory_stats()
    cfg = Config.fromfile(args.config)
    cfg.model.pretrained = None
    assert cfg.model.train_cfg is not None  # needed by forward_train recal
    cfg.model.update(meta_info=dict(
        figures_path=os.path.join('/tmp', 'ema_suite_fig_' + args.tag),
        project_name='TJ4D-R4Det_ema_suite'))
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    load_ema_weights(model, args.ckpt, weights=args.weights)
    model = MMDataParallel(model.cuda(), device_ids=[0])

    loader, n_frames = build_recal_loader(
        cfg, args.recal_bs, args.recal_batches, args.window)

    if args.mode == 'mem-probe':
        info = recal(model, cfg, loader, args.mem_probe_batches)
        peak_alloc = torch.cuda.max_memory_allocated() / 2**30
        peak_res = torch.cuda.max_memory_reserved() / 2**30
        out = dict(mode='mem-probe', recal_bs=args.recal_bs,
                   peak_alloc_gb=round(peak_alloc, 2),
                   peak_reserved_gb=round(peak_res, 2),
                   gate=(peak_res + 2.0 < 24.5), **info)
        json.dump(out, open(args.out, 'w'), indent=2)
        print('[mem-probe] ' + json.dumps(out), flush=True)
        return

    t0 = time.monotonic()
    recal_info = recal(model, cfg, loader, args.recal_batches)
    t_recal = time.monotonic() - t0

    data_cfg = cfg.data.val
    data_cfg.test_mode = True
    dataset = build_dataset(data_cfg)
    assert len(dataset) == 2040, len(dataset)
    val_loader = build_dataloader(dataset, samples_per_gpu=1,
                                  workers_per_gpu=4, dist=False,
                                  shuffle=False)
    t1 = time.monotonic()
    results = single_gpu_test(model, val_loader)
    t_fwd = time.monotonic() - t1
    eval_res = dataset.evaluate(results, logger='print')

    out = dict(tag=args.tag, mode='eval', weights=args.weights,
               ckpt=args.ckpt, ckpt_sha256=sha256(args.ckpt),
               recal=dict(bs=args.recal_bs, window=args.window,
                          frames=n_frames, **recal_info),
               val_forward_minutes=round(t_fwd / 60, 1),
               total_minutes=round((time.monotonic() - t0) / 60, 1),
               eval={k: float(v) for k, v in eval_res.items()
                     if isinstance(v, (int, float))})
    with open(args.out, 'w') as f:
        json.dump(out, f, indent=2)
    print('[suite] TAG=%s Overall_3D_moderate=%.4f (%.1f min)' % (
        args.tag, out['eval'][K + 'Overall_3D_moderate'],
        out['total_minutes']), flush=True)


if __name__ == '__main__':
    main()
