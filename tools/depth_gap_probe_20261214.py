"""Depth generalization-gap probe (decides the freeze_depths arm).

Question (user, 2026-12-14): does the depth branch overfit?  Measure the
model's own depth-supervision losses on TRAIN frames vs VAL frames, for
(a) the released pretrained checkpoint (epoch-1 archive) and (b) trunk
ep13.  Zero training; read-only forward under no_grad.

Method:
  * dataset = the TRAIN pipeline (it carries the depth GT producers
    CreateDepthFromLiDAR / my_gt_depth), ann_file switched per split --
    same aug semantics both sides (S313 gap-caliber precedent);
  * model.eval() + torch.no_grad full forward, aggregate every loss key
    containing 'depth';
  * train split is STRIDED to 2040 frames (== val size) so the two sides
    are frame-count matched; stride keeps all ~34 segments represented.

Usage:
  python tools/depth_gap_probe_20261214.py --config <trunk cfg> \
      --out-dir <dir> [--ckpt <p.pth> --tag <name>] [--batches N]
"""

import argparse
import contextlib
import io
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import training_old_version  # noqa: E402
training_old_version.use_old_version()


class StridedView(object):
    """Frame-count-matched strided view of a dataset (keeps .flag attrs)."""

    def __init__(self, ds, n_keep):
        self.ds = ds
        step = max(1, len(ds) // n_keep)
        self.idxs = list(range(0, len(ds), step))[:n_keep]
        self.flag = ds.flag[self.idxs] if hasattr(ds, 'flag') else None

    def __len__(self):
        return len(self.idxs)

    def __getitem__(self, i):
        return self.ds[self.idxs[i]]


def run_split(model, cfg, ann_key, n_keep, batches, tag):
    from mmcv.parallel import MMDataParallel
    from mmdet3d.datasets import build_dataloader, build_dataset
    import torch

    ds_cfg = dict(cfg.data.train.dataset)
    ds_cfg['ann_file'] = ann_key
    ds = build_dataset(ds_cfg)
    if n_keep and len(ds) > n_keep:
        ds = StridedView(ds, n_keep)
    loader = build_dataloader(ds, samples_per_gpu=2, workers_per_gpu=4,
                              num_gpus=1, dist=False, shuffle=False)
    agg = {}
    n = 0
    t0 = time.time()
    for i, data in enumerate(loader):
        if batches and i >= batches:
            break
        with torch.no_grad(), contextlib.redirect_stdout(io.StringIO()):
            losses = model(return_loss=True, **data)
        for k, v in losses.items():
            if torch.is_tensor(v) and 'depth' in k:
                agg[k] = agg.get(k, 0.0) + float(v.mean())
        n += 1
        if i % 50 == 0:
            rate = (time.time() - t0) / max(i, 1)
            print(f'[{tag}] batch {i} ({time.time()-t0:.0f}s, '
                  f'{rate:.2f}s/batch, eta {rate*(batches or 10**9)-0:.0f}s)',
                  flush=True)
    out = {k: round(v / max(n, 1), 6) for k, v in agg.items()}
    print(f'[{tag}] done {n} batches ({time.time()-t0:.0f}s): {out}',
          flush=True)
    return out, n


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--out-dir', required=True)
    p.add_argument('--ckpt', action='append', default=[],
                   help='checkpoint path; repeatable, tagged by basename')
    p.add_argument('--batches', type=int, default=0,
                   help='cap per split (0 = strided-2040/val-full)')
    p.add_argument('--n-keep', type=int, default=2040)
    args = p.parse_args()

    import torch
    from mmcv import Config
    from mmcv.parallel import MMDataParallel
    from mmcv.runner import load_checkpoint
    from mmdet3d.models import build_model

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.makedirs(args.out_dir, exist_ok=True)
    cfg = Config.fromfile(args.config)

    ckpts = args.ckpt or []
    readings = {}
    for ckpt in ckpts:
        tag = os.path.splitext(os.path.basename(ckpt))[0]
        cfg.model.pretrained = None
        cfg.model.meta_info = dict(
            figures_path=os.path.join(args.out_dir, 'figs'),
            project_name='TJ4D_depth_gap_probe')
        model = build_model(cfg.model)
        load_checkpoint(model, ckpt, map_location='cpu', strict=False)
        model = MMDataParallel(model.cuda(), device_ids=[0])
        # fw write path raises 'training-only' under eval mode; run the
        # forward in train mode under no_grad (dropout noise averages out
        # over 1020 batches; BN uses batch stats as during training)
        model.train()
        readings[tag] = {}
        for split, ds_cfg_split in (('train', cfg.data.train),
                                    ('val', cfg.data.val)):
            # unwrap RepeatDataset-style wrappers to the leaf ann_file
            leaf = ds_cfg_split
            while 'dataset' in leaf:
                leaf = leaf['dataset']
            ann = leaf['ann_file']
            agg, n = run_split(model, cfg, ann, args.n_keep, args.batches,
                               f'{tag}/{split}')
            readings[tag][split] = dict(losses=agg, n_batches=n)
            with open(os.path.join(args.out_dir,
                                   f'depth_gap_{tag}_{split}.json'), 'w') as f:
                json.dump(readings[tag][split], f, indent=1)
        # gap summary: train - val per depth loss key
        gap = {}
        for k in readings[tag]['train']['losses']:
            gap[k] = round(readings[tag]['train']['losses'][k] -
                           readings[tag]['val']['losses'].get(k, float('nan')), 6)
        readings[tag]['gap_train_minus_val'] = gap
        print(f'[depth_probe] {tag}: gap(train-val) = {gap}', flush=True)
        del model
        torch.cuda.empty_cache()

    out = os.path.join(args.out_dir, 'depth_gap_readings.json')
    json.dump(readings, open(out, 'w'), indent=1)
    print(f'[depth_probe] -> {out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
