#!/usr/bin/env python3
"""Gradient-interference probe for the future-write arm (n3v3 autopsy item 3).

Question: on parameters SHARED between the detection objective and the
future-write objective (fusion/RSSM trunk minus the write head), how aligned
are the two gradient vectors on the same batch?

Structural fact this probe verifies first (rssm_fusion.py n3v3 bb462ba):
`_FutureStateCheckpoint.backward` recomputes the fusion state path under
`torch.enable_grad()` and calls `torch.autograd.backward(outputs, gradients)`
-- the write-loss gradient IS deposited into the fusion module parameters
(the outer Function returns None, but the leaf params accumulate).  So the
trained objective  total_loss = det_losses + loss_rssm_future_write  sees
g_total = g_det + g_write on the shared set, and the interference diagnostic
is cos(g_det, g_write) per batch.

Method (read-only wrt training, no optimizer, weights untouched):
  1. training-mode forward on a real train-split batch -> losses dict
  2. write_loss = losses['loss_rssm_future_write'] (absent -> skip batch)
  3. zero shared grads; write_loss.backward(retain_graph=True); snapshot g_w
  4. zero shared grads; det_loss(sum of other loss* keys).backward();
     snapshot g_d
  5. cos = <g_d, g_w> / (|g_d| |g_w|) over the flattened shared set;
     also norms, ratio, per-submodule breakdown, and a negative control
     (a backbone param must stay grad-free after the write backward --
     proves the write gradient does not escape the fusion).

Usage (from the snapshot root):
  OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=<uuid> \
  python tools/probe_n3v3_grad_cosine_20261206.py \
    --config <arm config> --checkpoint <epoch .pth> --out <readings.json>
"""
import argparse
import json
import os
import sys
import time

SNAP_DEFAULT = '/data/lurui/source/r4det_n3v3_20261204'


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--snapshot-root', default=SNAP_DEFAULT)
    p.add_argument('--config', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--split', default='train', choices=('val', 'train'),
                   help='train default: the interference question is about '
                        'the training-time objective (G5 template deviation '
                        'note applies identically)')
    p.add_argument('--batches', type=int, default=20,
                   help='valid (dual-loss) batches to collect')
    p.add_argument('--max-scan', type=int, default=80)
    p.add_argument('--batch-size', type=int, default=1,
                   help='loader samples_per_gpu override; default 1: the '
                        'training forward at spg=2 retains both loss graphs '
                        'simultaneously in this probe (write backward keeps '
                        'the graph for the det backward) and OOMs a 24GB '
                        '4090; spg=1 halves the footprint. Cosine is a '
                        'per-batch diagnostic; same override for all arms.')
    p.add_argument('--exclude-substr', nargs='*', default=(),
                   help='extra param-name substrings to exclude from the '
                        'shared set (future_write_head is always excluded)')
    return p.parse_args()


def main():
    args = parse_args()
    t0 = time.time()
    snapshot_root = os.path.abspath(args.snapshot_root)
    if snapshot_root not in sys.path:
        sys.path.insert(0, snapshot_root)
    os.environ['PYTHONPATH'] = (snapshot_root + os.pathsep +
                                os.environ.get('PYTHONPATH', ''))
    import training_old_version  # noqa: E402
    training_old_version.use_old_version()
    import numpy as np  # noqa: E402
    import torch  # noqa: E402
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4')))
    torch.manual_seed(0)
    np.random.seed(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    from mmcv import Config  # noqa: E402
    from mmcv.parallel import MMDataParallel  # noqa: E402
    from mmcv.runner import load_checkpoint  # noqa: E402
    from mmdet.utils import compat_cfg  # noqa: E402
    from mmdet3d.datasets import build_dataloader, build_dataset  # noqa: E402
    from mmdet3d.models import build_model  # noqa: E402

    cfg = compat_cfg(Config.fromfile(args.config))
    cfg.model.pretrained = None
    figures = '/tmp/r4det_grad_cosine_figures'
    os.makedirs(figures, exist_ok=True)
    cfg.model['meta_info'] = dict(figures_path=figures,
                                  project_name='TJ4D_grad_cosine_probe')

    LOADER_KEYS = ('samples_per_gpu', 'workers_per_gpu', 'shuffle', 'sampler',
                   'batch_sampler', 'pin_memory', 'persistent_workers',
                   'prefetch_factor')
    ds_cfg = dict(cfg.data[args.split])
    for k in LOADER_KEYS:
        ds_cfg.pop(k, None)
    dataset = build_dataset(ds_cfg)
    loader = build_dataloader(
        dataset, samples_per_gpu=args.batch_size,
        workers_per_gpu=0, dist=False, shuffle=False, drop_last=True)

    model = build_model(cfg.model, train_cfg=cfg.get('train_cfg'),
                        test_cfg=cfg.get('test_cfg'))
    load_checkpoint(model, args.checkpoint, map_location='cpu',
                    strict=False, logger=None)
    model = MMDataParallel(model.cuda(), device_ids=[0])
    module = model.module
    model.train()
    # BatchNorm1d in train mode crashes at batch-1 (spg=1 OOM mitigation);
    # switch BN1d to eval (checkpoint running stats) exactly like the
    # fw_v1_autopsy capture convention. BN2d stays in train mode to match
    # training-time feature statistics; a BN2d singleton batch is retried
    # once after a full-BN eval fallback (logged).
    n_bn1d = 0
    for m in module.modules():
        if isinstance(m, torch.nn.BatchNorm1d) and m.training:
            m.eval()
            n_bn1d += 1
    print(f'[grad] {n_bn1d} BatchNorm1d modules set to eval (batch-1 '
          'safety; BN2d left in train mode)', flush=True)

    fusion = module.temporal_fusion
    excludes = ('future_write_head',) + tuple(args.exclude_substr)
    shared = [(n, p) for n, p in fusion.named_parameters()
              if p.requires_grad and not any(e in n for e in excludes)]
    assert shared, 'empty shared parameter set'
    # negative control: one backbone parameter must not receive write grads
    backbone_param = None
    for n, p in module.named_parameters():
        if p.requires_grad and ('img_backbone' in n or 'backbone' in n):
            backbone_param = (n, p)
            break

    def flatten(grads):
        parts = [g.reshape(-1) for g in grads if g is not None]
        return torch.cat(parts, 0) if parts else None

    def snapshot(params):
        out = []
        for _, p in params:
            out.append(p.grad.detach().clone()
                       if p.grad is not None else torch.zeros_like(p))
        return out

    def coverage(grads):
        return sum(1 for g in grads if g.abs().sum() > 0)

    def zero(params):
        for _, p in params:
            p.grad = None

    records = []
    escape_note = None
    scanned = 0
    data_iter = iter(loader)
    while len(records) < args.batches and scanned < args.max_scan:
        try:
            data = next(data_iter)
        except StopIteration:
            break
        scanned += 1
        zero(shared)
        if backbone_param is not None:
            zero([backbone_param])
        try:
            losses = model(return_loss=True, **data)
        except ValueError as exc:
            if 'more than 1 value per channel' in str(exc):
                n_bn = 0
                for m in module.modules():
                    if isinstance(m, (torch.nn.BatchNorm1d,
                                      torch.nn.BatchNorm2d,
                                      torch.nn.BatchNorm3d)) and m.training:
                        m.eval()
                        n_bn += 1
                print(f'[grad] FALLBACK: {n_bn} BN modules -> eval after '
                      'singleton-batch failure', flush=True)
                losses = model(return_loss=True, **data)
            else:
                raise
        def as_tensor(v):
            if isinstance(v, (list, tuple)):
                v = sum(v[1:], v[0]) if len(v) > 1 else v[0]
            return v

        write_loss = as_tensor(losses.get('loss_rssm_future_write')) \
            if losses.get('loss_rssm_future_write') is not None else None
        det_keys = sorted(k for k in losses
                          if k.startswith('loss')
                          and k != 'loss_rssm_future_write')
        if write_loss is None or not det_keys or \
                not torch.isfinite(write_loss.detach()):
            print(f'[grad] batch {scanned}: no dual losses / non-finite '
                  f'write loss, skip', flush=True)
            del losses, write_loss
            torch.cuda.empty_cache()
            continue
        if float(write_loss.detach()) == 0.0:
            # all edges of this batch are single-class (v1 rule -> joint
            # write loss structurally zero -> zero write gradient).  Train
            # supply is sparse: only ~1/4 of batches carry any write
            # gradient (2026-12-06 dbg scan).  Skip: cosine undefined.
            print(f'[grad] batch {scanned}: zero write loss (single-class '
                  'edges), skip', flush=True)
            del losses, write_loss
            torch.cuda.empty_cache()
            continue
        det_loss = None
        for k in det_keys:
            v = as_tensor(losses[k])
            det_loss = v if det_loss is None else det_loss + v
        # write gradient (deposited by _FutureStateCheckpoint.backward)
        write_loss.backward(retain_graph=True)
        g_w = snapshot(shared)
        write_head_norm = float(torch.sqrt(sum(
            p.grad.detach().pow(2).sum()
            for n, p in fusion.named_parameters()
            if 'future_write_head' in n and p.grad is not None)))
        # escape control: backbone must be untouched by the write backward
        if backbone_param is not None and \
                backbone_param[1].grad is not None and \
                float(backbone_param[1].grad.abs().sum()) > 0:
            escape_note = (f'write backward leaked into backbone param '
                           f'{backbone_param[0]} at batch {scanned}')
        zero(shared)
        if backbone_param is not None:
            zero([backbone_param])
        # detection gradient
        det_loss.backward()
        g_d = snapshot(shared)
        fw, fd = flatten(g_w), flatten(g_d)
        if fw is None or fd is None or fw.numel() == 0 or \
                fw.numel() != fd.numel():
            del losses, write_loss, det_loss, g_w, g_d
            torch.cuda.empty_cache()
            continue
        dot = float(torch.dot(fw, fd))
        nw = float(fw.norm())
        nd = float(fd.norm())
        cos = dot / (nw * nd) if nw > 0 and nd > 0 else None
        # intersection-only cosine (params with nonzero grads from BOTH
        # losses) as a secondary readout
        both = [i for i in range(len(g_w))
                if g_w[i].abs().sum() > 0 and g_d[i].abs().sum() > 0]
        cos_inter = None
        if both:
            fi = torch.cat([g_w[i].reshape(-1) for i in both])
            di = torch.cat([g_d[i].reshape(-1) for i in both])
            ni, ndi = float(fi.norm()), float(di.norm())
            cos_inter = float(torch.dot(fi, di)) / (ni * ndi) \
                if ni > 0 and ndi > 0 else None
        # per-submodule breakdown (top-level fusion children)
        sub = {}
        for (n, _), gw, gd in zip(shared, g_w, g_d):
            if gw is None or gd is None:
                continue
            key = n.split('.')[0]
            a, b, c = sub.get(key, (0.0, 0.0, 0.0))
            sub[key] = (a + float(torch.dot(gw.reshape(-1),
                                            gd.reshape(-1))),
                        b + float(gw.norm() ** 2),
                        c + float(gd.norm() ** 2))
        sub_out = {k: dict(dot=v[0],
                           write_norm=v[1] ** 0.5,
                           det_norm=v[2] ** 0.5,
                           cos=(v[0] / (v[1] * v[2]) ** 0.5
                                if v[1] > 0 and v[2] > 0 else None))
                   for k, v in sub.items()}
        records.append(dict(
            batch=scanned,
            det_loss=float(det_loss.detach()),
            write_loss=float(write_loss.detach()),
            cos=cos, cos_intersection=cos_inter,
            n_params_both=(len(both) if cos_inter is not None
                           or both else 0),
            dot=dot, write_norm=nw, det_norm=nd,
            norm_ratio=(nd / nw if nw > 0 else None),
            n_shared_params=len(shared),
            write_head_grad_norm=write_head_norm,
            per_submodule=sub_out))
        zero(shared)
        if len(records) % 5 == 0:
            print(f'[grad] {len(records)}/{args.batches} valid batches '
                  f'(scanned {scanned})', flush=True)
        del losses, write_loss, det_loss, g_w, g_d, fw, fd
        torch.cuda.empty_cache()

    cos_list = [r['cos'] for r in records if r['cos'] is not None]
    cos_int_list = [r['cos_intersection'] for r in records
                    if r.get('cos_intersection') is not None]
    ratio_list = [r['norm_ratio'] for r in records
                  if r['norm_ratio'] is not None]
    reading = dict(
        schema='n3v3_autopsy_grad_cosine_v1',
        probe='gradient_interference_shared_trunk',
        generated=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        snapshot_root=snapshot_root, config=args.config,
        checkpoint=args.checkpoint, split=args.split,
        n_shared_params=len(shared),
        shared_param_names=[n for n, _ in shared],
        batches_requested=args.batches, batches_scanned=scanned,
        n_valid_batches=len(records),
        mean_cos=float(np.mean(cos_list)) if cos_list else None,
        median_cos=float(np.median(cos_list)) if cos_list else None,
        cos_std=float(np.std(cos_list)) if cos_list else None,
        mean_cos_intersection=(float(np.mean(cos_int_list))
                               if cos_int_list else None),
        median_cos_intersection=(float(np.median(cos_int_list))
                                 if cos_int_list else None),
        mean_det_norm=float(np.mean([r['det_norm'] for r in records]))
        if records else None,
        mean_write_norm=float(np.mean([r['write_norm'] for r in records]))
        if records else None,
        mean_norm_ratio=float(np.mean(ratio_list)) if ratio_list else None,
        gradient_escape_note=escape_note,
        per_batch=records,
        note='cos(g_det, g_write) on fusion params minus future_write_head; '
             'cos ~ -1 = fully opposing updates on the shared trunk, '
             'cos ~ 0 = independent, cos > 0 = reinforcing. Gradients are '
             'pre-optimizer single-batch components of the actual training '
             'sum (total = det + weighted write).',
        elapsed_sec=round(time.time() - t0, 1))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w') as fh:
        json.dump(reading, fh, indent=2)
    print('[grad]', json.dumps(dict(
        n=len(records), mean_cos=reading['mean_cos'],
        median_cos=reading['median_cos'],
        mean_det_norm=reading['mean_det_norm'],
        mean_write_norm=reading['mean_write_norm'],
        escape=escape_note)), flush=True)


if __name__ == '__main__':
    main()
