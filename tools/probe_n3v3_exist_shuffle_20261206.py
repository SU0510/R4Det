#!/usr/bin/env python3
"""G5-analog causal gate for the n3v3 existence head (autopsy item 2).

Template: tools/probe_v2ac_disp_shuffle_20261203.py (disp branch version).
Adapted to the n3v3 write objective: per-edge class-balanced BCE on
existence labels (v1 semantics + v2a denoising).  For every future_write_loss
call on a trained checkpoint, on real train-split batches:
  aligned   = future_write_loss(logits, labels)        (as trained)
  shuffled  = future_write_loss(logits, labels[perm])  (batch-level permute)
Gate: after training, aligned must sit clearly below shuffled (the head has
extracted label-correlated signal); ratio ~1 means the head output is
label-independent (shortcut/dead head).  Compare against the ep8 P1n3 AUC
0.8591 (head learnable mid-training) for the longitudinal read.

Single-class edges (loss structurally zero) are recorded but excluded from
the ratio; the v3 builder already filters, so most calls are dual-class.

Read-only wrt training: no optimizer step, weights untouched.  Monkeypatches
rssm_fusion.future_write_loss exactly like the n3v3 hook toolkit.

Usage (from the snapshot root):
  OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=<uuid> \
  python tools/probe_n3v3_exist_shuffle_20261206.py \
    --config <n3v3 config> --checkpoint <epoch .pth> --out <readings.json>
"""
import argparse
import json
import os
import sys
import time

import numpy as np  # noqa: E402
import torch  # noqa: E402

SNAP_DEFAULT = '/data/lurui/source/r4det_n3v3_20261204'
CONFIG_DEFAULT = ('configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_'
                  'bptt0_gpu6base_det_future_write_n3v3.py')


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--snapshot-root', default=SNAP_DEFAULT)
    p.add_argument('--config', default=CONFIG_DEFAULT)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--split', default='train', choices=('val', 'train'),
                   help='train default (G5 template; val pipeline lacks '
                        'train_step fields, 2026-12-04 recorded deviation)')
    p.add_argument('--batches', type=int, default=20,
                   help='dual-class edge calls to collect (per edge name '
                        'aggregated afterwards)')
    p.add_argument('--max-scan', type=int, default=120)
    p.add_argument('--shuffle-seed', type=int, default=20261206)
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
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4')))
    torch.manual_seed(0)
    np.random.seed(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    from mmcv import Config  # noqa: E402
    from mmcv.parallel import MMDataParallel  # noqa: E402
    from mmcv.runner import load_checkpoint  # noqa: E402
    from mmdet.utils import compat_cfg  # noqa: E402
    import mmdet3d.models.fusion_layers.rssm_fusion as rf  # noqa: E402
    from mmdet3d.datasets import build_dataloader, build_dataset  # noqa: E402
    from mmdet3d.models import build_model  # noqa: E402

    cfg = compat_cfg(Config.fromfile(args.config))
    cfg.model.pretrained = None
    figures = '/tmp/r4det_g5n3_figures'
    os.makedirs(figures, exist_ok=True)
    cfg.model['meta_info'] = dict(figures_path=figures, project_name='TJ4D')

    LOADER_KEYS = ('samples_per_gpu', 'workers_per_gpu', 'shuffle', 'sampler',
                   'batch_sampler', 'pin_memory', 'persistent_workers',
                   'prefetch_factor')
    ds_cfg = dict(cfg.data[args.split])
    for k in LOADER_KEYS:
        ds_cfg.pop(k, None)
    dataset = build_dataset(ds_cfg)
    loader = build_dataloader(
        dataset, samples_per_gpu=int(cfg.data.get('samples_per_gpu', 2)),
        workers_per_gpu=0, dist=False, shuffle=False, drop_last=True)

    model = build_model(cfg.model, train_cfg=cfg.get('train_cfg'),
                        test_cfg=cfg.get('test_cfg'))
    load_checkpoint(model, args.checkpoint, map_location='cpu',
                    strict=False, logger=None)
    model = MMDataParallel(model.cuda(), device_ids=[0])
    model.train()
    assert getattr(model.module.temporal_fusion, 'future_write_head',
                   None) is not None, 'checkpoint must carry the write head'

    records = []
    holder = dict(edge=None)
    orig_fwl = rf.future_write_loss
    orig_sample = rf.sample_object_states

    def sample_wrapper(h, z, target, point_cloud_range, context_radius=1):
        holder['edge'] = str(target.get('edge_name', 'recent'))
        return orig_sample(h, z, target, point_cloud_range, context_radius)

    def fwl_capture(logits, labels, valid, loss_weight=0.1):
        loss, stats = orig_fwl(logits, labels, valid, loss_weight)
        with torch.no_grad():
            lab = labels.reshape(-1)
            lg = logits.reshape(-1) if logits.dim() > 1 else logits
            n = lab.shape[0]
            n_pos = int((lab > 0.5).sum())
            n_neg = int((lab <= 0.5).sum())
            aligned = float(loss.detach())
            shuffled = None
            if n > 1 and n_pos > 0 and n_neg > 0:
                lg_v = lg[valid] if valid is not None else lg
                lab_v = lab[valid] if valid is not None else lab
                g = torch.Generator(device='cpu')
                g.manual_seed(args.shuffle_seed + len(records))
                perm = torch.randperm(lab_v.shape[0],
                                      generator=g).to(lab_v.device)
                keep = torch.ones(lab_v.shape[0], dtype=torch.bool,
                                  device=lab_v.device)
                shuf, _ = orig_fwl(lg_v.detach(), lab_v[perm], keep,
                                   loss_weight)
                shuffled = float(shuf.detach())
            records.append(dict(
                edge=holder.get('edge'), n=int(n), n_pos=n_pos,
                n_neg=n_neg, aligned=aligned, shuffled=shuffled))
        return loss, stats

    rf.sample_object_states = sample_wrapper
    rf.future_write_loss = fwl_capture
    try:
        scanned = 0
        data_iter = iter(loader)
        while sum(1 for r in records if r['shuffled'] is not None) \
                < args.batches and scanned < args.max_scan:
            try:
                data = next(data_iter)
            except StopIteration:
                break
            scanned += 1
            with torch.no_grad():
                model.train_step(data, None)
            if scanned % 20 == 0:
                print(f'[G5-n3] scanned {scanned}, valid calls '
                      f'{sum(1 for r in records if r["shuffled"] is not None)}',
                      flush=True)
    finally:
        rf.sample_object_states = orig_sample
        rf.future_write_loss = orig_fwl

    valid = [r for r in records if r['shuffled'] is not None]
    per_edge = {}
    for name in sorted({r['edge'] for r in valid}):
        sub = [r for r in valid if r['edge'] == name]
        ma = float(np.mean([r['aligned'] for r in sub]))
        ms = float(np.mean([r['shuffled'] for r in sub]))
        per_edge[name] = dict(n=len(sub), mean_aligned=ma, mean_shuffled=ms,
                              ratio=(ms / ma if ma > 0 else None))
    mean_a = float(np.mean([r['aligned'] for r in valid])) if valid else None
    mean_s = float(np.mean([r['shuffled'] for r in valid])) if valid else None
    reading = dict(
        schema='n3v3_autopsy_g5_exist_shuffle_v1',
        probe='existence_head_shuffle_causal_gate',
        generated=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        snapshot_root=snapshot_root, config=args.config,
        checkpoint=args.checkpoint, split=args.split,
        batches_scanned=scanned, n_valid_calls=len(valid),
        n_single_class_calls=len(records) - len(valid),
        mean_aligned=mean_a, mean_shuffled=mean_s,
        ratio=(mean_s / mean_a if mean_a and mean_s and mean_a > 0 else None),
        per_edge=per_edge, per_call=records,
        gate_note='G5-analog: trained head must show aligned << shuffled '
                  '(ratio >> 1). ratio ~ 1 at late epochs = head output '
                  'label-independent (shortcut/regression of head health). '
                  'Longitudinal anchor: ep8 P1n3 AUC 0.8591.',
        elapsed_sec=round(time.time() - t0, 1))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w') as fh:
        json.dump(reading, fh, indent=2)
    print('[G5-n3]', json.dumps(dict(
        n=len(valid), mean_aligned=mean_a, mean_shuffled=mean_s,
        ratio=reading['ratio'], per_edge={
            k: v['ratio'] for k, v in per_edge.items()})), flush=True)


if __name__ == '__main__':
    main()
