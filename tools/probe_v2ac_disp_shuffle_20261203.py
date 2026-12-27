#!/usr/bin/env python3
"""G5 causal-intervention probe for the v2a+c arm (prereg §4.5).

Load a TRAINED v2ac checkpoint and run train-mode forwards on real batches,
capturing for every disp-supervised call:
  aligned   = SmoothL1(disp_pred, disp_targets)      (as trained)
  shuffled  = SmoothL1(disp_pred, disp_targets[perm]) (batch-level permute)
Gate (prereg: 置换损失必须显著大于对齐损失): report the mean ratio and the
per-batch readings; interpretation anchors on the init-time smoke
(v2ac_smoke_evidence.json G5 where aligned≈shuffled by construction).
Mechanistic expectation after training: aligned drops below its init level,
shuffled stays at init level → ratio ≫ 1.

Read-only wrt training: no backward, no optimizer, model weights untouched.
Monkeypatches me_rssm-side `rf.future_disp_loss` exactly like the launch
smoke (rssm_fusion.py:1004 call site), so no model code is modified.

Usage (from the snapshot root):
  OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=<uuid> \
  python tools/probe_v2ac_disp_shuffle_20261203.py \
    --checkpoint <work_dir>/epoch_2.pth --out <evidence.json>
"""
import argparse
import json
import os
import sys
import time

import numpy as np  # noqa: E402
import torch  # noqa: E402
from mmcv import Config  # noqa: E402
from mmcv.parallel import MMDataParallel  # noqa: E402
from mmcv.runner import load_checkpoint  # noqa: E402
from mmcv.utils import import_modules_from_strings  # noqa: E402

import mmdet3d.models.fusion_layers.rssm_fusion as rf  # noqa: E402
from mmdet3d.datasets import build_dataset, build_dataloader  # noqa: E402
from mmdet3d.models import build_model  # noqa: E402

CONFIG = ('configs/r4det/'
          'TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_'
          'future_write_v2ac.py')


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default=CONFIG)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--split', default='train', choices=('val', 'train'),
                   help='default train: the val pipeline lacks fields needed '
                        'by train_step mask-target sampling (2026-12-04 '
                        'overnight failure); init-time smoke G5 also used '
                        'the train split, so comparability is preserved. '
                        'Prereg said "val 批" -- recorded deviation.')
    p.add_argument('--batches', type=int, default=20,
                   help='disp-valid batches to collect')
    p.add_argument('--max-scan', type=int, default=400)
    p.add_argument('--shuffle-seed', type=int, default=20261203)
    return p.parse_args()


def main():
    args = parse_args()
    t0 = time.time()
    torch.manual_seed(0)
    np.random.seed(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    cfg = Config.fromfile(args.config)
    import_modules_from_strings(**cfg.custom_imports)
    cfg.model.pretrained = None
    figures_path = '/tmp/r4det_v2ac_probe_figures'
    os.makedirs(figures_path, exist_ok=True)
    cfg.model['meta_info'] = {'figures_path': figures_path,
                              'project_name': 'TJ4D'}

    dataset = build_dataset(cfg.data[args.split])
    data_loader = build_dataloader(
        dataset, samples_per_gpu=cfg.data.samples_per_gpu,
        workers_per_gpu=0, dist=False, shuffle=False)

    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    load_checkpoint(model, args.checkpoint, map_location='cpu',
                    strict=False, logger=None)
    if torch.cuda.is_available():
        wrapper = MMDataParallel(model.cuda(), device_ids=[0])
    else:
        wrapper = model
    wrapper.train()
    head = model.temporal_fusion.future_write_head
    assert head.with_disp and head.disp_out is not None, \
        'checkpoint/config must contain the disp branch'

    records = []
    orig_fdl = rf.future_disp_loss

    def fdl_capture(disp_pred, disp_targets, disp_valid, loss_weight=0.1):
        loss, stats = orig_fdl(disp_pred, disp_targets, disp_valid,
                               loss_weight)
        n = disp_targets.shape[0]
        if int(disp_valid.sum()) > 0 and n > 1:
            with torch.no_grad():
                g = torch.Generator(device='cpu')
                g.manual_seed(args.shuffle_seed + len(records))
                perm = torch.randperm(n, generator=g).to(
                    disp_targets.device)
                shuf_loss, _ = orig_fdl(disp_pred.detach(),
                                        disp_targets[perm], disp_valid,
                                        loss_weight)
            records.append(dict(
                aligned=float(loss.detach()),
                shuffled=float(shuf_loss.detach()),
                n_valid=int(disp_valid.sum())))
        return loss, stats

    rf.future_disp_loss = fdl_capture
    try:
        scanned = 0
        data_iter = iter(data_loader)
        while len(records) < args.batches and scanned < args.max_scan:
            try:
                data = next(data_iter)
            except StopIteration:
                break
            scanned += 1
            with torch.no_grad():
                wrapper.train_step(data, None)
            if scanned % 25 == 0:
                print(f'[G5] scanned {scanned}, records {len(records)}',
                      flush=True)
    finally:
        rf.future_disp_loss = orig_fdl

    aligned = [r['aligned'] for r in records]
    shuffled = [r['shuffled'] for r in records]
    mean_a = float(np.mean(aligned)) if aligned else None
    mean_s = float(np.mean(shuffled)) if shuffled else None
    reading = dict(
        schema='v2ac_g5_disp_shuffle_v1', probe='disp_shuffle_causal_gate',
        generated=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        checkpoint=args.checkpoint, split=args.split,
        batches_requested=args.batches, batches_scanned=scanned,
        n_disp_valid_batches=len(records),
        mean_aligned=mean_a, mean_shuffled=mean_s,
        ratio=(mean_s / mean_a) if (mean_a and mean_s) else None,
        per_batch=records,
        gate_note='prereg §4.5: shuffled must be significantly greater '
                  'than aligned; compare against init-time smoke G5 '
                  '(aligned≈shuffled). Mechanistic pass = aligned below '
                  'init level while shuffled stays at init level.',
        elapsed_sec=round(time.time() - t0, 1))
    with open(args.out, 'w') as fh:
        json.dump(reading, fh, indent=2)
    print('[G5]', json.dumps(dict(n=len(records), mean_aligned=mean_a,
                                  mean_shuffled=mean_s,
                                  ratio=reading['ratio'])), flush=True)


if __name__ == '__main__':
    main()
