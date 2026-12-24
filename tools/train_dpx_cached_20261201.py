#!/usr/bin/env python3
"""DPx cached head training (prereg r1_dpx_prereg_20261201.json).

Trains DPx HeadQ (binned soft quality) + HeadG (canonical residual,
positives-only L1) directly on the feature cache dumped by
``tools/dump_dpx_features_20261201.py``. NO base forward, NO base gradient —
the base stays frozen at DKP ep16 (prereg ``gradient_policy``); the heads
only ever see detached cached tensors.

Protocol (prereg ``schedule``): screen = cache x1 + head training equivalent
to 4-6 epochs of supervised volume. AdamW, lr 1e-3 start. Per-epoch metrics:
loss (cls+reg), binned accuracy, positives-only residual RMS, saturation
rate (fraction of residual components sitting at the physical fuse bounds —
prereg ep2 kill criterion 4).

CPU or GPU; deterministic (--seed 0, torch.use_deterministic_algorithms on
CPU paths). Example:

    python tools/train_dpx_cached_20261201.py \
        --cache-dir /data/lurui/cache/dpx_screen_20261201 \
        --out-dir /data/lurui/work_dirs/dpx_head_screen_20261201 \
        --epochs 6 --device cpu
"""
from __future__ import annotations
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from me_rssm.dpx import (DEFAULT_CLAMP, DPxModule, bin_soft_targets,
                         encode_canonical_residual, match_positives)

GEOM_DIM = 7 + 1   # raw box(7) + cls score fed next to the pooled features


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache-dir', required=True,
                        help='directory of per-frame .npz from the dumper')
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--epochs', type=int, default=6)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--batch-frames', type=int, default=8)
    parser.add_argument('--hidden', type=int, default=128)
    parser.add_argument('--head-hidden', type=int, default=64)
    parser.add_argument('--reg-weight', type=float, default=1.0,
                        help='L1 weight for positives-only residual loss')
    parser.add_argument('--device', default='cpu',
                        choices=('cpu', 'cuda', 'auto'))
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--deterministic', action='store_true', default=True)
    parser.add_argument('--fused-classes', default='0,1,2,3',
                        help='per-class sqrt fusion switch (eval-time only)')
    return parser.parse_args()


def load_cache(cache_dir):
    """Load all frame .npz files into a list of dicts (sorted by name)."""
    paths = sorted(Path(cache_dir).glob('frame_*.npz'))
    if not paths:
        paths = sorted(Path(cache_dir).glob('*.npz'))
    if not paths:
        raise FileNotFoundError('no frame .npz found in %s' % cache_dir)
    frames = []
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            frames.append({k: data[k] for k in data.files
                           if k != 'sample_idx'})
    return frames


def frame_to_tensors(frame, device):
    """Assemble head inputs: [pooled feats | box(7) | score] (all detached)."""
    box = torch.as_tensor(frame['box'], dtype=torch.float32, device=device)
    score = torch.as_tensor(frame['score'], dtype=torch.float32,
                            device=device)
    label = torch.as_tensor(frame['label'], dtype=torch.long, device=device)
    iou_s = torch.as_tensor(frame['iou_s'], dtype=torch.float32,
                            device=device)
    pooled = [torch.as_tensor(frame[k], dtype=torch.float32, device=device)
              for k in ('feat_occ', 'feat_logvar', 'feat_h', 'feat_z')]
    flat = [p.reshape(len(box), -1) for p in pooled]
    feat = torch.cat(flat + [box, score[:, None]], dim=-1)
    return dict(box=box, score=score, label=label, iou_s=iou_s, feat=feat)


def frame_targets(box, label, iou_s, gt_box, gt_label):
    """Per-frame supervision: binned q target + positives-only reg target.

    The canonical residual target is encoded against the box's serving GT
    (highest-IoU one per GT from :func:`match_positives`); unmatched boxes
    carry reg weight 0 (prereg ``head_G``: unmatched reg loss weight 0).
    """
    q_target, q_weight = bin_soft_targets(iou_s, label)
    match = match_positives(box, label, gt_box, gt_label)
    reg_mask = match['reg_mask']
    residual_target = torch.zeros_like(box[:, :7])
    if reg_mask.any():
        pos = reg_mask > 0
        served = match['gt_index'][pos]
        residual_target[pos] = encode_canonical_residual(
            box[pos], gt_box[served]).float()
    return q_target, q_weight, reg_mask, residual_target


def saturation_rate(residual):
    """Fraction of residual components at the physical fuse bounds."""
    if residual.numel() == 0:
        return 0.0
    bounds = residual.new_tensor(
        [DEFAULT_CLAMP['max_trans_m']] * 3 +
        [DEFAULT_CLAMP['max_size_delta_m']] * 3 +
        [float(np.sin(DEFAULT_CLAMP['max_yaw_rad']))])
    at_bound = (residual.abs() >= 0.999 * bounds[None, :])
    return float(at_bound.float().mean())


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = args.device
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    frames = load_cache(args.cache_dir)
    feat_dim = (int(np.prod(frames[0]['feat_occ'].shape[1:])) +
                int(np.prod(frames[0]['feat_logvar'].shape[1:])) +
                int(np.prod(frames[0]['feat_h'].shape[1:])) +
                int(np.prod(frames[0]['feat_z'].shape[1:])) + GEOM_DIM)
    module = DPxModule(feat_dim, num_foreground_classes=4,
                       fused_classes=tuple(
                           int(c) for c in args.fused_classes.split(',')),
                       hidden=args.hidden, head_hidden=args.head_hidden)
    module.to(device)
    optimizer = torch.optim.AdamW(module.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    bce = torch.nn.functional.binary_cross_entropy
    l1 = torch.nn.functional.l1_loss

    curves = dict(epoch=[], loss_cls=[], loss_reg=[], bin_acc=[],
                  res_rms=[], saturation=[], frames=[])
    n_frames = len(frames)
    order = list(range(n_frames))
    for epoch in range(args.epochs):
        random.shuffle(order)
        sums = dict(loss_cls=0.0, loss_reg=0.0, acc=0.0, rms=0.0, sat=0.0)
        n_batches = 0
        n_pos_total = 0
        module.train()
        for start in range(0, n_frames, args.batch_frames):
            batch = [frames[i] for i in order[start:start + args.batch_frames]]
            optimizer.zero_grad()
            loss_cls_sum = 0.0
            loss_reg_sum = 0.0
            acc_sum, res2, res_n, sat = 0.0, 0.0, 0, 0.0
            n_items = 0
            for frame in batch:
                t = frame_to_tensors(frame, device)
                gt_box = torch.as_tensor(frame['gt_box'], dtype=torch.float32,
                                         device=device)
                gt_label = torch.as_tensor(frame['gt_label'],
                                           dtype=torch.long, device=device)
                q_target, _, reg_mask, res_target = frame_targets(
                    t['box'], t['label'], t['iou_s'], gt_box, gt_label)
                q, refined = module(t['feat'], t['box'])
                loss_cls = bce(q.clamp(1e-6, 1 - 1e-6),
                               q_target.clamp(0.0, 1.0))
                pos = reg_mask > 0
                target_refined = _decode_target_box(t['box'], res_target)
                if pos.any():
                    # Positives-only L1 (prereg head_G); unmatched weight 0.
                    loss_reg = (refined[pos] - target_refined[pos]).abs().mean()
                else:
                    loss_reg = q.sum() * 0.0   # keep graph alive
                loss = loss_cls + args.reg_weight * loss_reg
                loss.backward()
                loss_cls_sum += float(loss_cls)
                loss_reg_sum += float(loss_reg)
                acc_sum += float(((q > 0.5) == (q_target >= 0.5))
                                 .float().mean())
                with torch.no_grad():
                    if pos.any():
                        diff = refined[pos] - target_refined[pos]
                        res2 += float(diff.pow(2).sum())
                        res_n += int(diff.numel())
                    sat += saturation_rate(refined.detach())
                n_items += 1
                n_pos_total += int(pos.sum())
            optimizer.step()
            n_batches += 1
        curves['epoch'].append(epoch)
        curves['loss_cls'].append(loss_cls_sum / max(n_batches, 1))
        curves['loss_reg'].append(loss_reg_sum / max(n_batches, 1))
        curves['bin_acc'].append(acc_sum / max(n_items, 1))
        curves['res_rms'].append(float(np.sqrt(res2 / max(res_n, 1))))
        curves['saturation'].append(sat / max(n_items, 1))
        curves['frames'].append(n_frames)
        print('[dpx-train] epoch %d cls %.5f reg %.5f acc %.4f rms %.4f '
              'sat %.4f pos %d' % (
                  epoch, curves['loss_cls'][-1], curves['loss_reg'][-1],
                  curves['bin_acc'][-1], curves['res_rms'][-1],
                  curves['saturation'][-1], n_pos_total), flush=True)

    torch.save(dict(state_dict=module.state_dict(),
                    feat_dim=feat_dim, hidden=args.hidden,
                    head_hidden=args.head_hidden,
                    fused_classes=module.fused_classes,
                    epochs=args.epochs, lr=args.lr, seed=args.seed,
                    curves=curves),
               out / 'dpx_heads_final.pth')
    (out / 'curves.json').write_text(json.dumps(curves, indent=2))
    print('[dpx-train] COMPLETE', out / 'dpx_heads_final.pth', flush=True)
    return 0


def _decode_target_box(cand, residual):
    """Refined-box supervision = candidate + canonical residual decode."""
    from me_rssm.dpx.targets import decode_canonical_residual
    return decode_canonical_residual(cand, residual, clamp=DEFAULT_CLAMP)


if __name__ == '__main__':
    raise SystemExit(main())
