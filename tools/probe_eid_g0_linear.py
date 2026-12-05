#!/usr/bin/env python3
"""G0 kill-test (prereg §3): can z_t linearly encode echo identity?

Frozen writeback-concat ep14 checkpoint, val frames. For each sampled
sequence: run the standard forward to collect z_t per frame + build the
3-channel identity target from the same frame's Doppler canvas (the
IdentityField logic, ego-compensated). Fit a linear probe (logistic
regression, CPU, sklearn-free closed form via least squares on one-hot)
on a subset of cells, report per-channel AUC on held-out cells.

Channels: static / dynamic / empty. Prereg line: >=2/3 channels
AUC >= 0.70 -> B component alive; <= 0.55 on >=2/3 -> z does not encode
identity (archive as mechanism-negative, drop B).

GPU needed for the z forward (batch of frames through the real model).
This script is the RUNNER; it is executed only when a GPU is free.

Usage:
  python -I tools/probe_eid_g0_linear.py \
      --ckpt /data/lurui/work_dirs/writeback_concat_3card_seed0_20261113/epoch_14.pth \
      --config /data/lurui/source/r4det_e271dbe_writeback_20261113/configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_writeback_concat.py \
      --gpu-id 0 --frames 120 --out docs/evidence/eid_g0_linear_ep14.json
"""
import argparse
import json
import os
import pickle
import sys

import numpy as np
import torch


def build_model(config_path, ckpt_path, device):
    from mmcv import Config
    from mmdet3d.models import build_model
    cfg = Config.fromfile(config_path)
    # replicate train_vod.py runtime injection (meta_info required by
    # R4Det.__init__)
    # project_name must contain 'tj4d': R4Det.__init__ derives
    # self.dataset_type from it (missing attr crashes voxelpainting).
    cfg.model.update(meta_info=dict(
        figures_path='/tmp/eid_g0_figures',
        project_name='tj4d_eid_g0_probe'))
    os.makedirs('/tmp/eid_g0_figures', exist_ok=True)
    model = build_model(cfg.model)
    ckpt = torch.load(ckpt_path, map_location='cpu')
    state = ckpt.get('state_dict', ckpt)
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f'load: missing={len(missing)} unexpected={len(unexpected)}')
    model = model.to(device).eval()
    return model, cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--config', required=True)
    ap.add_argument('--gpu-id', type=int, default=0)
    ap.add_argument('--frames', type=int, default=120)
    ap.add_argument('--seq-len', type=int, default=3,
                    help='frames per sequence fed through the state')
    ap.add_argument('--holdout', type=float, default=0.3)
    ap.add_argument('--out', default='docs/evidence/eid_g0_linear_ep14.json')
    args = ap.parse_args()

    sys.path.insert(0, os.getcwd())
    from me_rssm.eid import IdentityField
    from me_rssm.modality_bus import ModalityContext

    device = torch.device(f'cuda:{args.gpu_id}'
                          if torch.cuda.is_available() else 'cpu')
    model, cfg = build_model(args.config, args.ckpt, device)

    # probe5-proven driving: full model(return_loss=False) call; the
    # fusion's z_state and the bus canvas both refer to the LAST frame
    # after the call. G0 is a per-frame probe: identity target built
    # from the SAME (last) frame's canvas, no accumulation needed.
    from mmdet3d.datasets import build_dataloader, build_dataset
    # (ckpt already loaded inside build_model; double-load removed)
    if device.type == 'cuda':
        from mmcv.parallel import MMDataParallel
        model = MMDataParallel(model, device_ids=[args.gpu_id])
    model.eval()

    dataset = build_dataset(cfg.data.val)
    loader = build_dataloader(
        dataset, samples_per_gpu=1, workers_per_gpu=2, shuffle=False,
        dist=False)

    pc_range = [0.0, -40.0, -3.0, 70.4, 40.0, 1.0]
    field_mod = IdentityField(pc_range)
    inner = model.module if hasattr(model, 'module') else model

    Zs, Ts = [], []
    for bi, data in enumerate(loader):
        if len(Zs) >= args.frames:
            break
        with torch.no_grad():
            model(return_loss=False, rescale=True, **data)
        z_t = inner.temporal_fusion.z_state
        canvas = ModalityContext.get('velocity_bev')
        if z_t is None or canvas is None:
            continue
        H_, W_ = z_t.shape[-2:]
        c = canvas
        if c.shape[-2:] == (2 * W_, 2 * H_):
            import torch.nn.functional as F
            c = F.avg_pool2d(c.float(), kernel_size=2)
            c = c.permute(0, 1, 3, 2)
        elif c.shape[-2:] != (H_, W_):
            continue
        ref = torch.zeros(1, 8, H_, W_, device=z_t.device)
        _, tgt, _ = field_mod(c.to(z_t.device), ref)
        Zs.append(z_t.cpu().numpy())
        Ts.append(tgt.cpu().numpy())
        if len(Zs) % 20 == 0:
            print(f'frames {len(Zs)}')

    Z = np.concatenate(Zs)         # (N, Cz, H, W)
    T = np.concatenate(Ts)         # (N, 3, H, W)
    print('collected:', Z.shape, T.shape)

    # ---- linear probe per channel (cell-level samples) ---------------
    # sample = (frame, cell); feature = that cell's Cz-dim z vector;
    # label = hard identity channel at that cell. Subsample 40k cells.
    rng = np.random.RandomState(0)
    N, Cz, Hh, Ww = Z.shape
    Zc = Z.transpose(0, 2, 3, 1).reshape(-1, Cz)          # (N*H*W, Cz)
    Tc = T.reshape(N, 3, -1).transpose(0, 2, 1).reshape(-1, 3)
    all_idx = rng.choice(Zc.shape[0], size=min(40000, Zc.shape[0]),
                         replace=False)
    aucs = {}
    for ch, name in enumerate(('static', 'dynamic', 'empty')):
        yb = (Tc[all_idx, ch] > 0.5).astype(np.float64)
        pos = np.where(yb > 0.5)[0]
        neg = np.where(yb <= 0.5)[0]
        m = min(len(pos), len(neg), 15000)
        if m < 50:
            aucs[name] = None
            print(f'{name}: insufficient support (pos {len(pos)}, '
                  f'neg {len(neg)})')
            continue
        rng.shuffle(neg)
        sel = np.concatenate([pos[:m], neg[:m]])
        X = Zc[all_idx[sel]].astype(np.float32)
        yy = yb[sel]
        cut = int(len(sel) * 0.7)
        perm = rng.permutation(len(sel))
        tr, te = perm[:cut], perm[cut:]
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        Xtr = (X[tr] - mu) / sd
        Xte = (X[te] - mu) / sd
        Wls = np.linalg.lstsq(np.c_[Xtr, np.ones(len(tr))],
                              yy[tr], rcond=None)[0]
        score = np.c_[Xte, np.ones(len(te))] @ Wls
        order = np.argsort(score)
        ranks = np.empty(len(te))
        ranks[order] = np.arange(1, len(te) + 1)
        pos_te = yy[te] > 0.5
        auc = (ranks[pos_te].sum()
               - pos_te.sum() * (pos_te.sum() + 1) / 2) / (
            pos_te.sum() * (~pos_te).sum())
        aucs[name] = float(auc)
        print(f'{name:8s} AUC = {auc:.4f}  (pos {pos_te.sum()}, '
              f'neg {(~pos_te).sum()})')

    alive = sum(1 for v in aucs.values() if v is not None and v >= 0.70)
    dead = sum(1 for v in aucs.values() if v is not None and v <= 0.55)
    verdict = ('B_ALIVE' if alive >= 2 else
               'B_DEAD' if dead >= 2 else 'B_INCONCLUSIVE')
    print('\nG0 verdict:', verdict, aucs)

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    json.dump(dict(aucs=aucs, verdict=verdict,
                   n_frames=int(Z.shape[0]), seq_len=args.seq_len,
                   ckpt=args.ckpt, frames_collected=int(Z.shape[0])),
              open(args.out, 'w'), indent=2)
    print('saved ->', args.out)


if __name__ == '__main__':
    main()
