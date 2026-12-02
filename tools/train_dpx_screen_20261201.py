#!/usr/bin/env python3
"""DPx screen exploration-matrix runner (prereg r1_dpx_prereg_20261201.json
head_training_protocol + exploration_matrix; CPU-only).

Loads the feature cache ONCE, precomputes supervision targets (both positive
definitions), then sweeps a list of configurations sequentially:

    lr x hidden x target(B1 binned / B2 continuous) x trunk(shared/split)
    x headG-unmatched(drop / weak-identity) x headG-posdef(wide / strict)

Each config trains 10 epochs (epoch-4/6/10 readouts == separate runs with
the same seed, because the data order is re-shuffled per epoch
deterministically); after every epoch it scores the TRAIN-HOLDOUT frames
(ranking AUC per class = primary prereg selection metric, binned accuracy,
positives-only residual RMS, saturation rate). Holdout frames are NEVER
trained on; the val cache is never touched by this script.

All randomness is seeded (seed 0); per-config torch seeds are derived
deterministically from the config index so arms are exactly reproducible.
"""
from __future__ import annotations
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch as _torch
_avail_default = _torch.cuda.is_available
if not _avail_default():
    # some repo ops assert torch.cuda.is_available() at import time only; with
    # CUDA_VISIBLE_DEVICES empty no GPU is visible or used (CPU-only mandate)
    _torch.cuda.is_available = lambda: True
from me_rssm.dpx import (DEFAULT_CLAMP, HeadG, HeadQ, bin_soft_targets,
                         encode_canonical_residual, match_positives)
from me_rssm.dpx.targets import decode_canonical_residual, box_geom_feats
if not _avail_default():
    _torch.cuda.is_available = _avail_default   # restore: CPU-only thereafter

CLASS_NAMES = ('Pedestrian', 'Cyclist', 'Car', 'Truck')
POS_THRESH = np.array([0.25, 0.25, 0.5, 0.5])   # binned-target thresholds
GEOM_DIM = 7 + 1


# ---------------------------------------------------------------- module
class ScreenDPx(nn.Module):
    """Shared or split trunk + HeadQ + HeadG (refine -> score structure)."""

    def __init__(self, feat_dim, hidden, head_hidden, trunk='shared'):
        super().__init__()
        self.trunk_mode = trunk
        if trunk == 'shared':
            self.trunk = nn.Sequential(
                nn.Linear(feat_dim, hidden), nn.ReLU(inplace=True),
                nn.Linear(hidden, hidden), nn.ReLU(inplace=True))
            self.head_q = HeadQ(hidden + 6, head_hidden)
            self.head_g = HeadG(hidden, head_hidden)
        elif trunk == 'split':
            self.trunk_q = nn.Sequential(
                nn.Linear(feat_dim, hidden), nn.ReLU(inplace=True),
                nn.Linear(hidden, hidden), nn.ReLU(inplace=True))
            self.trunk_g = nn.Sequential(
                nn.Linear(feat_dim, hidden), nn.ReLU(inplace=True),
                nn.Linear(hidden, hidden), nn.ReLU(inplace=True))
            self.head_q = HeadQ(hidden + 6, head_hidden)
            self.head_g = HeadG(hidden, head_hidden)
        else:
            raise ValueError(trunk)

    def forward(self, feat, cand):
        if self.trunk_mode == 'shared':
            h = self.trunk(feat)
            residual = self.head_g(h)
        else:
            residual = self.head_g(self.trunk_g(feat))
        refined = decode_canonical_residual(cand, residual,
                                            clamp=DEFAULT_CLAMP)
        if self.trunk_mode == 'shared':
            q = self.head_q(torch.cat([h, box_geom_feats(refined)], dim=-1))
        else:
            q = self.head_q(torch.cat(
                [self.trunk_q(feat), box_geom_feats(refined)], dim=-1))
        return q, refined, residual


# ---------------------------------------------------------------- helpers
def load_split(path, key):
    return json.load(open(path))[key]


def load_frames(cache_dir, sids):
    frames = []
    for sid in sids:
        p = Path(cache_dir) / ('frame_%s.npz' % sid)
        with np.load(p, allow_pickle=False) as d:
            frames.append({k: d[k] for k in d.files})
    return frames


def precompute_targets(frames, posdef):
    """Per-frame supervision tensors (independent of hyperparams)."""
    kw = dict(pos_iou_threshold=0.1, pos_center_dist=2.0)
    if posdef == 'strict':
        # PartA2-style: IoU-threshold-only positives, no centre-distance arm
        kw = dict(pos_iou_threshold=0.5, pos_center_dist=0.0)
    out = []
    for fr in frames:
        box = torch.as_tensor(fr['box'][:, :7], dtype=torch.float32)
        label = torch.as_tensor(fr['label'], dtype=torch.long)
        iou_s = torch.as_tensor(fr['iou_s'], dtype=torch.float32)
        gt = torch.as_tensor(fr['gt_box'][:, :7], dtype=torch.float32)
        gtl = torch.as_tensor(fr['gt_label'], dtype=torch.long)
        m = match_positives(box, label, gt, gtl, **kw)
        reg_mask = m['reg_mask']
        res_t = torch.zeros_like(box)
        pos = reg_mask > 0
        if pos.any():
            res_t[pos] = encode_canonical_residual(
                box[pos], gt[m['gt_index'][pos]]).float()
        q1, w1 = bin_soft_targets(iou_s, label)
        out.append(dict(box=box, label=label, iou_s=iou_s, score=torch.as_tensor(
            fr['score'], dtype=torch.float32), q_b1=q1, reg_mask=reg_mask,
            res_t=res_t))
    return out


def frame_feats(fr, drop_occ=False):
    """feat layout: [occ(1)? | logvar(7) | h(256) | z(256) | box(7) | score].

    v2 (frozen r2 design_locked.head_Q_inputs_v2) removes radar_occ from the
    Head-Q inputs — --drop-occ / cfg-driven.
    """
    parts = []
    if not drop_occ:
        parts.append(fr['feat_occ'].reshape(len(fr['box']), -1))
    parts += [
        fr['feat_logvar'].reshape(len(fr['box']), -1),
        fr['feat_h'].reshape(len(fr['box']), -1),
        fr['feat_z'].reshape(len(fr['box']), -1),
        fr['box'][:, :7], fr['score'][:, None]]
    return torch.as_tensor(np.concatenate(parts, axis=1),
                           dtype=torch.float32)


PAIR_K = 32          # frozen r2: top-K candidates per frame
PAIR_MARGIN = 0.05   # frozen r2: |Δiou| gate
PAIR_MAX = 64        # frozen r2: per-frame pair cap
PAIR_TAU = 0.1       # frozen r2: logistic temperature
PAIR_STATS = {'frames': 0, 'pairs': 0, 'capped_frames': 0}   # provenance


def pairwise_loss_frame(q, iou, score, label, epoch, frame_id):
    """Frozen r2 objective component: within-frame pairwise ranking loss.

    Top-K=32 by score, same-class pairs with |Δiou| >= 0.05, direction
    sign(Δiou), per-pair weight |Δiou|, downsampled to <=64 pairs with a
    frame-deterministic RNG. Loss = weighted softplus(-sign*(q_i-q_j)/tau).
    Returns 0.0-tensor when <1 valid pair (keeps the graph alive via q).
    """
    import numpy as np
    k = min(PAIR_K, len(q))
    order = np.argsort(-score.numpy(), kind='mergesort')[:k]
    qi = q[order].cpu()
    ii = iou[order].cpu().numpy()
    li = label[order].cpu().numpy()
    pairs = []
    for a in range(k):
        for b in range(a + 1, k):
            if li[a] != li[b]:
                continue
            di = ii[a] - ii[b]
            if abs(di) < PAIR_MARGIN:
                continue
            pairs.append((a, b, 1.0 if di > 0 else -1.0, abs(di)))
    if not pairs:
        return q.sum() * 0.0
    PAIR_STATS['frames'] += 1
    PAIR_STATS['capped_frames'] += int(len(pairs) > PAIR_MAX)
    rng = np.random.default_rng([epoch, frame_id])
    if len(pairs) > PAIR_MAX:
        idx = rng.choice(len(pairs), PAIR_MAX, replace=False)
        pairs = [pairs[t] for t in idx]
    PAIR_STATS['pairs'] += len(pairs)   # post-cap: pairs actually used
    a = torch.tensor([p[0] for p in pairs])
    b = torch.tensor([p[1] for p in pairs])
    sign = torch.tensor([p[2] for p in pairs], dtype=torch.float32)
    w = torch.tensor([p[3] for p in pairs], dtype=torch.float32)
    margin = sign * (qi[a] - qi[b]) / PAIR_TAU
    return (torch.nn.functional.softplus(-margin) * w).sum() / w.sum()


def auc(score, label):
    """Mann-Whitney AUC with average-rank tie handling."""
    label = np.asarray(label, dtype=np.int64)
    n1 = int(label.sum())
    n0 = int(len(label) - n1)
    if n1 == 0 or n0 == 0:
        return float('nan')
    order = np.argsort(score, kind='mergesort')
    ranks = np.empty(len(score), dtype=np.float64)
    sorted_scores = np.asarray(score)[order]
    # average ranks for ties
    i = 0
    r = 1
    while i < len(sorted_scores):
        j = i
        while j + 1 < len(sorted_scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (r + r + (j - i))
        r += j - i + 1
        i = j + 1
    return float((ranks[label == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def holdout_metrics(module, hold, batch=8, device='cpu'):
    module.eval()
    qs, labels, ious, res_stats = [], [], [], [0.0, 0, 0.0]
    acc_n, acc_pos = 0.0, 0
    with torch.no_grad():
        for s in range(0, len(hold), batch):
            chunk = hold[s:s + batch]
            feat = torch.cat([h['feat'] for h in chunk]).to(device)
            box = torch.cat([h['t']['box'] for h in chunk]).to(device)
            q, refined, residual = module(feat, box)
            off = 0
            for h in chunk:
                n = len(h['t']['box'])
                qs.append(q[off:off + n].cpu().numpy())
                labels.append(h['t']['label'].numpy())
                ious.append(h['t']['iou_s'].numpy())
                pos = h['t']['reg_mask'] > 0
                if pos.any():
                    target_refined = decode_canonical_residual(
                        h['t']['box'], h['t']['res_t'], clamp=DEFAULT_CLAMP)
                    diff = (refined[off:off + n][pos] -
                            target_refined[pos]).numpy()
                    res_stats[0] += float((diff ** 2).sum())
                    res_stats[1] += diff.size
                acc_pos += int(((q[off:off + n].cpu().numpy() > 0.5) ==
                                (h['t']['iou_s'].numpy() >=
                                 POS_THRESH[h['t']['label'].numpy()])).sum())
                acc_n += n
                off += n
            res_stats[2] += saturation_rate(residual.detach()).item() * \
                int(box.shape[0])
    q = np.concatenate(qs)
    lab = np.concatenate(labels)
    iou = np.concatenate(ious)
    per_class = {}
    for c in range(4):
        m = lab == c
        per_class[CLASS_NAMES[c]] = auc(q[m], (iou[m] >= POS_THRESH[c]))
    micro = auc(q, (iou >= POS_THRESH[lab]))
    return dict(auc_per_class=per_class, auc_micro=micro,
                bin_acc=acc_pos / max(acc_n, 1),
                res_rms=float(np.sqrt(res_stats[0] / max(res_stats[1], 1))),
                saturation=res_stats[2] / max(acc_n, 1))


def saturation_rate(residual):
    bounds = residual.new_tensor(
        [DEFAULT_CLAMP['max_trans_m']] * 3 +
        [DEFAULT_CLAMP['max_size_delta_m']] * 3 +
        [float(np.sin(DEFAULT_CLAMP['max_yaw_rad']))])
    return (residual.abs() >= 0.999 * bounds[None, :]).float().mean()


def train_config(cfg, fit, hold, feat_dim, device='cpu', epochs=10,
                 batch_frames=8, reg_weight=1.0, weak_weight=0.1):
    global PAIR_K
    PAIR_K = int(cfg.get('pair_k', 32))   # frozen r2: K=32 main, K=64 ablation
    torch.manual_seed(cfg['seed'])
    np.random.seed(cfg['seed'])
    module = ScreenDPx(feat_dim, cfg['hidden'], 64, trunk=cfg['trunk'])
    module.to(device)
    opt = torch.optim.AdamW(module.parameters(), lr=cfg['lr'], weight_decay=1e-4)
    curve = []
    order = np.arange(len(fit))
    for ep in range(epochs):
        module.train()
        np.random.shuffle(order)
        sums = dict(loss=0.0, loss_reg=0.0, n=0)
        ps0 = dict(PAIR_STATS)
        t0 = time.time()
        for s in range(0, len(order), batch_frames):
            chunk = [fit[i] for i in order[s:s + batch_frames]]
            feat = torch.cat([c['feat'] for c in chunk]).to(device)
            box = torch.cat([c['t']['box'] for c in chunk]).to(device)
            lab = torch.cat([c['t']['label'] for c in chunk]).to(device)
            iou = torch.cat([c['t']['iou_s'] for c in chunk]).to(device)
            rmask = torch.cat([c['t']['reg_mask'] for c in chunk]).to(device)
            res_t = torch.cat([c['t']['res_t'] for c in chunk]).to(device)
            if cfg['target'] == 'B1':
                thr = torch.as_tensor(POS_THRESH, dtype=torch.float32,
                                      device=lab.device)[lab]
                q_t = torch.where(
                    iou >= thr, torch.ones_like(iou),
                    torch.where(iou < 0.25, torch.zeros_like(iou),
                                iou * 2 - 0.5))
            else:
                q_t = iou
            q, refined, residual = module(feat, box)
            if cfg['target'] == 'B1':
                loss_q = torch.nn.functional.binary_cross_entropy(
                    q.clamp(1e-6, 1 - 1e-6), q_t.clamp(0, 1))
            elif cfg['target'] == 'pair':
                loss_q = q.sum() * 0.0
            else:   # 'B1_pair' handled after the per-frame loop below
                loss_q = torch.nn.functional.binary_cross_entropy(
                    q.clamp(1e-6, 1 - 1e-6), q_t.clamp(0, 1))
            loss_pair = q.sum() * 0.0
            off = 0
            if cfg['target'] in ('pair', 'B1_pair'):
                for ci, c in enumerate(chunk):
                    n_c = len(c['t']['box'])
                    loss_pair = loss_pair + pairwise_loss_frame(
                        q[off:off + n_c], iou[off:off + n_c],
                        c['t']['score'], c['t']['label'], ep, c['fid'])
                    off += n_c
                loss_pair = loss_pair / max(len(chunk), 1)
            pos = rmask > 0
            # prereg head_G: supervise the REFINED BOX against the decoded
            # target box (canonical residual decode of the served GT),
            # identical to tools/train_dpx_cached_20261201.py
            target_refined = decode_canonical_residual(box, res_t,
                                                       clamp=DEFAULT_CLAMP)
            if cfg['unmatched'] == 'weak':
                neg = ~pos.bool()
                loss_reg = refined[pos].sub(
                    target_refined[pos]).abs().mean() if pos.any() \
                    else q.sum() * 0
                loss_neg = (refined[neg] - box[neg]).abs().mean() * \
                    weak_weight if neg.any() else q.sum() * 0
                loss = loss_q + reg_weight * loss_reg + loss_neg
            else:
                loss_reg = refined[pos].sub(
                    target_refined[pos]).abs().mean() if pos.any() \
                    else q.sum() * 0
                loss = loss_q + loss_pair + reg_weight * loss_reg
            opt.zero_grad()
            loss.backward()
            opt.step()
            sums['loss'] += float(loss_q)
            sums['loss_reg'] += float(loss_reg)
            sums['n'] += 1
        m = holdout_metrics(module, hold, device=device)
        n_pf = PAIR_STATS['frames'] - ps0['frames']
        m.update(epoch=ep + 1, loss_q=sums['loss'] / max(sums['n'], 1),
                 loss_reg=sums['loss_reg'] / max(sums['n'], 1),
                 pairs_per_frame=(PAIR_STATS['pairs'] - ps0['pairs']) /
                 max(n_pf, 1),
                 capped_frame_frac=(PAIR_STATS['capped_frames'] -
                                    ps0['capped_frames']) / max(n_pf, 1),
                 seconds=round(time.time() - t0, 1), **{
                     k: cfg[k] for k in ('lr', 'hidden', 'target', 'trunk',
                                         'unmatched', 'posdef')},
                 level=cfg.get('level', 'sigma0'),
                 pair_k=cfg.get('pair_k'),
                 drop_occ=cfg.get('drop_occ'))
        curve.append(m)
        print('[screen] %s ep%d AUC %.4f (P %.3f C %.3f Car %.3f T %.3f) '
              'acc %.4f rms %.4f sat %.4f %.0fs' % (
                  cfg['name'], ep + 1, m['auc_micro'],
                  m['auc_per_class']['Pedestrian'],
                  m['auc_per_class']['Cyclist'],
                  m['auc_per_class']['Car'], m['auc_per_class']['Truck'],
                  m['bin_acc'], m['res_rms'], m['saturation'], m['seconds']),
              flush=True)
    return module, curve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache-dir', required=True)
    ap.add_argument('--split-json', required=True,
                    help='fit/holdout frame lists (from the evidence dir)')
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--configs', required=True,
                    help='json list of config dicts')
    ap.add_argument('--epochs', type=int, default=10)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--drop-occ', action='store_true',
                    help='v2: remove radar_occ from the Head-Q inputs '
                         '(frozen r2 head_Q_inputs_v2); feat_dim shrinks by 1')
    args = ap.parse_args()
    drop_occ = bool(args.drop_occ)

    split = json.load(open(args.split_json))
    fit_sids, hold_sids = split['fit'], split['holdout']
    print('[screen] fit %d holdout %d' % (len(fit_sids), len(hold_sids)),
          flush=True)
    fit_frames = load_frames(args.cache_dir, fit_sids)
    hold_frames = load_frames(args.cache_dir, hold_sids)
    feat_dim = int(fit_frames[0]['feat_h'].shape[1] +
                   fit_frames[0]['feat_z'].shape[1] +
                   fit_frames[0]['feat_logvar'].shape[1] + 1 + GEOM_DIM)
    if drop_occ:
        feat_dim -= 1
    by_posdef = {}
    for pd in ('wide', 'strict'):
        by_posdef[pd] = precompute_targets(fit_frames + hold_frames, pd)
    # attach: fit/holdout order preserved by concatenation
    n_fit = len(fit_sids)
    drop_occ = bool(args.drop_occ)
    fit = [dict(feat=frame_feats(fr, drop_occ), t=None, fid=i)
           for i, fr in enumerate(fit_frames)]
    hold = [dict(feat=frame_feats(fr, drop_occ), t=None, fid=i)
            for i, fr in enumerate(hold_frames)]
    for pd, tgt in by_posdef.items():
        for i, d in enumerate(fit):
            if pd == 'wide':
                d.setdefault('t_wide', tgt[i])
            else:
                d.setdefault('t_strict', tgt[i])
        for j, d in enumerate(hold):
            d['t_' + pd] = tgt[n_fit + j]
    del fit_frames, hold_frames, by_posdef
    for d in fit + hold:
        d['t'] = d['t_wide']

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    configs = json.load(open(args.configs))
    for cfg in configs:
        if 'drop_occ' in cfg:
            assert bool(cfg['drop_occ']) == drop_occ, (
                'config drop_occ %r disagrees with --drop-occ %r'
                % (cfg['drop_occ'], drop_occ))
        cfg['drop_occ'] = drop_occ   # stamped into the saved head config
        for d in fit + hold:
            d['t'] = d['t_' + cfg['posdef']]
        module, curve = train_config(cfg, fit, hold, feat_dim,
                                     device=args.device, epochs=args.epochs)
        torch.save(dict(state_dict=module.state_dict(), config=cfg,
                        curve=curve, feat_dim=feat_dim),
                   out / ('heads_%s.pth' % cfg['name']))
        json.dump(curve, open(out / ('curve_%s.json' % cfg['name']), 'w'),
                  indent=1)
    print('[screen] COMPLETE', flush=True)


if __name__ == '__main__':
    main()
