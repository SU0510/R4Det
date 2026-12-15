#!/usr/bin/env python3
"""DPx kill-gate probe: per-input shuffle (prereg ep2_screen_kill gate 1).

For each DPx-exclusive input group (radar_occ / SGCB logvar / RSSM h /
RSSM z), permute that group's feature columns ACROSS BOXES within each
holdout frame (fixed seed, box-count-preserving) and recompute Head-Q.
Verdict per group: mean |delta q| and delta ranking-AUC. A group whose
permutation leaves q unchanged is redundant (prereg: 冗余判死 for
radar/logvar/hz); a group whose permutation DEGRADES AUC carries signal.

Feature column layout (train_dpx_screen frame_feats):
  [0] occ | [1:9] logvar | [9:265] h | [265:521] z | [521:528] box | [528] score
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / 'tools'))

_avail_default = torch.cuda.is_available
if not _avail_default():
    torch.cuda.is_available = lambda: True
from train_dpx_screen_20261201 import (ScreenDPx, auc, load_frames,
                                       POS_THRESH)  # noqa: E402
if not _avail_default():
    torch.cuda.is_available = _avail_default

GROUPS = dict(occ=slice(0, 1), logvar=slice(1, 9), h=slice(9, 265),
              z=slice(265, 521))
CLASS_NAMES = ('Pedestrian', 'Cyclist', 'Car', 'Truck')


def q_all(module, frames, device='cpu', perm_groups=()):
    qs, labs, ious = [], [], []
    with torch.no_grad():
        for fr in frames:
            feat, box, _, _ = frame_tensors(fr)
            n = len(box)
            for g in perm_groups:
                cols = GROUPS[g]
                rng = np.random.RandomState(hash(g) % (2 ** 31))
                feat[:, cols] = torch.as_tensor(
                    feat[:, cols].numpy()[rng.permutation(n)])
            q, _, _ = module(feat, box)
            qs.append(q.numpy())
            labs.append(fr['label'])
            ious.append(fr['iou_s'])
    return np.concatenate(qs), np.concatenate(labs), np.concatenate(ious)


def frame_tensors(fr):
    feat = np.concatenate([
        fr['feat_occ'].reshape(len(fr['box']), -1),
        fr['feat_logvar'].reshape(len(fr['box']), -1),
        fr['feat_h'].reshape(len(fr['box']), -1),
        fr['feat_z'].reshape(len(fr['box']), -1),
        fr['box'][:, :7], fr['score'][:, None]], axis=1)
    return (torch.as_tensor(feat, dtype=torch.float32),
            torch.as_tensor(fr['box'][:, :7], dtype=torch.float32),
            torch.as_tensor(fr['score'], dtype=torch.float32),
            torch.as_tensor(fr['label'], dtype=torch.long))


def summarize(q, lab, iou):
    per = {CLASS_NAMES[c]: round(auc(q[lab == c],
                                     iou[lab == c] >= POS_THRESH[c]), 4)
           for c in range(4)}
    return dict(auc_micro=round(auc(q, iou >= POS_THRESH[lab]), 4),
                auc_per_class=per)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--heads', required=True)
    ap.add_argument('--cache-dir', required=True)
    ap.add_argument('--split-json', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    ck = torch.load(args.heads, map_location='cpu')
    module = ScreenDPx(ck['feat_dim'], ck['config']['hidden'], 64,
                       trunk=ck['config']['trunk'])
    module.load_state_dict(ck['state_dict'])
    module.eval()
    sids = json.load(open(args.split_json))['holdout']
    frames = load_frames(args.cache_dir, sids)
    q0, lab, iou = q_all(module, frames)
    res = dict(baseline=summarize(q0, lab, iou), groups={})
    for g in GROUPS:
        q1, _, _ = q_all(module, frames, perm_groups=(g,))
        dq = np.abs(q1 - q0)
        s0 = summarize(q0, lab, iou)
        s1 = summarize(q1, lab, iou)
        res['groups'][g] = dict(
            mean_abs_dq=round(float(dq.mean()), 6),
            p99_abs_dq=round(float(np.percentile(dq, 99)), 6),
            auc_micro_baseline=s0['auc_micro'],
            auc_micro_shuffled=s1['auc_micro'],
            d_auc_micro=round(s1['auc_micro'] - s0['auc_micro'], 4),
            auc_per_class_shuffled=s1['auc_per_class'])
        print('[shuffle] %-6s mean|dq| %.5f  dAUC %+.4f (%.4f -> %.4f)' % (
            g, res['groups'][g]['mean_abs_dq'],
            res['groups'][g]['d_auc_micro'],
            s0['auc_micro'], s1['auc_micro']), flush=True)
    json.dump(res, open(args.out, 'w'), indent=1)
    print('[shuffle] COMPLETE ->', args.out, flush=True)


if __name__ == '__main__':
    main()
