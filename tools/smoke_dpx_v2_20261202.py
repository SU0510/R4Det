#!/usr/bin/env python3
"""CPU mechanical smoke for the DPx v2 screen additions (rule 8, 2026-12-02).

Covers the frozen-r2 falsification_gates.smoke list:
  1. pairwise loss unit checks (direction / |diou| weight / margin gate /
     class filter / K=32 top-score selection / 64-pair cap / determinism);
  2. jitter supervision consistency: cached iou_s of dumped jitter frames
     recomputed independently from (jittered box, gt) via match_positives;
  3. drop_occ end-to-end: synthetic mini-cache -> train (B1_pair, --drop-occ)
     -> load_heads reads drop_occ -> frame_tensors/run_dpx produce occ-free
     forward; q-renms determinism (two runs identical);
  4. real 32-holdout-frame eval-CLI mechanical smoke with the patched script
     (round-1 head, arm qrenms) -- numbers are meaningless by design.

No val cache is touched. Run with the r4det env python, repo root cwd.
"""
from __future__ import annotations
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

REPO = Path('/home/lurui/workspace/R4Det')
SNAP = '/data/lurui/source/r4det_sgcbq_dpx_20261201'
sys.path.insert(0, str(REPO / 'tools'))
_avail = torch.cuda.is_available
if not _avail():
    torch.cuda.is_available = lambda: True
from train_dpx_screen_20261201 import (PAIR_STATS, pairwise_loss_frame)  # noqa
if not _avail():
    torch.cuda.is_available = _avail

RESULTS = []


def check(name, ok, detail=''):
    RESULTS.append((name, bool(ok), detail))
    print('[%s] %s %s' % ('PASS' if ok else 'FAIL', name, detail), flush=True)


# ------------------------------------------------------------------ part 1
def part1_pairwise():
    torch.manual_seed(0)
    n = 6
    iou = torch.tensor([0.9, 0.5, 0.8, 0.3, 0.85, 0.2])
    score = torch.tensor([0.9, 0.85, 0.8, 0.7, 0.6, 0.5])
    label = torch.tensor([2, 2, 2, 2, 1, 1])   # last two: other class
    q = torch.tensor([0.9, 0.5, 0.8, 0.3, 0.5, 0.5], requires_grad=True)

    # (a) direction: matching iou order scores lower loss than swapped
    l_ok = float(pairwise_loss_frame(q, iou, score, label, 0, 7))
    q_bad = torch.tensor([0.5, 0.9, 0.3, 0.8, 0.5, 0.5], requires_grad=True)
    l_bad = float(pairwise_loss_frame(q_bad, iou, score, label, 0, 7))
    check('pair_direction', l_bad > l_ok,
          'ok=%.4f bad=%.4f' % (l_ok, l_bad))

    # (b) |diou| weight: exact analytic value. Frame (same class): q violates
    # pairs (0,1) w=.4 and (0,2) w=.1 (softplus(10) each); pair (1,2) has
    # equal q -> softplus(0). Loss = weighted mean by w.
    #   weighted iou (.9,.5,.8): (.4V+.1V+.3*ln2)/.8 = 6.50996
    #   counterfactual iou (.6,.5,.4) (same signs, same margins, pair dious
    #   .1/.2/.1): (.1V+.2V+.1*ln2)/.4 = 7.67332
    # differing values == the |diou| weights are actually applied.
    V = float(np.log1p(np.e ** 10))
    q2 = torch.tensor([0.0, 1.0, 1.0])
    s2 = torch.tensor([0.9, 0.8, 0.7])
    l2 = torch.tensor([2, 2, 2])
    l_w = float(pairwise_loss_frame(q2, torch.tensor([0.9, 0.5, 0.8]),
                                    s2, l2, 0, 1))
    l_eq = float(pairwise_loss_frame(q2, torch.tensor([0.6, 0.5, 0.4]),
                                     s2, l2, 0, 1))
    exp_w = (0.4 * V + 0.1 * V + 0.3 * np.log(2)) / 0.8
    exp_eq = (0.1 * V + 0.2 * V + 0.1 * np.log(2)) / 0.4
    check('pair_weight_diou',
          abs(l_w - exp_w) < 1e-4 and abs(l_eq - exp_eq) < 1e-4
          and l_w != l_eq,
          'weighted=%.5f (expect %.5f) != counterfactual=%.5f '
          '(expect %.5f)' % (l_w, exp_w, l_eq, exp_eq))

    # (c) margin gate: |diou| < 0.05 -> zero loss
    q_pair = torch.tensor([0.0, 1.0])
    s_pair = torch.tensor([0.9, 0.8])
    l_pair = torch.tensor([2, 2])
    l_gate = float(pairwise_loss_frame(
        q_pair, torch.tensor([0.82, 0.80]), s_pair, l_pair, 0, 1))
    check('pair_margin_gate', l_gate == 0.0, 'loss=%.6f' % l_gate)

    # (d) class filter: only cross-class pairs -> zero
    l_cls = float(pairwise_loss_frame(
        q_pair, torch.tensor([0.9, 0.5]), s_pair,
        torch.tensor([2, 1]), 0, 1))
    check('pair_class_filter', l_cls == 0.0, 'loss=%.6f' % l_cls)

    # (e) K=32 top-score selection + (f) 64-pair cap + (g) determinism
    rng = np.random.default_rng(0)
    n2 = 80
    iou3 = torch.as_tensor(rng.random(n2) * 0.9)
    score3 = torch.as_tensor(rng.random(n2))       # random order vs iou
    label3 = torch.full((n2,), 2)
    q3 = torch.as_tensor(rng.random(n2), dtype=torch.float32)
    before = dict(PAIR_STATS)
    l3a = float(pairwise_loss_frame(q3, iou3, score3, label3, 3, 42))
    mid = dict(PAIR_STATS)
    l3b = float(pairwise_loss_frame(q3, iou3, score3, label3, 3, 42))
    pairs_used = mid['pairs'] - before['pairs']
    # K=32 survivors -> <= 32*31/2 pairs, capped at 64
    check('pair_topk_cap', pairs_used == 64 and
          mid['capped_frames'] - before['capped_frames'] == 1,
          'pairs=%d (cap 64, K=32 max 496)' % pairs_used)
    check('pair_determinism', l3a == l3b, 'loss=%.6f' % l3a)
    # low-score candidate with huge diou must be excluded by top-K
    iou4 = torch.zeros(40); iou4[0] = 0.95; iou4[1:] = 0.9
    score4 = torch.zeros(40); score4[0] = 0.0; score4[1:] = 0.5
    l4 = float(pairwise_loss_frame(torch.ones(40), iou4, score4,
                                   torch.zeros(40, dtype=torch.long), 0, 1))
    check('pair_k_excludes_low_score', l4 == 0.0,
          'box0 score=0 not in top-32 -> no pairs')


# ------------------------------------------------------------------ part 2
def part2_jitter_targets():
    from me_rssm.dpx.targets import match_positives
    import os
    os.environ.setdefault('OMP_NUM_THREADS', '8')
    torch.set_num_threads(4)
    fit = json.load(open(REPO / 'docs/evidence/dpx_screen_20261201/'
                         'split_fit_holdout_seed0.json'))['fit']
    fitset = set(fit)
    base = Path('/data/lurui/work_dirs/dpx_feature_cache_20261201/'
                'train_split_jitter/L2')
    done = sorted(base.glob('frame_*.npz')) if base.exists() else []
    sample = [p for p in done
              if p.stem[len('frame_'):] in fitset][:64]
    if len(sample) < 8:
        check('jitter_target_consistency', True,
              'SKIPPED: only %d dumped fit frames so far (rerun later)'
              % len(sample))
        return
    worst = 0.0
    n_frames = 0
    for p in sample:
        with np.load(p, allow_pickle=False) as d:
            fr = {k: d[k] for k in d.files}
        box = torch.as_tensor(fr['box'][:, :7], dtype=torch.float32)
        lab = torch.as_tensor(fr['label'], dtype=torch.long)
        gt = torch.as_tensor(fr['gt_box'][:, :7], dtype=torch.float32)
        gtl = torch.as_tensor(fr['gt_label'], dtype=torch.long)
        same = lab[:, None].long() == gtl[None, :].long()
        iou_re = (match_positives(box, lab, gt, gtl)['iou_matrix'].float()
                  * same.float()).max(dim=1).values.numpy()
        worst = max(worst, float(np.abs(iou_re - fr['iou_s']).max()))
        n_frames += 1
    check('jitter_target_consistency', worst < 1e-5,
          '%d frames, max|diou_s|=%.2e (cached vs recomputed from jittered '
          'box/gt)' % (n_frames, worst))


# ------------------------------------------------------------------ part 3
def synth_cache(out_dir, n_frames=12):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    sids, pos_frac = [], []
    for i in range(n_frames):
        sid = '%06d' % (100000 + i)
        n = int(rng.integers(30, 50))
        m = int(rng.integers(2, 5))
        gt = np.zeros((m, 7))
        gt[:, 0] = rng.uniform(5, 60, m)
        gt[:, 1] = rng.uniform(-30, 30, m)
        gt[:, 2] = -1.0
        gt[:, 3] = rng.uniform(0.5, 2.0, m)
        gt[:, 4] = gt[:, 3] * rng.uniform(1.5, 3.0, m)
        gt[:, 5] = 1.6
        gt[:, 6] = rng.uniform(-3.14, 3.14, m)
        gtl = rng.integers(0, 4, m)
        box = np.zeros((n, 7))
        for j in range(n):
            k = int(rng.integers(0, m))
            box[j, :2] = gt[k, :2] + rng.normal(0, 0.5, 2)   # mostly close
            box[j, 2] = gt[k, 2]
            box[j, 3:6] = gt[k, 3:6] * rng.uniform(0.9, 1.1, 3)
            box[j, 6] = gt[k, 6] + rng.normal(0, 0.15)
        box[:, 3:6] = np.clip(box[:, 3:6], 0.1, None)
        score = rng.random(n).astype(np.float64)
        label = rng.integers(0, 4, n)
        # iou_s: coarse but valid in [0,1] (targets recomputed by the script)
        iou_s = np.clip(1.0 - np.linalg.norm(
            box[:, :2][:, None] - gt[None, :, :2], axis=-1).min(axis=1) / 10.0,
            0.0, 1.0)
        arrays = dict(
            box=box, score=score, label=label.astype(np.int64),
            iou_s=iou_s, gt_box=gt, gt_label=gtl.astype(np.int64),
            feat_occ=rng.random(n).astype(np.float32),
            feat_logvar=rng.normal(0, .1, (n, 7)).astype(np.float32),
            feat_h=rng.random((n, 8)).astype(np.float32),
            feat_z=rng.random((n, 8)).astype(np.float32))
        np.savez(out / ('frame_%s.npz' % sid), sample_idx=np.array(sid),
                 **arrays)
        sids.append(sid)
        pos_frac.append(float((iou_s > 0).mean()))
    return out, sids


def part3_drop_occ_end_to_end(tmp):
    from me_rssm.dpx import match_positives  # noqa: F401 (import sanity)
    cache, sids = synth_cache(tmp / 'cache')
    split = {'fit': sids[:8], 'holdout': sids[8:]}
    (tmp / 'split.json').write_text(json.dumps(split))
    cfgs = [dict(name='smoke_b1pair', lr=0.001, hidden=16, target='B1_pair',
                 trunk='shared', unmatched='drop', posdef='wide', seed=5,
                 drop_occ=True, pair_k=32)]
    (tmp / 'cfgs.json').write_text(json.dumps(cfgs))
    env_py = sys.executable
    cmd = [env_py, str(REPO / 'tools/train_dpx_screen_20261201.py'),
           '--cache-dir', str(cache), '--split-json', str(tmp / 'split.json'),
           '--out-dir', str(tmp / 'heads'), '--configs', str(tmp / 'cfgs.json'),
           '--epochs', '1', '--drop-occ']
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    check('train_dropocc_b1pair_runs', r.returncode == 0,
          (r.stdout[-300:] + r.stderr[-500:]) if r.returncode else
          '1 epoch B1_pair --drop-occ on synthetic cache')
    ck = torch.load(tmp / 'heads' / 'heads_smoke_b1pair.pth',
                    map_location='cpu')
    check('head_config_stamps_dropocc',
          bool(ck['config'].get('drop_occ')) is True,
          'saved config drop_occ=%r feat_dim=%d' %
          (ck['config'].get('drop_occ'), ck['feat_dim']))

    # eval-side: load_heads + frame_tensors + run_dpx + qrenms determinism
    sys.path.insert(0, SNAP)
    sys.path.insert(0, str(REPO / 'tools'))
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        'eval_dpx_mod', REPO / 'tools/eval_dpx_offline_20261201.py')
    mod = importlib.util.module_from_spec(spec)
    real_avail = torch.cuda.is_available
    if not real_avail():
        torch.cuda.is_available = lambda: True
    spec.loader.exec_module(mod)
    frames = []
    for sid in sids[8:]:
        with np.load(cache / ('frame_%s.npz' % sid), allow_pickle=False) as d:
            fr = {k: d[k] for k in d.files}
        fr['sample_idx'] = sid
        frames.append(fr)
    module, hcfg, drop_occ = mod.load_heads(
        tmp / 'heads' / 'heads_smoke_b1pair.pth')
    f0, _, _, _ = mod.frame_tensors(frames[0], drop_occ=True)
    f1, _, _, _ = mod.frame_tensors(frames[0], drop_occ=False)
    check('eval_dropocc_read_and_dim',
          drop_occ is True and f0.shape[1] == module.trunk[0].in_features
          and f1.shape[1] == f0.shape[1] + 1,
          'drop_occ=%s feat %d == module in %d; with-occ %d' %
          (drop_occ, f0.shape[1], module.trunk[0].in_features, f1.shape[1]))
    out_a = mod.run_dpx(module, frames[:3], arm_mode='dpx', drop_occ=True)
    out_b = mod.run_dpx(module, frames[:3], arm_mode='dpx', drop_occ=True)
    same = all(np.array_equal(out_a[k][0], out_b[k][0]) and
               np.array_equal(out_a[k][1], out_b[k][1]) for k in out_a)
    check('dpx_arm_deterministic', same and len(out_a) == 3, '')
    try:
        out_r1 = mod.run_dpx(module, frames[:3], arm_mode='qrenms',
                             drop_occ=True)
        out_r2 = mod.run_dpx(module, frames[:3], arm_mode='qrenms',
                             drop_occ=True)
        same_r = all(np.array_equal(out_r1[k][0], out_r2[k][0]) and
                     np.array_equal(out_r1[k][1], out_r2[k][1]) and
                     np.array_equal(out_r1[k][2], out_r2[k][2])
                     for k in out_r1)
        kept = sum(len(v[0]) for v in out_r1.values())
        tot = sum(len(fr['box']) for fr in frames[:3])
        check('qrenms_deterministic', same_r and 0 < kept <= tot,
              'kept %d/%d boxes across 3 frames' % (kept, tot))
        out_g = mod.run_dpx(module, frames[:3], arm_mode='dpx',
                            gated_classes=[2], drop_occ=True)
        check('gated_classes_runs', len(out_g) == 3,
              'gated=[2] (Car-only fusion) forward OK')
    except Exception as e:   # mmcv nms_rotated unavailable -> hard fail
        check('qrenms_deterministic', False, 'EXC %r' % e)
    if not real_avail():
        torch.cuda.is_available = real_avail


def part4_real_holdout_cli(tmp):
    head = '/data/lurui/work_dirs/dpx_screen_20261201/heads/' \
           'heads_lr0.001_h256_B1.pth'
    if not Path(head).exists():
        check('real_cli_smoke', False, 'round-1 head missing')
        return
    env_py = sys.executable
    outs = []
    for tag in ('a', 'b'):
        o = tmp / ('cli_' + tag)
        cmd = [env_py, str(REPO / 'tools/eval_dpx_offline_20261201.py'),
               '--heads', head,
               '--cache-dir',
               '/data/lurui/work_dirs/dpx_feature_cache_20261201/'
               'train_split_fixed',
               '--frame-list', str(REPO / 'docs/evidence/dpx_screen_20261201/'
                                   'split_fit_holdout_seed0.json'),
               '--split', 'train', '--out-dir', str(o),
               '--arms', 'actual,dpx', '--arm-mode', 'qrenms', '--limit', '32']
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800,
                           cwd=str(REPO))
        if r.returncode != 0:
            check('real_cli_smoke', False, r.stderr[-600:])
            return
        s = json.load(open(o / 'summary.json'))
        outs.append(s['eval']['dpx']['pts_bbox/KITTI/Overall_3D_moderate'])
    check('real_cli_smoke', outs[0] == outs[1],
          'qrenms 32-frame Overall_3D_moderate=%.4f identical over 2 runs '
          '(mechanical only)' % outs[0])


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--parts', default='1,2,3,4')
    ap.add_argument('--tmp', default='')
    args = ap.parse_args()
    parts = {int(p) for p in args.parts.split(',')}
    tmp = Path(args.tmp) if args.tmp else Path(
        tempfile.mkdtemp(prefix='dpx_v2_smoke_'))
    tmp.mkdir(parents=True, exist_ok=True)
    if 1 in parts:
        part1_pairwise()
    if 2 in parts:
        part2_jitter_targets()
    if 3 in parts:
        part3_drop_occ_end_to_end(tmp)
    if 4 in parts:
        part4_real_holdout_cli(tmp)
    n_fail = sum(1 for _, ok, _ in RESULTS if not ok)
    print('\n[smoke] %d checks, %d FAIL' % (len(RESULTS), n_fail), flush=True)
    (Path(tmp) / 'smoke_results.json').write_text(json.dumps(
        dict(results=[dict(name=n, ok=o, detail=d) for n, o, d in RESULTS],
             n_fail=n_fail), indent=1))
    raise SystemExit(1 if n_fail else 0)


if __name__ == '__main__':
    main()
