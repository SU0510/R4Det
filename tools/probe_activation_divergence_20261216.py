#!/usr/bin/env python
"""Per-module train-vs-val activation divergence probe (non-destructive).

Follow-up to §313/§317: identify WHICH modules carry train-specific
(memorization) content, to target LoRA.  Non-destructive: forward hooks only,
model weights untouched, eval pipeline on BOTH splits (no augmentation
confound), BN frozen (model.eval), RSSM state reset per sample (verified
R4Det.py:1913 eval path).

Design:
  collect  one process per (split, shard) on its own GPU; forwards a fixed
           rng(0) subset of frames; per hooked module accumulates per-channel
           sum/sumsq/count of the module OUTPUT (float64, mergeable).
  merge    combines shard jsons -> per-module divergence
           d_c = |mean_train_c - mean_val_c| / sqrt(0.5*(var_t+var_v)+eps),
           D = mean_c d_c (+ p90), ranked.

Both splits run the SAME eval pipeline: the train split is built from
cfg.data.val with ann_file swapped to TJ4D_infos_train.pkl (the S313
generalization-gap precedent).  state resets per sample; burn-in history
frames pass through the same hooks on both sides (same structure).
"""
import argparse
import hashlib
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import torch  # noqa: E402

import training_old_version  # noqa: E402
training_old_version.use_old_version()

torch.set_num_threads(4)

# Top-level detector attributes to hook (module-suspicion-table units) plus
# depth-1 children of pts_bbox_head.  Resolved against the built model;
# missing attributes are reported and skipped (never silent).
TOP_ATTRS = [
    'pts_voxel_encoder', 'pts_backbone', 'pts_neck', 'pts_middle_encoder',
    'img_backbone', 'img_neck', 'img_view_transformer', 'depth_net',
    'cross_attention', 'PaintBEVFusion', 'temporal_fusion',
    'proposal_layer_former', 'proposal_layer_latter', 'rangeview_foreground',
    'pts_bbox_head',
]
HEAD_EXCLUDE = set()  # everything under the head is a suspect unit


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()


def pick_tensor(out):
    """First tensor with >=2 dims from a module output (tuple/list/dict/tensor)."""
    if torch.is_tensor(out):
        return out
    if isinstance(out, (list, tuple)):
        for x in out:
            t = pick_tensor(x)
            if t is not None:
                return t
    if isinstance(out, dict):
        for x in out.values():
            t = pick_tensor(x)
            if t is not None:
                return t
    return None


def resolve_targets(model):
    """name -> module for the hook set (attributes + head depth-1 children)."""
    targets = {}
    missing = []
    for attr in TOP_ATTRS:
        m = getattr(model, attr, None)
        if m is None or not isinstance(m, torch.nn.Module):
            missing.append(attr)
            continue
        targets[attr] = m
    head = getattr(model, 'pts_bbox_head', None)
    if head is not None:
        for name, child in head.named_children():
            if name in HEAD_EXCLUDE:
                continue
            key = f'head.{name}'
            if key not in targets:
                targets[key] = child
    return targets, missing


class Stats:
    """Per-channel float64 sum/sumsq/count accumulator for one module."""

    def __init__(self):
        self.sum = None      # np.float64 [C]
        self.sumsq = None    # np.float64 [C]
        self.count = None    # np.float64 [C]
        self.n_calls = 0

    def add(self, x):
        with torch.no_grad():
            v = x.detach()
            if v.dim() <= 3:      # (B,C) / (B,N,C): channel dim is LAST
                axes = tuple(range(v.dim() - 1))
            else:                 # (B,C,...) conv/LSS convention: channel dim 1
                axes = (0,) + tuple(range(2, v.dim()))
            s = v.sum(dim=axes).double().cpu().numpy()
            s2 = (v.double() ** 2).sum(dim=axes).cpu().numpy()
            c = float(v.numel()) / float(s.shape[0])  # works for any dims:
            # per-channel value count = total elements / channels
        if self.sum is None:
            self.sum, self.sumsq = s, s2
            self.count = np.full(s.shape, c, dtype=np.float64)
        else:
            assert s.shape == self.sum.shape, (s.shape, self.sum.shape)
            self.sum += s
            self.sumsq += s2
            self.count += c
        self.n_calls += 1

    def to_dict(self):
        if self.sum is None:      # module never fired on this path
            return dict(sum=None, sumsq=None, count=None, n_calls=0)
        return dict(sum=self.sum.tolist(), sumsq=self.sumsq.tolist(),
                    count=self.count.tolist(), n_calls=self.n_calls)


def run_collect(args):
    from mmcv import Config
    from mmdet3d.datasets import build_dataset, build_dataloader
    from mmdet3d.models import build_model

    torch.manual_seed(0)
    np.random.seed(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    cfg = Config.fromfile(args.config)
    project = os.path.splitext(os.path.basename(args.config))[0]
    figures_path = os.path.join('/tmp', 'act_div_probe_figures')
    os.makedirs(figures_path, exist_ok=True)
    cfg.model.update(meta_info={'figures_path': figures_path,
                                'project_name': project})
    model = build_model(cfg.model,
                        train_cfg=cfg.get('train_cfg'),
                        test_cfg=cfg.get('test_cfg'))
    ckpt = torch.load(args.ckpt, map_location='cpu')
    sd = ckpt.get('state_dict', ckpt)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not missing, f'missing keys: {missing[:5]}'
    model = model.cuda().eval()

    targets, miss_attrs = resolve_targets(model)
    assert len(targets) >= 10, f'too few hook targets: {list(targets)}'

    stats = {name: Stats() for name in targets}
    handles = []

    def make_hook(name):
        def hook(_m, _inp, out):
            t = pick_tensor(out)
            if t is not None and t.dim() >= 2:
                stats[name].add(t)
        return hook

    for name, m in targets.items():
        handles.append(m.register_forward_hook(make_hook(name)))

    # dataset: val config both sides; train split = ann_file swap (S313)
    val_cfg = cfg.data.val
    val_cfg.test_mode = True
    if args.split == 'train':
        assert args.ann_file and os.path.isfile(args.ann_file), args.ann_file
        val_cfg.ann_file = args.ann_file
    dataset = build_dataset(val_cfg)
    n_frames = args.frames * args.n_shards
    g = np.random.default_rng(0)
    take = np.sort(g.permutation(len(dataset))[:n_frames])
    lo = args.shard * args.frames
    hi = min(lo + args.frames, len(take))
    my_idx = take[lo:hi]
    assert len(my_idx) > 0
    subset = torch.utils.data.Subset(dataset, my_idx.tolist())
    loader = build_dataloader(subset, samples_per_gpu=1, workers_per_gpu=2,
                              dist=False, shuffle=False)
    from mmcv.parallel import MMDataParallel
    wrapped = MMDataParallel(model, device_ids=[0])

    print(f'[actdiv] split={args.split} shard={args.shard}/{args.n_shards} '
        f'frames={len(subset)} ckpt_sha={sha256(args.ckpt)[:12]} '
        f'hooks={len(targets)} missing_attrs={miss_attrs}', flush=True)
    t0 = time.time()
    for i, batch in enumerate(loader):
        wrapped(return_loss=False, **batch)
        if (i + 1) % 25 == 0:
            r = (i + 1) / (time.time() - t0)
            print(f'[actdiv] {i+1}/{len(subset)} {r:.2f}/f '
                  f'eta {(len(subset)-i-1)/max(r,1e-9)/60:.1f}min', flush=True)
    for h in handles:
        h.remove()
    dt = time.time() - t0

    out = dict(split=args.split, shard=args.shard, frames=int(len(subset)),
               seconds=dt, ckpt=args.ckpt, ckpt_sha256=sha256(args.ckpt),
               config=args.config, ann_file=args.ann_file,
               missing_attrs=miss_attrs,
               modules={k: v.to_dict() for k, v in stats.items()})
    with open(args.out, 'w') as f:
        json.dump(out, f)
    dead = [k for k, v in stats.items() if v.n_calls == 0]
    nonfinite = [k for k, v in stats.items()
                 if v.sum is not None and not np.isfinite(v.sum).all()]
    print(f'[actdiv] DONE {args.split}/{args.shard} frames={len(subset)} '
          f'{dt/60:.1f}min dead_hooks={dead} nonfinite={nonfinite}',
          flush=True)
    assert not nonfinite, f'non-finite stats in {nonfinite}'


def merge(args):
    shards = []
    for p in args.inputs:
        with open(p) as f:
            shards.append(json.load(f))
    splits = sorted({s['split'] for s in shards})
    assert splits == ['train', 'val'], splits
    ckpts = {s['ckpt_sha256'] for s in shards}
    assert len(ckpts) == 1, f'multiple ckpts across shards: {ckpts}'

    def combine(split):
        acc = {}
        for s in shards:
            if s['split'] != split:
                continue
            for name, m in s['modules'].items():
                if m['sum'] is None:
                    continue
                sum_ = np.asarray(m['sum'], dtype=np.float64)
                sumsq = np.asarray(m['sumsq'], dtype=np.float64)
                cnt = float(np.asarray(m['count'], dtype=np.float64).sum())
                if name in acc:
                    acc[name][0] += sum_
                    acc[name][1] += sumsq
                    acc[name][2] += cnt
                else:
                    acc[name] = [sum_.copy(), sumsq.copy(), cnt]
        out = {}
        for name, (s1, s2, c) in acc.items():
            mean = s1 / max(c, 1.0)
            var = np.maximum(s2 / max(c, 1.0) - mean ** 2, 0.0)
            out[name] = dict(mean=mean, var=var, count=c,
                             n_calls=sum(sh['modules'][name]['n_calls']
                                         for sh in shards
                                         if sh['split'] == split
                                         and name in sh['modules']))
        return out

    tr, va = combine('train'), combine('val')
    names = sorted(set(tr) & set(va))
    only_one = sorted(set(tr) ^ set(va))
    rows = []
    for name in names:
        mt, vt = tr[name]['mean'], tr[name]['var']
        mv, vv = va[name]['mean'], va[name]['var']
        pooled = 0.5 * (vt + vv)
        d = np.abs(mt - mv) / np.sqrt(pooled + 1e-6)
        rows.append(dict(module=name, D_mean=float(d.mean()),
                         D_p90=float(np.percentile(d, 90)),
                         D_max=float(d.max()),
                         act_scale=float(0.5 * (np.abs(mt).mean() +
                                                np.abs(mv).mean())),
                         calls=f"{tr[name]['n_calls']}/{va[name]['n_calls']}"))
    rows.sort(key=lambda r: -r['D_mean'])
    result = dict(ckpt=shards[0]['ckpt'], ckpt_sha256=shards[0]['ckpt_sha256'],
                  frames_per_split=sum(s['frames'] for s in shards
                                       if s['split'] == 'train'),
                  modules=rows, only_in_one_split=only_one,
                  note='d_c=|mean_t-mean_v|/sqrt(0.5(var_t+var_v)+1e-6); '
                       'D=mean over channels; eval pipeline both sides')
    with open(args.out, 'w') as f:
        json.dump(result, f, indent=2)
    print(f"[actdiv] MERGE frames/split={result['frames_per_split']} "
          f"modules={len(rows)} only_one_split={only_one}")
    print(f"{'module':40s} {'D_mean':>8s} {'D_p90':>8s} {'D_max':>8s} "
          f"{'act_scale':>10s} {'calls(t/v)':>14s}")
    for r in rows:
        print(f"{r['module']:40s} {r['D_mean']:8.4f} {r['D_p90']:8.4f} "
              f"{r['D_max']:8.4f} {r['act_scale']:10.4f} {r['calls']:>14s}")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('collect')
    c.add_argument('--split', choices=('train', 'val'), required=True)
    c.add_argument('--shard', type=int, required=True)
    c.add_argument('--n-shards', type=int, default=2)
    c.add_argument('--frames', type=int, default=400,
                   help='frames per shard (total = frames * n_shards)')
    c.add_argument('--config', required=True)
    c.add_argument('--ckpt', required=True)
    c.add_argument('--ann-file', default=None,
                   help='train infos pkl (required for --split train)')
    c.add_argument('--out', required=True)
    m = sub.add_parser('merge')
    m.add_argument('--inputs', nargs='+', required=True)
    m.add_argument('--out', required=True)
    a = p.parse_args()
    if a.cmd == 'collect':
        run_collect(a)
    else:
        merge(a)


if __name__ == '__main__':
    main()
