#!/usr/bin/env python
"""Short real-training check for Stage A v2 loss balance (GPU5, 2026-12-18).

Runs real train-pipeline forward/backward/optimizer steps (same model, dataset,
batch size, loss aggregation as the trainer; fixed base LR, no LR scheduler or
checkpoint writes) and records RSSM losses / KL clamp diagnostics / key module
gradient norms per step.  Purpose: verify prior learns and KL does not collapse
toward the free-nats floor before a full 3-epoch run.
"""
import argparse
import json
import math
import os
import sys
import time
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
os.environ.setdefault('OMP_NUM_THREADS', '4')

import numpy as np  # noqa: E402
import torch  # noqa: E402
import training_old_version  # noqa: E402
training_old_version.use_old_version()
torch.set_num_threads(4)

from mmcv import Config  # noqa: E402
from mmcv.parallel import MMDataParallel, collate  # noqa: E402
from mmcv.runner import build_optimizer, load_checkpoint  # noqa: E402
from mmdet3d.datasets import build_dataset  # noqa: E402
from mmdet3d.models import build_model  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--ckpt', default='')
    p.add_argument('--iters', type=int, default=120)
    p.add_argument('--out', required=True)
    p.add_argument('--log-every', type=int, default=10)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--save-dir', default='')
    return p.parse_args()


def _scalar(v):
    if isinstance(v, torch.Tensor) and v.numel() == 1:
        return float(v.detach().cpu())
    return None


def main():
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    cfg = Config.fromfile(args.config)
    cfg.model.update(meta_info=dict(
        figures_path=tempfile.mkdtemp(prefix='short_train_v2_'),
        project_name='tj4d_short_v2'))
    model = build_model(cfg.model, train_cfg=cfg.get('train_cfg'),
                        test_cfg=cfg.get('test_cfg'))
    ckpt = args.ckpt or cfg.get('load_from')
    rd = load_checkpoint(model, ckpt, map_location='cpu', strict=False,
                         logger=None)
    print('[load]', ckpt, 'result=', rd, flush=True)
    opt = build_optimizer(model, cfg.optimizer)
    model = MMDataParallel(model.cuda().train(), device_ids=[0])
    inner = model.module
    fusion = inner.temporal_fusion

    save_steps = set()
    if args.save_dir:
        os.makedirs(args.save_dir, exist_ok=True)
        save_steps = {0, args.iters // 2, args.iters - 1}

    def _save_state(step):
        if not args.save_dir:
            return
        path = os.path.join(args.save_dir, 'step%d.pth' % step)
        torch.save(model.module.state_dict(), path)
        print('[save] %s' % path, flush=True)

    if 0 in save_steps:
        _save_state(0)

    ds = build_dataset(cfg.data.train)
    spg = cfg.data.samples_per_gpu
    dl = DataLoader(ds, batch_size=spg, shuffle=False, num_workers=2,
                    collate_fn=lambda x: collate(x, samples_per_gpu=spg))
    it = iter(dl)

    def grad_norm(prefixes):
        tot = 0.0
        for n, p in fusion.named_parameters():
            if p.grad is None:
                continue
            if any(n.startswith(pre) for pre in prefixes):
                tot += float(p.grad.detach().pow(2).sum().cpu())
        return math.sqrt(tot)

    stat_keys = [
        'stat_kl_raw_mean', 'stat_kl_effective_mean', 'stat_clamped_ratio',
        'stat_mu_diff_sq', 'stat_posterior_std', 'stat_prior_std',
        'stat_kl_dyn_mean', 'stat_kl_rep_mean', 'stat_kl_dyn_clamped_ratio',
        'stat_kl_rep_clamped_ratio']
    loss_keys = ['loss_rssm_forecast', 'loss_rssm_post_recon',
                 'loss_rssm_prior_recon', 'loss_rssm_kl', 'loss_rssm_latent']
    records = []
    t_start = time.time()
    for step in range(args.iters):
        batch = next(it)
        t0 = time.time()
        losses = model(return_loss=True, **batch)
        scalar_losses = {k: float(v.detach().cpu())
                         for k, v in losses.items()
                         if isinstance(v, torch.Tensor) and v.numel() == 1}
        total = sum(v for k, v in losses.items()
                    if isinstance(v, torch.Tensor) and v.numel() == 1
                    and 'loss' in k)
        opt.zero_grad()
        if isinstance(total, torch.Tensor) and total.requires_grad:
            total.backward()
        grads = dict(
            prior_mu=grad_norm(('prior_mu',)),
            prior_logstd=grad_norm(('prior_logstd',)),
            transition=grad_norm(('transition',)),
            encoder=grad_norm(('encoder',)),
            posterior_mu=grad_norm(('posterior_mu',)),
            posterior_occ_head=grad_norm(('posterior_occ_head',)),
            prior_occ_head=grad_norm(('prior_occ_head',)),
            prior_occ_cont_head=grad_norm(('prior_occ_cont_head',)),
            occ_pred_head=grad_norm(('occ_pred_head',)),
        )
        opt.step()
        opt.zero_grad()
        torch.cuda.synchronize()
        if step in save_steps and step != 0:
            _save_state(step)

        rec = dict(
            step=step, elapsed=round(time.time() - t0, 3),
            total_loss=float(total.detach().cpu()) if isinstance(total, torch.Tensor) else None,
            peak_gib=round(torch.cuda.max_memory_allocated() / 2 ** 30, 3),
            grad=grads,
        )
        for k in loss_keys:
            if k in scalar_losses:
                rec[k] = scalar_losses[k]
        for k in stat_keys:
            if k in scalar_losses:
                rec[k] = scalar_losses[k]
        records.append(rec)
        if step % args.log_every == 0 or step == args.iters - 1:
            print(f'[short {step:3d}/{args.iters}] '
                  f'kl_raw={rec.get("stat_kl_raw_mean", float("nan")):.4f} '
                  f'clamp={rec.get("stat_clamped_ratio", float("nan")):.3f} '
                  f'mu_diff={rec.get("stat_mu_diff_sq", float("nan")):.4f} '
                  f'post_std={rec.get("stat_posterior_std", float("nan")):.3f} '
                  f'prior_std={rec.get("stat_prior_std", float("nan")):.3f} '
                  f'fc={rec.get("loss_rssm_forecast", float("nan")):.4f} '
                  f'post={rec.get("loss_rssm_post_recon", float("nan")):.4f} '
                  f'g_prior_mu={grads["prior_mu"]:.4g} '
                  f'g_prior_ls={grads["prior_logstd"]:.4g} '
                  f'g_tr={grads["transition"]:.4g} '
                  f'peak={rec["peak_gib"]:.2f}G', flush=True)
        del losses, total
        # Short smoke has an extra split prior head (~0.4 GiB peak); release
        # unallocated cached blocks every step so 24 GiB cards do not fragment.
        torch.cuda.empty_cache()

    def mean_of(k):
        v = [r[k] for r in records if k in r]
        return float(np.mean(v)) if v else None

    def first_last(k):
        v = [r[k] for r in records if k in r]
        return (float(v[0]), float(v[-1])) if v else (None, None)

    summary = dict(
        config=args.config, ckpt=ckpt, iters=args.iters, seed=args.seed,
        elapsed_sec=round(time.time() - t_start, 2),
        peak_gib=max(r['peak_gib'] for r in records),
        means={k: mean_of(k) for k in stat_keys + loss_keys},
        first_last={k: first_last(k) for k in
                    ('stat_kl_raw_mean', 'stat_clamped_ratio',
                     'stat_mu_diff_sq', 'stat_posterior_std',
                     'stat_prior_std', 'loss_rssm_forecast',
                     'loss_rssm_post_recon', 'loss_rssm_kl')},
        grad_means={g: float(np.mean([r['grad'][g] for r in records]))
                    for g in records[0]['grad']},
        grad_first_last={g: (records[0]['grad'][g], records[-1]['grad'][g])
                         for g in records[0]['grad']},
        n_missing_forecast=sum(1 for r in records
                               if 'loss_rssm_forecast' not in r),
        finite=all(math.isfinite(r['total_loss'])
                   for r in records if r['total_loss'] is not None),
    )
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    with open(args.out, 'w') as fh:
        json.dump(dict(summary=summary, records=records), fh)
    print('[SUMMARY]', json.dumps(summary, ensure_ascii=False), flush=True)
    print('[written]', args.out, flush=True)


if __name__ == '__main__':
    main()
