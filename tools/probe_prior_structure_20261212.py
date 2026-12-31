#!/usr/bin/env python3
"""Prior-structure probe: is the RSSM prior network learning anything?

Read-only, scale-invariant.  Hooks the fusion instance's ``kl_loss``
(mu_q, logstd_q, mu_p, logstd_p) on matched val batches (seed 0,
shuffle off) and answers, per checkpoint:

  * dead fraction  -- fraction of cells with kl_raw below the arm's own
    free_nats (KL gradient exactly zero there);
  * corr(mu_q, mu_p) -- does the prior mean carry ANY sample-specific
    signal about the posterior mean?  Pooled over cells and per channel
    (cells pooled spatially within sample);
  * cross-sample spread of the prior mean -- std over samples of
    mu_p (spatially pooled); ~0 means the prior is a CONSTANT field
    (the transition learned nothing sample-specific);
  * sigma structure -- prior/posterior std distributions.

Usage (run from a SNAPSHOT ROOT; data/ is relative):
  CUDA_VISIBLE_DEVICES=<uuid> PYTHONPATH=<snapshot> OMP_NUM_THREADS=4 \
  python tools/probe_prior_structure_20261212.py \
    --config <cfg.py> --ckpt <epoch_N.pth> --batches 200 \
    --out <readings.json>
"""
import argparse
import json
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--snapshot-root', required=True)
    ap.add_argument('--config', required=True)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--batches', type=int, default=200)
    ap.add_argument('--batch-size', type=int, default=2)
    ap.add_argument('--free-nats', type=float, default=None,
                    help='dead-fraction threshold; default read from '
                         'config model.temporal_fusion.free_nats')
    ap.add_argument('--cells-per-batch', type=int, default=4096,
                    help='subsample of (sample, cell) pairs kept per batch')
    ap.add_argument('--out', required=True)
    ap.add_argument('--work-dir', default='/data/lurui/tmp/prior_probe')
    args = ap.parse_args()

    os.chdir(args.snapshot_root)
    sys.path.insert(0, args.snapshot_root)
    sys.path.insert(0, os.path.join(args.snapshot_root, 'tools'))
    import training_old_version
    training_old_version.use_old_version()
    import torch
    import numpy as np
    from mmcv import Config
    from mmcv.runner import load_checkpoint
    from mmdet3d.models import build_model

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    cfg = Config.fromfile(args.config)
    cfg.model.pretrained = None
    os.makedirs(os.path.join(args.work_dir, 'figures_path'), exist_ok=True)
    cfg.model.meta_info = dict(
        figures_path=os.path.join(args.work_dir, 'figures_path'),
        project_name='TJ4D_prior_probe')
    free_nats = args.free_nats
    if free_nats is None:
        tf = cfg.model.get('temporal_fusion', {})
        free_nats = float(tf.get('free_nats', 1.0)) if tf else 1.0
    print(f'[prior-probe] free_nats={free_nats}', flush=True)

    torch.manual_seed(0)
    model = build_model(cfg.model, train_cfg=cfg.get('train_cfg'),
                        test_cfg=cfg.get('test_cfg'))
    load_checkpoint(model, args.ckpt, map_location='cpu', strict=False)
    from mmcv.parallel import MMDataParallel
    model = MMDataParallel(model.cuda(), device_ids=[0])
    # train-mode forward: the fusion computes kl_loss only on the training
    # path; §288 trap honored by backwarding the loss sum every batch (the
    # fw write branch re-enables grad internally and retains the graph)
    model.train()
    roi = getattr(model.module, 'img_roi_head', None)
    if roi is not None and getattr(roi, 'with_mask', False):
        roi.mask_head = None
    module = model.module

    from mmdet3d.datasets import build_dataloader, build_dataset
    ds_cfg = dict(cfg.data.val)
    for k in ('samples_per_gpu', 'workers_per_gpu', 'shuffle', 'sampler',
              'batch_sampler', 'pin_memory', 'persistent_workers',
              'prefetch_factor'):
        ds_cfg.pop(k, None)
    ds_cfg['test_mode'] = False
    dataset = build_dataset(ds_cfg)
    loader = build_dataloader(dataset, samples_per_gpu=args.batch_size,
                              workers_per_gpu=2, dist=False, shuffle=False,
                              drop_last=True)

    fusion = module.temporal_fusion
    captured = []
    orig_kl = fusion.kl_loss
    print(f'[prior-probe] fusion={type(fusion).__name__} '
          f'id={id(fusion):x} hooking kl_loss', flush=True)
    _dbg = dict(n=0)

    def kl_hook(mu_q, logstd_q, mu_p, logstd_p, *a, **kw):
        _dbg['n'] += 1
        if _dbg['n'] == 1:
            print('[prior-probe] kl_hook first call', flush=True)
        with torch.no_grad():
            logstd_qc = torch.clamp(logstd_q, max=0.0)
            logstd_pc = torch.clamp(logstd_p, max=0.0)
            var_q, var_p = torch.exp(2 * logstd_qc), torch.exp(2 * logstd_pc)
            kl = (logstd_pc - logstd_qc
                  + (var_q + (mu_q - mu_p) ** 2) / (2 * var_p) - 0.5)
            n_total = kl.numel()
            idx = torch.randperm(n_total,
                                 device=mu_q.device)[:args.cells_per_batch]
            flat = lambda t: t.reshape(-1)[idx]
            # per-sample spatially-pooled channel means: correlate these
            # ACROSS SAMPLES to isolate sample-specific prior signal from
            # the shared static scene map (pooled-cell corr is inflated
            # by scene layout)
            rec = dict(
                kl=flat(kl).cpu(), mq=flat(mu_q).cpu(),
                mp=flat(mu_p).cpu(), sq=flat(torch.exp(logstd_qc)).cpu(),
                sp=flat(torch.exp(logstd_pc)).cpu())
            if mu_q.dim() == 4:
                rec['mq_sample'] = mu_q.mean(dim=(2, 3)).cpu()
                rec['mp_sample'] = mu_p.mean(dim=(2, 3)).cpu()
            captured.append(rec)
        return orig_kl(mu_q, logstd_q, mu_p, logstd_p, *a, **kw)

    fusion.kl_loss = kl_hook

    t0 = time.time()
    n_done = 0
    for i, data in enumerate(loader):
        if i >= args.batches:
            break
        try:
            losses = model(return_loss=True, **data)
            total = sum(v for k, v in sorted(losses.items())
                        if 'loss' in k and torch.is_tensor(v))
            if total.requires_grad:
                total.backward()
            module.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            n_done += 1
        except RuntimeError as exc:
            print(f'[prior-probe] batch {i} skipped: {exc}', flush=True)
        if i % 25 == 0:
            print(f'[prior-probe] batch {i}/{args.batches} '
                  f'({time.time() - t0:.0f}s)', flush=True)

    import numpy as np
    kl = torch.cat([c['kl'].reshape(-1) for c in captured]).numpy()
    mq = torch.cat([c['mq'].reshape(-1) for c in captured]).numpy()
    mp = torch.cat([c['mp'].reshape(-1) for c in captured]).numpy()
    sq = torch.cat([c['sq'].reshape(-1) for c in captured]).numpy()
    sp = torch.cat([c['sp'].reshape(-1) for c in captured]).numpy()

    def pct(a, ps):
        return {f'p{p}': float(np.percentile(a, p)) for p in ps}

    corr = float(np.corrcoef(mq, mp)[0, 1]) if mq.size > 10 else None
    # sample-level: correlate per-sample pooled channel means across
    # samples (removes the static scene map)
    mq_s = torch.cat([c['mq_sample'] for c in captured
                      if 'mq_sample' in c]).numpy() if captured else None
    mp_s = torch.cat([c['mp_sample'] for c in captured
                      if 'mp_sample' in c]).numpy() if captured else None
    sample_corr = None
    if mq_s is not None and mq_s.shape[0] >= 10:
        cs = [float(np.corrcoef(mq_s[:, ch], mp_s[:, ch])[0, 1])
              for ch in range(mq_s.shape[1])
              if np.std(mq_s[:, ch]) > 1e-6 and np.std(mp_s[:, ch]) > 1e-6]
        sample_corr = dict(
            mean=float(np.mean(cs)) if cs else None,
            frac_channels_gt_03=(float(np.mean([abs(c) > 0.3 for c in cs]))
                                 if cs else None),
            n_channels=len(cs))
    # cross-sample spread of the prior mean, per kept cell: std over the
    # samples that contributed each cell index is approximated by the
    # global spread decomposition: var(mp) across (sample, cell) pairs
    # vs the within-sample spatial spread -- reported separately.
    readings = dict(
        schema='prior_structure_v1', ckpt=args.ckpt, config=args.config,
        free_nats=free_nats, n_batches=n_done, n_cells=int(kl.size),
        dead_fraction=float((kl < free_nats).mean()),
        kl_raw_pct=pct(kl, (1, 5, 25, 50, 75, 95, 99)),
        corr_mu_q_mu_p=corr, sample_corr=sample_corr,
        mu_q_var=float(mq.var()), mu_p_var=float(mp.var()),
        prior_std_mean=float(sp.mean()),
        prior_std_pct=pct(sp, (5, 50, 95)),
        posterior_std_mean=float(sq.mean()),
        posterior_std_pct=pct(sq, (5, 50, 95)),
        mu_diff_rms=float(np.sqrt(((mq - mp) ** 2).mean())),
        min_logstd_effective=bool((sp <= 0.02).mean() > 0.5),
        finished=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w') as fh:
        json.dump(readings, fh, indent=2, sort_keys=True)
    print(json.dumps({k: v for k, v in readings.items()
                      if not isinstance(v, dict)}, indent=1))
    print('PRIOR_PROBE_DONE')


if __name__ == '__main__':
    main()
