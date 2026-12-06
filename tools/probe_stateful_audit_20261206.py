#!/usr/bin/env python3
"""Exhaustive stateful-buffer audit for the n3v4 BN-closure gate (prereg
docs/n3v4_bnclosure_prereg_20261206.md section 3).

Question: does the future-write branch's computation (the reentry forward
through `_forward_future_write` -- checkpoint state path + the decoder
re-entry -- plus the `_FutureStateCheckpoint.backward` recompute) mutate ANY
stateful buffer of the model outside a snapshot/restore contract?

Operational definition of LEAK (the object the n3v4 fix closes, prereg
section 2 "唯一变量：写分支计算期 stateful 统计零污染"):
  a buffer counted in the census (EVERY named buffer whose name contains
  'running_' or ends with 'num_batches_tracked' -- not only _BatchNorm
  modules) whose CONTENT or _version changes across
    window W1: entry -> exit of one `_forward_future_write` call, or
    window W2: entry -> exit of one `loss.backward()` of the full train
               step (the only place the backward recompute can mutate
               state).
Legit train-mode BN updates of the CURRENT-frame normal forward are NOT
leaks; they are recorded separately as `step_evolution` (they exist in any
training run, write or not, so a raw pre/post-step diff can never be the
gate criterion).

Verdict (frozen in prereg section 3):
  leak list empty  -> zero-leak branch: the hypothesis premise collapses
                      (the h-amplitude drift must be write-gradient-through-
                      weights conduction, no statistical pollution fixable),
                      the arm DOES NOT launch;
  leak list filled -> main-repo fix -> re-audit until zero drift -> launch
                      flow.

Usage (run from a snapshot root pinned via PYTHONPATH):
  OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=<gpu6 uuid> \
  python tools/probe_stateful_audit_20261206.py \
    --config <arm config> --checkpoint <epoch .pth> --out <audit.json>
Smoke first:  --batches 1 --max-scan 4
"""
import argparse
import json
import os
import sys
import time

SNAP_DEFAULT = '/data/lurui/source/r4det_n3v3_20261204'


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--snapshot-root', default=SNAP_DEFAULT)
    p.add_argument('--config', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--batches', type=int, default=12,
                   help='batches with >=1 write-edge call to audit')
    p.add_argument('--max-scan', type=int, default=80)
    p.add_argument('--samples-per-gpu', type=int, default=2,
                   help='training spg=2 is the audit default; on OOM the '
                        'probe retries spg=1 with BatchNorm1d -> eval '
                        '(logged as a deviation, same convention as the '
                        'grad-cosine probe).')
    p.add_argument('--device', default='cuda', choices=('cuda', 'cpu'))
    p.add_argument('--no-checkpoint', action='store_true',
                   help='debug: skip ckpt load (random init), exactly like '
                        'the launch smoke')
    return p.parse_args()


def is_stateful_name(name):
    return ('running_' in name) or name.endswith('num_batches_tracked')


def census_buffers(module):
    """Exhaustive census: EVERY running_*/num_batches_tracked buffer."""
    out = []
    for name, buf in module.named_buffers():
        if is_stateful_name(name):
            owner = name.rsplit('.', 1)[0]
            mod = dict(module.named_modules()).get(owner)
            out.append((name, buf, type(mod).__name__ if mod else '?'))
    return out


def snapshot_state(entries):
    """content clone + version per buffer."""
    return [(buf.detach().clone(), int(buf._version))
            for _, buf, _ in entries]


def diff_state(entries, before, tag):
    """Per-buffer mutation record for one window."""
    rows = []
    for (name, buf, owner_cls), (content, version) in zip(entries, before):
        v_now = int(buf._version)
        max_abs = max_rel = 0.0
        n_changed = 0
        if buf.shape != content.shape:  # defensive; should not happen
            rows.append(dict(name=name, owner_class=owner_cls, tag=tag,
                             shape_changed=True))
            continue
        if buf.numel():
            delta = (buf.detach() - content).abs()
            max_abs = float(delta.max())
            denom = content.abs().clamp_min(1e-12)
            max_rel = float((delta / denom).max())
            n_changed = int((delta > 0).sum())
        if max_abs > 0.0 or v_now != version:
            rows.append(dict(
                name=name, owner_class=owner_cls, tag=tag,
                max_abs_drift=max_abs, max_rel_drift=max_rel,
                n_changed_elems=n_changed, numel=int(buf.numel()),
                version_before=version, version_after=v_now,
                covered_by_snapshot_bn=None))  # filled by caller if wanted
    return rows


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
    import numpy as np  # noqa: E402
    import torch  # noqa: E402
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4')))
    torch.manual_seed(0)
    np.random.seed(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    from mmcv import Config  # noqa: E402
    from mmcv.parallel import MMDataParallel  # noqa: E402
    from mmcv.runner import load_checkpoint  # noqa: E402
    from mmcv.utils import import_modules_from_strings  # noqa: E402
    from mmdet3d.datasets import build_dataloader, build_dataset  # noqa: E402
    from mmdet3d.models import build_model  # noqa: E402

    # Setup mirrors tools/smoke_future_write_n3v3_20261204.py exactly (no
    # compat_cfg, no train_cfg -- a compat_cfg'd/train_cfg'd build OOMed a
    # 24GB 4090 at spg=2 while the launch smoke of the same arm passes; the
    # audit must run the same build the training/smoke path uses).
    cfg = Config.fromfile(args.config)
    import_modules_from_strings(**cfg.custom_imports)
    cfg.model.pretrained = None
    figures = '/tmp/r4det_state_audit_figures'
    os.makedirs(figures, exist_ok=True)
    cfg.model['meta_info'] = dict(figures_path=figures,
                                  project_name='TJ4D_state_audit_probe')

    LOADER_KEYS = ('samples_per_gpu', 'workers_per_gpu', 'shuffle', 'sampler',
                   'batch_sampler', 'pin_memory', 'persistent_workers',
                   'prefetch_factor')
    ds_cfg = dict(cfg.data['train'])
    for k in LOADER_KEYS:
        ds_cfg.pop(k, None)
    dataset = build_dataset(ds_cfg)
    loader = build_dataloader(
        dataset, samples_per_gpu=args.samples_per_gpu,
        workers_per_gpu=0, dist=False, shuffle=False, drop_last=True)

    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    if args.no_checkpoint or args.checkpoint == 'NONE':
        # structural audit: random init (leak presence is a skeleton
        # property, independent of the weights)
        print('[audit] no ckpt loaded (random init, structural audit)',
              flush=True)
    else:
        load_ret = load_checkpoint(model, args.checkpoint,
                                   map_location='cpu', strict=False,
                                   logger=None)
    if args.device == 'cuda':
        model = MMDataParallel(model.cuda(), device_ids=[0])
    module = model.module if hasattr(model, 'module') else model
    model.train()

    entries = census_buffers(module)
    census = [dict(name=n, shape=list(b.shape), dtype=str(b.dtype),
                   owner_class=cls, version=int(b._version))
              for n, b, cls in entries]
    print(f'[audit] census: {len(entries)} stateful buffers '
          f'(running_*/num_batches_tracked) across the whole model',
          flush=True)

    fusion = module.temporal_fusion
    orig_ffw = fusion._forward_future_write
    audit_state = {'entries': entries, 'w1': [], 'w2': [], 'calls': 0}

    def wrapped_ffw(*a, **kw):
        before = snapshot_state(entries)
        try:
            return orig_ffw(*a, **kw)
        finally:
            rows = diff_state(entries, before, 'W1_write_forward')
            audit_state['w1'].extend(rows)
            audit_state['calls'] += 1

    fusion._forward_future_write = wrapped_ffw

    # spg=1 fallback state (batch-1 BN1d trap, same convention as the
    # grad-cosine probe).  Leak validity requires that NO frozen BN1d sits
    # under the fusion (the write path's only stateful surface).
    bn1d_frozen = []
    bn1d_eval_used = False

    def freeze_bn1d():
        for m in module.modules():
            if isinstance(m, torch.nn.BatchNorm1d) and m.training:
                m.eval()
                bn1d_frozen.append(m)


    def as_tensor(v):
        if isinstance(v, (list, tuple)):
            v = sum(v[1:], v[0]) if len(v) > 1 else v[0]
        return v

    audited = []
    scanned = 0
    deviations = []
    data_iter = iter(loader)
    while len(audited) < args.batches and scanned < args.max_scan:
        try:
            data = next(data_iter)
        except StopIteration:
            break
        scanned += 1
        calls_before = audit_state['calls']
        pre_forward = snapshot_state(entries)
        try:
            try:
                losses = model(return_loss=True, **data)
            except ValueError as exc:
                if 'more than 1 value per channel' not in str(exc):
                    raise
                if bn1d_eval_used:
                    raise
                bn1d_eval_used = True
                freeze_bn1d()
                deviations.append(
                    f'batch {scanned}: BN1d singleton trap -> {len(bn1d_frozen)} '
                    'BatchNorm1d modules set to eval (none may sit under '
                    'temporal_fusion; verified in output)')
                losses = model(return_loss=True, **data)
        except torch.cuda.OutOfMemoryError as exc:
            deviations.append(
                f'OOM at batch {scanned} (spg={args.samples_per_gpu}): '
                f'{str(exc).splitlines()[0][:200]}')
            torch.cuda.empty_cache()
            break
        calls_after_forward = audit_state['calls']
        print(f'[audit] batch {scanned}: forward done, '
              f'mem={torch.cuda.memory_allocated()/2**20:.0f}MiB '
              f'peak={torch.cuda.max_memory_allocated()/2**20:.0f}MiB '
              f'calls={calls_after_forward - calls_before}', flush=True)
        write_loss = as_tensor(losses.get('loss_rssm_future_write')) \
            if losses.get('loss_rssm_future_write') is not None else None
        if calls_after_forward == calls_before:
            # write path never fired on this batch -> not an audit batch.
            # MUST still run the backward: the fusion stores a differentiable
            # kl_per_sample on the module (_last_kl_per_sample), so skipping
            # the backward would retain this batch's whole activation graph
            # into the next forward (OOM at spg=2; training and the launch
            # smoke never skip the backward).
            total = None
            for k in sorted(losses):
                if 'loss' in k:
                    v = as_tensor(losses[k])
                    total = v if total is None else total + v
            total.backward()
            module.zero_grad(set_to_none=True)
            del losses, total
            torch.cuda.empty_cache()
            continue
        total = None
        for k in sorted(losses):
            if 'loss' in k:
                v = as_tensor(losses[k])
                total = v if total is None else total + v
        pre_backward = snapshot_state(entries)
        # W2: full backward -- the only place the checkpoint recompute can
        # mutate state; its own snapshot/restore must leave zero residue.
        total.backward()
        w2_rows = diff_state(entries, pre_backward, 'W2_backward')
        audit_state['w2'].extend(w2_rows)
        post_step = snapshot_state(entries)
        step_rows = diff_state(entries, pre_forward, 'step_evolution')
        audited.append(dict(
            batch=scanned,
            n_write_calls_in_batch=calls_after_forward - calls_before,
            n_write_calls_cum=calls_after_forward,
            write_loss=(float(write_loss.detach()) if write_loss is not None
                        else None),
            total_loss=float(total.detach()),
            W2_mutations=w2_rows,
            step_evolution_mutations=step_rows))
        print(f'[audit] batch {scanned}: write_calls='
              f'{audited[-1]["n_write_calls_in_batch"]} write_loss='
              f'{audited[-1]["write_loss"]} W2_mutations='
              f'{len(w2_rows)} step_evolution={len(step_rows)}', flush=True)
        del losses, total, pre_forward, pre_backward, post_step
        torch.cuda.empty_cache()

    fusion._forward_future_write = orig_ffw

    def merge(rows_list):
        merged = {}
        for rows in rows_list:
            for r in rows:
                key = r['name']
                m = merged.setdefault(key, dict(
                    name=key, owner_class=r['owner_class'], n_windows=0,
                    max_abs_drift=0.0, max_rel_drift=0.0,
                    max_version_delta=0, tags=set()))
                m['n_windows'] += 1
                m['max_abs_drift'] = max(m['max_abs_drift'],
                                         r.get('max_abs_drift', 0.0))
                m['max_rel_drift'] = max(m['max_rel_drift'],
                                         r.get('max_rel_drift', 0.0))
                m['max_version_delta'] = max(
                    m['max_version_delta'],
                    abs(r.get('version_after', 0)
                        - r.get('version_before', 0)))
                m['tags'].add(r['tag'])
        for m in merged.values():
            m['tags'] = sorted(m['tags'])
        return merged

    w1_merged = merge([audit_state['w1']])
    w2_merged = merge([r['W2_mutations'] for r in audited])
    leak_list = sorted(set(w1_merged) | set(w2_merged))
    zero_drift_assertion = (len(leak_list) == 0)

    fusion_buf_classes = {cls for n, b, cls in entries
                          if n.startswith('temporal_fusion.')}
    reading = dict(
        schema='n3v4_bnclosure_stateful_audit_v1',
        probe='exhaustive_stateful_buffer_audit',
        generated=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        snapshot_root=snapshot_root, config=args.config,
        checkpoint=args.checkpoint, device=args.device,
        samples_per_gpu=args.samples_per_gpu,
        bn1d_eval_used=bn1d_eval_used,
        n_bn1d_frozen=len(bn1d_frozen),
        fusion_stateful_owner_classes=sorted(fusion_buf_classes),
        prereg='docs/n3v4_bnclosure_prereg_20261206.md section 3',
        leak_definition=(
            'content or _version change of any running_*/'
            'num_batches_tracked buffer across W1 (_forward_future_write '
            'entry->exit) or W2 (loss.backward() entry->exit); legit '
            'current-frame BN updates are step_evolution, not leaks'),
        n_census_buffers=len(entries),
        census=census,
        batches_requested=args.batches, batches_scanned=scanned,
        n_audited_batches=len(audited),
        n_write_calls_total=audit_state['calls'],
        W1_write_forward_mutations=sorted(w1_merged.values(),
                                          key=lambda r: r['name']),
        W2_backward_mutations=sorted(w2_merged.values(),
                                     key=lambda r: r['name']),
        leak_buffers=leak_list,
        zero_drift_assertion_passed=zero_drift_assertion,
        verdict=('ZERO_LEAK_DO_NOT_LAUNCH' if zero_drift_assertion
                 else 'LEAK_FOUND_FIX_AND_REAUDIT'),
        deviations=deviations,
        per_batch=audited,
        elapsed_sec=round(time.time() - t0, 1))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w') as fh:
        json.dump(reading, fh, indent=2)
    print('[audit]', json.dumps(dict(
        n_audited=len(audited), write_calls=audit_state['calls'],
        W1=len(w1_merged), W2=len(w2_merged),
        verdict=reading['verdict'],
        leak_buffers=leak_list)), flush=True)


if __name__ == '__main__':
    main()
