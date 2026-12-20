#!/usr/bin/env python3
"""h2 same_target existence-head batch-level shuffle causal gate (phase2 item 2).

Question answered: after training, is the h2 write head using STATE signal
or purely re-reading geometry (the causal-level companion to the E2-vs-0.884
AUC read)?  For every future_write_loss call on a trained checkpoint, on
real TRAIN-split batches (train_step, as trained):
    aligned   = future_write_loss(logits, labels, valid, **kw)   (as trained)
    shuffled  = future_write_loss(logits, labels[perm], valid, **kw)
Gate: aligned must sit clearly below shuffled (ratio = shuffled/aligned >> 1
means the head extracted label-correlated signal); ratio ~ 1 at late epochs
= head output is label-independent (shortcut / dead head).  This is the G5
causal gate for the h2 arm; the AUC 0.884 geometry bound is only a
descriptive reference, this probe is the causal-level supplement.

Template: tools/probe_n3v3_exist_shuffle_20261206.py (n3v3 consecutive
layout).  h2 deltas (same as tools/probe_h2_auc_20261208.py, all
smoke-verified there):
  * the fusion binds future_write_loss / sample_object_states at
    rssm_fusion module top (from me_rssm.future_write import ...) -- patching
    the rssm_fusion module attributes DOES intercept;
  * the loss wrapper MUST take **kw and forward class_ids /
    neg_class_balance (the E2 edge passes class-balance kwargs; dropping
    them TypeErrors every E2 loss call);
  * edge identity from target['edge_name'] ('e1'/'e2') via the
    sample-before-loss holder;
  * h2 fires sampling+loss for BOTH edges every batch even when unavailable
    (empty/single-class edges give zeroed loss) -- single-class calls are
    recorded but excluded from the ratio.

Shuffle caveat (documented, by design): the batch-level label permutation
keeps class_ids / neg_class_balance row-fixed (class_ids filtered to the
valid rows to satisfy the future_write_loss pre-mask contract), so the
class-balance reweighting machinery is held constant and only the
label<->logit correlation is broken.  The shuffled loss is therefore a
valid label-independent reference under the SAME weighting machinery, not
a different objective.

OOM-trap note (docs section 288.4): the whole train_step runs under an
external torch.no_grad(), so per-edge losses created under the write
branch's internal enable_grad are combined UNDER no_grad and the returned
loss dict carries NO graph -- the n3v3-template pattern is graph-safe for
h2 as well (verified by the grad probes).  A defensive re-check runs after
every batch: if any returned loss tensor unexpectedly requires_grad, it is
backwarded and zero_grad'ed so no graph can be retained across batches.

Read-only wrt training: no optimizer step, weights untouched.

Usage (run from the SNAPSHOT ROOT -- relative data/ + getcwd()-based config
load; snapshot stays git-read-only):
  OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=<uuid> \
  python tools/probe_h2_exist_shuffle_20261208.py \
    --checkpoint <epoch .pth> --out <readings.json>
Smoke (CPU, zero GPU): add --device cpu --batches 2 --max-scan 6.
"""
import argparse
import json
import os
import random
import sys
import time

H2_SNAPSHOT_DEFAULT = '/data/lurui/source/r4det_h2_20261206'
H2_CONFIG_NAME = ('TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_'
                  'laca_sgcb_future_write_h2.py')


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--snapshot-root', default=H2_SNAPSHOT_DEFAULT)
    p.add_argument('--config', default=None,
                   help='default: <snapshot>/configs/r4det/' + H2_CONFIG_NAME)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--split', default='train', choices=('val', 'train'),
                   help='train default (G5 template; causal gate must run '
                        'the train_step path, not the val pipeline)')
    p.add_argument('--batches', type=int, default=20,
                   help='dual-class edge calls to collect (aggregated per '
                        'edge name afterwards)')
    p.add_argument('--max-scan', type=int, default=120)
    p.add_argument('--batch-size', type=int, default=2)
    p.add_argument('--shuffle-seed', type=int, default=20261208)
    p.add_argument('--device', default='cuda', choices=('cuda', 'cpu'))
    p.add_argument('--work-dir', default='/data/lurui/work_dirs/'
                   'fw_interpret_phase2_20261208',
                   help='writable scratch (figures_path); NOT the snapshot')
    return p.parse_args()


# --------------------------------------------------------------------------
# HARD CPU-ONLY ENFORCEMENT -- identical pattern to probe_h2_auc_20261208.py
# (which passed a zero-GPU-footprint CPU smoke on 2026-12-08): keep
# torch.cuda.is_available() True during IMPORT + MODEL BUILD (the snapshot
# asserts cuda availability at mmdet3d.ops import time), flip _CPU_MODE right
# after the checkpoint load; every runtime guard then takes the CPU branch
# and any UNGUARDED .cuda() raises (fail-fast).  A CPU smoke therefore never
# allocates GPU memory on any device.
# --------------------------------------------------------------------------
_CPU_MODE = [False]


def _is_available():
    return not _CPU_MODE[0]


def _device_count():
    return 0 if _CPU_MODE[0] else 1


def bootstrap(snapshot_root, device):
    import torch  # noqa: E402
    if device == 'cpu':
        torch.cuda.is_available = _is_available
        torch.cuda.device_count = _device_count
    if snapshot_root not in sys.path:
        sys.path.insert(0, snapshot_root)
    os.environ['PYTHONPATH'] = (snapshot_root + os.pathsep +
                                os.environ.get('PYTHONPATH', ''))
    import training_old_version  # noqa: E402
    training_old_version.use_old_version()
    import numpy as np  # noqa: E402
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4')))
    from mmcv import Config  # noqa: E402
    from mmcv.parallel import MMDataParallel, scatter  # noqa: E402
    from mmcv.runner import load_checkpoint  # noqa: E402
    from mmdet.utils import compat_cfg, setup_multi_processes  # noqa: E402
    from mmdet3d.datasets import build_dataloader, build_dataset  # noqa: E402
    from mmdet3d.models import build_model  # noqa: E402
    import mmdet3d.models.fusion_layers.rssm_fusion as rf_mod  # noqa: E402
    return dict(np=np, torch=torch, Config=Config,
                MMDataParallel=MMDataParallel, scatter=scatter,
                load_checkpoint=load_checkpoint, compat_cfg=compat_cfg,
                setup_multi_processes=setup_multi_processes,
                build_dataloader=build_dataloader,
                build_dataset=build_dataset, build_model=build_model,
                rf=rf_mod)


def reset_seed(seed, torch, np_):
    random.seed(seed)
    np_.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def move_to_cpu(value):
    import torch
    if torch.is_tensor(value):
        return value.cpu()
    if isinstance(value, dict):
        return type(value)((k, move_to_cpu(v)) for k, v in value.items())
    if isinstance(value, list):
        return [move_to_cpu(v) for v in value]
    if isinstance(value, tuple):
        return tuple(move_to_cpu(v) for v in value)
    return value


def unwrap_dc(x):
    if hasattr(x, 'data') and type(x).__name__ == 'DataContainer':
        return x.data
    return x


LOADER_KEYS = ('samples_per_gpu', 'workers_per_gpu', 'shuffle', 'sampler',
               'batch_sampler', 'pin_memory', 'persistent_workers',
               'prefetch_factor')


def strip_loader_keys(ds_cfg):
    out = dict(ds_cfg)
    for k in LOADER_KEYS:
        out.pop(k, None)
    return out


_WORK_DIR = ['/data/lurui/work_dirs/fw_interpret_phase2_20261208']


def load_config(M, args):
    cfg_path = args.config or os.path.join(
        args.snapshot_root, 'configs/r4det', H2_CONFIG_NAME)
    cfg = M['compat_cfg'](M['Config'].fromfile(cfg_path))
    fw_cfg = cfg.model.temporal_fusion.get('future_write', None)
    layout = str((fw_cfg or {}).get('edge_layout', 'consecutive'))
    if layout != 'same_target':
        raise SystemExit(
            f'refusing to run: config {cfg_path} edge_layout={layout!r} '
            '(this probe gates the h2 same_target layout only)')
    return cfg, cfg_path


def build_model(M, cfg, ckpt, device):
    cfg.model.pretrained = None
    os.makedirs(os.path.join(_WORK_DIR[0], 'figures_path'), exist_ok=True)
    cfg.model.meta_info = dict(
        figures_path=os.path.join(_WORK_DIR[0], 'figures_path'),
        project_name='TJ4D_fw_h2_exist_shuffle_probe')
    reset_seed(0, M['torch'], M['np'])
    model = M['build_model'](cfg.model, train_cfg=cfg.get('train_cfg'),
                             test_cfg=cfg.get('test_cfg'))
    M['load_checkpoint'](model, ckpt, map_location='cpu', strict=False)
    if device == 'cpu':
        model = model.cpu()
        _CPU_MODE[0] = True  # flip AFTER load: runtime guards -> CPU branch
        print('[probe] CPU mode: cuda guards flipped off after ckpt load '
              '(unguarded .cuda() now raises)', flush=True)
    else:
        model = M['MMDataParallel'](model, device_ids=[0])
    model.train()
    core = model.module if hasattr(model, 'module') else model
    fusion = core.temporal_fusion
    assert getattr(fusion, 'future_write_head', None) is not None, \
        'checkpoint must carry the write head'
    return model


def build_split_dataset(M, cfg, split, batch_size):
    ds_cfg = strip_loader_keys(cfg.data[split])
    reset_seed(0, M['torch'], M['np'])
    dataset = M['build_dataset'](ds_cfg)
    loader = M['build_dataloader'](
        dataset, samples_per_gpu=batch_size, workers_per_gpu=0,
        dist=False, shuffle=False, drop_last=True)
    return dataset, loader


def install_shuffle_hooks(M, args, records):
    """Patch rssm_fusion.sample_object_states (edge-name holder) and
    rssm_fusion.future_write_loss (aligned vs batch-level-shuffled capture,
    **kw forwarded).  Returns undo()."""
    rf = M['rf']
    torch = M['torch']
    orig_sample = rf.sample_object_states
    orig_loss = rf.future_write_loss
    holder = dict(edge=None)

    def sample_wrapper(h, z, target, point_cloud_range, context_radius=1):
        name = str(target.get('edge_name', 'UNNAMED'))
        holder['edge'] = name
        return orig_sample(h, z, target, point_cloud_range, context_radius)

    def loss_wrapper(logits, labels, valid=None, loss_weight=0.1, **kw):
        # h2 delta vs the n3v3 template: forward class_ids/neg_class_balance
        # (E2 class balance) or the E2 call TypeErrors.
        out = orig_loss(logits, labels, valid, loss_weight=loss_weight, **kw)
        loss_t = out[0] if isinstance(out, tuple) else out
        with torch.no_grad():
            lab = labels.reshape(-1).detach()
            lg = logits.detach()
            if lg.dim() > 1:
                lg = lg.reshape(-1)
            n = int(lab.shape[0])
            n_pos = int((lab > 0.5).sum())
            n_neg = int((lab <= 0.5).sum())
            aligned = float(loss_t.detach())
            shuffled = None
            if n > 1 and n_pos > 0 and n_neg > 0:
                lg_v = lg[valid] if valid is not None else lg
                lab_v = lab[valid] if valid is not None else lab
                # kw for the shuffled recompute: class_ids is aligned with
                # labels BEFORE valid masking (future_write_loss contract),
                # so it must be filtered to the valid rows and paired with
                # an all-True valid mask over the already-filtered rows.
                kw2 = dict(kw)
                cid = kw2.get('class_ids')
                if cid is not None:
                    cid = torch.as_tensor(cid).detach().reshape(-1)
                    if valid is not None:
                        cid = cid[valid.reshape(-1).bool()]
                    kw2['class_ids'] = cid
                keep = torch.ones(lg_v.shape[0], dtype=torch.bool,
                                  device=lg_v.device)
                g = torch.Generator(device='cpu')
                g.manual_seed(args.shuffle_seed + len(records))
                perm = torch.randperm(lab_v.shape[0], generator=g)
                perm = perm.to(lab_v.device)
                shuf_out = orig_loss(lg_v, lab_v[perm], keep,
                                     loss_weight=loss_weight, **kw2)
                shuf_t = shuf_out[0] if isinstance(shuf_out, tuple) \
                    else shuf_out
                shuffled = float(shuf_t.detach())
            records.append(dict(
                edge=holder.get('edge'), n=n, n_pos=n_pos, n_neg=n_neg,
                aligned=aligned, shuffled=shuffled,
                kw_keys=sorted(kw.keys()),
                logits_requires_grad=bool(logits.requires_grad),
                loss_requires_grad=bool(loss_t.requires_grad),
                grad_enabled=bool(torch.is_grad_enabled())))
        return out

    rf.sample_object_states = sample_wrapper
    rf.future_write_loss = loss_wrapper

    def undo():
        rf.sample_object_states = orig_sample
        rf.future_write_loss = orig_loss

    return undo


def main():
    args = parse_args()
    t0 = time.time()
    _WORK_DIR[0] = args.work_dir
    M = bootstrap(args.snapshot_root, args.device)
    torch = M['torch']
    np_ = M['np']
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    cfg, cfg_path = load_config(M, args)
    args.config = cfg_path

    if args.device == 'cpu':
        cfg = cfg.copy()
        # CUDA-only kernels (DFA3D backward projection / sa_radarnet voxel
        # painting) raise on CPU; disable in memory -- the gated path
        # (target build, sampling, write loss, hooks) is identical; GPU runs
        # do NOT apply this.
        cfg.model.use_sa_radarnet = False
        cfg.model.use_backward_projection = False
        print('[probe] CPU mode: use_sa_radarnet/use_backward_projection '
              'disabled in memory (CUDA-only kernels)', flush=True)

    model = build_model(M, cfg, args.checkpoint, args.device)
    module = model.module if hasattr(model, 'module') else model
    dataset, loader = build_split_dataset(M, cfg, args.split,
                                          args.batch_size)

    records = []
    undo = install_shuffle_hooks(M, args, records)
    n_scanned = 0
    n_backward_defensive = 0
    try:
        data_iter = iter(loader)
        while sum(1 for r in records if r['shuffled'] is not None) \
                < args.batches and n_scanned < args.max_scan:
            try:
                data = next(data_iter)
            except StopIteration:
                break
            n_scanned += 1
            if args.device == 'cpu':
                data = move_to_cpu(M['scatter'](data, [-1])[0])
            with torch.no_grad():
                losses = model.train_step(data, None)
            # Defensive graph-retention re-check (section 288.4): under the
            # external no_grad ambient the returned losses must be
            # graph-free; if any tensor loss unexpectedly carries a graph,
            # backward+zero it so nothing is retained across batches.
            retained = []
            if isinstance(losses, dict):
                for k in sorted(losses):
                    v = losses[k]
                    if torch.is_tensor(v) and 'loss' in k \
                            and v.requires_grad:
                        retained.append(k)
                if retained:
                    total = None
                    for k in retained:
                        total = losses[k] if total is None \
                            else total + losses[k]
                    total.backward()
                    module.zero_grad(set_to_none=True)
                    n_backward_defensive += 1
            else:
                # mmcv EngineRunner-style dict expected; anything else is a
                # contract break -> record and continue (readings still
                # valid, all capture happens inside the loss hook).
                records.append(dict(edge='__train_step_return__',
                                    note=type(losses).__name__))
            if n_scanned % 10 == 0:
                print(f'[probe] scanned {n_scanned}, valid calls '
                      f'{sum(1 for r in records if r["shuffled"] is not None)}',
                      flush=True)
    finally:
        undo()

    valid = [r for r in records if r.get('shuffled') is not None]
    per_edge = {}
    for name in sorted({r['edge'] for r in valid}):
        sub = [r for r in valid if r['edge'] == name]
        ma = float(np_.mean([r['aligned'] for r in sub]))
        ms = float(np_.mean([r['shuffled'] for r in sub]))
        per_edge[name] = dict(n=len(sub), mean_aligned=ma, mean_shuffled=ms,
                              ratio=(ms / ma if ma > 0 else None))
    mean_a = float(np_.mean([r['aligned'] for r in valid])) if valid else None
    mean_s = float(np_.mean([r['shuffled'] for r in valid])) if valid else None
    reading = dict(
        schema='fw_h2_exist_shuffle_readings_v1',
        probe='h2 existence_head_batch_level_shuffle_causal_gate',
        generated=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        snapshot_root=os.path.abspath(args.snapshot_root),
        config=cfg_path, checkpoint=os.path.abspath(args.checkpoint),
        split=args.split, device=args.device,
        batches_requested=args.batches, batches_scanned=n_scanned,
        n_valid_calls=len(valid),
        n_single_class_calls=sum(1 for r in records
                                 if r.get('shuffled') is None),
        mean_aligned=mean_a, mean_shuffled=mean_s,
        ratio=(mean_s / mean_a if mean_a and mean_s and mean_a > 0
               else None),
        per_edge=per_edge, per_call=records,
        defensive_backwards=n_backward_defensive,
        shuffle_caveat='batch-level label permutation keeps class_ids/'
                       'neg_class_balance row-fixed (weighting machinery '
                       'held constant); only the label<->logit correlation '
                       'is broken',
        gate_note='G5-analog: trained head must show aligned << shuffled '
                  '(ratio >> 1 = state signal used). ratio ~ 1 at late '
                  'epochs = head output label-independent (pure-geometry '
                  're-read / shortcut). Causal-level companion to the E2 '
                  'AUC vs 0.884 geometry bound.',
        elapsed_sec=round(time.time() - t0, 1))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w') as fh:
        json.dump(reading, fh, indent=2)
    print('[h2-shuffle]', json.dumps(dict(
        n=len(valid), mean_aligned=mean_a, mean_shuffled=mean_s,
        ratio=reading['ratio'], per_edge={
            k: v['ratio'] for k, v in per_edge.items()})), flush=True)
    if not valid:
        raise SystemExit('no dual-class edge call captured -- gate cannot '
                         'be evaluated (increase --max-scan?)')


if __name__ == '__main__':
    main()
