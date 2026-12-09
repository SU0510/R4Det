#!/usr/bin/env python3
"""Per-class write-gradient ledger probe (fw v2 component B premise, P2).

Purpose (docs/fw_v2_design_20261210.md section 3 component B / section 2
evidence #6):
  * measure, per GT class, the EXACT class share of the write-loss gradient
    on the shared write-graph parameters {align, transition, encoder,
    posterior} and compare it against (a) the class share of the write LOSS
    and (b) the det-loss gradient norm on the same parameters;
  * premise of the class-gradient guard: the gradient share is what damages
    shared features (section 1.4b: E2 neg_class_balance amplifies rare-class
    negative gradients -> Cyc mid-run -3.44), and loss share does NOT
    predict it (#6: Car largest share yet +2.70; Truck smallest yet -2.07);
  * calibrate the guard threshold tau: r_c = |g_c| / |g_det| per class per
    batch; tau must bind the damaging class (Cyc) without touching others.

Method (exact decomposition):
  For each edge call the fusion makes to future_write_loss(logits, labels,
  valid, loss_weight, class_ids, neg_class_balance) the probe captures the
  GRAPH-CARRying logits plus labels/valid/class_ids and rebuilds, with the
  exact training formula (pos_weight clamp 0.1-10, neg_class_balance
  element weights n_neg/(K*n_c), combine normalization over available
  edges), the per-class partial loss
      L_c = sum_active_e (w_e / sum_w) * loss_weight *
            mean(raw * elw * 1[class_ids == c]).
  sum_c L_c == joint write loss exactly (every valid row carries a class),
  so d(L_c)/d(theta) is the exact per-class decomposition of the write
  gradient; gradient norms and cosines are computed per batch (scale
  invariance: only ratios |g_c|/|g_det| and cos(g_c, g_det) are reported).

Negative controls (frozen):
  * reconstruction gate: |sum_c L_c - joint_write_loss| / joint < 1e-3 per
    batch, else the batch is DROPPED and counted (a violation means the
    recompute diverged from the training formula -> all readings void);
  * 'other' parameter group (decoder/output_proj/prior_*/...) must carry
    ~zero write gradient (section 287 ledger); reported, not gated;
  * backbone parameter must receive no write gradient (escape control).

Usage (cwd = snapshot root):
  OMP_NUM_THREADS<=4 python tools/probe_class_grad_ledger_20261209.py \
    --mode selftest
  python tools/probe_class_grad_ledger_20261209.py --mode capture \
    --ckpt <h2 epoch_18.pth> --batches 80 --out <capture.pt>
  python tools/probe_class_grad_ledger_20261209.py --mode analyze \
    --capture <capture.pt> --readings-out <json>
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
CLASS_NAMES = ('Pedestrian', 'Cyclist', 'Car', 'Truck')
GROUP_SPECS = (
    ('align', ('align_h_offset_mask', 'align_z_offset_mask')),
    ('transition', ('transition',)),
    ('encoder', ('encoder',)),
    ('posterior', ('posterior_mu', 'posterior_logstd')),
)
RECON_TOL = 1e-3


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', required=True,
                   choices=('selftest', 'capture', 'analyze'))
    p.add_argument('--snapshot-root', default=H2_SNAPSHOT_DEFAULT)
    p.add_argument('--config', default=None)
    p.add_argument('--ckpt', default=None)
    p.add_argument('--out', default=None)
    p.add_argument('--capture', default=None)
    p.add_argument('--readings-out', default=None)
    p.add_argument('--batches', type=int, default=80)
    p.add_argument('--batch-size', type=int, default=2)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--work-dir', default='/data/lurui/work_dirs/'
                   'fw_interpret_20261208')
    return p.parse_args()


# ---------------------------------------------------------------------------
# exact per-class decomposition math (shared by selftest and analyze)
# ---------------------------------------------------------------------------

def edge_raw_weights(logits, labels, valid, class_ids, neg_class_balance):
    """Rebuild (raw_bce, element_weight, pos_mask) with the EXACT training
    formula of me_rssm.future_write_loss (lines 549-589 of the h2 snapshot).
    Returns tensors aligned with the VALID rows."""
    import torch
    import torch.nn.functional as F
    lg = logits[valid]
    lb = labels[valid]
    cid = class_ids[valid.reshape(-1).bool()] \
        if class_ids is not None else None
    pos = lb > 0.5
    neg = ~pos
    n_pos = pos.sum()
    n_neg = neg.sum()
    has_both = bool((n_pos > 0) and (n_neg > 0))
    pos_weight = (n_neg.float() / n_pos.float().clamp_min(1)).clamp(0.1, 10.0)
    raw = F.binary_cross_entropy_with_logits(
        lg, lb, pos_weight=pos_weight, reduction='none')
    if neg_class_balance and cid is not None and neg.any():
        neg_ids = cid[neg]
        uniq, inverse, counts = torch.unique(
            neg_ids, return_inverse=True, return_counts=True)
        k = uniq.numel()
        per_element = n_neg.float() / (
            float(k) * counts.float().clamp_min(1))
        elw = torch.ones_like(raw)
        elw[neg] = per_element[inverse]
    else:
        elw = torch.ones_like(raw)
    return raw, elw, cid, has_both


def selftest():
    """Pure-math gate: sum_c L_c == joint write loss, and autograd through
    the decomposition returns the same per-parameter gradient as a direct
    backward of the joint loss."""
    import torch
    g = torch.Generator().manual_seed(0)
    n = 24
    logits = (torch.rand(n, generator=g) * 6 - 3).requires_grad_(True)
    labels = (torch.rand(n, generator=g) > 0.7).float()
    valid = torch.ones(n, dtype=torch.bool)
    valid[3] = False
    class_ids = torch.randint(0, 4, (n,), generator=g)
    loss_weight = 0.1
    # two synthetic edges with fwv1-h2 weights 2:1, one balanced one not
    edges = [
        dict(logits=logits, labels=labels, valid=valid,
             class_ids=class_ids, neg_class_balance=False, weight=2.0),
        dict(logits=logits.detach().clone().requires_grad_(True),
             labels=(torch.rand(n, generator=g) > 0.5).float(),
             valid=valid, class_ids=class_ids,
             neg_class_balance=True, weight=1.0),
    ]
    checks = {}
    for variant in ('plain', 'autograd'):
        # joint (training formula, combine normalization over available)
        active = []
        for e in edges:
            raw, elw, cid, has_both = edge_raw_weights(
                e['logits'], e['labels'], e['valid'], e['class_ids'],
                e['neg_class_balance'])
            if has_both:
                active.append((e, raw, elw))
        denom = sum(e['weight'] for e, _, _ in active)
        joint = sum((loss_weight * (raw * elw).mean()) *
                    (e['weight'] / denom) for e, raw, elw in active)
        # per-class decomposition
        per_c = []
        for c in range(4):
            lc = 0.0
            for e, raw, elw in active:
                cid = edge_raw_weights(e['logits'], e['labels'], e['valid'],
                                       e['class_ids'],
                                       e['neg_class_balance'])[2]
                if cid is None:
                    continue
                m = (cid == c).float()
                lc = lc + (loss_weight * (raw * elw * m).mean()) * \
                    (e['weight'] / denom)
            per_c.append(lc)
        recon = sum(per_c)
        checks[f'{variant}_recon_rel_err'] = float(
            abs(recon - joint) / max(abs(joint), 1e-12))
        if variant == 'autograd':
            # gradient equality: d(joint)/d(logits_e) vs sum_c d(L_c)/d(logits_e)
            for ei, e in enumerate(edges):
                gj = torch.autograd.grad(joint, e['logits'],
                                         retain_graph=True)[0]
                gc = torch.zeros_like(gj)
                for c in range(4):
                    piece = torch.autograd.grad(per_c[c], e['logits'],
                                                retain_graph=True,
                                                allow_unused=True)[0]
                    if piece is not None:
                        gc = gc + piece
                checks[f'{variant}_edge{ei}_grad_max_absdiff'] = float(
                    (gj - gc).abs().max())
    ok = checks['plain_recon_rel_err'] < RECON_TOL and \
        checks['autograd_recon_rel_err'] < RECON_TOL and \
        all(v < 1e-6 for k, v in checks.items() if k.endswith('grad_max_absdiff'))
    print(json.dumps(checks, indent=2, sort_keys=True))
    print('SELFTEST_OK' if ok else 'SELFTEST_FAIL')
    if not ok:
        raise SystemExit(2)


# ---------------------------------------------------------------------------
# capture
# ---------------------------------------------------------------------------

def bootstrap(snapshot_root):
    import torch
    if snapshot_root not in sys.path:
        sys.path.insert(0, snapshot_root)
    os.environ['PYTHONPATH'] = (snapshot_root + os.pathsep +
                                os.environ.get('PYTHONPATH', ''))
    import training_old_version
    training_old_version.use_old_version()
    import numpy as np
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4')))
    from mmcv import Config
    from mmcv.parallel import MMDataParallel
    from mmcv.runner import load_checkpoint
    from mmdet.utils import compat_cfg
    from mmdet3d.datasets import build_dataloader, build_dataset
    from mmdet3d.models import build_model
    import me_rssm.future_write as fw_mod
    import mmdet3d.models.fusion_layers.rssm_fusion as rf_mod
    return dict(torch=torch, np=np, Config=Config,
                MMDataParallel=MMDataParallel, load_checkpoint=load_checkpoint,
                compat_cfg=compat_cfg, build_dataloader=build_dataloader,
                build_dataset=build_dataset, build_model=build_model,
                fw=fw_mod, rf=rf_mod)


LOADER_KEYS = ('samples_per_gpu', 'workers_per_gpu', 'shuffle', 'sampler',
               'batch_sampler', 'pin_memory', 'persistent_workers',
               'prefetch_factor')


def unwrap_dc(x):
    if hasattr(x, 'data') and type(x).__name__ == 'DataContainer':
        return x.data
    return x


def get_metas_lists(data, np_):
    metas = unwrap_dc(data['img_metas'])
    if isinstance(metas, tuple):
        metas = list(metas)
    metas = [unwrap_dc(m) for m in metas]
    first = metas[0]
    if isinstance(first, dict):
        metas = [metas]
    elif isinstance(first, list) and first and isinstance(first[0], list):
        metas = metas[0]
        metas = [unwrap_dc(m) for m in metas]
        if len(metas) == 1 and isinstance(metas[0], dict):
            metas = [metas]
    return metas


def set_bn1d_eval(module):
    import torch
    n = 0
    for m in module.modules():
        if isinstance(m, torch.nn.BatchNorm1d) and m.training:
            m.eval()
            n += 1
    print(f'[ledger] {n} BatchNorm1d modules set to eval', flush=True)


def bn_state(module):
    import torch
    return {k: v.detach().clone()
            for k, v in module.state_dict().items()
            if ('running_mean' in k or 'running_var' in k
                or 'num_batches_tracked' in k)}


def restore_bn_state(module, saved):
    import torch
    with torch.no_grad():
        buffers = dict(module.named_buffers())
        for k, v in saved.items():
            key = k[len('module.'):] if k.startswith('module.') else k
            if key in buffers:
                buffers[key].copy_(v)


class CallState:
    def __init__(self):
        self.cur = None


def install_hooks(M, module, state):
    """Capture every future_write_loss call with its GRAPH tensors."""
    rf = M['rf']
    orig_sample = rf.sample_object_states
    orig_loss = rf.future_write_loss
    holder = dict(edge=None)

    def sample_wrapper(h, z, target, point_cloud_range, context_radius=1):
        rows, valid = orig_sample(h, z, target, point_cloud_range,
                                  context_radius)
        holder['edge'] = dict(
            name=str(target.get('edge_name', 'UNNAMED')),
            weight=float(target.get('edge_weight', 1.0)))
        return rows, valid

    def loss_wrapper(logits, labels, valid=None, loss_weight=0.1, **kw):
        rec = state.cur
        if rec is not None:
            edge = holder.get('edge') or dict(name='UNKNOWN', weight=1.0)
            rec['calls'].append(dict(
                edge=edge['name'], edge_weight=edge['weight'],
                loss_weight=float(loss_weight),
                neg_class_balance=bool(kw.get('neg_class_balance', False)),
                logits=logits,            # graph tensor, NOT detached
                labels=labels.detach(),
                valid=valid.detach() if valid is not None else None,
                class_ids=(kw.get('class_ids').detach()
                           if kw.get('class_ids') is not None else None),
            ))
        return orig_loss(logits, labels, valid, loss_weight=loss_weight, **kw)

    rf.sample_object_states = sample_wrapper
    rf.future_write_loss = loss_wrapper

    def undo():
        rf.sample_object_states = orig_sample
        rf.future_write_loss = orig_loss

    return undo


def group_of(name):
    for gname, substrs in GROUP_SPECS:
        if any(s in name for s in substrs):
            return gname
    return 'other'


def run_capture(args, M):
    import torch
    import torch.nn.functional as F
    np_ = M['np']
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    cfg_path = args.config or os.path.join(
        args.snapshot_root, 'configs/r4det', H2_CONFIG_NAME)
    cfg = M['compat_cfg'](M['Config'].fromfile(cfg_path))
    cfg.model.pretrained = None
    os.makedirs(os.path.join(args.work_dir, 'figures_path'), exist_ok=True)
    cfg.model.meta_info = dict(
        figures_path=os.path.join(args.work_dir, 'figures_path'),
        project_name='TJ4D_fw_class_grad_ledger')
    random.seed(0)
    np_.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    model = M['build_model'](cfg.model, train_cfg=cfg.get('train_cfg'),
                             test_cfg=cfg.get('test_cfg'))
    M['load_checkpoint'](model, args.ckpt, map_location='cpu', strict=False)
    model = M['MMDataParallel'](model.cuda(), device_ids=[0])
    module = model.module
    model.train()
    # val pipeline carries no gt_masks: disable the ROI mask head's train
    # path in memory only (same convention as probe_h2_auc_20261208.py)
    roi = getattr(module, 'img_roi_head', None)
    if roi is not None and getattr(roi, 'with_mask', False):
        roi.mask_head = None
        print('[ledger] in-memory img_roi_head.mask_head=None '
              '(test-pipeline data has no gt_masks)', flush=True)
    set_bn1d_eval(module)

    ds_cfg = dict(cfg.data.val)
    for k in LOADER_KEYS:
        ds_cfg.pop(k, None)
    ds_cfg['test_mode'] = False
    dataset = M['build_dataset'](ds_cfg)
    loader = M['build_dataloader'](
        dataset, samples_per_gpu=args.batch_size,
        workers_per_gpu=args.workers, dist=False, shuffle=False,
        drop_last=True)

    fusion = module.temporal_fusion
    excludes = ('future_write_head',)
    shared = [(n, p) for n, p in fusion.named_parameters()
              if p.requires_grad and not any(e in n for e in excludes)]
    assert shared, 'empty shared parameter set'
    groups = sorted(set(group_of(n) for n, _ in shared))
    print(f'[ledger] shared params: {len(shared)}, groups: {groups}',
          flush=True)
    # escape control: one backbone parameter
    backbone_param = next(
        ((n, p) for n, p in module.named_parameters()
         if p.requires_grad and 'backbone' in n), None)

    state = CallState()
    undo = install_hooks(M, module, state)
    saved_bn = bn_state(module)

    def rebuild_model():
        """Allocator reset: full model rebuild.  Fragmentation from varying
        voxel shapes is not recoverable by empty_cache; rebuild proactively
        every REBUILD_EVERY scans instead of waiting for the OOM cliff."""
        import gc
        nonlocal model, module, undo, saved_bn, fusion, backbone_param, \
            shared
        try:
            undo()
        except Exception:
            pass
        state.cur = None
        del model
        gc.collect()
        torch.cuda.empty_cache()
        model = M['build_model'](cfg.model, train_cfg=cfg.get('train_cfg'),
                                 test_cfg=cfg.get('test_cfg'))
        M['load_checkpoint'](model, args.ckpt, map_location='cpu',
                             strict=False)
        model = M['MMDataParallel'](model.cuda(), device_ids=[0])
        module = model.module
        model.train()
        roi = getattr(module, 'img_roi_head', None)
        if roi is not None and getattr(roi, 'with_mask', False):
            roi.mask_head = None
        set_bn1d_eval(module)
        fusion = module.temporal_fusion
        shared = [(n, p) for n, p in fusion.named_parameters()
                  if p.requires_grad and not any(e in n for e in excludes)]
        backbone_param = next(
            ((n, p) for n, p in module.named_parameters()
             if p.requires_grad and 'backbone' in n), None)
        undo = install_hooks(M, module, state)
        saved_bn = bn_state(module)
        print('[ledger] model rebuilt (allocator reset)', flush=True)

    def flatnorm(grads):
        parts = [g.reshape(-1) for g in grads if g is not None]
        if not parts:
            return None, None
        flat = torch.cat(parts, 0)
        return float(flat.norm()), float(
            sum(g.abs().sum() > 0 for g in grads))

    def group_norms(grads):
        out = {}
        for gname, _ in GROUP_SPECS + (('other', None),):
            parts = [g.reshape(-1) for n, g in zip([n for n, _ in shared],
                                                   grads)
                     if g is not None and group_of(n) == gname]
            out[gname] = float(torch.cat(parts, 0).norm()) if parts else 0.0
        return out

    batch_records = []
    counters = dict(scanned=0, used=0, zero_write=0, recon_fail=0,
                    no_calls=0, oom=0, rebuilds=0)
    oom_streak = 0
    t0 = time.time()
    try:
        for data in loader:
            if counters['used'] >= args.batches:
                break
            counters['scanned'] += 1
            if counters['scanned'] % 100 == 0:
                # proactive allocator reset BEFORE fragmentation exhausts
                # the GPU (the OOM cliff is not self-recovering)
                counters['rebuilds'] += 1
                rebuild_model()
            rec_calls = []
            state.cur = dict(calls=rec_calls)
            try:
                losses = model(return_loss=True, **data)
            except ValueError as exc:
                if 'more than 1 value per channel' in str(exc):
                    for m in module.modules():
                        if isinstance(m, (torch.nn.BatchNorm1d,
                                          torch.nn.BatchNorm2d,
                                          torch.nn.BatchNorm3d)):
                            m.eval()
                    losses = model(return_loss=True, **data)
                else:
                    raise
            except torch.cuda.OutOfMemoryError:
                counters['oom'] += 1
                oom_streak += 1
                state.cur = None
                rec_calls.clear()  # drop captured graph refs immediately
                del data
                torch.cuda.empty_cache()
                if oom_streak >= 15:
                    counters['rebuilds'] += 1
                    rebuild_model()
                    oom_streak = 0
                print(f'[ledger] batch {counters["scanned"]}: OOM, skip',
                      flush=True)
                continue
            oom_streak = 0
            state.cur = None
            # BN running-stat restore is DEFERRED to after all autograd.grad
            # calls below: an eval-mode BN (mixed-validity batches use
            # _batch_norm_eval_if_mixed) saves running_mean/var for its
            # backward; an inplace buffer copy before grad raises
            # "modified by an inplace operation".

            def as_tensor(v):
                if isinstance(v, (list, tuple)):
                    return sum(v[1:], v[0]) if len(v) > 1 else v[0]
                return v

            fw_loss = as_tensor(losses.get('loss_rssm_future_write')) \
                if losses.get('loss_rssm_future_write') is not None else None
            det_keys = sorted(k for k in losses
                              if k.startswith('loss')
                              and k != 'loss_rssm_future_write')
            if fw_loss is None or not det_keys:
                counters['no_calls'] += 1
                restore_bn_state(module, saved_bn)
                del losses
                torch.cuda.empty_cache()
                continue
            if not torch.isfinite(fw_loss.detach()) or \
                    float(fw_loss.detach()) == 0.0:
                counters['zero_write'] += 1
                restore_bn_state(module, saved_bn)
                del losses, fw_loss
                torch.cuda.empty_cache()
                continue
            det_loss = None
            for k in det_keys:
                v = as_tensor(losses[k])
                det_loss = v if det_loss is None else det_loss + v

            # drop calls that produced empty/never-both edges up front
            live = []
            for call in rec_calls:
                if call['valid'] is None or call['logits'].numel() == 0:
                    continue
                live.append(call)
            if not live:
                counters['zero_write'] += 1
                restore_bn_state(module, saved_bn)
                del losses, fw_loss, det_loss
                torch.cuda.empty_cache()
                continue

            # det gradient on the shared write-graph parameters
            g_det = torch.autograd.grad(
                det_loss, [p for _, p in shared], retain_graph=True,
                allow_unused=True)
            det_norm, det_cover = flatnorm(g_det)
            if det_norm is None or det_norm == 0.0:
                counters['no_calls'] += 1
                restore_bn_state(module, saved_bn)
                del losses, fw_loss, det_loss, g_det
                torch.cuda.empty_cache()
                continue

            # available-edge normalization (combine rule)
            active = []
            for call in live:
                raw, elw, cid, has_both = edge_raw_weights(
                    call['logits'], call['labels'], call['valid'],
                    call['class_ids'], call['neg_class_balance'])
                if has_both:
                    active.append((call, raw, elw, cid))
            if not active:
                counters['zero_write'] += 1
                restore_bn_state(module, saved_bn)
                del losses, fw_loss, det_loss, g_det
                torch.cuda.empty_cache()
                continue
            denom_w = sum(c['edge_weight'] for c, _, _, _ in active)

            # per-class partial losses (exact class share of the joint)
            per_class_loss = {}
            for c in range(4):
                lc = None
                for call, raw, elw, cid in active:
                    if cid is None:
                        continue
                    m = (cid == c).float()
                    piece = (call['loss_weight'] *
                             (raw * elw * m).mean()) * \
                        (call['edge_weight'] / denom_w)
                    lc = piece if lc is None else lc + piece
                if lc is not None:
                    per_class_loss[c] = lc
            recon = sum(v for v in per_class_loss.values())
            rel_err = float(abs(recon - fw_loss) /
                            max(abs(fw_loss.detach()), 1e-12))
            if rel_err > RECON_TOL:
                counters['recon_fail'] += 1
                print(f'[ledger] batch {counters["scanned"]}: RECON FAIL '
                      f'rel_err={rel_err:.2e} -> batch dropped', flush=True)
                del losses, fw_loss, det_loss, g_det, active, per_class_loss
                restore_bn_state(module, saved_bn)
                torch.cuda.empty_cache()
                continue

            g_backbone = None
            if backbone_param is not None:
                g_backbone = torch.autograd.grad(
                    fw_loss, [backbone_param[1]], retain_graph=True,
                    allow_unused=True)[0]
            class_grads = {}
            for c, lc in per_class_loss.items():
                class_grads[c] = torch.autograd.grad(
                    lc, [p for _, p in shared], retain_graph=True,
                    allow_unused=True)

            entry = dict(
                batch=counters['scanned'],
                image_idxs=[[int(m['sample_idx']) for m in ml]
                            for ml in get_metas_lists(data, np_)],
                det_norm=det_norm, det_cover=det_cover,
                write_loss=float(fw_loss.detach()),
                recon_rel_err=rel_err,
                backbone_write_grad_absmax=(
                    float(g_backbone.abs().max())
                    if g_backbone is not None else None),
                edges=[dict(
                    edge=call['edge'], edge_weight=call['edge_weight'],
                    neg_class_balance=call['neg_class_balance'],
                    n_valid=int(call['valid'].sum()),
                    n_pos=int((call['labels'][call['valid']] > 0.5).sum()),
                ) for call, _, _, _ in active],
                classes={},
            )
            for c, grads in class_grads.items():
                cnorm, ccover = flatnorm(grads)
                g_flat = torch.cat(
                    [g.reshape(-1) for g in grads if g is not None], 0) \
                    if any(g is not None for g in grads) else None
                d_flat = torch.cat(
                    [g.reshape(-1) for g in g_det if g is not None], 0)
                cos = None
                if g_flat is not None and g_flat.numel() == d_flat.numel():
                    cos = float(torch.nn.functional.cosine_similarity(
                        g_flat, d_flat, dim=0))
                entry['classes'][str(c)] = dict(
                    loss_share=float(per_class_loss[c].detach()),
                    grad_norm=cnorm,
                    ratio=(cnorm / det_norm if cnorm is not None else None),
                    cover=ccover, cos_to_det=cos,
                    groups=group_norms(grads))
            entry['det_groups'] = group_norms(g_det)
            batch_records.append(entry)
            counters['used'] += 1
            restore_bn_state(module, saved_bn)
            del losses, fw_loss, det_loss, g_det, active, per_class_loss
            del class_grads, g_backbone
            torch.cuda.empty_cache()
            if counters['used'] % 10 == 0:
                print(f'[ledger] batch {counters["used"]}/{args.batches} '
                      f'({time.time()-t0:.0f}s, scanned '
                      f'{counters["scanned"]})', flush=True)
    finally:
        state.cur = None
        undo()
        restore_bn_state(module, saved_bn)

    payload = dict(
        schema='fw_class_grad_ledger_v1', ckpt=os.path.abspath(args.ckpt),
        config=os.path.abspath(cfg_path), n_batches=counters['used'],
        counters=counters, shared_param_names=[n for n, _ in shared],
        group_map={n: group_of(n) for n, _ in shared},
        class_names=CLASS_NAMES, captured_at=time.strftime(
            '%Y-%m-%dT%H:%M:%S%z'), batch_records=batch_records)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save(payload, args.out)
    print(f'[ledger] saved {args.out}: {counters["used"]} batches, '
          f'counters={counters}, {time.time()-t0:.0f}s', flush=True)


# ---------------------------------------------------------------------------
# analyze
# ---------------------------------------------------------------------------

def run_analyze(args):
    import numpy as np
    import torch
    payload = torch.load(args.capture, map_location='cpu')
    recs = payload['batch_records']
    if not recs:
        raise SystemExit('no usable batches in capture')
    per_class = {c: dict(ratios=[], cosines=[], loss_shares=[],
                         grad_norms=[], groups={})
                 for c in range(4)}
    for gname, _ in GROUP_SPECS + (('other', None),):
        for c in range(4):
            per_class[c]['groups'][gname] = []
    for r in recs:
        for c, e in r['classes'].items():
            ci = int(c)
            if e['ratio'] is not None:
                per_class[ci]['ratios'].append(e['ratio'])
            if e['cos_to_det'] is not None:
                per_class[ci]['cosines'].append(e['cos_to_det'])
            per_class[ci]['loss_shares'].append(e['loss_share'])
            per_class[ci]['grad_norms'].append(e['grad_norm'])
            for gname, gv in e['groups'].items():
                per_class[ci]['groups'][gname].append(gv)
    out = dict(
        schema='fw_class_grad_ledger_readings_v1',
        ckpt=payload['ckpt'], config=payload['config'],
        n_batches=payload['n_batches'], counters=payload['counters'],
        classes={})
    ratios_by_class = {}
    for c in range(4):
        d = per_class[c]
        ratios = d['ratios']
        med = float(np.median(ratios)) if ratios else None
        out['classes'][CLASS_NAMES[c]] = dict(
            n_batches=len(ratios),
            ratio_median=med,
            ratio_mean=float(np.mean(ratios)) if ratios else None,
            ratio_p90=float(np.percentile(ratios, 90)) if ratios else None,
            ratio_max=float(np.max(ratios)) if ratios else None,
            cos_median=float(np.median(d['cosines']))
            if d['cosines'] else None,
            loss_share_median=float(np.median(d['loss_shares']))
            if d['loss_shares'] else None,
            grad_norm_median=float(np.median(d['grad_norms']))
            if d['grad_norms'] else None,
            group_ratio_median={
                g: (float(np.median(np.asarray(gv) /
                                   np.asarray(d['grad_norms'])))
                    if len(gv) == len(d['grad_norms']) and gv else None)
                for g, gv in d['groups'].items()},
        )
        if ratios:
            ratios_by_class[CLASS_NAMES[c]] = med
    # tau calibration: the guard binds class c iff ratio_c > tau; report
    # the tau that binds ONLY the max-ratio class and the tau that binds
    # every class whose ratio exceeds the fw-health band (1/13-1/17 ~ 0.06-0.077)
    if ratios_by_class:
        ordered = sorted(ratios_by_class.items(), key=lambda kv: -kv[1])
        out['tau_calibration'] = dict(
            ratio_ranking=ordered,
            tau_binds_only_top=float(ordered[1][1]) if len(ordered) > 1
            else None,
            top_class=ordered[0][0],
            health_band=(1.0 / 17, 1.0 / 13),
        )
    with open(args.readings_out, 'w') as fh:
        json.dump(out, fh, indent=2, sort_keys=True)
    print('[ledger-readings]', json.dumps(
        {k: v['ratio_median'] for k, v in out['classes'].items()},
        sort_keys=True), flush=True)


def main():
    args = parse_args()
    if args.mode == 'selftest':
        selftest()
        return
    if args.mode == 'capture':
        if not args.ckpt or not os.path.exists(args.ckpt):
            raise SystemExit(f'checkpoint missing: {args.ckpt}')
        if not args.out:
            raise SystemExit('--out required with --mode capture')
        M = bootstrap(args.snapshot_root)
        run_capture(args, M)
        return
    if not args.capture:
        raise SystemExit('--capture required with --mode analyze')
    run_analyze(args)


if __name__ == '__main__':
    main()
