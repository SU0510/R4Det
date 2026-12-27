#!/usr/bin/env python3
"""fwv1-h2 same_target dual-edge existence-AUC probe (GPU7 interpretation line).

Purpose (docs/fw_h2_prereg_20261206.md section 5, frozen):
  * E1 (t-1->t, weight 2) existence AUC >= 0.70 is the mid-run mechanism
    gate (v1 single-edge reference 0.854; dual-task shared-trunk discount
    already reserved);
  * E2 (t-2->t, weight 1) AUC is REPORTED against the pure-geometry upper
    bound 0.884 (section 277): E2 hugging the bound = shortcut warning,
    recorded and interpreted, not a stop gate;
  * per-edge AUCs are reported separately (same_target layout: BOTH edges
    point at frame t; E1/E2 build INDEPENDENT targets and share the write
    head trunk).

Hook adaptation vs tools/probe_fw_v1_autopsy_20261202.py (_install_hooks_n3v3,
the p1n3 consecutive-layout probe):
  * h2 R4Det.py imports ``build_same_target_future_write_edges`` INSIDE the
    forward method (function-level ``from me_rssm.future_write import ...``),
    so patching the ``me_rssm.future_write`` module attribute DOES intercept
    (unlike the module-top consecutive import, which needed an R4Det-module
    patch).  The wrapper records the per-frame GT (fw_frames/fw_labels/
    fw_valid) for diagnostics.
  * the fusion calls ``future_write_loss(logits, labels, valid,
    loss_weight=..., class_ids=..., neg_class_balance=...)`` -- the E2 edge
    passes class-balance kwargs.  The n3v3-era wrapper signature dropped
    them; here the wrapper takes **kw and forwards (dropping them would
    TypeError every E2 loss call).
  * edge identity flows from ``target['edge_name']`` ('e1'/'e2', set by
    ``_build_future_write_edges``) via the sample-before-loss holder, same
    threading trick as n3v3.  Edge processing order is e2 (t=0) then e1
    (t=1) in the burn-in loop; per-edge pooling is order-independent.
  * every edge fires sampling+loss even when unavailable (empty/single-class
    targets give zeroed loss, not a skip) -- hooks see both edges per batch.

Known trap honored (§288 backlog item 2 / probe_stateful_audit_20261206.py):
  the fusion stores a differentiable ``_last_kl_per_sample`` on the module
  and the write branch runs under an internal ``torch.enable_grad``, so the
  capture loop MUST run a full loss-sum backward after every forward
  (skipping it retains each batch's activation graph -> GPU OOM), then
  zero_grad + empty_cache.

Usage (run from the SNAPSHOT ROOT -- relative data/ + getcwd()-based config
load; snapshot stays git-read-only):
  OMP_NUM_THREADS<=4 python tools/probe_h2_auc_20261208.py \
    --mode capture --device cuda --ckpt <epoch_N.pth> \
    --out <work_dirs>/h2_auc_ep<N>_capture.pt
  ... --mode analyze --capture <...>.pt --readings-out <...>.json
  ... --mode smoke  (CPU 2-batch hook/dtype/keys gate; CUDA-only feature
      paths use_sa_radarnet/use_backward_projection are disabled in memory
      for CPU, exactly like the autopsy/audit probes; GPU runs never touch
      those flags)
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
E1_GATE = 0.70          # prereg section 5 mechanism gate
E2_GEOM_BOUND = 0.884   # prereg section 5 / section 277 geometry upper bound
E2_NEAR_BOUND = 0.87    # shortcut-warning reporting threshold (bound -0.014)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', required=True,
                   choices=('capture', 'analyze', 'smoke'))
    p.add_argument('--snapshot-root', default=H2_SNAPSHOT_DEFAULT)
    p.add_argument('--device', default='cuda', choices=('cuda', 'cpu'))
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--config', default=None,
                   help='default: <snapshot>/configs/r4det/' + H2_CONFIG_NAME)
    # capture
    p.add_argument('--ckpt', default=None)
    p.add_argument('--out', default=None, help='capture .pt path')
    p.add_argument('--batches', type=int, default=0,
                   help='0 = all val batches, else cap (smoke/GPU single-'
                        'batch smoke)')
    p.add_argument('--batch-size', type=int, default=2)
    p.add_argument('--workers', type=int, default=0)
    p.add_argument('--work-dir', default='/data/lurui/work_dirs/'
                   'fw_interpret_20261208',
                   help='writable scratch (figures_path); NOT the snapshot')
    # analyze
    p.add_argument('--capture', default=None)
    p.add_argument('--readings-out', default=None)
    # smoke
    p.add_argument('--out-dir', default=None,
                   help='smoke: directory for smoke_report.json + scratch')
    return p.parse_args()


# --------------------------------------------------------------------------
# environment / construction (mirrors probe_fw_v1_autopsy_20261202.py)
# --------------------------------------------------------------------------

# HARD CPU-ONLY ENFORCEMENT (pattern from tools/c11_ece_score_dump_20261205.py):
# the snapshot code asserts torch.cuda.is_available() at some module-import
# time (mmdet3d.ops locatt) and guards runtime ops with it, so for --device
# cpu we keep is_available() True during IMPORT + MODEL BUILD (zero driver
# init beyond enumeration) and flip _CPU_MODE right after the checkpoint
# load -- every runtime guard then takes the CPU branch and any UNGUARDED
# .cuda() call raises (fail-fast).  A CPU smoke therefore never allocates
# GPU memory on any device.
_CPU_MODE = [False]


def _is_available():
    return not _CPU_MODE[0]


def _device_count():
    return 0 if _CPU_MODE[0] else 1


def bootstrap(snapshot_root, device):
    """sys.path + legacy switch + heavy imports. Must run BEFORE mmdet3d."""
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
    import me_rssm.future_write as fw_mod  # noqa: E402
    import mmdet3d.models.fusion_layers.rssm_fusion as rf_mod  # noqa: E402
    return dict(np=np, torch=torch, Config=Config,
                MMDataParallel=MMDataParallel, scatter=scatter,
                load_checkpoint=load_checkpoint, compat_cfg=compat_cfg,
                setup_multi_processes=setup_multi_processes,
                build_dataloader=build_dataloader,
                build_dataset=build_dataset, build_model=build_model,
                fw=fw_mod, rf=rf_mod)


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


def get_metas_lists(data, np_):
    """List-over-samples of list-over-frames of meta dicts (see the autopsy
    probe for the handled nestings)."""
    metas = unwrap_dc(data['img_metas'])
    if isinstance(metas, tuple):
        metas = list(metas)
    assert isinstance(metas, list) and len(metas) > 0, 'img_metas not a list'
    metas = [unwrap_dc(m) for m in metas]
    first = metas[0]
    if isinstance(first, dict):
        metas = [metas]
    elif isinstance(first, list) and first and isinstance(first[0], list):
        metas = metas[0]
        metas = [unwrap_dc(m) for m in metas]
        if len(metas) == 1 and isinstance(metas[0], dict):
            metas = [metas]
    for m_list in metas:
        assert isinstance(m_list, list) and len(m_list) >= 2 and \
            isinstance(m_list[0], dict) and 'sample_idx' in m_list[0], \
            'unexpected img_metas structure: %r' % (type(m_list[0]),)
    return metas


LOADER_KEYS = ('samples_per_gpu', 'workers_per_gpu', 'shuffle', 'sampler',
               'batch_sampler', 'pin_memory', 'persistent_workers',
               'prefetch_factor')


def strip_loader_keys(ds_cfg):
    out = dict(ds_cfg)
    for k in LOADER_KEYS:
        out.pop(k, None)
    return out


def set_bn1d_eval(module):
    """BatchNorm1d in train mode requires batch>1; BN2d (write-head path)
    stays in train mode to match training-time features."""
    n = 0
    import torch
    for m in module.modules():
        if isinstance(m, torch.nn.BatchNorm1d) and m.training:
            m.eval()
            n += 1
    if n:
        print(f'[probe] {n} BatchNorm1d modules set to eval '
              '(batch-1 safety; BN2d left in train mode)', flush=True)


def set_all_bn_eval(module):
    import torch
    n = 0
    for m in module.modules():
        if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d,
                          torch.nn.BatchNorm3d)) and m.training:
            m.eval()
            n += 1
    print(f'[probe] FALLBACK: {n} BN modules switched to eval after '
          'singleton-batch failure', flush=True)
    return n


def bn_state(model_module, torch):
    return {k: v.detach().clone()
            for k, v in model_module.state_dict().items()
            if ('running_mean' in k or 'running_var' in k
                or 'num_batches_tracked' in k)}


def restore_bn_state(model_module, saved):
    import torch
    with torch.no_grad():
        for k, v in saved.items():
            key = k[len('module.'):] if k.startswith('module.') else k
            if key in dict(model_module.named_buffers()):
                dict(model_module.named_buffers())[key].copy_(v)


_WORK_DIR = ['/data/lurui/work_dirs/fw_interpret_20261208']


def args_work_dir():
    return _WORK_DIR[0]


def load_config(M, args):
    cfg_path = args.config or os.path.join(
        args.snapshot_root, 'configs/r4det', H2_CONFIG_NAME)
    cfg = M['compat_cfg'](M['Config'].fromfile(cfg_path))
    fw_cfg = cfg.model.temporal_fusion.get('future_write', None)
    layout = str((fw_cfg or {}).get('edge_layout', 'consecutive'))
    if layout != 'same_target':
        raise SystemExit(
            f'refusing to run: config {cfg_path} edge_layout={layout!r} '
            '(this probe hooks the same_target builder only)')
    return cfg, cfg_path


def build_model(M, cfg, ckpt, device):
    cfg.model.pretrained = None
    os.makedirs(os.path.join(args_work_dir(), 'figures_path'), exist_ok=True)
    cfg.model.meta_info = dict(
        figures_path=os.path.join(args_work_dir(), 'figures_path'),
        project_name='TJ4D_fw_h2_auc_probe')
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
    set_bn1d_eval(core)
    return model


def build_val_dataset(M, cfg, batch_size, workers):
    ds_cfg = strip_loader_keys(cfg.data.val)
    ds_cfg['pipeline'] = list(ds_cfg.get('pipeline') or [])
    ds_cfg['test_mode'] = False  # GT needed for the training-mode forward
    reset_seed(0, M['torch'], M['np'])
    dataset = M['build_dataset'](ds_cfg)
    loader = M['build_dataloader'](
        dataset, samples_per_gpu=batch_size, workers_per_gpu=workers,
        dist=False, shuffle=False, drop_last=True)
    return dataset, loader


# --------------------------------------------------------------------------
# capture (h2 hooks)
# --------------------------------------------------------------------------

class CaptureState:
    def __init__(self):
        self.cur = None
        self.enabled = True


def _install_hooks_h2(M, module, state, fusion):
    """h2 same_target hooks (see module docstring for the n3v3 deltas).

    Patches:
      * ``me_rssm.future_write.build_same_target_future_write_edges`` --
        intercepted because R4Det.py imports it function-level at call time;
        records the per-frame source GT (fw_frames/fw_labels/fw_valid).
      * ``rssm_fusion.sample_object_states`` -- rows + per-call edge meta
        (edge_name / source_index / centers / labels / sample_ids).
      * ``rssm_fusion.future_write_loss`` -- per-edge logits/labels; forwards
        class_ids/neg_class_balance (E2 class balance) untouched.
      * ``fusion.pop_pending_future_write`` -- end-of-pass marker that
        finalizes edge_meta/edge_order.
    """
    rf = M['rf']
    fw = M['fw']
    orig_build = fw.build_same_target_future_write_edges
    orig_sample = rf.sample_object_states
    orig_loss = rf.future_write_loss
    orig_pop = fusion.pop_pending_future_write
    orig_combine = rf.combine_future_write_edges
    # sample runs before loss within one edge; edges run sequentially, so a
    # single name holder threads the edge identity to the loss hook.
    holder = dict(edge=None)

    def build_wrapper(frame_boxes, frame_labels, frame_valid, frame_points,
                      point_cloud_range, device, e1_weight=2.0,
                      e2_weight=1.0, **kw):
        edges = orig_build(frame_boxes, frame_labels, frame_valid,
                           frame_points, point_cloud_range, device,
                           e1_weight=e1_weight, e2_weight=e2_weight, **kw)
        rec = state.cur
        if rec is not None and state.enabled:
            np_ = M['np']
            rec.setdefault('fw_frames', []).append([
                [(b.tensor.detach().cpu().numpy() if hasattr(b, 'tensor')
                  else np_.asarray(b.detach().cpu())) for b in fr]
                for fr in frame_boxes])
            rec.setdefault('fw_labels', []).append([
                [np_.asarray(l.detach().cpu()) for l in fl]
                for fl in frame_labels])
            rec.setdefault('fw_valid', []).append([
                [bool(v) for v in fv] for fv in frame_valid])
        return edges

    def sample_wrapper(h, z, target, point_cloud_range, context_radius=1):
        rows, valid = orig_sample(h, z, target, point_cloud_range,
                                  context_radius)
        rec = state.cur
        if rec is not None and state.enabled:
            name = str(target.get('edge_name', 'UNNAMED'))
            holder['edge'] = name
            rec.setdefault('rows', []).append(
                rows.detach().float().cpu().numpy())
            rec.setdefault('rows_edge', []).append(name)
            rec.setdefault('centers_hook', []).append(
                target['centers'].detach().float().cpu().numpy())
            rec.setdefault('_edge_meta_acc', []).append(dict(
                name=name,
                source_index=int(target.get('source_index', 0)),
                edge_weight=float(target.get('edge_weight', 1.0)),
                centers=target['centers'].detach().float().cpu().numpy(),
                labels=target['labels'].reshape(-1).detach().float()
                .cpu().numpy(),
                sample_ids=target['sample_ids'].detach().cpu().numpy()))
        return rows, valid

    def loss_wrapper(logits, labels, valid=None, loss_weight=0.1, **kw):
        # h2 delta vs n3v3: E2 calls carry class_ids / neg_class_balance --
        # forward them or the E2 loss call TypeErrors.
        rec = state.cur
        if rec is not None and state.enabled:
            rec.setdefault('logits', []).append(
                logits.detach().float().cpu().numpy())
            rec.setdefault('logits_edge', []).append(holder.get('edge'))
            rec.setdefault('loss_labels', []).append(
                labels.reshape(-1).detach().float().cpu().numpy())
            rec.setdefault('grad_probe', []).append(dict(
                logits_requires_grad=bool(logits.requires_grad),
                grad_enabled_at_loss=bool(
                    __import__('torch').is_grad_enabled())))
        out = orig_loss(logits, labels, valid, loss_weight=loss_weight,
                        **kw)
        if rec is not None and state.enabled and rec.get('grad_probe'):
            # future_write_loss returns (loss, stats)
            loss_t = out[0] if isinstance(out, tuple) else out
            rec['grad_probe'][-1]['loss_requires_grad'] = bool(
                loss_t.requires_grad) if torch_is_tensor(loss_t) else None
        return out

    def combine_wrapper(edge_losses, edge_weights, available=None):
        result = orig_combine(edge_losses, edge_weights, available)
        rec = state.cur
        if rec is not None and state.enabled:
            try:
                torch_ = __import__('torch')
                rec.setdefault('combine_probe', []).append(dict(
                    n_edges=len(edge_losses),
                    in_loss_requires_grad=[bool(l.requires_grad)
                                           for l in edge_losses],
                    available=list(available) if available is not None
                    else None,
                    out_type=type(result).__name__,
                    out_requires_grad=bool(
                        torch_.is_tensor(result) and result.requires_grad),
                    grad_enabled=bool(torch_.is_grad_enabled())))
            except Exception:  # probe must never break the capture
                pass
        return result

    def pop_wrapper():
        rec = state.cur
        pre = {}
        try:
            torch_ = __import__('torch')
            pre = dict(
                n_pending=len(fusion.pending_future_write_edges),
                edge_loss_requires_grad={
                    e['name']: bool(e['loss'].requires_grad)
                    for e in fusion.pending_future_write_edges},
                head_param_requires_grad=any(
                    p.requires_grad
                    for p in fusion.future_write_head.parameters()),
                grad_enabled_at_pre_pop=bool(torch_.is_grad_enabled()))
        except Exception:  # probe must never break the capture
            pre = {'probe_error': True}
        result = orig_pop()
        if rec is not None and state.enabled:
            acc = rec.pop('_edge_meta_acc', None)
            if acc:
                rec.setdefault('edge_meta', []).append(acc)
                rec['edge_order'] = [m['name'] for m in acc]
            try:
                torch_ = __import__('torch')
                joint = result[0] if isinstance(result, tuple) else result
                pre['joint_requires_grad'] = bool(
                    torch_.is_tensor(joint) and joint.requires_grad)
                pre['joint_is_none'] = joint is None
                pre['grad_enabled_at_pop'] = bool(torch_.is_grad_enabled())
            except Exception:  # probe must never break the capture
                pass
            rec.setdefault('pop_probe', []).append(pre)
        return result

    fw.build_same_target_future_write_edges = build_wrapper
    rf.sample_object_states = sample_wrapper
    rf.future_write_loss = loss_wrapper
    rf.combine_future_write_edges = combine_wrapper
    fusion.pop_pending_future_write = pop_wrapper

    def undo():
        fw.build_same_target_future_write_edges = orig_build
        rf.sample_object_states = orig_sample
        rf.future_write_loss = orig_loss
        rf.combine_future_write_edges = orig_combine
        fusion.pop_pending_future_write = orig_pop

    return undo


def run_capture(args, M, cfg, ckpt, dataset, loader, out_path, torch):
    state = CaptureState()
    model = build_model(M, cfg, ckpt, args.device)
    module = model.module if hasattr(model, 'module') else model
    # The val/test pipeline carries no gt_masks; disable the ROI mask head's
    # train path in memory only (irrelevant to every reading here).
    roi = getattr(module, 'img_roi_head', None)
    if roi is not None and getattr(roi, 'with_mask', False):
        roi.mask_head = None
        print('[probe] in-memory img_roi_head.mask_head=None '
              '(test-pipeline data has no gt_masks)', flush=True)
    fusion = module.temporal_fusion
    undo = _install_hooks_h2(M, module, state, fusion)
    saved_bn = bn_state(module, torch)
    records = []
    n_done = 0
    n_backward = 0
    meta = dict(bn_train_fallback=False)
    t0 = time.time()
    try:
        for data in loader:
            if args.device == 'cpu':
                data = move_to_cpu(M['scatter'](data, [-1])[0])
            for attempt in (0, 1):
                rec = dict(image_idxs=[], frame_valid=[], rows=[],
                           rows_edge=[], centers_hook=[], logits=[],
                           logits_edge=[], loss_labels=[], edge_meta=[],
                           edge_order=[], fw_frames=[], fw_labels=[],
                           fw_valid=[])
                state.cur = rec
                try:
                    with torch.no_grad():
                        out = model(return_loss=True, **data)
                    break
                except ValueError as exc:
                    state.cur = None
                    if attempt == 0 and 'more than 1 value per channel' \
                            in str(exc):
                        if set_all_bn_eval(module) > 0:
                            meta['bn_train_fallback'] = True
                        continue
                    raise
            # OOM trap (§288): the write branch runs under an internal
            # enable_grad and the fusion stores _last_kl_per_sample WITH
            # graph -- backward the loss sum every batch, then zero_grad.
            total = None
            loss_keys = []
            if isinstance(out, dict):
                for k in sorted(out):
                    if 'loss' in k and torch.is_tensor(out[k]):
                        loss_keys.append(k)
                        v = out[k]
                        total = v if total is None else total + v
            if total is not None and total.requires_grad:
                total.backward()
                module.zero_grad(set_to_none=True)
                n_backward += 1
            else:
                meta.setdefault('backward_skipped', []).append(dict(
                    batch=n_done, loss_keys=loss_keys,
                    total_is_none=total is None,
                    total_requires_grad=bool(total is not None and
                                             total.requires_grad),
                    per_key_requires_grad={
                        k: bool(out[k].requires_grad) for k in loss_keys}))
            del out, total
            if args.device == 'cuda':
                torch.cuda.empty_cache()
            metas = get_metas_lists(data, M['np'])
            for m_list in metas:
                rec['image_idxs'].append(
                    [int(m['sample_idx']) for m in m_list])
                rec['frame_valid'].append(
                    [bool(m.get('is_prev_frame_valid', True))
                     for m in m_list])
            records.append(rec)
            state.cur = None
            restore_bn_state(module, saved_bn)
            n_done += 1
            if n_done % 20 == 0:
                print(f'[probe] batch {n_done} '
                      f'({time.time()-t0:.0f}s)', flush=True)
            if args.batches and n_done >= args.batches:
                break
    finally:
        state.cur = None
        undo()
        restore_bn_state(module, saved_bn)

    payload = dict(
        schema='fw_h2_auc_capture_v1',
        ckpt=os.path.abspath(ckpt),
        device=args.device, n_batches=n_done,
        batch_size=args.batch_size, n_backward=n_backward,
        config=os.path.abspath(args.config or ''),
        edge_layout='same_target',
        captured_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        bn_train_fallback=meta['bn_train_fallback'],
        backward_skipped=meta.get('backward_skipped', []),
        records=records,
    )
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    torch.save(payload, out_path)
    n_cand = sum(len(c) for r in records for c in r['logits'])
    n_rows = sum(len(c) for r in records for c in r['rows'])
    print(f'[probe] saved {out_path}: {n_done} batches, '
          f'{n_cand} head candidates, {n_rows} sampled rows, '
          f'{n_backward} backwards, {time.time()-t0:.0f}s', flush=True)
    return payload


# --------------------------------------------------------------------------
# analyze (per-edge existence AUC; prereg section 5)
# --------------------------------------------------------------------------

def torch_is_tensor(x):
    return bool(__import__('torch').is_tensor(x))


def auc_score(y, s):
    from sklearn.metrics import roc_auc_score
    import numpy as np
    y = np.asarray(y)
    s = np.asarray(s)
    if len(y) == 0 or y.min() == y.max():
        return None
    return float(roc_auc_score(y, s))


def analyze_edge_auc(payload, out_path):
    np_ = __import__('numpy')
    per_edge_acc = {}
    n_records = 0
    dropped_records = []
    align_checked = 0
    align_mismatch = 0
    dtypes = set()
    for bi, rec in enumerate(payload['records']):
        calls = rec.get('logits') or []
        tags = list(rec.get('logits_edge') or [])
        labels_arrs = rec.get('loss_labels') or []
        if not calls:
            continue
        n_records += 1
        if not (len(calls) == len(tags) == len(labels_arrs)):
            dropped_records.append(dict(
                batch=bi, reason=f'call/tag/label count mismatch: '
                f'{len(calls)}/{len(tags)}/{len(labels_arrs)}'))
            continue
        metas = rec.get('edge_meta') or []
        meta_by_name = {}
        if metas:
            for m in metas[-1]:  # last successful attempt
                meta_by_name[m['name']] = m
        ok = True
        for ci, name in enumerate(tags):
            lg = calls[ci]
            lb = labels_arrs[ci]
            if len(lg) != len(lb):
                dropped_records.append(dict(
                    batch=bi, edge=name,
                    reason=f'logit/label len mismatch {len(lg)}/{len(lb)}'))
                ok = False
                continue
            m = meta_by_name.get(name)
            if m is not None:
                if len(lg) != len(m['sample_ids']):
                    align_mismatch += 1
                else:
                    align_checked += 1
            dtypes.add(str(lg.dtype))
            dtypes.add(str(lb.dtype))
            bucket = per_edge_acc.setdefault(
                name, dict(logits=[], labels=[]))
            if len(lg):
                bucket['logits'].append(lg)
                bucket['labels'].append(lb)
        if not ok:
            continue
    per_edge = {}
    for name in sorted(per_edge_acc):
        lg = np_.concatenate(per_edge_acc[name]['logits'], 0)
        lb = np_.concatenate(per_edge_acc[name]['labels'], 0)
        entry = dict(
            n=int(len(lb)), n_pos=int(lb.sum()), n_neg=int((1 - lb).sum()),
            auc=auc_score(lb, lg))
        if name == 'e1':
            entry['gate_pass'] = (entry['auc'] is not None
                                  and entry['auc'] >= E1_GATE)
        if name == 'e2':
            entry['geom_bound'] = E2_GEOM_BOUND
            entry['delta_vs_bound'] = (None if entry['auc'] is None
                                       else entry['auc'] - E2_GEOM_BOUND)
            entry['near_bound_shortcut_warning'] = (
                entry['auc'] is not None and entry['auc'] >= E2_NEAR_BOUND)
        per_edge[name] = entry
    # pooled (both edges)
    pooled_auc = None
    n_pooled = 0
    if per_edge_acc:
        all_lg = [a for v in per_edge_acc.values() for a in v['logits']]
        all_lb = [a for v in per_edge_acc.values() for a in v['labels']]
        if all_lg:
            lg = np_.concatenate(all_lg, 0)
            lb = np_.concatenate(all_lb, 0)
            n_pooled = int(len(lb))
            pooled_auc = auc_score(lb, lg)
    unexpected = sorted(set(per_edge) - {'e1', 'e2'})
    reading = dict(
        schema='fw_h2_auc_readings_v1', probe='h2 same_target edge AUC',
        ckpt=payload.get('ckpt'), config=payload.get('config'),
        device=payload.get('device'), n_batches=payload.get('n_batches'),
        n_backward=payload.get('n_backward'),
        bn_train_fallback=payload.get('bn_train_fallback'),
        captured_at=payload.get('captured_at'),
        e1_gate=E1_GATE, e2_geom_bound=E2_GEOM_BOUND,
        per_edge=per_edge, pooled_auc=pooled_auc, n_pooled=n_pooled,
        n_records=n_records, dropped_records=dropped_records,
        meta_alignment_checked=align_checked,
        meta_alignment_mismatch=align_mismatch,
        dtypes=sorted(dtypes), unexpected_edge_names=unexpected,
        note='scale-invariant readings only; logits source = '
             'rssm_fusion.future_write_loss hook (pre-valid-mask rows; '
             'builder already filtered valid rows); edge identity from '
             "target['edge_name'] via sample-before-loss holder; per-edge "
             'AUC is the prereg section 5 reading (E1 gate 0.70, E2 vs '
             'geometry bound 0.884)',
    )
    with open(out_path, 'w') as fh:
        json.dump(reading, fh, indent=2, sort_keys=True)
    print('[h2-AUC]', json.dumps(dict(
        per_edge={k: v['auc'] for k, v in per_edge.items()},
        pooled=pooled_auc, dtypes=sorted(dtypes),
        unexpected=unexpected)), flush=True)
    return reading


# --------------------------------------------------------------------------
# smoke (CPU 2-batch hook/dtype/keys gate)
# --------------------------------------------------------------------------

def run_smoke(args, M, cfg, torch, np_):
    out_dir = args.out_dir or os.path.join(args_work_dir(), 'smoke_h2')
    os.makedirs(out_dir, exist_ok=True)
    if not args.ckpt or not os.path.exists(args.ckpt):
        raise SystemExit(f'smoke checkpoint missing: {args.ckpt}')
    if args.device != 'cpu':
        raise SystemExit('smoke is CPU-only (GPU single-batch smoke is run '
                         'by the pipeline via --mode capture --batches 1)')
    cfg = cfg.copy()
    # CUDA-only kernels (DFA3D backward projection / sa_radarnet voxel
    # painting) raise on CPU; disable in memory -- captured paths (target
    # build, write head, hooks, analysis) are identical; GPU captures do
    # NOT apply this.
    cfg.model.use_sa_radarnet = False
    cfg.model.use_backward_projection = False
    print('[smoke] CPU mode: use_sa_radarnet/use_backward_projection '
          'disabled in memory (CUDA-only kernels)', flush=True)
    reset_seed(args.seed, torch, np_)
    smoke_bs = args.batch_size or 2
    n_batches = args.batches or 2
    args.batches = n_batches
    val_ds, val_loader = build_val_dataset(M, cfg, smoke_bs, workers=0)
    cap_pt = os.path.join(out_dir, 'smoke_h2_capture.pt')
    run_capture(args, M, cfg, args.ckpt, val_ds, val_loader, cap_pt, torch)
    payload = torch.load(cap_pt, map_location='cpu')
    readings = analyze_edge_auc(
        payload, os.path.join(out_dir, 'smoke_h2_readings.json'))

    report = dict(
        started=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        device='cpu', batches=n_batches, batch_size=smoke_bs,
        ckpt=os.path.abspath(args.ckpt), checks={})
    per_edge = readings['per_edge']
    report['checks']['hooks_fired'] = readings['n_records'] > 0
    report['checks']['e1_present'] = 'e1' in per_edge and \
        per_edge['e1']['n'] > 0
    report['checks']['e2_present'] = 'e2' in per_edge and \
        per_edge['e2']['n'] > 0
    report['checks']['rows_captured'] = payload['records'] and \
        any(r['rows'] for r in payload['records'])
    report['checks']['dtype_aligned'] = readings['dtypes'] == \
        ['float32'] and bool(readings['dtypes'])
    # OOM-trap gate (§288): the property that matters is "no activation
    # graph retained across batches".  The per-batch loss-sum backward
    # handles every batch whose loss carries a graph; batches whose joint
    # took the `zero = sum(p.sum()...)*0.0` fallback computed UNDER
    # external no_grad are genuinely graph-free (p.sum() of a grad
    # parameter created under disabled grad mode has requires_grad=False),
    # so a skipped backward there is correct, not a trap violation.
    report['checks']['no_graph_retained'] = \
        payload.get('n_backward', 0) > 0 or all(
            not s.get('total_requires_grad', True)
            for s in payload.get('backward_skipped', []))
    report['n_backward'] = payload.get('n_backward', 0)
    report['checks']['no_unexpected_edges'] = \
        not readings['unexpected_edge_names']
    report['checks']['meta_alignment_ok'] = \
        readings['meta_alignment_mismatch'] == 0 and \
        readings['meta_alignment_checked'] > 0
    report['per_edge_counts'] = {k: dict(n=v['n'], n_pos=v['n_pos'],
                                         n_neg=v['n_neg'],
                                         auc=v['auc'])
                                 for k, v in per_edge.items()}
    report['bn_train_fallback'] = payload.get('bn_train_fallback')
    report['finished'] = time.strftime('%Y-%m-%dT%H:%M:%S%z')
    ok = all(report['checks'].values())
    with open(os.path.join(out_dir, 'smoke_report.json'), 'w') as fh:
        json.dump(report, fh, indent=2, sort_keys=True)
    print(json.dumps(report['checks'], indent=2, sort_keys=True))
    print('SMOKE_OK' if ok else 'SMOKE_FAIL')
    if not ok:
        raise SystemExit(2)


def main():
    args = parse_args()
    _WORK_DIR[0] = args.work_dir
    M = bootstrap(args.snapshot_root, args.device)
    torch = M['torch']
    np_ = M['np']
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    cfg, cfg_path = load_config(M, args)
    args.config = cfg_path

    if args.mode == 'smoke':
        run_smoke(args, M, cfg, torch, np_)
        return

    if args.mode == 'capture':
        if not args.ckpt or not os.path.exists(args.ckpt):
            raise SystemExit(f'checkpoint missing: {args.ckpt}')
        if not args.out:
            raise SystemExit('--out required with --mode capture')
        cfgc = cfg
        if args.device == 'cpu':
            cfgc = cfg.copy()
            cfgc.model.use_sa_radarnet = False
            cfgc.model.use_backward_projection = False
            print('[probe] CPU mode: CUDA-only feature paths disabled '
                  'in memory', flush=True)
        dataset, loader = build_val_dataset(M, cfgc, args.batch_size,
                                            workers=args.workers)
        run_capture(args, M, cfgc, args.ckpt, dataset, loader, args.out,
                    torch)
        return

    # analyze
    if not args.capture:
        raise SystemExit('--capture required with --mode analyze')
    payload = torch.load(args.capture, map_location='cpu')
    out = args.readings_out or (os.path.splitext(args.capture)[0] +
                                '_readings.json')
    analyze_edge_auc(payload, out)


if __name__ == '__main__':
    main()
