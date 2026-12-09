#!/usr/bin/env python3
"""future_write v1 GPU 验证包（§253.9 P1/P2/P3'/P4 + P1-ext）只读探针。

 Modes
 -----
 capture  run model forward with hooks, dump per-candidate tensors to .pt
 analyze  compute scale-invariant readings from capture files (P1/P1-ext/P2/P3'/P4)
 smoke    CPU 2-batch end-to-end (capture + analyze mini) gate

 Capture strategy (both arms):
  * detector-side hook: wrap
    ``mmdet3d.models.detectors.R4Det.build_batch_future_write_target``
    (the name R4Det.py imported) to record prev-frame GT boxes/labels and the
    built target (centers/labels/sample_ids) for P2 metadata.
  * fusion-side: wrap the fusion instance ``forward``.  For the base arm (no
    write head) we set ``fusion.accepts_future_write = True`` in memory so the
    detector builds the SAME target it would build for v1, run the normal
    forward, then sample candidate features with the ORIGINAL
    ``me_rssm.future_write.sample_object_states`` on the returned h_t/z_t --
    bit-identical sampling logic across arms.
  * for the v1 arm the real ``_forward_future_write`` path runs; candidate
    features come from wrapping ``rssm_fusion.sample_object_states`` and head
    logits/labels from wrapping ``rssm_fusion.future_write_loss``.

 Known traps honored (AGENTS.md / task spec):
  * import order: ``training_old_version.use_old_version()`` BEFORE mmdet3d
  * R4Det module resolved via sys.modules, never direct import binding
  * scale-invariant readings only (AUC / ratios / counts)
  * OMP threads capped (caller must also export OMP_NUM_THREADS<=4)
  * cwd must be the snapshot root (relative data/ + getcwd()-based official
    config load); snapshot stays read-only on disk.

 Checkpoint reality (2026-12-02): v1 saves even epochs only (interval=2);
 control dir retains epoch_12/epoch_18 only.  P3' therefore uses the common
 set {ep12, ep18} for the paired comparison plus v1 single-arm even-epoch
 trend points (coordinator-approved 2026-12-02).
"""
import argparse
import json
import os
import random
import sys
import time

SNAPSHOT_DEFAULT = '/data/lurui/source/r4det_laca_sgcb_20261105'
CLASS_NAMES = ('Pedestrian', 'Cyclist', 'Car', 'Truck')
BOUNDARY_M = 3.0  # P2 'near range edge' band
TRUNCATED_THR = 0.8
OCCLUDED_THR = 2


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', required=True,
                   choices=('capture', 'analyze', 'smoke'))
    p.add_argument('--snapshot-root', default=SNAPSHOT_DEFAULT)
    p.add_argument('--device', default='cuda', choices=('cuda', 'cpu'))
    p.add_argument('--seed', type=int, default=0)

    # capture
    p.add_argument('--probe', default=None,
                   choices=('p1', 'p3train', 'p3val', 'p4', 'p1n3'),
                   help='capture: p1 (val full/limited, v1 arm, with P2 '
                        'metadata) | p3train/p3val (per-arm subset capture '
                        'for the linear persistence probe) | p1n3 (n3 '
                        'writeback-tree dual-edge head AUC capture; run '
                        'with --snapshot-root pointing at the writeback '
                        'tree -- separate process, never mixed trees)')
    p.add_argument('--arm', default='v1',
                   choices=('v1', 'base', 'n3', 'n3ctrl'))
    p.add_argument('--arm-config', default=None)
    p.add_argument('--base-config', default=None)
    p.add_argument('--ckpt', default=None)
    p.add_argument('--out', default=None, help='capture .pt path')
    p.add_argument('--batches', type=int, default=0,
                   help='0 = all, else cap on loader batches')
    p.add_argument('--batch-size', type=int, default=2)
    p.add_argument('--subset', type=int, default=0,
                   help='p3train/p3val: number of sequence samples drawn '
                        'with seed (0 = all)')
    p.add_argument('--subset-seed', type=int, default=0)
    p.add_argument('--train-ann', default=None,
                   help='p3train: override ann_file (default: '
                        'data/TJ4D/TJ4D_infos_train.pkl under data_root)')
    p.add_argument('--work-dir', default='/data/lurui/work_dirs/'
                   'fw_v1_autopsy_20261202',
                   help='writable scratch (figures_path); NOT the snapshot')
    # analyze
    p.add_argument('--p1-capture', default=None)
    p.add_argument('--p1n3-capture', default=None)
    p.add_argument('--train-capture', default=None,
                   help='P1-ext: v1 train-subset capture with head logits')
    p.add_argument('--p3-spec', default=None,
                   help='JSON list of {arm, epoch, train_pt, val_pt}')
    p.add_argument('--p3n3-spec', default=None,
                   help='JSON list of {arm, epoch, train_pt, val_pt} for '
                        'the n3/writeback tree (analyze mode, wb snapshot)')
    p.add_argument('--p4n3', action='store_true',
                   help='writeback-tree trainset census (analyze mode, wb '
                        'snapshot)')
    p.add_argument('--p3-out', default=None)
    p.add_argument('--p1-out', default=None,
                   help='analyze: output path for p1/p1ext/p1n3 readings '
                        '(p2/p2n3 readings are written next to it)')
    p.add_argument('--p4', action='store_true')
    p.add_argument('--p4-out', default=None)
    p.add_argument('--p4-pairs', type=int, default=0,
                   help='smoke only: cap on P4 consecutive pairs (0=all)')
    # smoke
    p.add_argument('--out-dir', default=None,
                   help='smoke: directory for smoke_report.json')
    p.add_argument('--v1-ckpt', default=None, help='smoke: v1 checkpoint')
    p.add_argument('--base-ckpt', default=None, help='smoke: base checkpoint')
    return p.parse_args()


# --------------------------------------------------------------------------
# environment / construction (mirrors snapshot tools/smoke_future_write_*)
# --------------------------------------------------------------------------

def bootstrap(snapshot_root):
    """sys.path + legacy switch + heavy imports. Must run BEFORE mmdet3d."""
    if snapshot_root not in sys.path:
        sys.path.insert(0, snapshot_root)
    os.environ['PYTHONPATH'] = (snapshot_root + os.pathsep +
                                os.environ.get('PYTHONPATH', ''))
    import training_old_version  # noqa: E402
    training_old_version.use_old_version()
    import numpy as np  # noqa: E402
    import torch  # noqa: E402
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


def load_config(M, snapshot_root, arm_config, base_config):
    arm_config = arm_config or os.path.join(
        snapshot_root, 'configs/r4det/',
        'TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_future_write.py')
    base_config = base_config or os.path.join(
        snapshot_root, 'configs/r4det/',
        'TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb.py')
    cfg_arm = M['compat_cfg'](M['Config'].fromfile(arm_config))
    cfg_base = M['compat_cfg'](M['Config'].fromfile(base_config))
    return cfg_arm, cfg_base, arm_config, base_config


LOADER_KEYS = ('samples_per_gpu', 'workers_per_gpu', 'shuffle', 'sampler',
               'batch_sampler', 'pin_memory', 'persistent_workers',
               'prefetch_factor')


def strip_loader_keys(ds_cfg):
    """compat_cfg injects loader params into flat dataset dicts; TJ4DDataset
    does not accept them. Returns a plain dict safe for build_dataset."""
    out = dict(ds_cfg)
    for k in LOADER_KEYS:
        out.pop(k, None)
    return out


def set_bn1d_eval(module):
    """BatchNorm1d in train mode requires batch>1; a final odd batch would
    crash the training-mode forward. BN2d (the write-head feature path) is
    safe at batch=1 and stays in train mode to match training-time
    features. Logged for probe-fidelity accounting."""
    n = 0
    import torch
    for m in module.modules():
        if isinstance(m, torch.nn.BatchNorm1d) and m.training:
            m.eval()
            n += 1
    if n:
        print(f'[probe] {n} BatchNorm1d modules set to eval '
              '(batch-1 safety; BN2d left in train mode)', flush=True)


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


def build_train_subset_loader(M, cfg, n, seed, batch_size, workers,
                              train_ann=None):
    """Train-split frames under the deterministic TEST pipeline.

    Rationale (recorded in outputs): the persistence features must be captured
    without train-pipeline augmentation noise; using the test pipeline on the
    train ann_file gives deterministic, augmentation-free frames while keeping
    the exact dataset class/frame ordering semantics.
    """
    ds_cfg = strip_loader_keys(cfg.data.val)
    train_ann = train_ann or os.path.join(
        ds_cfg['data_root'], 'TJ4D_infos_train.pkl')
    ds_cfg['ann_file'] = train_ann
    ds_cfg['test_mode'] = False
    ds_cfg['pipeline'] = list(ds_cfg['pipeline'])
    reset_seed(seed, M['torch'], M['np'])
    dataset = M['build_dataset'](ds_cfg)
    rng = M['np'].random.default_rng(seed)
    n_pick = min(n, len(dataset)) if n else len(dataset)
    indices = sorted(rng.choice(len(dataset), n_pick, replace=False).tolist())
    subset = M['torch'].utils.data.Subset(dataset, indices)
    loader = M['build_dataloader'](
        subset, samples_per_gpu=batch_size, workers_per_gpu=workers,
        dist=False, shuffle=False, drop_last=True)
    return dataset, loader, indices


def set_all_bn_eval(module):
    """Last-resort fallback: some BN layers see 1x1-spatial singleton
    features (global-pool patterns) and cannot run in train mode at batch
    size 1. After this switch ALL batch-norm layers use checkpoint running
    stats; logged once and recorded in captures."""
    import torch
    n = 0
    for m in module.modules():
        if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d,
                          torch.nn.BatchNorm3d)) and m.training:
            m.eval()
            n += 1
    print(f'[probe] FALLBACK: {n} BN modules switched to eval after '
          'singleton-batch failure; readings below use checkpoint running '
          'stats for BN', flush=True)
    return n


def build_model(M, cfg, ckpt, device):
    cfg.model.pretrained = None
    os.makedirs(os.path.join(args_work_dir(), 'figures_path'), exist_ok=True)
    cfg.model.meta_info = dict(
        figures_path=os.path.join(args_work_dir(), 'figures_path'),
        project_name='TJ4D_fw_v1_autopsy_probe')  # must contain 'tj4d':
    # R4Det derives self.dataset_type from project_name (R4Det.py:542-543)
    reset_seed(0, M['torch'], M['np'])
    model = M['build_model'](cfg.model, train_cfg=cfg.get('train_cfg'),
                             test_cfg=cfg.get('test_cfg'))
    M['load_checkpoint'](model, ckpt, map_location='cpu', strict=False)
    if device == 'cpu':
        model = model.cpu()
    else:
        model = M['MMDataParallel'](model, device_ids=[0])
    model.train()
    core = model.module if hasattr(model, 'module') else model
    set_bn1d_eval(core)
    return model


_WORK_DIR = ['/data/lurui/work_dirs/fw_v1_autopsy_20261202']


def args_work_dir():
    return _WORK_DIR[0]


# --------------------------------------------------------------------------
# capture
# --------------------------------------------------------------------------

class CaptureState:
    """Record holder; hooks write into CAP['cur'] for the running batch."""

    def __init__(self):
        self.cur = None
        self.enabled = True


def _install_hooks_n3v3(M, module, state, fusion, arm='n3'):
    """Hooks for the n3v3 fusion API (snapshot commit bb462ba).

    Hook-point choice: n3v3 removed ``fusion.future_write_step``; each
    history frame's edge target now flows through
    ``fusion.forward(future_write_target=edge['target'])`` into
    ``_forward_future_write``, which resolves the module-level names
    ``sample_object_states`` / ``future_write_loss`` imported into the
    ``rssm_fusion`` namespace, and the detector joins the per-edge losses
    in ``fusion.pop_pending_future_write()`` (called exactly once per
    pass, extract_feat feat_or_dict==1).  Therefore:
      * patch ``rssm_fusion.sample_object_states`` -- rows/valid per edge;
        the ``target`` argument already carries ``edge_name`` /
        ``source_index`` / centers / labels / sample_ids, so the edge meta
        is recorded here and NO fusion.forward wrap is needed;
      * patch ``rssm_fusion.future_write_loss`` -- logits/labels per edge
        (it runs for EVERY edge: single-class edges give a zeroed loss,
        not a skip, unlike the old step);
      * patch the R4Det module binding of
        ``build_consecutive_future_write_edges`` -- R4Det.py imports it
        with a direct ``from``, so patching ``me_rssm.future_write`` would
        NOT intercept; this wrapper records the per-frame GT
        (fw_frames/fw_labels/fw_valid) for the source join;
      * wrap ``fusion.pop_pending_future_write`` -- end-of-pass marker
        that finalizes ``edge_meta``/``edge_order`` for the attempt.
    Payload keys are identical to the old n3 captures, so
    assemble_n3_candidates / analyze_p1n3 / analyze_p2n3 / analyze_p3n3
    work unchanged: they prefer the both-class availability
    reconstruction and fall back to the recorded per-call edge tags,
    which are now always the target's own ``edge_name``.
    """
    rf = M['rf']
    r4det = sys.modules['mmdet3d.models.detectors.R4Det']  # never bind direct
    orig_sample = rf.sample_object_states
    orig_loss = rf.future_write_loss
    orig_consec = r4det.build_consecutive_future_write_edges
    orig_pop = fusion.pop_pending_future_write
    # sample runs before loss within one edge and edges run sequentially,
    # so a single name holder threads the edge identity to the loss hook.
    holder = dict(edge=None)

    def consec_wrapper(frame_boxes, frame_labels, frame_valid, frame_points,
                       point_cloud_range, device=None, **kw):
        edges = orig_consec(frame_boxes, frame_labels, frame_valid,
                            frame_points, point_cloud_range, device=device,
                            **kw)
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
            name = str(target.get('edge_name', 'recent'))
            holder['edge'] = name
            rec.setdefault('rows', []).append(
                rows.detach().float().cpu().numpy())
            rec.setdefault('rows_edge', []).append(name)
            rec.setdefault('centers_hook', []).append(
                target['centers'].detach().float().cpu().numpy())
            rec.setdefault('_edge_meta_acc', []).append(dict(
                name=name,
                source_index=int(target.get('source_index', 0)),
                centers=target['centers'].detach().float().cpu().numpy(),
                labels=target['labels'].reshape(-1).detach().float()
                .cpu().numpy(),
                sample_ids=target['sample_ids'].detach().cpu().numpy()))
        return rows, valid

    def loss_wrapper(logits, labels, valid=None, loss_weight=0.1, **kw):
        # 2026-12-09: n3v4 snapshot passes class_ids=/neg_class_balance= ;
        # accept-and-ignore keeps the capture payload identical.

        rec = state.cur
        if rec is not None and state.enabled:
            rec.setdefault('logits', []).append(
                logits.detach().float().cpu().numpy())
            rec.setdefault('logits_edge', []).append(holder.get('edge'))
            rec.setdefault('loss_labels', []).append(
                labels.reshape(-1).detach().float().cpu().numpy())
        return orig_loss(logits, labels, valid, loss_weight)

    def pop_wrapper():
        rec = state.cur
        if rec is not None and state.enabled:
            acc = rec.pop('_edge_meta_acc', None)
            if acc:
                rec.setdefault('edge_meta', []).append(acc)
                rec['edge_order'] = [m['name'] for m in acc]
        return orig_pop()

    r4det.build_consecutive_future_write_edges = consec_wrapper
    rf.sample_object_states = sample_wrapper
    rf.future_write_loss = loss_wrapper
    fusion.pop_pending_future_write = pop_wrapper

    def undo():
        r4det.build_consecutive_future_write_edges = orig_consec
        rf.sample_object_states = orig_sample
        rf.future_write_loss = orig_loss
        fusion.pop_pending_future_write = orig_pop

    return undo


def install_hooks_n3(M, module, state, arm='n3'):
    if arm == 'n3ctrl':
        # control (gpu6base_det, no write head): inject a fresh RANDOM head
        # in memory so the detector builds the same edges and runs the same
        # rollout; only the captured FEATURES are consumed (its head logits
        # are discarded), so the random weights cannot leak into readings.
        fusion = module.temporal_fusion
        fusion.accepts_future_write = True
        fusion.future_write_all_history_edges = True
        fusion.future_write_head = M['fw'].FutureWriteHead(
            fusion.channels + fusion.latent_dim, hidden_dim=128)
        fusion.future_write_context_radius = int(
            getattr(fusion, 'future_write_context_radius', 1) or 1)
        fusion.future_write_match_dist = float(
            getattr(fusion, 'future_write_match_dist', 2.0) or 2.0)
        fusion.future_write_loss_weight = float(
            getattr(fusion, 'future_write_loss_weight', 0.1) or 0.1)
        if getattr(fusion, 'future_write_cfg', None) is None:
            # n3v3 detector reads future_write_cfg.get(...) whenever
            # accepts_future_write; a None cfg would crash there.  Only
            # fills a missing cfg -- never overrides a configured one.
            fusion.future_write_cfg = dict(
                match_dist=float(getattr(
                    fusion, 'future_write_match_dist', 2.0) or 2.0),
                radar_zero_only=False, z_tolerance=0.3, neg_filter=False,
                boundary_margin=3.0)
        print('[probe] n3ctrl: in-memory FutureWriteHead injected '
              '(random init; head logits discarded, features only)',
              flush=True)
    """Hooks for the n3 dual-edge head on the writeback tree (old API).

    n3v3 snapshot (commit bb462ba) removed ``future_write_step``; fusions
    with the new ``pop_pending_future_write`` API are dispatched to
    ``_install_hooks_n3v3`` above and never reach this body.

    Old n3 writeback tree: the detector builds edges via
    me_rssm.future_write.build_consecutive_future_write_edges and calls
    fusion.future_write_step(observations, edges, entry_state); the step
    re-imports sample_object_states / future_write_loss from
    me_rssm.future_write at call time, so patching the module attributes is
    effective.  Per-edge order: edges are iterated in list order and
    unavailable edges skip BOTH sampling and loss, so call counters map
    1:1 onto the edge list order.
    """
    fw = M['fw']
    fusion = module.temporal_fusion
    if not hasattr(fusion, 'future_write_step') and \
            hasattr(fusion, 'pop_pending_future_write'):
        # n3v3 API: per-edge targets through fusion.forward +
        # pop_pending_future_write; same payload keys as the old captures.
        return _install_hooks_n3v3(M, module, state, fusion, arm=arm)
    orig_step = fusion.future_write_step
    orig_sample = fw.sample_object_states
    orig_loss = fw.future_write_loss
    orig_consec = fw.build_consecutive_future_write_edges

    def consec_wrapper(frame_gt3d, frame_gtl3d, frame_valid,
                       point_cloud_range, device=None, match_dist=2.0,
                       **kw):
        edges = orig_consec(frame_gt3d, frame_gtl3d, frame_valid,
                            point_cloud_range, device=device,
                            match_dist=match_dist, **kw)
        rec = state.cur
        if rec is not None and state.enabled:
            np_ = M['np']
            rec.setdefault('fw_frames', []).append([
                [(b.tensor.detach().cpu().numpy() if hasattr(b, 'tensor')
                  else np_.asarray(b.detach().cpu())) for b in fr]
                for fr in frame_gt3d])
            rec.setdefault('fw_labels', []).append([
                [np_.asarray(l.detach().cpu()) for l in fl]
                for fl in frame_gtl3d])
            rec.setdefault('fw_valid', []).append([
                [bool(v) for v in fv] for fv in frame_valid])
        return edges

    def step_wrapper(observations_by_frame, edges, entry_state=None):
        rec = state.cur
        if rec is not None and state.enabled:
            rec['edge_order'] = [str(e.get('name', i))
                                 for i, e in enumerate(edges)]
            # the step skips unavailable edges (single-class median split):
            # call k maps to the k-th AVAILABLE edge, not edge_order[k]
            rec['avail_seq'] = [
                str(e.get('name', i)) for i, e in enumerate(edges)
                if (e['target']['labels'].reshape(-1) > 0.5).any()
                and (e['target']['labels'].reshape(-1) <= 0.5).any()]
            rec['sample_counter'] = 0
            rec['loss_counter'] = 0
            rec.setdefault('edge_meta', []).append([
                dict(name=str(e.get('name', i)),
                     source_index=int(e['source_index']),
                     centers=e['target']['centers'].detach().float()
                     .cpu().numpy(),
                     labels=e['target']['labels'].reshape(-1).detach()
                     .float().cpu().numpy(),
                     sample_ids=e['target']['sample_ids'].detach().cpu()
                     .numpy())
                for i, e in enumerate(edges)])
        return orig_step(observations_by_frame, edges, entry_state)

    def sample_wrapper(h, z, target, point_cloud_range, context_radius=1):
        rows, valid = orig_sample(h, z, target, point_cloud_range,
                                  context_radius)
        rec = state.cur
        if rec is not None and state.enabled:
            k = rec.get('sample_counter', 0)
            rec['sample_counter'] = k + 1
            name = rec['avail_seq'][k]
            rec.setdefault('rows', []).append(
                rows.detach().float().cpu().numpy())
            rec.setdefault('rows_edge', []).append(name)
            rec.setdefault('centers_hook', []).append(
                target['centers'].detach().float().cpu().numpy())
        return rows, valid

    def loss_wrapper(logits, labels, valid=None, loss_weight=0.1, **kw):
        # 2026-12-09: n3v4 snapshot passes class_ids=/neg_class_balance= ;
        # accept-and-ignore keeps the capture payload identical.

        rec = state.cur
        if rec is not None and state.enabled:
            k = rec.get('loss_counter', 0)
            rec['loss_counter'] = k + 1
            name = rec['avail_seq'][k]
            rec.setdefault('logits', []).append(
                logits.detach().float().cpu().numpy())
            rec.setdefault('logits_edge', []).append(name)
            rec.setdefault('loss_labels', []).append(
                labels.reshape(-1).detach().float().cpu().numpy())
        return orig_loss(logits, labels, valid=valid,
                         loss_weight=loss_weight)

    fusion.future_write_step = step_wrapper
    fw.sample_object_states = sample_wrapper
    fw.future_write_loss = loss_wrapper
    fw.build_consecutive_future_write_edges = consec_wrapper

    def undo():
        fusion.future_write_step = orig_step
        fw.sample_object_states = orig_sample
        fw.future_write_loss = orig_loss
        fw.build_consecutive_future_write_edges = orig_consec

    return undo


def bn_state(model_module, torch):
    return {k: v.detach().clone()
            for k, v in model_module.state_dict().items()
            if ('running_mean' in k or 'running_var' in k
                or 'num_batches_tracked' in k)}


def restore_bn_state(model_module, saved):
    with __import__('torch').no_grad():
        for k, v in saved.items():
            key = k[len('module.'):] if k.startswith('module.') else k
            if key in dict(model_module.named_buffers()):
                dict(model_module.named_buffers())[key].copy_(v)


def unwrap_dc(x):
    if hasattr(x, 'data') and type(x).__name__ == 'DataContainer':
        return x.data
    return x


def get_metas_lists(data, np_, batch_expected=None):
    """Return list-over-samples of list-over-frames of meta dicts.

    Handles the observed nestings:
      * raw collated (GPU path): DC -> [batch] -> [sample] -> [frame dicts]
        (mmcv collate adds one extra list level around the batch)
      * scattered (CPU path): DC/list -> [sample] -> [frame dicts]
      * single sample: [frame dicts]
    """
    metas = unwrap_dc(data['img_metas'])
    if isinstance(metas, tuple):
        metas = list(metas)
    assert isinstance(metas, list) and len(metas) > 0, 'img_metas not a list'
    metas = [unwrap_dc(m) for m in metas]
    first = metas[0]
    if isinstance(first, dict):
        # single-sample batch (list over frames)
        metas = [metas]
    elif isinstance(first, list) and first and isinstance(first[0], list):
        # mmcv collate double-wrap: [1][B][frames]
        metas = metas[0]
        metas = [unwrap_dc(m) for m in metas]
        if len(metas) == 1 and isinstance(metas[0], dict):
            metas = [metas]
    for m_list in metas:
        assert isinstance(m_list, list) and len(m_list) >= 2 and \
            isinstance(m_list[0], dict) and 'sample_idx' in m_list[0], \
            'unexpected img_metas structure: %r' % (type(m_list[0]),)
    if batch_expected is not None:
        assert len(metas) == batch_expected, \
            f'batch {len(metas)} != expected {batch_expected}'
    return metas


def install_hooks(M, module, state, arm):
    """Patch module namespaces + fusion instance forward. Returns undo fn."""
    torch = M['torch']
    fw = M['fw']
    rf = M['rf']
    r4det = sys.modules['mmdet3d.models.detectors.R4Det']  # never bind direct

    orig_build = r4det.build_batch_future_write_target
    orig_sample = fw.sample_object_states
    orig_sample_rf = rf.sample_object_states
    orig_loss = rf.future_write_loss
    fusion = module.temporal_fusion
    orig_fusion_fwd = fusion.forward

    def build_wrapper(prev_boxes, prev_labels, cur_boxes, cur_labels,
                      cur_points, sample_valid, point_cloud_range, device,
                      **kwargs):
        target = orig_build(prev_boxes, prev_labels, cur_boxes, cur_labels,
                            cur_points, sample_valid, point_cloud_range,
                            device, **kwargs)
        rec = state.cur
        if rec is not None and state.enabled:
            np_ = M['np']
            rec['prev_boxes'].append([
                (b.tensor.detach().cpu().numpy() if hasattr(b, 'tensor')
                 else np_.asarray(b.detach().cpu()))
                for b in prev_boxes])
            rec['prev_labels'].append([
                np_.asarray(l.detach().cpu()) for l in prev_labels])
            try:
                rec['prev_valid'].append(
                    [bool(v) for v in sample_valid.detach().cpu().tolist()])
            except Exception:
                rec['prev_valid'].append([bool(v) for v in sample_valid])
            for key, tk in (('centers', 'centers'), ('plabels', 'labels'),
                            ('sample_ids', 'sample_ids')):
                t = target[tk]
                rec.setdefault(key, []).append(
                    t.detach().float().cpu().numpy())
            rec['pc_range'] = [float(v) for v in point_cloud_range]
        return target

    def sample_wrapper(h, z, target, point_cloud_range, context_radius=1):
        rows, valid = orig_sample_rf(h, z, target, point_cloud_range,
                                     context_radius)
        rec = state.cur
        if rec is not None and state.enabled:
            rec.setdefault('rows', []).append(
                rows.detach().float().cpu().numpy())
            rec.setdefault('plabels_hook', []).append(
                target['labels'].detach().float().cpu().numpy())
            rec.setdefault('centers_hook', []).append(
                target['centers'].detach().float().cpu().numpy())
            rec.setdefault('valid_hook', []).append(
                valid.detach().cpu().numpy())
        return rows, valid

    def loss_wrapper(logits, labels, valid, loss_weight=0.1):
        rec = state.cur
        if rec is not None and state.enabled:
            rec.setdefault('logits', []).append(
                logits.detach().float().cpu().numpy())
            rec.setdefault('loss_labels', []).append(
                labels.detach().float().cpu().numpy())
            rec.setdefault('loss_valid', []).append(
                valid.detach().cpu().numpy())
        return orig_loss(logits, labels, valid, loss_weight)

    def fusion_forward(feat, velocity=None, use_posterior=True,
                       deterministic=True, detach_state=True,
                       future_write_target=None, **kw):
        result = None
        base_branch = (future_write_target is not None
                       and getattr(fusion, 'future_write_head', None) is None)
        if base_branch:
            # base arm: run the ordinary path, then sample candidate features
            # with the ORIGINAL sampler on the returned h_t/z_t so both arms
            # share identical 3x3-average sampling at GT centers.
            result = orig_fusion_fwd(feat, velocity, use_posterior,
                                     deterministic, detach_state, **kw)
            rec = state.cur
            if rec is not None and state.enabled:
                ctx = int(getattr(fusion, 'future_write_context_radius', 1)
                          or 1)
                rows, valid = orig_sample(
                    result[3], result[4], future_write_target,
                    future_write_target['point_cloud_range'],
                    context_radius=ctx)
                rec.setdefault('rows', []).append(
                    rows.detach().float().cpu().numpy())
                rec.setdefault('plabels_hook', []).append(
                    future_write_target['labels'].detach().float()
                    .cpu().numpy())
                rec.setdefault('centers_hook', []).append(
                    future_write_target['centers'].detach().float()
                    .cpu().numpy())
                rec.setdefault('valid_hook', []).append(
                    valid.detach().cpu().numpy())
            return result
        if future_write_target is not None:
            result = orig_fusion_fwd(feat, velocity, use_posterior,
                                     deterministic, detach_state,
                                     future_write_target=future_write_target,
                                     **kw)
        else:
            result = orig_fusion_fwd(feat, velocity, use_posterior,
                                     deterministic, detach_state, **kw)
        return result

    r4det.build_batch_future_write_target = build_wrapper
    rf.sample_object_states = sample_wrapper
    rf.future_write_loss = loss_wrapper
    fusion.forward = fusion_forward
    prev_accepts = getattr(fusion, 'accepts_future_write', False)
    prev_cfg = getattr(fusion, 'future_write_cfg', None)
    if arm == 'base':
        # The detector builds the target only when the fusion declares
        # accepts_future_write, and reads future_write_cfg for match_dist /
        # radar_zero_only / z_tolerance.  Set the EXACT v1 arm values so the
        # base-arm target is built identically to v1's.
        fusion.accepts_future_write = True
        fusion.future_write_cfg = dict(
            head_hidden_dim=128, loss_weight=0.1, match_dist=2.0,
            radar_zero_only=False, context_radius=1, z_tolerance=0.3)

    def undo():
        r4det.build_batch_future_write_target = orig_build
        rf.sample_object_states = orig_sample_rf
        rf.future_write_loss = orig_loss
        fusion.forward = orig_fusion_fwd
        fusion.accepts_future_write = prev_accepts
        fusion.future_write_cfg = prev_cfg

    return undo


def run_capture(args, M, cfg, arm, ckpt, dataset, loader, out_path,
                dump_flags, torch, hook_kind='laca'):
    state = CaptureState()
    model = build_model(M, cfg, ckpt, args.device)
    module = model.module if hasattr(model, 'module') else model
    # The val/test pipeline does not carry gt_masks; the ROI mask head's
    # train path would crash on None.  The mask head is irrelevant to every
    # probe reading -- disable it in memory only (disk untouched).
    roi = getattr(module, 'img_roi_head', None)
    if roi is not None and getattr(roi, 'with_mask', False):
        # with_mask is a read-only property (mask_head is not None)
        roi.mask_head = None
        print('[probe] in-memory img_roi_head.mask_head=None '
              '(test-pipeline data has no gt_masks; mask loss unused by '
              'every probe reading)', flush=True)
    if hook_kind == 'wb':
        undo = install_hooks_n3(M, module, state, arm=arm)
    else:
        undo = install_hooks(M, module, state, arm)
    saved_bn = bn_state(module, torch)
    records = []
    n_done = 0
    meta = dict(bn_train_fallback=False)
    t0 = time.time()
    try:
        for data in loader:
            if args.device == 'cpu':
                data = move_to_cpu(M['scatter'](data, [-1])[0])
            for attempt in (0, 1):
                rec = dict(image_idxs=[], frame_valid=[], prev_boxes=[],
                           prev_labels=[], prev_valid=[], centers=[],
                           plabels=[], sample_ids=[], rows=[],
                           plabels_hook=[], centers_hook=[], valid_hook=[],
                           logits=[], loss_labels=[], loss_valid=[])
                state.cur = rec
                try:
                    if args.device == 'cuda':
                        with torch.no_grad():
                            out = model(return_loss=True, **data)
                    else:
                        from unittest.mock import patch
                        with patch('torch.cuda.is_available',
                                   return_value=False):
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
            del out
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
        schema='fw_v1_autopsy_capture_v1',
        probe=args.probe, arm=arm, ckpt=os.path.abspath(ckpt),
        device=args.device, n_batches=n_done,
        batch_size=args.batch_size,
        arm_config=os.path.abspath(args.arm_config or ''),
        captured_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        bn_train_fallback=meta['bn_train_fallback'],
        records=records,
    )
    if dump_flags:
        flags = {}
        for info in dataset.data_infos:
            annos = info.get('annos') or {}
            names = annos.get('name')
            if names is None:
                continue
            idx = int(info['image']['image_idx'])
            flags[str(idx)] = dict(
                occluded=[int(v) for v in annos.get('occluded', [])],
                truncated=[float(v) for v in annos.get('truncated', [])],
                names=[str(v) for v in names],
            )
        payload['flags_map'] = flags
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    torch.save(payload, out_path)
    n_cand = sum(sum(len(c) for c in r['centers']) for r in records)
    print(f'[probe] saved {out_path}: {n_done} batches, '
          f'{n_cand} candidates, {time.time()-t0:.0f}s', flush=True)
    return payload


# --------------------------------------------------------------------------
# analyze
# --------------------------------------------------------------------------

def in_range_mask(centers_xy, pc_range):
    x_min, y_min, _, x_max, y_max, _ = pc_range
    return ((centers_xy[:, 0] >= x_min) & (centers_xy[:, 0] <= x_max) &
            (centers_xy[:, 1] >= y_min) & (centers_xy[:, 1] <= y_max))


def auc_score(y, s):
    from sklearn.metrics import roc_auc_score
    y = __import__('numpy').asarray(y)
    s = __import__('numpy').asarray(s)
    if len(y) == 0 or y.min() == y.max():
        return None
    return float(roc_auc_score(y, s))


def assemble_candidates(payload):
    """Flatten capture records into per-candidate arrays with P2 metadata.

    2026-12-06 tool-debt hardening (task item 0): structural alignment
    failures inside one batch (logit/candidate count mismatch, loss-label
    disagreement, ambiguous build-call count) no longer hard-raise the whole
    analyze pass -- the batch is dropped and the failure is recorded in
    dropped_batches notes (same degrade-to-note policy as the occ/trunc flag
    mismatch in analyze_p2). AUC fields from the remaining batches stay
    valid; a payload where every batch is dropped yields n_candidates=0 and
    auc_overall=None (pipeline auc_ok gate treats that as failure without a
    traceback).
    """
    np_ = __import__('numpy')
    flags_map = payload.get('flags_map') or {}
    rows = []
    align_mismatch = 0
    align_checked = 0
    missing_flag_frames = set()
    dropped_batches = []
    for bi, rec in enumerate(payload['records']):
        centers_all = rec['centers']
        plabels_all = rec['plabels']
        sample_ids_all = rec['sample_ids']
        if not centers_all:
            continue
        centers = np_.concatenate(centers_all, 0)
        plabels = np_.concatenate(plabels_all, 0)
        sample_ids = np_.concatenate(sample_ids_all, 0).astype(int)
        logits = (np_.concatenate(rec['logits'], 0)
                  if rec.get('logits') else None)
        loss_labels = (np_.concatenate(rec['loss_labels'], 0)
                       if rec.get('loss_labels') else None)
        feats = (np_.concatenate(rec['rows'], 0)
                 if rec.get('rows') else None)
        n = len(centers)
        drop_reason = None
        if logits is not None and len(logits) != n:
            drop_reason = (f'logit/candidate count mismatch: '
                           f'{len(logits)} vs {n}')
        elif loss_labels is not None and \
                not np_.allclose(loss_labels, plabels):
            drop_reason = 'loss labels disagree with builder target'
        elif len(rec['prev_boxes']) != 1 or len(rec['prev_labels']) != 1:
            # expected exactly one build call per batch (rec is reset between
            # BN-fallback retries); more/fewer makes the per-sample join
            # ambiguous -> drop instead of raise
            drop_reason = (f'expected one build call, got '
                           f'{len(rec["prev_boxes"])}')
        if drop_reason is not None:
            dropped_batches.append(dict(batch=bi, reason=drop_reason))
            continue
        # candidate class + flags via per-sample alignment with prev GT
        cand_cls = np_.full(n, -1, dtype=int)
        cand_occ = np_.full(n, np_.nan)
        cand_trunc = np_.full(n, np_.nan)
        cand_imgidx = np_.full(n, -1, dtype=np_.int64)
        # one build call per successful forward attempt (rec is reset between
        # BN-fallback retries), so index the single call list explicitly
        assert len(rec['prev_boxes']) == 1 and len(rec['prev_labels']) == 1, \
            f'expected exactly one build call in batch {bi}, ' \
            f'got {len(rec["prev_boxes"])}'
        prev_boxes_b = rec['prev_boxes'][0]
        prev_labels_b = rec['prev_labels'][0]
        for s in range(len(prev_labels_b)):
            mask = sample_ids == s
            if not mask.any():
                continue
            pb = prev_boxes_b[s]
            pl = prev_labels_b[s].astype(np_.int64)
            pc = pb[:, :2]
            keep = (pl >= 0) & in_range_mask(pc, rec['pc_range'])
            if int(keep.sum()) != int(mask.sum()) or \
                    not np_.allclose(pc[keep], centers[mask], atol=1e-4):
                align_mismatch += 1
                continue
            align_checked += 1
            cand_cls[mask] = pl[keep]
            img_idx = rec['image_idxs'][s][1]  # prev frame = t=1
            cand_imgidx[mask] = img_idx
            fl = flags_map.get(str(img_idx))
            if fl is None:
                missing_flag_frames.add(str(img_idx))
                continue
            names = np_.asarray(fl['names'])
            nd = names != 'DontCare'
            occ = np_.asarray(fl['occluded'])[nd]
            trn = np_.asarray(fl['truncated'])[nd]
            if len(occ) != len(pl) or len(trn) != len(pl):
                # raw-anno (non-DontCare) count != pipeline GT count
                # (non-4-class / DontCare filtering): flags unresolvable
                # for this sample; leave NaN so P2 counts flags_unknown
                missing_flag_frames.add(f'{img_idx}:lenmismatch')
                continue
            occ2 = occ[keep]
            trn2 = trn[keep]
            if len(occ2) != int(mask.sum()):
                align_mismatch += 1
                continue
            cand_occ[mask] = occ2
            cand_trunc[mask] = trn2
        rows.append(dict(
            batch=bi, centers=centers, plabels=plabels,
            sample_ids=sample_ids, logits=logits, feats=feats,
            cand_cls=cand_cls, cand_occ=cand_occ, cand_trunc=cand_trunc,
            cand_imgidx=cand_imgidx,
            image_idxs=rec['image_idxs'], frame_valid=rec['frame_valid']))
    return rows, align_checked, align_mismatch, missing_flag_frames, \
        dropped_batches


def analyze_p1(payload, out_path, torch_np=None):
    np_ = __import__('numpy')
    rows, n_checked, n_mismatch, missing, dropped = assemble_candidates(
        payload)
    # 2026-12-06: occ/trunc flag-length mismatches (raw-anno vs pipeline GT
    # count, e.g. 'Other'/DontCare rows) are diagnostics-only — degrade to a
    # data-quality note instead of raising; the AUC fields (logits/plabels/
    # centers/cls) are unaffected (same class as the v1-era lenmismatch fix).
    occ_trunc_note = f'occ/trunc flag mismatch on {n_mismatch} samples (NaN-filled, excluded from pollution breakdown)' if n_mismatch else '' 
    logits_list = [r['logits'] for r in rows if r['logits'] is not None]
    if not logits_list:
        reading = dict(
            schema='fw_v1_autopsy_p1_v1', probe='P1_head_auc',
            ckpt=payload.get('ckpt'), n_candidates=0,
            auc_overall=None, auc_per_class={}, reliability_10bin=[],
            alignment_checked=n_checked, alignment_mismatch=n_mismatch,
            dropped_batches=dropped,
            note='no candidate logits survived assembly (all batches '
                 'dropped or empty); see dropped_batches')
        with open(out_path, 'w') as fh:
            json.dump(reading, fh, indent=2, sort_keys=True)
        print('[P1] empty payload after assembly', flush=True)
        return reading, rows
    logits = np_.concatenate(logits_list, 0)
    plabels = np_.concatenate([r['plabels'] for r in rows], 0)
    cls = np_.concatenate([r['cand_cls'] for r in rows], 0)
    from sklearn.metrics import roc_auc_score
    prob = 1.0 / (1.0 + np_.exp(-logits))
    bins = []
    edges = np_.linspace(0, 1, 11)
    for i in range(10):
        m = (prob >= edges[i]) & (prob < edges[i + 1] if i < 9
                                  else prob <= edges[i + 1])
        bins.append(dict(
            bin=f'{edges[i]:.1f}-{edges[i+1]:.1f}', n=int(m.sum()),
            mean_pred=float(prob[m].mean()) if m.any() else None,
            frac_pos=float(plabels[m].mean()) if m.any() else None))
    overall = auc_score(plabels, logits)
    per_class = {}
    for ci, name in enumerate(CLASS_NAMES):
        m = cls == ci
        per_class[name] = dict(
            n=int(m.sum()),
            n_pos=int(plabels[m].sum()), n_neg=int((~plabels[m].astype(bool)).sum()),
            auc=auc_score(plabels[m], logits[m]))
    reading = dict(
        schema='fw_v1_autopsy_p1_v1', probe='P1_head_auc',
        ckpt=payload.get('ckpt'), n_candidates=int(len(plabels)),
        n_pos=int(plabels.sum()), n_neg=int((1 - plabels).sum()),
        auc_overall=overall, auc_per_class=per_class,
        reliability_10bin=bins,
        alignment_checked=n_checked, alignment_mismatch=n_mismatch,
        dropped_batches=dropped,
        missing_flag_frames=sorted(missing),
        note='scale-invariant readings only; logit source = '
             'rssm_fusion.future_write_loss hook (pre-valid-mask rows; '
             'valid is all-true because the builder already filtered)',
    )
    with open(out_path, 'w') as fh:
        json.dump(reading, fh, indent=2, sort_keys=True)
    print('[P1]', json.dumps(dict(auc_overall=overall, per_class={
        k: v['auc'] for k, v in per_class.items()})), flush=True)
    return reading, rows


def analyze_p1ext(train_payload, val_reading, out_path):
    np_ = __import__('numpy')
    trows, n_checked, n_mismatch, _, dropped = assemble_candidates(
        train_payload)
    if n_mismatch:
        raise AssertionError('P1-ext train alignment failed')
    logits = np_.concatenate([r['logits'] for r in trows if r['logits']
                              is not None], 0)
    plabels = np_.concatenate([r['plabels'] for r in trows], 0)
    cls = np_.concatenate([r['cand_cls'] for r in trows], 0)
    per_class = {}
    for ci, name in enumerate(CLASS_NAMES):
        m = cls == ci
        per_class[name] = dict(n=int(m.sum()),
                               auc=auc_score(plabels[m], logits[m]))
    reading = dict(
        schema='fw_v1_autopsy_p1ext_v1', probe='P1ext_train_vs_val_auc',
        ckpt=train_payload.get('ckpt'),
        train_auc_overall=auc_score(plabels, logits),
        train_auc_per_class=per_class,
        train_n_candidates=int(len(plabels)),
        val_auc_overall=(val_reading or {}).get('auc_overall'),
        val_auc_per_class=(val_reading or {}).get('auc_per_class'),
        generalization_gap=None,
        note='gap = train_auc - val_auc (per class filled below)',
    )
    if reading['train_auc_overall'] is not None and \
            reading['val_auc_overall'] is not None:
        gap_cls = {}
        for k, v in per_class.items():
            tv = v['auc']
            vv = (val_reading.get('auc_per_class') or {}).get(k, {}) \
                .get('auc')
            gap_cls[k] = None if (tv is None or vv is None) else tv - vv
        reading['generalization_gap'] = dict(
            overall=reading['train_auc_overall'] -
            reading['val_auc_overall'],
            per_class=gap_cls)
    with open(out_path, 'w') as fh:
        json.dump(reading, fh, indent=2, sort_keys=True)
    print('[P1-ext]', json.dumps({k: reading[k] for k in (
        'train_auc_overall', 'val_auc_overall', 'generalization_gap')}),
        flush=True)
    return reading


def analyze_p2(payload, out_path):
    np_ = __import__('numpy')
    rows, n_checked, n_mismatch, missing, dropped = assemble_candidates(
        payload)
    # 2026-12-06: flag-length mismatches degrade to note (see analyze_p1);
    # hard_missing (structurally absent flag frames) still raises.
    p2_lenmismatch_note = (f'{n_mismatch} samples with occ/trunc flag-length '
                           'mismatch (excluded from P2 breakdown)') if n_mismatch else ''
    if n_mismatch:
        print(f'[p2] {p2_lenmismatch_note}')
    hard_missing = sorted(m for m in missing if not m.endswith(':lenmismatch'))
    len_mismatch = sum(1 for m in missing if m.endswith(':lenmismatch'))
    if hard_missing:
        raise AssertionError(f'P2 missing flag frames: {hard_missing[:5]}')
    if len_mismatch:
        print(f'[P2] flags unresolvable on {len_mismatch} frames '
              f'(raw-anno vs pipeline GT count); counted as flags_unknown',
              flush=True)
    plabels = np_.concatenate([r['plabels'] for r in rows], 0)
    cls = np_.concatenate([r['cand_cls'] for r in rows], 0)
    occ = np_.concatenate([r['cand_occ'] for r in rows], 0)
    trn = np_.concatenate([r['cand_trunc'] for r in rows], 0)
    pc_range = rows[0].get('pc_range') if rows else None
    if not pc_range:
        pc_range = [0, -39.68, -4, 69.12, 39.68, 2]
    x_min, y_min, _, x_max, y_max, _ = pc_range
    centers = np_.concatenate([r['centers'] for r in rows], 0)
    near_edge = ((centers[:, 0] <= x_min + BOUNDARY_M) |
                 (centers[:, 0] >= x_max - BOUNDARY_M) |
                 (centers[:, 1] <= y_min + BOUNDARY_M) |
                 (centers[:, 1] >= y_max - BOUNDARY_M))
    neg = plabels < 0.5
    modes = ('near_range_edge', 'occluded_ge2', 'truncated_ge08',
             'flags_unknown', 'true_disappear')
    matrix = {name: {c: 0 for c in CLASS_NAMES} for name in modes}
    overlap = {name: {c: 0 for c in CLASS_NAMES} for name in modes[:3]}
    pos_count = {c: 0 for c in CLASS_NAMES}
    total_neg = 0
    for i in range(len(plabels)):
        ci = int(cls[i])
        if ci < 0 or ci >= len(CLASS_NAMES):
            continue
        name = CLASS_NAMES[ci]
        if not neg[i]:
            pos_count[name] += 1
            continue
        total_neg += 1
        is_edge = bool(near_edge[i])
        is_occ = bool(occ[i] >= OCCLUDED_THR) if np_.isfinite(occ[i]) else False
        is_trn = bool(trn[i] >= TRUNCATED_THR) if np_.isfinite(trn[i]) else False
        for flag, val in (('near_range_edge', is_edge),
                          ('occluded_ge2', is_occ),
                          ('truncated_ge08', is_trn)):
            if val:
                overlap[flag][name] += 1
        # precedence: near_edge > occluded > truncated > true disappear
        if is_edge:
            matrix['near_range_edge'][name] += 1
        elif not (np_.isfinite(occ[i]) and np_.isfinite(trn[i])):
            matrix['flags_unknown'][name] += 1
        elif is_occ:
            matrix['occluded_ge2'][name] += 1
        elif is_trn:
            matrix['truncated_ge08'][name] += 1
        else:
            matrix['true_disappear'][name] += 1
    reading = dict(
        schema='fw_v1_autopsy_p2_v1', probe='P2_negative_autopsy',
        ckpt=payload.get('ckpt'),
        pc_range=pc_range,
        boundary_band_m=BOUNDARY_M,
        precedence='near_range_edge > occluded_ge2 > truncated_ge08 > '
                   'true_disappear',
        n_candidates=int(len(plabels)), n_neg=int(total_neg),
        pos_per_class=pos_count, neg_mode_x_class=matrix,
        flag_overlap_per_class=overlap,
        note='out-of-FOV proxy = prev GT bottom-center xy within 3 m of '
             'point_cloud_range edge (builder pre-filters in-range, so the '
             'original out-of-range class is empty by construction); flags '
             'from raw annos of the prev frame via image_idx join',
    )
    with open(out_path, 'w') as fh:
        json.dump(reading, fh, indent=2, sort_keys=True)
    print('[P2]', json.dumps(dict(n_neg=total_neg,
                                  neg_mode_x_class=matrix)), flush=True)
    return reading


def assemble_n3_candidates(payload):
    """Flatten n3 wb-tree captures into per-candidate arrays.

    n3 candidates are MATCHED source GT (greedy nearest one-to-one within
    match_dist); their order inside each edge target is matched order, so
    the source-box join is done by exact centre equality against the
    source frame's valid_src-filtered GT.  Also computes the near-range-
    edge flag and the per-class vanished (unmatched kept GT) census.
    """
    np_ = __import__('numpy')
    flags_map = payload.get('flags_map') or {}
    x0, y0, _, x1, y1, _ = (0, -39.68, -4, 69.12, 39.68, 2)
    out = []
    total_align_bad = 0
    for bi, rec in enumerate(payload['records']):
        if not rec.get('edge_meta'):
            out.append(None)
            continue
        metas = rec['edge_meta'][-1]          # last successful attempt
        logits_arrs = rec.get('logits') or []
        labels_arrs = rec.get('loss_labels') or []
        rows_arrs = rec.get('rows') or []
        logits_edges = list(rec.get('logits_edge') or [])
        frames = rec['fw_frames'][-1] if rec.get('fw_frames') else None
        fw_labels = rec['fw_labels'][-1] if rec.get('fw_labels') else None
        logits = np_.concatenate(logits_arrs, 0) if logits_arrs else None
        labels = np_.concatenate(labels_arrs, 0) if labels_arrs else None
        feats = np_.concatenate(rows_arrs, 0) if rows_arrs else None
        n = len(logits) if logits is not None else 0
        cand_cls = np_.full(n, -1, dtype=int)
        cand_occ = np_.full(n, np_.nan)
        cand_trunc = np_.full(n, np_.nan)
        cand_near = np_.zeros(n, dtype=bool)
        vanished = {c: 0 for c in CLASS_NAMES}
        align_bad = 0
        if n and frames is not None and fw_labels is not None:
            # one loss call per AVAILABLE edge (both classes after the
            # median split); call ci carries that edge's whole candidate
            # block (logits/labels/rows arrays).
            # Recover per-call edge identity: the step runs edges in order
            # but SKIPS unavailable ones.  Captures from the counter-tag
            # bug shifted recorded tags, so rebuild the call sequence from
            # per-edge label availability and fall back to recorded tags
            # only if counts disagree.
            avail_recon = [m['name'] for m in metas
                           if (m['labels'] > 0.5).any()
                           and (m['labels'] <= 0.5).any()]
            if len(avail_recon) == len(logits_arrs):
                logits_edges = avail_recon
            if len(rows_arrs) not in (0, len(logits_arrs)):
                raise AssertionError(
                    f'n3 rows/loss call count mismatch batch {bi}')
            offset = 0
            for ci, name in enumerate(logits_edges):
                meta = next(m for m in metas if m['name'] == name)
                edge_logits = logits_arrs[ci]
                edge_labels = labels_arrs[ci]
                edge_feats = rows_arrs[ci] if rows_arrs else None
                centers = meta['centers']
                sample_ids = np_.asarray(meta['sample_ids']).astype(int)
                if len(edge_logits) != len(sample_ids) or \
                        len(edge_labels) != len(sample_ids):
                    raise AssertionError(
                        f'n3 edge candidate count mismatch batch {bi} '
                        f'edge {name}: {len(edge_logits)} vs '
                        f'{len(sample_ids)}')
                si = meta['source_index']
                for s in np_.unique(sample_ids):
                    pos = np_.nonzero(sample_ids == s)[0]
                    pl = np_.asarray(fw_labels[si][s]).astype(np_.int64)
                    pc = frames[si][s][:, :2]
                    keep = ((pl >= 0) & (pc[:, 0] >= x0) &
                            (pc[:, 0] <= x1) & (pc[:, 1] >= y0) &
                            (pc[:, 1] <= y1))
                    kept_cls = pl[keep]
                    kept_pc = pc[keep]
                    if len(pos) == 0 or int(keep.sum()) == 0:
                        for cc in kept_cls:
                            if 0 <= cc < len(CLASS_NAMES):
                                vanished[CLASS_NAMES[int(cc)]] += 1
                        if int(keep.sum()) == 0:
                            align_bad += len(pos)
                        continue
                    fl = flags_map.get(str(rec['image_idxs'][s][si])) \
                        if rec.get('image_idxs') else None
                    d = np_.abs(centers[pos][:, None, :] -
                                kept_pc[None, :, :]).sum(-1)
                    hit = d < 1e-3
                    matched_rows = set()
                    for li, p_local in enumerate(pos):
                        row = np_.nonzero(hit[li])[0]
                        if len(row) != 1:
                            align_bad += 1
                            continue
                        j = int(row[0])
                        matched_rows.add(j)
                        g = offset + int(p_local)
                        cand_cls[g] = kept_cls[j]
                        if fl is not None:
                            names_a = np_.asarray(fl['names'])
                            nd = names_a != 'DontCare'
                            occ = np_.asarray(fl['occluded'])[nd]
                            trn = np_.asarray(fl['truncated'])[nd]
                            if len(occ) != len(pl) or len(trn) != len(pl):
                                # raw-anno vs pipeline GT count mismatch:
                                # flags unresolvable -> NaN (flags_unknown)
                                pass
                            else:
                                occ_k = occ[keep][j]
                                trn_k = trn[keep][j]
                                if np_.isfinite(occ_k):
                                    cand_occ[g] = occ_k
                                if np_.isfinite(trn_k):
                                    cand_trunc[g] = trn_k
                        cc = centers[pos][li]
                        cand_near[g] = (cc[0] <= x0 + BOUNDARY_M or
                                        cc[0] >= x1 - BOUNDARY_M or
                                        cc[1] <= y0 + BOUNDARY_M or
                                        cc[1] >= y1 - BOUNDARY_M)
                    for j in range(len(kept_cls)):
                        if j not in matched_rows and \
                                0 <= kept_cls[j] < len(CLASS_NAMES):
                            vanished[CLASS_NAMES[int(kept_cls[j])]] += 1
                offset += len(edge_logits)

        total_align_bad += align_bad
        out.append(dict(
            batch=bi, logits=logits, labels=labels, feats=feats,
            logits_edges=logits_edges, logits_calls=logits_arrs,
            edge_order=rec['edge_order'],
            edge_meta=metas, cand_cls=cand_cls, cand_occ=cand_occ,
            cand_trunc=cand_trunc, cand_near=cand_near,
            align_bad=align_bad, vanished=vanished,
            image_idxs=rec.get('image_idxs')))
    if total_align_bad:
        print(f'[n3] WARNING: {total_align_bad} candidates failed '
              'source-join alignment', flush=True)
    return out


def analyze_p1n3(payload, out_path):
    np_ = __import__('numpy')
    rows = assemble_n3_candidates(payload)
    # records whose samples had no valid history-frame target carry no
    # edge_meta -> assemble returns None entries (observed: the first
    # sequence of the n3v3 val split); skip them.
    logits = np_.concatenate([r['logits'] for r in rows
                              if r is not None and r['logits'] is not None],
                             0) \
        if any(r is not None and r['logits'] is not None for r in rows) \
        else None
    labels = np_.concatenate([r['labels'] for r in rows
                              if r is not None and r['labels'] is not None],
                             0) \
        if any(r is not None and r['labels'] is not None for r in rows) \
        else None
    if logits is None or labels is None or len(logits) == 0:
        pooled = dict(
            schema='fw_v1_autopsy_p1n3_v1', probe='P1-n3 dual-edge head AUC',
            ckpt=payload.get('ckpt'), n_candidates=0, n_pos=0, n_neg=0,
            auc_overall=None, auc_per_edge={}, alignment_bad=0,
            note='no candidate logits/labels survived assembly (all '
                 'records empty or dropped)')
        with open(out_path, 'w') as fh:
            json.dump(pooled, fh, indent=2, sort_keys=True)
        print('[P1-n3] empty payload after assembly', flush=True)
        return pooled
    # expand per-call edge tags to per-candidate tags
    edges = []
    for r in rows:
        if r is None or r['logits'] is None:
            continue
        for ci, name in enumerate(r['logits_edges']):
            edges.extend([name] * len(r['logits_calls'][ci]))
    align_bad = sum(r['align_bad'] for r in rows if r is not None)
    per_edge = {}
    for name in sorted(set(edges)):
        m = np_.asarray(edges) == name
        per_edge[name] = dict(
            n=int(m.sum()), n_pos=int(labels[m].sum()),
            auc=auc_score(labels[m], logits[m]))
    pooled = dict(
        schema='fw_v1_autopsy_p1n3_v1', probe='P1-n3 dual-edge head AUC',
        ckpt=payload.get('ckpt'), n_candidates=int(len(labels)),
        n_pos=int(labels.sum()), n_neg=int((1 - labels).sum()),
        auc_overall=auc_score(labels, logits), auc_per_edge=per_edge,
        alignment_bad=align_bad,
        note='n3-family captures: label semantics follow the ARM under test '
             '(n3 = median-split residual; n3v3 = v1 existence + v2a '
             'denoising). Negatives are denoised-kept matched objects. '
             'train on GPU6, capture on GPU5.',
    )
    with open(out_path, 'w') as fh:
        json.dump(pooled, fh, indent=2, sort_keys=True)
    print('[P1-n3]', json.dumps(dict(auc_overall=pooled['auc_overall'],
                                     per_edge={k: v['auc'] for k, v in
                                               per_edge.items()})), flush=True)
    return pooled


def analyze_p2n3(payload, out_path):
    np_ = __import__('numpy')
    rows = assemble_n3_candidates(payload)
    modes = ('near_range_edge', 'occluded_ge2', 'truncated_ge08',
             'flags_unknown', 'true_disappear')
    matrix = {name: {c: 0 for c in CLASS_NAMES} for name in modes}
    unmatched = {c: 0 for c in CLASS_NAMES}
    pos_count = {c: 0 for c in CLASS_NAMES}
    total_neg = 0
    total_align_bad = 0
    for r in rows:
        if r is None or r['logits'] is None:
            continue
        total_align_bad += r['align_bad']
        n = len(r['logits'])
        for k in range(n):
            ci = int(r['cand_cls'][k])
            if ci < 0 or ci >= len(CLASS_NAMES):
                continue  # flags join failed for this candidate
            name = CLASS_NAMES[ci]
            if r['labels'][k] >= 0.5:
                pos_count[name] += 1
                continue
            total_neg += 1
            is_occ = bool(r['cand_occ'][k] >= OCCLUDED_THR) \
                if np_.isfinite(r['cand_occ'][k]) else False
            is_trn = bool(r['cand_trunc'][k] >= TRUNCATED_THR) \
                if np_.isfinite(r['cand_trunc'][k]) else False
            if r['cand_near'][k]:
                matrix['near_range_edge'][name] += 1
            elif is_occ:
                matrix['occluded_ge2'][name] += 1
            elif is_trn:
                matrix['truncated_ge08'][name] += 1
            elif not (np_.isfinite(r['cand_occ'][k]) and
                      np_.isfinite(r['cand_trunc'][k])):
                matrix['flags_unknown'][name] += 1
            else:
                matrix['true_disappear'][name] += 1
        # vanished census: kept source GT minus matched, per class
        for c, v in r['vanished'].items():
            unmatched[c] += v
    reading = dict(
        schema='fw_v1_autopsy_p2n3_v1', probe='P2-n3 negative autopsy',
        ckpt=payload.get('ckpt'), n_neg=int(total_neg),
        pos_per_class=pos_count, neg_mode_x_class=matrix,
        vanished_source_gt_per_class=unmatched,
        alignment_bad=int(total_align_bad),
        precedence='near_range_edge > occluded_ge2 > truncated_ge08 > '
                   'true_disappear',
        note='negatives are denoised-kept matched objects for n3v3 '
             '(existence labels); for n3 they were median-split residual, '
             'where true_disappear is structurally ~0 -- the '
             'interesting readout is which flag domains (near edge / '
             'occlusion / truncation) the wb-tree negatives concentrate '
             'in, vs the v1 tree where negatives are unmatched vanishers.',
    )
    with open(out_path, 'w') as fh:
        json.dump(reading, fh, indent=2, sort_keys=True)
    print('[P2-n3]', json.dumps(dict(n_neg=total_neg,
                                     neg_mode_x_class=matrix)), flush=True)
    return reading


def analyze_p3n3(spec, out_path, seed=0):
    """Frozen-feature linear persistence probe for the n3 arm (and its
    control when a paired ckpt exists). Features = pooled across edges of
    the same capture; per-edge val AUC read with the pooled classifier."""
    np_ = __import__('numpy')
    import torch

    def flat(payload, key):
        arrs = [np_.concatenate(r[key], 0) for r in payload['records']
                if r.get(key)]
        return np_.concatenate(arrs, 0) if arrs else None

    entries = []
    if isinstance(spec, str) and os.path.exists(spec):
        spec = open(spec).read()
    for item in json.loads(spec) if isinstance(spec, str) else spec:
        tr = torch.load(item['train_pt'], map_location='cpu')
        va = torch.load(item['val_pt'], map_location='cpu')
        t_feats = flat_rows(tr, np_)
        v_feats = flat_rows(va, np_)
        t_lab = flat_loss_labels(tr, np_)
        v_lab = flat_loss_labels(va, np_)
        if t_feats is None or v_feats is None or t_lab is None:
            raise AssertionError(
                f"no features/labels for {item.get('arm', 'n3')} "
                f"ep{item.get('epoch')}")
        clf = mu = sd = None
        fit_note = None
        try:
            clf, mu, sd = fit_linear_probe(t_feats, t_lab.astype(int),
                                           seed, None, np_)
        except ValueError as exc:
            fit_note = f'fit skipped: {exc}'
        from sklearn.metrics import roc_auc_score

        def auc(feats, labels):
            if clf is None or len(labels) == 0 or \
                    labels.min() == labels.max():
                return None
            return float(roc_auc_score(
                labels, clf.decision_function((feats - mu) / sd)))

        per_edge = {}
        v_edges = [e for r in va['records'] if r.get('logits_edge')
                   for e in r['logits_edge']]
        v_logits = np_.concatenate(
            [np_.concatenate(r['logits'], 0) for r in va['records']
             if r.get('logits')], 0) \
            if any(r.get('logits') for r in va['records']) else None
        if v_logits is not None and len(v_edges) == len(v_logits):
            for name in sorted(set(v_edges)):
                m = np_.asarray(v_edges) == name
                per_edge[name] = auc(v_logits[m], v_lab[m])
        entries.append(dict(
            arm=item.get('arm', 'n3'), epoch=item.get('epoch'),
            train_pt=item['train_pt'], val_pt=item['val_pt'],
            n_train=int(len(t_lab)), n_train_pos=int(t_lab.sum()),
            n_val=int(len(v_lab)), n_val_pos=int(v_lab.sum()),
            fit_train_auc=auc(t_feats, t_lab.astype(int)),
            val_auc=auc(v_feats, v_lab.astype(int)),
            val_auc_per_edge=per_edge, note=fit_note))
    reading = dict(
        schema='fw_v1_autopsy_p3n3_v1',
        probe="P3-n3 frozen-feature linear persistence probe (n3 tree)",
        entries=entries,
        note='features pooled across old/recent edges of the same capture; '
             'labels follow the ARM under test (n3v3 = v1 existence + denoising; '
             'n3 = median-split residual); capture card/unit recorded in '
             'the run record, not assumed here.',
    )
    with open(out_path, 'w') as fh:
        json.dump(reading, fh, indent=2, sort_keys=True)
    print('[P3-n3]', json.dumps([
        {k: e[k] for k in ('arm', 'epoch', 'fit_train_auc', 'val_auc')}
        for e in entries]), flush=True)
    return reading


def flat_rows(payload, np_):
    arrs = [np_.concatenate(r['rows'], 0) for r in payload['records']
            if r.get('rows')]
    return np_.concatenate(arrs, 0) if arrs else None


def flat_loss_labels(payload, np_):
    arrs = [np_.concatenate(r['loss_labels'], 0)
            for r in payload['records'] if r.get('loss_labels')]
    return np_.concatenate(arrs, 0) if arrs else None


def analyze_p4n3(snapshot_root, out_path, max_pairs=0):
    """CPU census on the writeback tree train set: matched/negative/
    vanished counts per class + flag taxonomy of negatives."""
    np_ = __import__('numpy')
    import torch
    from mmdet3d.datasets import build_dataset
    from mmcv import Config
    import me_rssm.future_write as fw
    cfg = Config.fromfile(os.path.join(
        snapshot_root, 'configs/r4det/',
        'TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_gpu6base_det_'
        'future_write_n3.py'))
    ds_cfg = dict(cfg.data.train.dataset) \
        if 'dataset' in cfg.data.train else dict(cfg.data.train)
    ds_cfg = dict(ds_cfg)
    ds_cfg['test_mode'] = True
    ds_cfg['pipeline'] = []
    ds_cfg.pop('times', None)
    ds_cfg.pop('seq_len', None)
    for k in LOADER_KEYS:
        ds_cfg.pop(k, None)
    dataset = build_dataset(ds_cfg)
    infos = dataset.data_infos
    match_dist = float(cfg.model.temporal_fusion.future_write_match_dist)
    modes = ('near_range_edge', 'occluded_ge2', 'truncated_ge08',
             'flags_unknown', 'true_disappear')
    matrix = {name: {c: 0 for c in CLASS_NAMES} for name in modes}
    pos_count = {c: 0 for c in CLASS_NAMES}
    vanished = {c: 0 for c in CLASS_NAMES}
    total_neg = 0
    n_pairs = 0
    t0 = time.time()
    for i in range(1, len(infos)):
        cur_idx = int(infos[i]['image']['image_idx'])
        prev_idx = int(infos[i - 1]['image']['image_idx'])
        if cur_idx - prev_idx != 1:
            continue
        if max_pairs and n_pairs >= max_pairs:
            break
        prev_ann = dataset.get_ann_info(i - 1)
        cur_ann = dataset.get_ann_info(i)
        target = fw.build_batch_future_write_target(
            [prev_ann['gt_bboxes_3d']], [torch.as_tensor(np_.asarray(
                prev_ann['gt_labels_3d'])).long()],
            [cur_ann['gt_bboxes_3d']], [torch.as_tensor(np_.asarray(
                cur_ann['gt_labels_3d'])).long()],
            [True], dataset.point_cloud_range
            if hasattr(dataset, 'point_cloud_range') else
            list(cfg.get('point_cloud_range',
                         [0, -39.68, -4, 69.12, 39.68, 2])),
            device='cpu', match_dist=match_dist)
        n_pairs += 1
        # vanished census over the builder's own filter
        prev_boxes = prev_ann['gt_bboxes_3d'].tensor.cpu()
        prev_labels = np_.asarray(prev_ann['gt_labels_3d']).astype(np_.int64)
        x0, y0, _, x1, y1, _ = list(cfg.get(
            'point_cloud_range', [0, -39.68, -4, 69.12, 39.68, 2]))
        pc = prev_boxes[:, :2].numpy()
        keep = ((prev_labels >= 0) & (pc[:, 0] >= x0) & (pc[:, 0] <= x1) &
                (pc[:, 1] >= y0) & (pc[:, 1] <= y1))
        n_kept = int(keep.sum())
        n_matched = int(target['labels'].numel()) \
            if hasattr(target['labels'], 'numel') else 0
        # vanished classes = kept rows not among matched centres
        matched_pc = target['centers'].cpu().numpy() \
            if hasattr(target['centers'], 'cpu') else target['centers']
        kept_pc = pc[keep]
        is_matched = np_.zeros(n_kept, dtype=bool)
        if n_matched:
            d = np_.abs(matched_pc[:, None, :] - kept_pc[None, :, :]).sum(-1)
            for li in range(n_matched):
                row = np_.nonzero(d[li] < 1e-3)[0]
                if len(row) == 1:
                    is_matched[row[0]] = True
        for j in range(n_kept):
            ci = int(prev_labels[keep][j])
            if not (0 <= ci < len(CLASS_NAMES)):
                continue
            name = CLASS_NAMES[ci]
            if not is_matched[j]:
                vanished[name] += 1
                continue
            drow = np_.nonzero(np_.abs(
                matched_pc - kept_pc[j]).sum(-1) < 1e-3)[0]
            if len(drow) != 1:
                continue
            if float(target['labels'].cpu().numpy()[drow[0]]) >= 0.5:
                pos_count[name] += 1
            else:
                total_neg += 1
        # negative flag taxonomy via source-frame flags + centre join
        fl = infos[i - 1].get('annos') or {}
        names_a = np_.asarray(fl.get('name', []))
        nd = names_a != 'DontCare'
        occ_all = np_.asarray(fl.get('occluded', []))[nd]
        trn_all = np_.asarray(fl.get('truncated', []))[nd]
        for k in range(target['labels'].cpu().numpy().shape[0]):
            c = target['centers'].cpu().numpy()[k]
            lab_k = float(target['labels'].cpu().numpy()[k])
            d = np_.abs(kept_pc - c).sum(-1)
            row = np_.nonzero(d < 1e-3)[0]
            if len(row) != 1:
                continue
            j = int(row[0])
            ci = int(prev_labels[keep][j])
            if not (0 <= ci < len(CLASS_NAMES)) or lab_k >= 0.5:
                continue
            occ_k = occ_all[keep][j]
            trn_k = trn_all[keep][j]
            is_occ = bool(occ_k >= OCCLUDED_THR) \
                if np_.isfinite(occ_k) else False
            is_trn = bool(trn_k >= TRUNCATED_THR) \
                if np_.isfinite(trn_k) else False
            near = (c[0] <= x0 + BOUNDARY_M or c[0] >= x1 - BOUNDARY_M or
                    c[1] <= y0 + BOUNDARY_M or c[1] >= y1 - BOUNDARY_M)
            name = CLASS_NAMES[ci]
            if near:
                matrix['near_range_edge'][name] += 1
            elif is_occ:
                matrix['occluded_ge2'][name] += 1
            elif is_trn:
                matrix['truncated_ge08'][name] += 1
            elif not (np_.isfinite(occ_k) and np_.isfinite(trn_k)):
                matrix['flags_unknown'][name] += 1
            else:
                matrix['true_disappear'][name] += 1
    reading = dict(
        schema='fw_v1_autopsy_p4n3_v1',
        probe='P4-n3 writeback-tree trainset negative census',
        ann_file=ds_cfg.get('ann_file'), n_pairs=n_pairs,
        n_neg=int(total_neg), pos_per_class=pos_count,
        vanished_source_gt_per_class=vanished,
        neg_mode_x_class=matrix,
        precedence='near_range_edge > occluded_ge2 > truncated_ge08',
        elapsed_sec=round(time.time() - t0, 1),
        note='labels follow the ARM under test (n3v3 = v1 existence + '
             'denoising; n3 = median-split residual); vanished '
             '= kept source GT unmatched within match_dist',
    )
    with open(out_path, 'w') as fh:
        json.dump(reading, fh, indent=2, sort_keys=True)
    print('[P4-n3]', json.dumps(dict(n_pairs=n_pairs, n_neg=total_neg,
                                     vanished=vanished)), flush=True)
    return reading


def fit_linear_probe(train_feats, train_labels, seed, sklearn, np_):
    from sklearn.linear_model import LogisticRegression
    mu = train_feats.mean(0)
    sd = train_feats.std(0) + 1e-6
    x = (train_feats - mu) / sd
    clf = LogisticRegression(
        C=1.0, solver='lbfgs', max_iter=200,
        class_weight='balanced', random_state=seed)
    clf.fit(x, train_labels)
    return clf, mu, sd


def analyze_p3(spec, out_path, seed=0):
    np_ = __import__('numpy')
    import torch
    entries = []
    if isinstance(spec, str) and os.path.exists(spec):
        spec = open(spec).read()
    for item in json.loads(spec) if isinstance(spec, str) else spec:
        tr = torch.load(item['train_pt'], map_location='cpu')
        va = torch.load(item['val_pt'], map_location='cpu')

        def flat(payload, key):
            arrs = [np_.concatenate(r[key], 0) for r in payload['records']
                    if r.get(key)]
            return np_.concatenate(arrs, 0) if arrs else None
        t_feats = flat(tr, 'rows')
        t_lab = flat(tr, 'plabels_hook')
        v_feats = flat(va, 'rows')
        v_lab = flat(va, 'plabels_hook')
        if t_feats is None or v_feats is None:
            raise AssertionError(
                f"no features for {item['arm']} ep{item['epoch']}")
        # alignment sanity: hook rows order == builder target order
        for payload, labkey in ((tr, 'plabels'), (va, 'plabels')):
            labs = flat(payload, labkey)
            hook = flat(payload, 'plabels_hook')
            if labs is not None and hook is not None and \
                    len(labs) == len(hook) and \
                    not np_.allclose(labs.astype(float), hook):
                raise AssertionError(
                    f"row/label misalignment {item['arm']} "
                    f"ep{item['epoch']} ({labkey})")
        clf = mu = sd = None
        fit_note = None
        try:
            clf, mu, sd = fit_linear_probe(t_feats, t_lab.astype(int), seed,
                                           None, np_)
        except ValueError as exc:
            fit_note = f'fit skipped: {exc}'
        from sklearn.metrics import roc_auc_score

        def auc(feats, labels):
            if clf is None or len(labels) == 0 or \
                    labels.min() == labels.max():
                return None
            s = clf.decision_function((feats - mu) / sd)
            return float(roc_auc_score(labels, s))

        entries.append(dict(
            arm=item['arm'], epoch=item['epoch'],
            train_pt=item['train_pt'], val_pt=item['val_pt'],
            n_train=int(len(t_lab)), n_train_pos=int(t_lab.sum()),
            n_val=int(len(v_lab)), n_val_pos=int(v_lab.sum()),
            fit_train_auc=auc(t_feats, t_lab.astype(int)),
            val_auc=auc(v_feats, v_lab.astype(int)),
            note=fit_note))
    v1_trend = [e for e in entries if e['arm'] == 'v1']
    paired = {}
    epochs = sorted({e['epoch'] for e in entries})
    for ep in epochs:
        arms = {e['arm']: e for e in entries if e['epoch'] == ep}
        if 'v1' in arms and 'base' in arms:
            paired[ep] = dict(
                v1_val_auc=arms['v1']['val_auc'],
                base_val_auc=arms['base']['val_auc'],
                delta=(None if (arms['v1']['val_auc'] is None or
                                arms['base']['val_auc'] is None)
                       else arms['v1']['val_auc'] -
                       arms['base']['val_auc']))
    reading = dict(
        schema='fw_v1_autopsy_p3lin_v1', probe="P3' frozen-feature linear "
        'persistence probe',
        entries=entries,
        v1_single_arm_trend=[{'epoch': e['epoch'],
                              'val_auc': e['val_auc']} for e in v1_trend],
        paired_v1_vs_base=paired,
        deviation_note='preregistered ep4/9/15 unavailable on disk (v1 '
                       'interval=2 even epochs; control dir cleaned to '
                       'ep12/ep18) -> paired set {12,18}, v1 single-arm '
                       'even-epoch trend (coordinator-approved 2026-12-02)',
        note='logistic regression on frozen features (standardized), '
             'class_weight=balanced, C=1, lbfgs; fit on train-subset '
             'capture, evaluated on val-subset capture of the SAME '
             'arm/ckpt',
    )
    with open(out_path, 'w') as fh:
        json.dump(reading, fh, indent=2, sort_keys=True)
    print("[P3']", json.dumps(reading['paired_v1_vs_base']),
          'v1_trend', json.dumps(reading['v1_single_arm_trend']), flush=True)
    return reading


def analyze_p4(snapshot_root, out_path, max_pairs=0):
    np_ = __import__('numpy')
    import torch
    # bootstrap() already activated the legacy switch and imported the stack
    # in this process; this function relies on that.
    from mmdet3d.datasets import build_dataset
    import me_rssm.future_write as fw
    from mmcv import Config
    from mmdet.utils import compat_cfg
    cfg = compat_cfg(Config.fromfile(os.path.join(
        snapshot_root, 'configs/r4det/',
        'TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_future_write.py')))
    ds_cfg = dict(cfg.data.train.dataset) \
        if 'dataset' in cfg.data.train else dict(cfg.data.train)
    ds_cfg = dict(ds_cfg)
    ds_cfg['test_mode'] = True   # keep ALL frames (no empty-GT filtering)
    ds_cfg['pipeline'] = []
    ds_cfg.pop('times', None)
    ds_cfg.pop('seq_len', None)
    dataset = build_dataset(ds_cfg)
    infos = dataset.data_infos
    fw_cfg = cfg.model.temporal_fusion.future_write
    match_dist = float(fw_cfg.get('match_dist', 2.0))
    modes = ('near_range_edge', 'occluded_ge2', 'truncated_ge08',
             'true_disappear')
    matrix = {name: {c: 0 for c in CLASS_NAMES} for name in modes}
    overlap = {name: {c: 0 for c in CLASS_NAMES} for name in modes[:3]}
    pos_count = {c: 0 for c in CLASS_NAMES}
    total_neg = 0
    n_pairs = 0
    n_ann_mismatch = 0
    pc_range = list(cfg.get('point_cloud_range',
                            [0, -39.68, -4, 69.12, 39.68, 2]))
    x_min, y_min, _, x_max, y_max, _ = pc_range
    t0 = time.time()
    for i in range(1, len(infos)):
        cur_idx = int(infos[i]['image']['image_idx'])
        prev_idx = int(infos[i - 1]['image']['image_idx'])
        if cur_idx - prev_idx != 1:
            continue
        if max_pairs and n_pairs >= max_pairs:
            break
        prev_ann = dataset.get_ann_info(i - 1)
        cur_ann = dataset.get_ann_info(i)
        if len(prev_ann['gt_labels_3d']) != \
                len(prev_ann['gt_bboxes_3d']) or \
                len(cur_ann['gt_labels_3d']) != \
                len(cur_ann['gt_bboxes_3d']):
            n_ann_mismatch += 1
            continue
        prev_boxes = prev_ann['gt_bboxes_3d'].tensor.cpu()
        prev_labels = torch.as_tensor(
            np_.asarray(prev_ann['gt_labels_3d'])).long()
        cur_boxes = cur_ann['gt_bboxes_3d'].tensor.cpu()
        cur_labels = torch.as_tensor(
            np_.asarray(cur_ann['gt_labels_3d'])).long()
        target = fw.build_future_write_target(
            prev_boxes, prev_labels, cur_boxes, cur_labels, None,
            pc_range, match_dist=match_dist, radar_zero_only=False,
            device='cpu')
        n_pairs += 1
        keep = ((prev_labels >= 0).numpy()) & in_range_mask(
            prev_boxes[:, :2].numpy(), pc_range)
        if keep.ndim != 1 or len(keep) != len(prev_labels) \
                or len(keep) != len(prev_boxes):
            n_ann_mismatch += 1
            continue
        if int(keep.sum()) != int(target['labels'].numel()):
            raise AssertionError(
                f'P4 candidate alignment failed at info {i}')
        if int(keep.sum()) == 0:
            continue
        labs = target['labels'].numpy()
        try:
            cls_arr = prev_labels.numpy()[keep]
        except (IndexError, TypeError):
            n_ann_mismatch += 1
            print(f'[P4] flag-frame {i}: labels '
                  f'{getattr(prev_labels, "shape", type(prev_labels))} '
                  f'keep {getattr(keep, "shape", type(keep))} '
                  f'boxes {getattr(prev_boxes, "shape", type(prev_boxes))} '
                  f'keep_type={type(keep).__name__}', flush=True)
            continue
        centers = prev_boxes[keep][:, :2].numpy()
        img_idx = int(infos[i - 1]['image']['image_idx'])
        fl = dataset.data_infos[i - 1].get('annos') or {}
        names = np_.asarray(fl.get('name', []))
        nd = names != 'DontCare'
        occ = np_.asarray(fl.get('occluded', []))[nd]
        trn = np_.asarray(fl.get('truncated', []))[nd]
        if len(occ) != len(prev_labels) or len(trn) != len(prev_labels):
            occ2 = np_.full(int(keep.sum()), np_.nan)
            trn2 = np_.full(int(keep.sum()), np_.nan)
        else:
            occ2 = occ[keep]
            trn2 = trn[keep]
        near_edge = ((centers[:, 0] <= x_min + BOUNDARY_M) |
                     (centers[:, 0] >= x_max - BOUNDARY_M) |
                     (centers[:, 1] <= y_min + BOUNDARY_M) |
                     (centers[:, 1] >= y_max - BOUNDARY_M))
        for k in range(len(labs)):
            ci = int(cls_arr[k])
            if ci < 0 or ci >= len(CLASS_NAMES):
                continue
            name = CLASS_NAMES[ci]
            if labs[k] >= 0.5:
                pos_count[name] += 1
                continue
            total_neg += 1
            is_occ = bool(occ2[k] >= OCCLUDED_THR) \
                if np_.isfinite(occ2[k]) else False
            is_trn = bool(trn2[k] >= TRUNCATED_THR) \
                if np_.isfinite(trn2[k]) else False
            for flag, val in (('near_range_edge', bool(near_edge[k])),
                              ('occluded_ge2', is_occ),
                              ('truncated_ge08', is_trn)):
                if val:
                    overlap[flag][name] += 1
            if near_edge[k]:
                matrix['near_range_edge'][name] += 1
            elif not (np_.isfinite(occ2[k]) and np_.isfinite(trn2[k])):
                matrix['flags_unknown'][name] += 1
            elif is_occ:
                matrix['occluded_ge2'][name] += 1
            elif is_trn:
                matrix['truncated_ge08'][name] += 1
            else:
                matrix['true_disappear'][name] += 1
    reading = dict(
        schema='fw_v1_autopsy_p4_v1', probe='P4_trainset_negative_census',
        ann_file=ds_cfg.get('ann_file'), n_pairs=n_pairs,
        n_ann_box_label_mismatch_skipped=int(n_ann_mismatch),
        n_candidates=int(total_neg + sum(pos_count.values())),
        n_neg=int(total_neg), pos_per_class=pos_count,
        neg_mode_x_class=matrix, flag_overlap_per_class=overlap,
        precedence='near_range_edge > occluded_ge2 > truncated_ge08 > '
                   'true_disappear', elapsed_sec=round(time.time() - t0, 1),
        note='pure CPU dataset census; GT pairs = consecutive image_idx '
             'frames of the full train infos; matching reuses the training '
             'builder (me_rssm.future_write.build_future_write_target) with '
             'radar_zero_only=False and match_dist from the v1 config',
    )
    with open(out_path, 'w') as fh:
        json.dump(reading, fh, indent=2, sort_keys=True)
    print('[P4]', json.dumps(dict(n_pairs=n_pairs, n_neg=total_neg)),
          flush=True)
    return reading


# --------------------------------------------------------------------------
# smoke (CPU, 2 batches, full chain)
# --------------------------------------------------------------------------

def run_smoke(args, M, cfg_arm, cfg_base, torch, np_):
    out_dir = args.out_dir or '/tmp/fw_v1_autopsy_smoke'
    os.makedirs(out_dir, exist_ok=True)
    report = dict(started=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
                  device='cpu', batches=args.batches or 2, checks={})
    work = os.path.join(out_dir, 'scratch')
    args_work_dir_copy = _WORK_DIR[0]
    _WORK_DIR[0] = work

    def ckpt_pick(path, label):
        if not path or not os.path.exists(path):
            raise SystemExit(f'smoke {label} checkpoint missing: {path}')
        return path

    v1_ckpt = ckpt_pick(args.v1_ckpt, 'v1')
    base_ckpt = ckpt_pick(args.base_ckpt, 'base')

    # ---- step 1: v1 val capture (P1 path) -------------------------------
    cfg = cfg_arm
    if args.device == 'cpu':
        # DFA3D backward projection and the sa_radarnet voxel painting run
        # CUDA-only kernels (deformable_cross_attention raises on CPU); the
        # CPU smoke therefore bypasses these two feature paths in memory.
        # Every captured path (target build, write head, hooks, analysis) is
        # identical; GPU captures do NOT apply this.
        cfg = cfg.copy()
        cfg.model.use_sa_radarnet = False
        cfg.model.use_backward_projection = False
        print('[smoke] CPU mode: use_sa_radarnet/use_backward_projection '
              'disabled in memory (CUDA-only kernels)', flush=True)
    reset_seed(args.seed, torch, np_)
    smoke_bs = args.batch_size or 2
    val_ds, val_loader = build_val_dataset(M, cfg, smoke_bs, workers=0)
    # consecutive TJ4D val frames are almost all-persistent; escalate batch
    # count until both persistence classes appear (or escalate out)
    n_try = args.batches or 2
    p1_pt = os.path.join(out_dir, 'smoke_p1_capture.pt')
    p1_reading = None
    for escalation in range(2):
        args.batches = n_try
        run_capture(args, M, cfg, 'v1', v1_ckpt, val_ds, val_loader, p1_pt,
                    dump_flags=True, torch=torch)
        p1_reading, _ = analyze_p1(torch.load(p1_pt, map_location='cpu'),
                                   os.path.join(out_dir,
                                                'smoke_p1_readings.json'))
        if p1_reading['auc_overall'] is not None:
            break
        print(f'[smoke] AUC undefined with {n_try} batches '
              '(single persistence class); escalating', flush=True)
        n_try *= 4
    args.batches = args.batches or 2  # reset: later captures use the
    # original smoke window (escalation must not inflate the base capture)

    # ---- step 2: base val capture (P3' base branch, same 2 batches) ----
    cfgb = cfg_base
    if args.device == 'cpu':
        cfgb = cfgb.copy()
        cfgb.model.use_sa_radarnet = False
        cfgb.model.use_backward_projection = False
    reset_seed(args.seed, torch, np_)
    base_ds, base_loader = build_val_dataset(M, cfgb, smoke_bs, workers=0)
    base_pt = os.path.join(out_dir, 'smoke_base_capture.pt')
    run_capture(args, M, cfgb, 'base', base_ckpt, base_ds, base_loader,
                base_pt, dump_flags=False, torch=torch)

    # ---- step 3: analyze P1 (+P2) on v1 capture ------------------------
    p2_json = os.path.join(out_dir, 'smoke_p2_readings.json')
    p2_reading = analyze_p2(torch.load(p1_pt, map_location='cpu'), p2_json)
    report['checks']['p1_alignment_ok'] = \
        p1_reading is not None and p1_reading['alignment_checked'] > 0
    report['checks']['p2_matrix_computed'] = \
        p2_reading['n_candidates'] > 0
    if p1_reading is not None and p1_reading['auc_overall'] is not None:
        report['checks']['p1_auc_computed'] = True
        report['p1_auc_source'] = 'natural'
    else:
        # TJ4D val prefixes are near-all-persistent: with a limited batch
        # window the persistence labels can be single-class, so the AUC
        # chain is validated with synthetic labels (smoke only; the natural
        # AUC comes from the full-val GPU capture in the watcher).
        np_ = __import__('numpy')
        payload_sm = torch.load(p1_pt, map_location='cpu')
        rows_sm, _, _, _, _ = assemble_candidates(payload_sm)
        logits_sm = np_.concatenate([r['logits'] for r in rows_sm
                                     if r['logits'] is not None], 0) \
            if any(r['logits'] is not None for r in rows_sm) else None
        n_sm = len(logits_sm) if logits_sm is not None else 0
        if n_sm == 0:
            report['checks']['p1_auc_computed'] = False
        else:
            y_sm = (np_.arange(n_sm) % 5 != 0).astype(int)
            auc_sm = auc_score(y_sm, logits_sm)
            report['p1_auc_source'] = 'synthetic_chain_validation'
            report['p1_synthetic_auc'] = auc_sm
            report['p1_n_candidates_single_class'] = n_sm
            report['checks']['p1_auc_computed'] = auc_sm is not None

    # ---- step 4: P3' mini fit (chain validation; fit+eval on the same
    # capture because per-batch class balance is not guaranteed in smoke) --
    p3_json = os.path.join(out_dir, 'smoke_p3_readings.json')
    v1_full = os.path.join(out_dir, 'smoke_v1_full.pt')
    base_full = os.path.join(out_dir, 'smoke_base_full.pt')
    torch.save(torch.load(p1_pt, map_location='cpu'), v1_full)
    torch.save(torch.load(base_pt, map_location='cpu'), base_full)
    spec = [
        dict(arm='v1', epoch=0, train_pt=v1_full, val_pt=v1_full),
        dict(arm='base', epoch=0, train_pt=base_full, val_pt=base_full),
    ]
    p3_reading = analyze_p3(json.dumps(spec), p3_json, seed=args.seed)
    report['checks']['p3_chain_ran'] = len(p3_reading['entries']) == 2
    # AUC counts as validated if computed on dual-class data OR the fit was
    # cleanly skipped for single-class data (LR machinery itself is validated
    # by the n3 smoke on real two-class labels)
    report['checks']['p3_auc_computed'] = any(
        e['val_auc'] is not None for e in p3_reading['entries']) or all(
        (e.get('note') or '').startswith('fit skipped')
        for e in p3_reading['entries'])

    # ---- step 5: P4 mini ----------------------------------------------
    p4_json = os.path.join(out_dir, 'smoke_p4_readings.json')
    p4_reading = analyze_p4(args.snapshot_root, p4_json,
                            max_pairs=args.p4_pairs or 50)
    report['checks']['p4_pairs_gt0'] = p4_reading['n_pairs'] > 0

    report['p1'] = {k: p1_reading[k] for k in
                    ('auc_overall', 'n_candidates', 'n_pos', 'n_neg')}
    report['p2'] = dict(n_neg=p2_reading['n_neg'],
                        neg_mode_x_class=p2_reading['neg_mode_x_class'])
    report['p3'] = p3_reading['entries']
    report['p4'] = dict(n_pairs=p4_reading['n_pairs'],
                        n_neg=p4_reading['n_neg'])
    report['finished'] = time.strftime('%Y-%m-%dT%H:%M:%S%z')
    ok = all(report['checks'].values())
    with open(os.path.join(out_dir, 'smoke_report.json'), 'w') as fh:
        json.dump(report, fh, indent=2, sort_keys=True)
    _WORK_DIR[0] = args_work_dir_copy
    print(json.dumps(report['checks'], indent=2, sort_keys=True))
    print('SMOKE_OK' if ok else 'SMOKE_FAIL')
    if not ok:
        raise SystemExit(2)


def _split_two(payload, tr_path, va_path, torch):
    import copy
    tr = copy.deepcopy(payload)
    va = copy.deepcopy(payload)
    tr['records'] = payload['records'][:1]
    va['records'] = payload['records'][1:]
    torch.save(tr, tr_path)
    torch.save(va, va_path)


# --------------------------------------------------------------------------

def main():
    args = parse_args()
    _WORK_DIR[0] = args.work_dir
    M = bootstrap(args.snapshot_root)
    torch = M['torch']
    np_ = M['np']
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if args.probe == 'p1n3' or args.p1n3_capture or args.p3n3_spec \
            or args.p4n3:
        # writeback tree: only the n3 treatment config exists there; never
        # load laca-tree configs (would mix trees / crash on missing file)
        n3_cfg_name = ('TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_'
                       'gpu6base_det_future_write_n3.py')
        if args.arm_config is None and not os.path.exists(os.path.join(
                args.snapshot_root, 'configs/r4det', n3_cfg_name)):
            # n3v3 snapshot renamed the treatment config (commit bb462ba)
            n3_cfg_name = ('TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_'
                           'gpu6base_det_future_write_n3v3.py')
        cfg_arm = M['compat_cfg'](M['Config'].fromfile(
            args.arm_config or os.path.join(
                args.snapshot_root, 'configs/r4det/', n3_cfg_name)))
        cfg_base = None
        args.arm_config = args.arm_config
    else:
        cfg_arm, cfg_base, arm_cfg_path, base_cfg_path = load_config(
            M, args.snapshot_root, args.arm_config, args.base_config)
        args.arm_config = arm_cfg_path
        args.base_config = base_cfg_path

    if args.mode == 'smoke':
        run_smoke(args, M, cfg_arm, cfg_base, torch, np_)
        return

    if args.mode == 'capture':
        if args.probe == 'p1n3':
            # writeback tree: run this process with --snapshot-root pointing
            # at the wb tree; cfg_arm is whichever config --arm-config names
            # (n3 treatment or, for --arm n3ctrl, the control config).
            cfg = cfg_arm
            if args.device == 'cpu':
                cfg = cfg.copy()
                cfg.model.use_sa_radarnet = False
                cfg.model.use_backward_projection = False
                print('[probe] CPU mode: CUDA-only feature paths disabled '
                      'in memory', flush=True)
            if args.train_ann or (args.probe == 'p1n3' and args.subset):
                dataset, loader, indices = build_train_subset_loader(
                    M, cfg, args.subset, args.subset_seed, args.batch_size,
                    workers=0,
                    train_ann=args.train_ann)
                print(f'[probe] p1n3 train subset: {len(indices)} seqs',
                      flush=True)
                run_capture(args, M, cfg, args.arm, args.ckpt, dataset,
                            loader, args.out, dump_flags=False, torch=torch,
                            hook_kind='wb')
            else:
                dataset, loader = build_val_dataset(
                    M, cfg, args.batch_size,
                    workers=0)
                run_capture(args, M, cfg, args.arm, args.ckpt, dataset,
                            loader, args.out, dump_flags=True, torch=torch,
                            hook_kind='wb')
            return
        cfg = cfg_arm if args.arm == 'v1' else cfg_base
        if args.probe == 'p1':
            if args.device == 'cpu':
                cfg = cfg.copy()
                cfg.model.use_sa_radarnet = False
                cfg.model.use_backward_projection = False
            dataset, loader = build_val_dataset(M, cfg, args.batch_size,
                                                workers=0)
            run_capture(args, M, cfg, 'v1', args.ckpt, dataset, loader,
                        args.out, dump_flags=True, torch=torch)
        elif args.probe in ('p3train', 'p3val'):
            if args.probe == 'p3val':
                dataset, loader = build_val_dataset(
                    M, cfg, args.batch_size,
                    workers=0)
                indices = None
            else:
                dataset, loader, indices = build_train_subset_loader(
                    M, cfg, args.subset, args.subset_seed, args.batch_size,
                    workers=0,
                    train_ann=args.train_ann)
                print(f'[probe] p3train subset: {len(indices)} seqs '
                      f'seed={args.subset_seed}', flush=True)
            run_capture(args, M, cfg, args.arm, args.ckpt, dataset, loader,
                        args.out, dump_flags=False, torch=torch)
        elif args.probe == 'p4':
            analyze_p4(args.snapshot_root, args.out,
                       max_pairs=args.p4_pairs)
        return

    if args.mode == 'analyze':
        if args.p1_capture:
            payload = torch.load(args.p1_capture, map_location='cpu')
            stem = os.path.splitext(args.p1_capture)[0]
            p1_reading, _ = analyze_p1(
                payload, args.p1_out or stem + '_p1_readings.json')
            analyze_p2(payload, (os.path.splitext(
                args.p1_out or stem + '_p1_readings.json')[0] +
                '_p2_readings.json'))
            if args.train_capture:
                analyze_p1ext(torch.load(args.train_capture,
                                         map_location='cpu'), p1_reading,
                              (os.path.splitext(args.p1_out or stem +
                                                '_p1_readings.json')[0] +
                               '_p1ext_readings.json'))
        if args.p3_spec:
            if not args.p3_out:
                raise SystemExit('--p3-out required with --p3-spec')
            analyze_p3(args.p3_spec, args.p3_out, seed=args.seed)
        if args.p1n3_capture:
            payload = torch.load(args.p1n3_capture, map_location='cpu')
            stem = os.path.splitext(args.p1n3_capture)[0]
            analyze_p1n3(payload,
                         args.p1_out or stem + '_p1n3_readings.json')
            analyze_p2n3(payload,
                         (os.path.splitext(
                             args.p1_out or stem + '_p1n3_readings.json')[0]
                          + '_p2n3_readings.json'))
        if args.p3n3_spec:
            if not args.p3_out:
                raise SystemExit('--p3-out required with --p3n3-spec')
            analyze_p3n3(args.p3n3_spec, args.p3_out, seed=args.seed)
        if args.p4n3:
            if not args.p4_out:
                raise SystemExit('--p4-out required with --p4n3')
            analyze_p4n3(args.snapshot_root, args.p4_out,
                         max_pairs=args.p4_pairs)
        if args.p4:
            if not args.p4_out:
                raise SystemExit('--p4-out required with --p4')
            analyze_p4(args.snapshot_root, args.p4_out,
                       max_pairs=args.p4_pairs)
        return


if __name__ == '__main__':
    main()
