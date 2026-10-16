#!/usr/bin/env python3
"""Residual-scale / common-mode interventions on a FROZEN checkpoint (inference only).

Independent from the stage-0 battery (``probe_history_necessity.py``): this file
never rewrites stage-0 outputs and only intervenes on ONE tensor -- the current
frame's residual ``r_t = output_proj(z_t)`` inside
``MotionAlignedRSSMFusion.forward``::

    output = r_t + feat        # deployed
    scale_<alpha>:    output = alpha * r_t + feat
    common_beta_<b>:  output = (r_t - b * c) + feat      # c = calibration mean map

Explicitly NOT touched (this is the whole point of the probe):

  * ``h_t`` / ``z_t`` / ``posterior_mu`` / ``prior_mu`` computation
  * ``self.h_state`` / ``self.z_state`` write-back (which happens *after*
    ``output_proj`` and uses ``h_t``/``z_t``, never the projection output)
  * history replay inputs / number of history frames / validity masks

so what is measured is the *readout scale of the residual*, not state dynamics.
Two independent gates prove the isolation: ``state_norm_sha`` (per-sample h/z
norms over the whole run) and ``state_digest`` (sha256 of the raw h/z bytes of
the stored paired samples) must be identical across every arm, and
``state_sha`` (parameters + persistent buffers) must never change.

Arms
----
  reference                deployed path, no patch (full val)
  identity                 all plumbing, zero intervention (bit-exact gate)
  scale_0 .. scale_1.25    alpha in {0, .125, .25, .5, .75, 1.0, 1.25}
  common_beta_0/0.25/0.5/1.0     beta sweep with the 256-sample calibration map
  common_random_map_beta_1.0     same, but the map's spatial layout is permuted
  common_mapA_beta_1.0 / common_mapB_beta_1.0
                           map estimated from the even / odd calibration halves
                           (estimator-stability control)

Calibration / evaluation split (no leakage): the common-mode family evaluates
only on the samples NOT used to estimate the map, and ``common_beta_0`` provides
the matched no-op baseline for that subset.  Priority-1 (train-split
calibration) is NOT implemented here; the val split is used as
``--calibration-mode stride`` (default; evenly spaced, covers all val scenes) or
``prefix``.  The scale family needs no calibration and runs the full split.

Index handling: the loader always reads the ORIGINAL dataset object through
``IndexSubset`` (slicing ``dataset.data_infos`` would silently invalidate every
history frame -- see §104.37.8).  A *separate* dataset instance is used for
subset AP evaluation only, where ``data_infos`` is sliced because the evaluator
just reads ``info['annos']`` in order.

Recorded per arm: full predictions + AP (repo evaluator), per-sample
``raw/residual/output/delta`` norms (online aggregation, no h/z dumping),
paired ``feature_l2_vs_reference`` / ``head_l2_vs_reference`` on the 32 stored
paired samples, model ``state_sha``, ``state_norm_sha`` and ``state_digest``.

Usage
-----
  CUDA_VISIBLE_DEVICES=4 python me_rssm/sanity/probe_rssm_residual_intervention.py \
    --config configs/r4det/TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head_no2d_igdr.py \
    --checkpoint /data/lurui/work_dirs/fgfull_N4_no2d_igdr_2x4_24e_seed1/epoch_16.pth \
    --out-dir /data/lurui/work_dirs/fgfull_N4_no2d_igdr_2x4_24e_seed1/residual_intervention_ep16 \
    --calibration-count 256 --samples-per-gpu 4 --workers 2

Smoke (wiring only, deliberately no AP): ``--limit 24 --arms reference,identity,scale_0.5,common_beta_1.0``
"""

import argparse
import hashlib
import inspect
import json
import os
import random
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings('ignore')

import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Import-order contract (docs 104.38):
# ``mmdet3d/core/bbox/structures/{base_box3d,lidar_box3d,box_3d_mode}.py``
# snapshot ``training_old_version.get_old_version()`` **at import time**.
# The sibling probes imported below transitively pull those modules in, so a
# ``use_old_version()`` call made inside ``main()`` came too late: the process
# then ran the NEW box3d implementation, which (a) changed the dataloader GT
# payload seen by the workers and (b) changed the evaluator's
# ``convert_valid_bboxes`` scoring path (measured: -2.73 AP on the ep16
# reference, docs 104.38.3).  Pin the flag here, before any sibling import.
import training_old_version  # noqa: E402

training_old_version.use_old_version()

from me_rssm.sanity.probe_history_necessity import (  # noqa: E402
    flatten_head_outputs, fingerprint, paired_l2, sha256_file)
from me_rssm.sanity.probe_rssm_common_mode import IndexSubset  # noqa: E402

def legacy_box3d_flags():
    """Import-time ``TRAINING_OLD_VERSION`` snapshots that gate this battery.

    Any ``False`` here means the process is NOT comparable with the training
    logs: the box3d structures (and therefore ``convert_valid_bboxes`` while
    scoring) would silently use the new implementation.
    """
    import mmdet3d.core.bbox.structures.base_box3d as base_module
    import mmdet3d.core.bbox.structures.box_3d_mode as mode_module
    import mmdet3d.core.bbox.structures.lidar_box3d as lidar_module
    return dict(
        root=training_old_version.get_old_version(),
        base_box3d=getattr(base_module, 'TRAINING_OLD_VERSION', None),
        lidar_box3d=getattr(lidar_module, 'TRAINING_OLD_VERSION', None),
        box_3d_mode=getattr(mode_module, 'TRAINING_OLD_VERSION', None))


PRIMARY = 'pts_bbox/KITTI/Overall_3D_moderate'
PER_CLASS = {
    'Car': 'pts_bbox/KITTI/Car_3D_moderate_strict',
    'Truck': 'pts_bbox/KITTI/Truck_3D_moderate_strict',
    'Pedestrian': 'pts_bbox/KITTI/Pedestrian_3D_moderate_loose',
    'Cyclist': 'pts_bbox/KITTI/Cyclist_3D_moderate_loose',
}

SCALE_ARMS = ('scale_0', 'scale_0.125', 'scale_0.25', 'scale_0.5',
              'scale_0.75', 'scale_0.9', 'scale_1.0', 'scale_1.1',
              'scale_1.25', 'scale_1.5', 'scale_2.0', 'scale_3.0',
              'scale_4.0')
COMMON_BETA_ARMS = ('common_beta_0', 'common_beta_0.25', 'common_beta_0.5',
                    'common_beta_1.0')
COMMON_MAP_ARMS = ('common_random_map_beta_1.0', 'common_mapA_beta_1.0',
                   'common_mapB_beta_1.0')
ARMS = ('reference', 'identity') + SCALE_ARMS + COMMON_BETA_ARMS + COMMON_MAP_ARMS

# Decisive readings first: the scale curve and beta=1 answer the question early.
RUN_ORDER = ('reference', 'identity', 'scale_1.0', 'scale_0.5', 'scale_0.25',
             'scale_0.75', 'scale_0.125', 'scale_1.25', 'scale_0',
             'scale_0.9', 'scale_1.1', 'scale_1.5', 'scale_2.0', 'scale_3.0',
             'scale_4.0',
             'common_beta_0', 'common_beta_1.0', 'common_beta_0.5',
             'common_beta_0.25', 'common_random_map_beta_1.0',
             'common_mapA_beta_1.0', 'common_mapB_beta_1.0')
assert sorted(RUN_ORDER) == sorted(ARMS)

COMMON_MAPS = ('full', 'random_map', 'mapA', 'mapB')


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--arms', default='all', help='comma list or "all"')
    parser.add_argument('--limit', type=int,
                        help='prefix wiring smoke; deliberately NO AP')
    parser.add_argument('--calibration-count', type=int, default=256)
    parser.add_argument('--calibration-mode', default='stride',
                        choices=('stride', 'prefix'))
    parser.add_argument('--samples-per-gpu', type=int, default=4,
                        help='val batch size (default 4)')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--store-samples', type=int, default=32,
                        help='paired samples kept for feature/head L2 vs reference')
    parser.add_argument('--resume', action='store_true',
                        help='skip arms whose summary.json already exists')
    return parser.parse_args()


def parse_arm(arm):
    """Return (family, alpha, beta, map_name) for an arm name."""
    if arm in ('reference', 'identity'):
        return 'identity', None, None, None
    if arm.startswith('scale_'):
        return 'scale', float(arm[len('scale_'):]), None, None
    if arm in COMMON_BETA_ARMS:
        return 'common', 1.0, float(arm[len('common_beta_'):]), 'full'
    body = arm[len('common_'):]
    map_name, beta_txt = body.split('_beta_')
    return 'common', 1.0, float(beta_txt), map_name


def resolve_arm_list(raw_arms):
    """Validate ``--arms`` through parse_arm (any alpha / beta is allowed).

    ``all`` runs the full battery in RUN_ORDER; an explicit comma list keeps
    the caller's order so ad-hoc grids (e.g. ``scale_1.7``) run as asked.
    """
    if raw_arms == 'all':
        return list(RUN_ORDER)
    resolved, unknown = [], []
    for arm in [txt.strip() for txt in raw_arms.split(',') if txt.strip()]:
        try:
            family, _alpha, _beta, map_name = parse_arm(arm)
        except (TypeError, ValueError):
            unknown.append(arm)
            continue
        if family == 'common' and map_name not in COMMON_MAPS:
            unknown.append(arm)
            continue
        if arm not in resolved:
            resolved.append(arm)
    if unknown:
        raise SystemExit('unknown arms: ' + ', '.join(unknown))
    return resolved


def build_index_plan(total, args):
    """Calibration / evaluation / store indices (loader always sees originals)."""
    limit = args.limit if args.limit is not None else total
    full_indices = list(range(min(limit, total)))
    if args.limit is not None:
        n_calib = max(4, min(args.calibration_count, limit // 4))
        calib_indices = list(range(n_calib))
    elif args.calibration_mode == 'prefix':
        calib_indices = list(range(min(args.calibration_count, total)))
    else:
        n_calib = max(2, min(args.calibration_count, total))
        calib_indices = sorted(set(
            np.linspace(0, total - 1, n_calib).round().astype(int).tolist()))
    calib_set = set(calib_indices)
    eval_indices = [i for i in full_indices if i not in calib_set]
    # Paired-sample selection is restricted to indices whose batch is COMPLETE
    # in BOTH runs: cuDNN picks a different kernel for a partial batch, which
    # shifts conv results by ~1e-6 (measured: indices 22/23 of a 24-sample
    # smoke, B=2 vs B=4) and would break the cross-family state digest.
    spg = max(1, args.samples_per_gpu or 1)
    full_complete = (len(full_indices) // spg) * spg
    eval_complete = (len(eval_indices) // spg) * spg
    pos_full = {index: pos for pos, index in enumerate(full_indices)}
    pos_eval = {index: pos for pos, index in enumerate(eval_indices)}
    eligible = [index for index in eval_indices
                if pos_full[index] < full_complete
                and pos_eval[index] < eval_complete]
    n_store = max(2, min(args.store_samples, len(eligible)))
    store_positions = np.linspace(0, len(eligible) - 1, n_store)
    store_indices = sorted({eligible[int(round(p))] for p in store_positions})
    if len(store_indices) < n_store:
        # last-resort top-up (keeps the code total-length agnostic)
        for index in eligible:
            if len(store_indices) >= n_store:
                break
            if index not in store_indices:
                store_indices.append(index)
        store_indices = sorted(store_indices)
    return dict(
        total=total, full_indices=full_indices, calib_indices=calib_indices,
        mapA_indices=calib_indices[0::2], mapB_indices=calib_indices[1::2],
        eval_indices=eval_indices, store_indices=store_indices,
        batch_geometry=dict(
            samples_per_gpu=spg, full_batches=len(full_indices) // spg,
            full_tail=len(full_indices) - full_complete,
            eval_batches=len(eval_indices) // spg,
            eval_tail=len(eval_indices) - eval_complete,
            eligible_store_pool=len(eligible)))


class ArmState:
    """Online per-arm bookkeeping: norms, paired samples, isolation digests."""

    def __init__(self, arm, store_indices, arm_indices):
        self.arm = arm
        self.store_indices = set(store_indices)
        # position in this arm's run -> original dataset index (IndexSubset)
        self.arm_indices = list(arm_indices)
        self.batch_offset = 0
        self.current_input = None      # fusion input feat (B,C,H,W)
        self.current_residual = None   # output_proj(z_t), PRE-intervention
        self.current_premask = None    # feat + intervened residual
        self.records = {key: [] for key in
                        ('raw_norm', 'residual_norm', 'output_norm', 'delta_norm',
                         'residual_over_raw', 'output_over_raw')}
        self.state_row_list = []
        self.stored_features = {}
        self.stored_head_vectors = {}
        self.state_hasher = hashlib.sha256()
        self.state_digest_samples = 0
        self.n_evaluated = 0

    def record(self, out, model, fusion):
        raw = self.current_input.detach().float()
        res = self.current_residual.detach().float()
        post = out['pts_feats'][0].detach().float()
        pre = self.current_premask.detach().float()
        batch = raw.shape[0]
        if pre.shape != raw.shape:
            pre = pre.permute(0, 1, 3, 2)
        raw64, res64, pre64 = raw.double(), res.double(), pre.double()
        raw_norm = raw64.flatten(1).norm(dim=1)
        res_norm = res64.flatten(1).norm(dim=1)
        out_norm = pre64.flatten(1).norm(dim=1)
        delta_norm = (pre64 - raw64).flatten(1).norm(dim=1)
        post64 = post.double()
        if tuple(post64.shape[2:]) != tuple(raw64.shape[2:]):
            post64 = post64.permute(0, 1, 3, 2)  # detector (B,C,W,H) -> (B,C,H,W)
        for i in range(batch):
            index = self.arm_indices[self.batch_offset + i]
            self.records['raw_norm'].append(float(raw_norm[i]))
            self.records['residual_norm'].append(float(res_norm[i]))
            self.records['output_norm'].append(float(out_norm[i]))
            self.records['delta_norm'].append(float(delta_norm[i]))
            self.records['residual_over_raw'].append(
                float(res_norm[i] / raw_norm[i]) if raw_norm[i] > 0 else None)
            self.records['output_over_raw'].append(
                float(out_norm[i] / raw_norm[i]) if raw_norm[i] > 0 else None)
            # Isolation: h/z are written back from h_t/z_t, so they must not
            # depend on the residual intervention at all.
            h_norm = float(fusion.h_state[i].detach().float().norm())
            z_norm = float(fusion.z_state[i].detach().float().norm())
            self.state_row_list.append((index, h_norm, z_norm))
            if index in self.store_indices:
                self.stored_features[index] = post[i].to(torch.float16).cpu()
                head = model.pts_bbox_head([post[i:i + 1]],
                                           cls_logit_residual=None)
                self.stored_head_vectors[index] = \
                    flatten_head_outputs(head).to(torch.float16).cpu()
                for state in (fusion.h_state, fusion.z_state):
                    arr = np.ascontiguousarray(
                        state[i].detach().float().cpu().numpy())
                    self.state_hasher.update(arr.tobytes())
                self.state_digest_samples += 1
            self.n_evaluated += 1

    def summary(self):
        rows = np.asarray(self.state_row_list, dtype=np.float64)
        out = {}
        for name, values in self.records.items():
            arr = np.asarray([v for v in values if v is not None],
                             dtype=np.float64)
            arr = arr[np.isfinite(arr)]
            if not arr.size:
                out[name] = None
                continue
            out[name] = dict(
                n=int(arr.size), mean=float(arr.mean()),
                median=float(np.median(arr)),
                p10=float(np.percentile(arr, 10)),
                p90=float(np.percentile(arr, 90)),
                max=float(arr.max()))
        if rows.size:
            out['h_norm'] = dict(mean=float(rows[:, 1].mean()),
                                 min=float(rows[:, 1].min()),
                                 max=float(rows[:, 1].max()))
            out['z_norm'] = dict(mean=float(rows[:, 2].mean()),
                                 min=float(rows[:, 2].min()),
                                 max=float(rows[:, 2].max()))
        out['n_samples'] = int(rows.shape[0]) if rows.size else 0
        out['state_norm_sha'] = hashlib.sha256(
            np.ascontiguousarray(rows).tobytes()).hexdigest()
        # Store-subset digest: identical index set in EVERY arm, so this is the
        # cross-arm isolation gate (full-run rows differ between families).
        keep = np.isin(rows[:, 0], np.asarray(sorted(self.store_indices),
                                              dtype=np.float64))
        store_rows = rows[keep]
        out['state_store_norm_sha'] = hashlib.sha256(
            np.ascontiguousarray(store_rows[:, 1:]).tobytes()).hexdigest()
        out['state_store_rows'] = int(store_rows.shape[0])
        # keep the raw per-index (h_norm, z_norm) values: they are the cheapest
        # way to tell a structural difference from float noise when two arms of
        # different index families are compared
        out['state_store_norms'] = [[int(row[0]), row[1], row[2]]
                                    for row in store_rows]
        out['state_digest'] = self.state_hasher.hexdigest()
        out['state_digest_samples'] = self.state_digest_samples
        return out


def residual_hook_factory(state, family, alpha, beta, common_map, book):
    """Patch ``output_proj``'s OUTPUT only; history replay is returned as-is."""

    def hook(module, inputs, output):
        if book['role'] != 'current':
            return output
        state.current_residual = output.detach()
        if family == 'identity':
            return output
        residual = output.float()
        if family == 'scale':
            residual = alpha * residual
        else:
            # common_map is already float32 on the compute device (moved once
            # per arm); never transfer it per forward call.
            residual = residual - beta * common_map.unsqueeze(0)
        return residual.to(dtype=output.dtype)

    return hook


def install_arm(model, arm, plan, maps, arm_indices):
    """Install one counterfactual. Returns (state, restore)."""
    fusion = model.temporal_fusion
    family, alpha, beta, map_name = parse_arm(arm)
    common_map = None
    if family == 'common':
        if maps is None:
            raise RuntimeError('calibration maps required for ' + arm)
        device = next(fusion.parameters()).device
        common_map = maps[map_name].detach().float().to(device)
    state = ArmState(arm, plan['store_indices'], arm_indices)
    book = {'role': None}
    orig_forward = fusion.forward
    orig_extract = model.extract_feat
    extract_sig = inspect.signature(orig_extract)

    def extract_wrapped(*args, **kwargs):
        bound = extract_sig.bind(*args, **kwargs)
        bound.apply_defaults()
        role = 'current' if bound.arguments['feat_or_dict'] == 1 else 'history'
        book['role'] = role
        try:
            out = orig_extract(*args, **kwargs)
        finally:
            book['role'] = None
        if role == 'current':
            state.record(out, model, fusion)
        return out

    def forward_wrapped(feat, **kwargs):
        role = book['role']
        out = orig_forward(feat, **kwargs)
        if role == 'current' and isinstance(out, (tuple, list)):
            state.current_input = feat
            state.current_premask = out[0]
        return out

    handle = fusion.output_proj.register_forward_hook(
        residual_hook_factory(state, family, alpha, beta, common_map, book))
    model.extract_feat = extract_wrapped
    fusion.forward = forward_wrapped

    def restore():
        handle.remove()
        if 'forward' in fusion.__dict__:
            del fusion.__dict__['forward']
        if 'extract_feat' in model.__dict__:
            del model.__dict__['extract_feat']

    return state, restore


def calibrate_common_maps(model, dataset, parallel, plan, args, config_path,
                          checkpoint):
    """One pass over the calibration indices; online accumulation only."""
    fusion = model.temporal_fusion
    book = {'role': None}
    acc = {'full': None, 'mapA': None, 'mapB': None}
    counters = {'full': 0, 'mapA': 0, 'mapB': 0}
    residual_norms = []
    position = {'value': 0}
    orig_extract = model.extract_feat
    extract_sig = inspect.signature(orig_extract)

    def extract_wrapped(*args, **kwargs):
        bound = extract_sig.bind(*args, **kwargs)
        bound.apply_defaults()
        book['role'] = 'current' if bound.arguments['feat_or_dict'] == 1 \
            else 'history'
        try:
            return orig_extract(*args, **kwargs)
        finally:
            book['role'] = None

    map_a_positions = set(range(0, len(plan['calib_indices']), 2))

    def hook(module, inputs, output):
        if book['role'] != 'current':
            return output
        x = output.detach().float()
        start = position['value']
        for j in range(x.shape[0]):
            pos = start + j
            row = x[j].cpu()
            acc['full'] = row.clone() if acc['full'] is None \
                else acc['full'] + row
            counters['full'] += 1
            if pos in map_a_positions:
                acc['mapA'] = row.clone() if acc['mapA'] is None \
                    else acc['mapA'] + row
                counters['mapA'] += 1
            else:
                acc['mapB'] = row.clone() if acc['mapB'] is None \
                    else acc['mapB'] + row
                counters['mapB'] += 1
            residual_norms.append(float(row.double().norm()))
        position['value'] = start + x.shape[0]
        return output

    handle = fusion.output_proj.register_forward_hook(hook)
    model.extract_feat = extract_wrapped
    maps = None
    started = time.time()
    try:
        fusion.reset_state()
        loader = build_loader(dataset, plan['calib_indices'], args)
        for data in loader:
            with torch.no_grad():
                parallel(return_loss=False, rescale=True, **data)
    finally:
        handle.remove()
        if 'extract_feat' in model.__dict__:
            del model.__dict__['extract_feat']
    if counters['full'] != len(plan['calib_indices']):
        raise AssertionError('calibration count mismatch: %d vs %d'
                             % (counters['full'], len(plan['calib_indices'])))
    full = acc['full'] / counters['full']
    map_a = acc['mapA'] / max(1, counters['mapA'])
    map_b = acc['mapB'] / max(1, counters['mapB'])
    generator = torch.Generator().manual_seed(0)
    flat = full.reshape(-1)
    random_map = flat[torch.randperm(flat.numel(), generator=generator)] \
        .reshape_as(full)
    maps = dict(full=full, mapA=map_a, mapB=map_b, random_map=random_map)
    meta = dict(
        n=counters['full'], mode=args.calibration_mode,
        indices=plan['calib_indices'], mapA_n=counters['mapA'],
        mapB_n=counters['mapB'], shape=list(full.shape),
        seconds=time.time() - started,
        residual_norm=dict(mean=float(np.mean(residual_norms)),
                           median=float(np.median(residual_norms))),
        map_sha={key: sha256_bytes(value) for key, value in maps.items()},
        map_rms={key: float(value.double().pow(2).mean().sqrt())
                 for key, value in maps.items()},
        map_abs_mean={key: float(value.double().abs().mean())
                      for key, value in maps.items()},
        random_map_seed=0,
        note='maps are means of output_proj(z_t) over CURRENT frames only; '
             'shape is the fusion (C,H,W) layout',
        config=str(Path(config_path).resolve()),
        checkpoint=str(Path(checkpoint).resolve()))
    return maps, meta


def sha256_bytes(tensor):
    array = np.ascontiguousarray(tensor.detach().float().cpu().numpy())
    return hashlib.sha256(array.tobytes()).hexdigest()


def build_loader(dataset, indices, args):
    from mmdet3d.datasets import build_dataloader
    return build_dataloader(
        IndexSubset(dataset, indices), samples_per_gpu=args.samples_per_gpu,
        workers_per_gpu=args.workers, dist=False, shuffle=False, seed=0)


def main():
    args = parse_args()
    arm_list = resolve_arm_list(args.arms)

    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if visible not in ('4', '5', '6', '7'):
        raise SystemExit(
            'set CUDA_VISIBLE_DEVICES to exactly one of 4,5,6,7 '
            '(4 = idle probe GPU; 5/6/7 only when no formal run is training)')

    flags = legacy_box3d_flags()
    if not all(value is True for value in flags.values()):
        raise SystemExit(
            'box3d TRAINING_OLD_VERSION not pinned before import: %r' % flags)
    import mmcv
    from mmcv import Config
    from mmcv.parallel import MMDataParallel
    from mmcv.runner import load_checkpoint
    from mmdet3d.datasets import build_dataset
    from mmdet3d.models import build_model
    from me_rssm.sanity.eval_dump_c import eval_kwargs_from_cfg
    try:
        from mmdet.utils import compat_cfg, setup_multi_processes
    except ImportError:  # pragma: no cover
        from mmdet3d.utils import compat_cfg, setup_multi_processes

    raw_cfg = Config.fromfile(args.config)
    raw_val_spg = raw_cfg.data.get('val', {}).get('samples_per_gpu')
    cfg = compat_cfg(raw_cfg)
    setup_multi_processes(cfg)
    cfg.model.pretrained, cfg.model.train_cfg = None, None
    cfg.data.val.test_mode = True
    dataset = build_dataset(cfg.data.val)
    eval_dataset = build_dataset(cfg.data.val)  # eval-only; data_infos sliced
    assert eval_dataset is not dataset
    original_infos = list(dataset.data_infos)
    if not args.samples_per_gpu:
        args.samples_per_gpu = raw_val_spg or 1
    plan = build_index_plan(len(dataset), args)

    cfg.model.meta_info = dict(
        project_name=Path(args.config).stem,
        figures_path='/tmp/r4det_residual_intervention_figures')
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    load_checkpoint(model, args.checkpoint, map_location='cpu', strict=True)
    model.CLASSES = dataset.CLASSES
    model.eval()
    parallel = MMDataParallel(model, device_ids=[0])
    parallel.cuda(0).eval()

    fusion = model.temporal_fusion
    if type(fusion).__name__ != 'MotionAlignedRSSMFusion':
        raise ValueError('standard mainline MotionAlignedRSSMFusion expected')
    if not hasattr(fusion, 'output_proj'):
        raise ValueError('fusion.output_proj not found')
    if not hasattr(model, 'pts_bbox_head') or model.pts_bbox_head is None:
        raise ValueError('pts_bbox_head required for head-level paired L2')
    head = model.pts_bbox_head
    if getattr(fusion, 'cls_residual_enabled', False):
        raise ValueError('semantic-readout arms are out of scope')
    if model.ped_center_head is not None or not head.use_sigmoid_cls or \
            not head.use_direction_classifier:
        raise ValueError('only the standard sigmoid Anchor3DHead is supported')

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'figures').mkdir(exist_ok=True)
    report_path = out_dir / 'report.json'
    state_sha = fingerprint(model.state_dict())
    sources = {str(Path(p).resolve()): sha256_file(p) for p in (
        args.config, args.checkpoint, __file__,
        ROOT / 'me_rssm/sanity/probe_history_necessity.py',
        ROOT / 'me_rssm/sanity/probe_rssm_common_mode.py',
        ROOT / 'me_rssm/sanity/eval_dump_c.py',
        ROOT / 'mmdet3d/models/detectors/R4Det.py',
        ROOT / 'mmdet3d/models/fusion_layers/rssm_fusion.py',
        ROOT / 'mmdet3d/datasets/TJ4D_dataset.py',
        ROOT / 'mmdet3d/core/evaluation/kitti_utils/eval.py',
        ROOT / 'mmdet3d/core/bbox/structures/base_box3d.py',
        ROOT / 'mmdet3d/core/bbox/structures/lidar_box3d.py',
        ROOT / 'mmdet3d/core/bbox/structures/box_3d_mode.py')}

    report = dict(
        scope='residual scale / common-mode intervention (stage-0 follow-up)',
        status='running', config=str(Path(args.config).resolve()),
        checkpoint=str(Path(args.checkpoint).resolve()),
        checkpoint_epoch=int(Path(args.checkpoint).stem.split('_')[-1]),
        cuda_visible_devices=visible, state_sha=state_sha, sources=sources,
        legacy_box3d_flags=flags,
        arms={}, feature_level={}, ap_deltas={}, checks={}, maps={},
        plan=dict(
            total=plan['total'], calibration=dict(
                mode=args.calibration_mode, count=len(plan['calib_indices']),
                indices=plan['calib_indices']),
            eval_count=len(plan['eval_indices']),
            store_indices=plan['store_indices'],
            batch_geometry=plan['batch_geometry'],
            note='scale/reference/identity run the FULL split; common_* arms run '
                 'only the calibration-disjoint eval subset (common_beta_0 is '
                 'their matched baseline)'),
        samples_per_gpu=args.samples_per_gpu, workers=args.workers,
        smoke=args.limit is not None)

    def save_report():
        with open(report_path, 'w') as handle:
            json.dump(report, handle, indent=2, sort_keys=True)

    save_report()
    reference_result = None
    reference_stored = None
    baseline_by_family = {}
    maps = None
    started_all = time.time()
    try:
        for arm in arm_list:
            arm_dir = out_dir / arm
            if args.resume and (arm_dir / 'summary.json').exists():
                print('[resume] skip ' + arm)
                with open(arm_dir / 'summary.json') as handle:
                    row = json.load(handle)
                report['arms'][arm] = row
                save_report()
                continue
            arm_dir.mkdir(exist_ok=True)
            family, _, _, _ = parse_arm(arm)
            arm_indices = plan['eval_indices'] if family == 'common' \
                else plan['full_indices']
            if family == 'common' and maps is None:
                print('[calibration] one pass over %d indices'
                      % len(plan['calib_indices']))
                maps, map_meta = calibrate_common_maps(
                    model, dataset, parallel, plan, args, args.config,
                    args.checkpoint)
                torch.save(maps, str(out_dir / 'common_maps.pt'))
                report['maps'] = map_meta
                save_report()
            random.seed(0)
            np.random.seed(0)
            torch.manual_seed(0)
            torch.cuda.manual_seed_all(0)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            fusion.reset_state()
            loader = build_loader(dataset, arm_indices, args)
            state, restore = install_arm(model, arm, plan, maps, arm_indices)
            outputs, input_shas = [], []
            started = time.time()
            progress = mmcv.ProgressBar(len(arm_indices))
            try:
                for data in loader:
                    state.batch_offset = len(outputs)
                    input_shas.append(fingerprint(data))
                    with torch.no_grad():
                        results = parallel(
                            return_loss=False, rescale=True, **data)
                    outputs.extend(results)
                    progress.update(len(results))
            finally:
                restore()
            print()
            if len(outputs) != len(arm_indices):
                raise AssertionError('prediction/index length mismatch for ' + arm)
            if fingerprint(model.state_dict()) != state_sha:
                raise AssertionError('parameters or persistent buffers changed')
            for path, expected in report['sources'].items():
                if sha256_file(path) != expected:
                    raise AssertionError('source changed during run: ' + path)
            row = dict(
                seconds=time.time() - started, n=len(outputs),
                evaluated_indices=len(arm_indices),
                prediction_sha=fingerprint(outputs), input_sha=input_shas,
                metrics=state.summary())
            stored = dict(features=state.stored_features,
                          heads=state.stored_head_vectors)
            row['ap'] = None
            row['primary_3d_moderate'] = None
            if args.limit is None:
                if arm_indices == plan['full_indices']:
                    row['ap'] = dataset.evaluate(
                        outputs, **eval_kwargs_from_cfg(cfg, 'bbox'))
                else:
                    eval_dataset.data_infos = [original_infos[i]
                                               for i in arm_indices]
                    row['ap'] = eval_dataset.evaluate(
                        outputs, **eval_kwargs_from_cfg(cfg, 'bbox'))
                row['primary_3d_moderate'] = row['ap'].get(PRIMARY)
                with open(arm_dir / 'ap.json', 'w') as handle:
                    json.dump(row['ap'], handle, indent=2, sort_keys=True)
            mmcv.dump(outputs, str(arm_dir / 'predictions.pkl'))
            with open(arm_dir / 'summary.json', 'w') as handle:
                json.dump(row, handle, indent=2, sort_keys=True)
            if arm == 'reference':
                reference_result, reference_stored = row, stored
                torch.save(state.stored_features,
                           str(arm_dir / 'stored_features.pt'))
                torch.save(state.stored_head_vectors,
                           str(arm_dir / 'stored_head_vectors.pt'))
            else:
                if reference_stored is not None:
                    report['feature_level'][arm] = paired_l2(
                        stored, reference_stored)
                baseline = baseline_by_family.get(family)
                if family == 'scale':
                    # The scale family's matched no-op is alpha=1.0, whose
                    # deployed predictions are bit-identical to the reference
                    # arm (both parse as family 'identity'), and the reference
                    # arm always runs first. Anchoring here keeps the deltas
                    # meaningful when a sweep does not contain scale_1.0 --
                    # otherwise the first scale arm silently becomes the base.
                    baseline = baseline_by_family.get('identity', baseline)
                if baseline is not None and row['ap'] is not None \
                        and baseline.get('ap') is not None:
                    base_ap = baseline['ap']
                    report['ap_deltas'][arm] = {
                        key: row['ap'][key] - base_ap[key]
                        for key in base_ap
                        if isinstance(base_ap[key], (int, float))
                        and isinstance(row['ap'].get(key), (int, float))}
                    report['ap_deltas'][arm]['--primary--'] = \
                        row['primary_3d_moderate'] - \
                        baseline['primary_3d_moderate']
                if arm in ('identity', 'scale_1.0') and reference_result:
                    exact = row['prediction_sha'] == \
                        reference_result['prediction_sha']
                    report['checks'][arm] = dict(
                        bit_exact=bool(exact),
                        reference_sha=reference_result['prediction_sha'],
                        arm_sha=row['prediction_sha'])
                    if not exact:
                        raise AssertionError(
                            arm + ' changed deployed predictions')
            report['arms'][arm] = row
            if family not in baseline_by_family:
                baseline_by_family[family] = row
            # state-isolation gate across every arm finished so far: compare on
            # the fixed store-subset index set (full-run rows differ between the
            # full-split and the calibration-disjoint subset families).
            norm_shas = {name: (value['metrics'] or {}).get(
                'state_store_norm_sha') for name, value in report['arms'].items()}
            digest = {name: (value['metrics'] or {}).get('state_digest')
                      for name, value in report['arms'].items()}
            inputs = {}
            for name, value in report['arms'].items():
                item_family = parse_arm(name)[0]
                inputs.setdefault(item_family, {})[name] = value.get('input_sha')
            input_identity = {
                item_family: len({json.dumps(sha, sort_keys=True)
                                  for sha in per_family.values()}) == 1
                for item_family, per_family in inputs.items()}
            report['checks']['state_isolation'] = dict(
                all_state_store_norm_sha_equal=len(set(norm_shas.values())) == 1,
                all_state_digest_equal=len(set(digest.values())) == 1,
                state_store_norm_sha=norm_shas, state_digest=digest,
                input_sha_identical_within_family=input_identity,
                note='h_t/z_t write-back is downstream of output_proj, so every '
                     'residual intervention must leave the state trajectory '
                     'bit-identical; input_sha compares the loaded batches '
                     'within each index family')
            save_report()
            del outputs, stored
            torch.cuda.empty_cache()
        report['status'] = 'smoke_complete_no_ap' if args.limit is not None \
            else 'full_val_complete'
        report['seconds_total'] = time.time() - started_all
    except BaseException as error:
        report.update(status='failed',
                      error=type(error).__name__ + ': ' + str(error))
        save_report()
        raise
    save_report()

    print('\n[residual intervention] ' + report['status'])
    for arm in arm_list:
        row = report['arms'].get(arm, {})
        primary = row.get('primary_3d_moderate')
        delta = report['ap_deltas'].get(arm, {}).get('--primary--')
        metrics = row.get('metrics') or {}
        ratio = (metrics.get('residual_over_raw') or {}).get('mean')
        print('  {:26s} 3D_mod={:>8s} d={:>8s} res/raw={:>7s}'.format(
            arm,
            'n/a' if primary is None else format(primary, '.4f'),
            'n/a' if delta is None else format(delta, '+.4f'),
            'n/a' if ratio is None else format(ratio, '.3f')))
    print('\n[isolation] ' + json.dumps(
        {key: value for key, value in
         report['checks'].get('state_isolation', {}).items()
         if key.startswith('all_')}))
    print('[json] %s' % report_path)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
