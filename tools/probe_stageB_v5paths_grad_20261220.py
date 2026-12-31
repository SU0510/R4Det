#!/usr/bin/env python
"""Training-mode per-loss RSSM gradient attribution probe (read-only).

Isolates each RSSM-relevant loss term of one training forward pass and reads
the parameter-gradient norm / RMS of the RSSM sub-modules for that term:

  trunk (bptt0 + future_write, 3D boxes ON):
      L_det (3D head loss from pts_bbox_head.loss), L_KL, L_recon, L_fw,
      L_props_latter, L_props_former (sanity: pre-fusion, RSSM grad must be 0)
  Stage A predictive (bptt2, forecast + posterior recon, 3D boxes OFF):
      L_forecast, L_post_recon, L_KL, L_props_latter, L_props_former

Method:
  * One real training batch per scored step (bs=2, train-mode forward_train,
    same pipeline as the run; depth-loss computation is stubbed to {} because
    it sits before the RSSM and would only add non-RSSM graph/memory).
  * For each isolated term: zero all grads, term.backward(retain_graph=True),
    read p.grad per module group, zero again.  (.backward + .grad is required:
    the bptt2/fw _FutureStateCheckpoint delivers parameter gradients as a side
    effect of its backward recompute, so autograd.grad(inputs=params) would
    miss them.)
  * KL raw counterfactual: repeat the same batch/seed forward with
    fusion.free_nats=0 and isolate L_KL -- gives the unclamped prior gradient
    and the suppression factor of the free-nats clamp.
  * BN running buffers are restored after the probe; no checkpoint is written.

Usage (from repo root, one free GPU):
  CUDA_VISIBLE_DEVICES=<uuid> OMP_NUM_THREADS=4 \
    /home/lurui/envs/miniforge3/envs/r4det/bin/python \
    tools/probe_rssm_grad_attribution_20261217.py \
    --config <cfg> --ckpt <ckpt> --batches <n> --out <json>
"""
import argparse
import gc
import hashlib
import json
import math
import os
import random
import sys
import time
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

# Legacy box3d structures must be active before mmdet3d imports (training path).
import training_old_version  # noqa: E402
training_old_version.use_old_version()

torch.set_num_threads(4)

MODULE_GROUPS = [
    'output_proj',
    'posterior_mu',
    'posterior_logstd',
    'encoder',
    'transition',
    'prior_mu',
    'prior_logstd',
    'decoder',
    'occ_pred_head',
    'posterior_occ_head',
    'prior_occ_head',
    'prior_occ_cont_head',
    'aligned_prior_readout',
    'aligned_prior_gate',
    'history_gate',
    'align_h_deform_conv',
    'align_z_deform_conv',
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--ckpt', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--batches', type=int, default=8)
    p.add_argument('--scan-cap', type=int, default=400)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--no-kl-raw', action='store_true')
    p.add_argument('--cfg-options', nargs='+', default=None)
    return p.parse_args()


def unwrap(v):
    from mmcv.parallel import DataContainer
    if isinstance(v, DataContainer):
        return v.data
    if isinstance(v, (list, tuple)):
        return [unwrap(x) for x in v]
    if isinstance(v, dict):
        return {k: unwrap(x) for k, x in v.items()}
    return v


def to_dev(v, dev):
    if torch.is_tensor(v):
        return v.to(dev, non_blocking=False)
    if isinstance(v, (list, tuple)):
        return [to_dev(x, dev) for x in v]
    if isinstance(v, dict):
        return {k: to_dev(x, dev) for k, x in v.items()}
    return v


def _flat_mean(v):
    """Runner-style flatten: tensor -> mean(); list -> sum of per-element
    mean(); non-tensor -> None.  Keeps autograd graph."""
    if isinstance(v, (list, tuple)):
        total = None
        for x in v:
            y = _flat_mean(x)
            if y is None:
                continue
            total = y if total is None else total + y
        return total
    if torch.is_tensor(v):
        return v.mean()
    return None


def _dict_loss_sum(d):
    """Sum all keys containing 'loss' (substring) in a loss dict, like the
    trainer's _parse_losses_fused selector.  Returns (tensor, parts)."""
    total = None
    parts = {}
    if not isinstance(d, dict):
        return None, parts
    for k, v in d.items():
        if not isinstance(k, str) or 'loss' not in k:
            continue
        t = _flat_mean(v)
        if t is None:
            continue
        parts[k] = float(t.detach().cpu())
        total = t if total is None else total + t
    return total, parts


def _scalar(v):
    if torch.is_tensor(v):
        if v.numel() == 1:
            return float(v.detach().cpu().reshape(()))
        return float(v.detach().float().mean().cpu())
    return None


def _stats_from_losses(losses):
    out = {}
    for k, v in losses.items():
        if isinstance(k, str) and k.startswith('stat_'):
            s = _scalar(v)
            if s is not None:
                out[k] = s
    return out


def build_groups(fusion, model=None):
    groups = {}
    mods = {}
    for name in MODULE_GROUPS:
        mod = getattr(fusion, name, None)
        if isinstance(mod, torch.nn.Module):
            mods[name] = mod
    if model is not None:
        _head = getattr(model, 'pts_bbox_head', None)
        if _head is not None:
            _pr = getattr(_head, 'prior_readout', None)
            if isinstance(_pr, torch.nn.Module):
                mods['prior_readout'] = _pr
    mods['rssm_all'] = fusion
    for name, mod in mods.items():
        ps = [p for p in mod.parameters() if p.requires_grad]
        groups[name] = {
            'params': ps,
            'numel': int(sum(p.numel() for p in ps)),
            'n_params': len(ps),
        }
    return groups


def read_group_grads(groups):
    res = {}
    for name, info in groups.items():
        sq = 0.0
        n_grad = 0
        for p in info['params']:
            g = p.grad
            if g is None:
                continue
            n_grad += 1
            sq += float(g.detach().double().pow(2).sum().cpu())
        norm = math.sqrt(sq)
        numel = info['numel']
        res[name] = {
            'grad_norm': norm,
            'grad_rms': (norm / math.sqrt(numel)) if numel else 0.0,
            'numel': numel,
            'n_params': info['n_params'],
            'n_grad_params': n_grad,
        }
    return res


def main():
    args = parse_args()
    report = {'config': args.config, 'ckpt': args.ckpt,
              'batches_requested': args.batches, 'seed': args.seed}
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    from mmcv import Config
    from mmdet3d.models import build_model
    from mmdet3d.datasets import build_dataset

    cfg = Config.fromfile(args.config)
    if args.cfg_options:
        import ast
        overrides = {}
        for item in args.cfg_options:
            k, v = item.split('=', 1)
            try:
                v = ast.literal_eval(v)
            except Exception:
                pass
            overrides[k] = v
        cfg.merge_from_dict(overrides)
    cfg.model.update(meta_info={'figures_path': '/tmp/grad_attr_figures',
                                'project_name': 'tj4d'})
    os.makedirs('/tmp/grad_attr_figures', exist_ok=True)
    model = build_model(cfg.model)
    ckpt = torch.load(args.ckpt, map_location='cpu')
    sd = ckpt.get('state_dict', ckpt)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    report['load'] = {
        'missing': list(missing)[:20], 'n_missing': len(missing),
        'unexpected': list(unexpected)[:20], 'n_unexpected': len(unexpected),
    }
    _allowed_missing = (
        'temporal_fusion.history_gate.',
        'temporal_fusion.aligned_prior_readout.',
        'temporal_fusion.aligned_prior_gate.',
        'pts_bbox_head.prior_readout.',
    )
    disallowed = [k for k in missing
                  if not k.startswith(_allowed_missing)]
    report['load']['missing_disallowed'] = disallowed[:20]
    if disallowed:
        raise RuntimeError('missing keys: %s' % disallowed[:10])

    fusion = model.temporal_fusion
    assert fusion is not None
    # Steady-state KL weight (trunk schedule ramps to 1.0 by ep8; Stage A pins 1.0).
    fusion.kl_scale = 1.0
    model.cuda().train()
    dev = next(model.parameters()).device
    report['env'] = {
        'python': sys.version.split()[0], 'torch': torch.__version__,
        'cuda_device': torch.cuda.get_device_name(0),
        'gpu_uuid': os.environ.get('CUDA_VISIBLE_DEVICES', ''),
        'config_sha256': sha256(args.config),
        'ckpt_sha256': sha256(args.ckpt),
    }
    report['model'] = {
        'fusion_class': type(fusion).__name__,
        'seq_len': int(model.seq_len),
        'rssm_bptt_steps': int(getattr(model, 'rssm_bptt_steps', -1)),
        'use_box3d_supervision': bool(
            getattr(model, 'use_box3d_supervision', False)),
        'use_props_supervision': bool(
            getattr(model, 'use_props_supervision', False)),
        'use_depth_supervision': bool(
            getattr(model, 'use_depth_supervision', False)),
        'use_msk2d_supervision': bool(
            getattr(model, 'use_msk2d_supervision', False)),
        'free_nats': float(fusion.free_nats),
        'kl_scale': float(fusion.kl_scale),
        'has_future_write': getattr(fusion, 'future_write_cfg', None)
        is not None,
        'has_forecast': getattr(fusion, 'forecast_cfg', None) is not None,
        'has_posterior_recon': getattr(fusion, 'posterior_occ_cfg', None)
        is not None,
    }
    is_stageA = (getattr(fusion, 'forecast_cfg', None) is not None)

    # Depth loss sits before the RSSM and only adds non-RSSM graph/memory.
    if getattr(model, 'depth_net', None) is not None:
        model.depth_net.get_depth_loss = lambda *a, **k: {}

    # Snapshot BN running buffers (train-mode forwards update them).
    bn_snapshot = {}
    for name, buf in model.named_buffers():
        if 'running_' in name or name.endswith('num_batches_tracked'):
            bn_snapshot[name] = buf.detach().clone()

    def restore_bn():
        with torch.no_grad():
            for name, buf in model.named_buffers():
                if name in bn_snapshot and buf.shape == bn_snapshot[name].shape:
                    buf.copy_(bn_snapshot[name])

    def clear_graph_stashes():
        """Drop graph-carrying tensors that forward passes stash on modules.

        train-mode forwards leave differentiable intermediates on the fusion
        and detector attributes (h_state/z_state, _post_recon_logits,
        _hist_frame_*, _last_kl_per_sample, _highres_radar_scatter, ...);
        without clearing them a second probe forward keeps the first graph
        alive and OOMs at 24 GiB.  Parameters/buffers live in _parameters /
        _buffers and are untouched.
        """
        fusion_mod = getattr(model, 'temporal_fusion', None)
        if fusion_mod is not None and hasattr(fusion_mod, 'reset_state'):
            try:
                fusion_mod.reset_state()
            except Exception:
                pass

        def _has_graph_tensor(obj, depth=0, seen=None):
            if depth > 5:
                return False
            if seen is None:
                seen = set()
            if torch.is_tensor(obj):
                return obj.grad_fn is not None
            if id(obj) in seen:
                return False
            seen.add(id(obj))
            if isinstance(obj, (list, tuple)):
                return any(_has_graph_tensor(x, depth + 1, seen)
                           for x in obj[:200])
            if isinstance(obj, dict):
                return any(_has_graph_tensor(x, depth + 1, seen)
                           for x in list(obj.values())[:200])
            return False

        skip = {'_parameters', '_buffers', '_modules', '_forward_hooks',
                '_forward_pre_hooks', '_backward_hooks', '_backward_pre_hooks',
                '_state_dict_hooks', '_state_dict_pre_hooks',
                '_load_state_dict_pre_hooks', '_load_state_dict_post_hooks'}
        for m in model.modules():
            for attr, val in list(vars(m).items()):
                if attr in skip:
                    continue
                if _has_graph_tensor(val):
                    setattr(m, attr, None)

    groups = build_groups(fusion, model)
    if hasattr(fusion, 'posterior_occ_loss'):
        def _probe_post_loss(self, logits, occ, vel, z, rcs, mask):
            weight = torch.where(
                occ > 0.5,
                torch.full_like(occ, fusion.posterior_occ_fg_alpha),
                torch.ones_like(occ))
            l_occ = F.binary_cross_entropy_with_logits(
                logits[:, 0:1], occ, weight=weight, reduction='mean')

            def _ml1(pred, tgt):
                diff = (pred - tgt).abs() * mask
                if fusion.posterior_masked_l1_norm == 'global':
                    return diff.sum() / diff.numel()
                return diff.sum() / mask.sum().clamp(min=1.0)

            l_vel = _ml1(logits[:, 1:2], vel)
            l_z = _ml1(logits[:, 2:3], z)
            l_rcs = _ml1(logits[:, 3:4], rcs)
            w = fusion.posterior_occ_loss_weight
            w_occ = getattr(fusion, 'posterior_occ_weight', 1.0)
            comps = {
                'L_post_occ': w * w_occ * l_occ,
                'L_post_vel': w * fusion.posterior_vel_weight * l_vel,
                'L_post_z': w * fusion.posterior_z_weight * l_z,
                'L_post_rcs': w * fusion.posterior_rcs_weight * l_rcs,
            }
            ch = getattr(fusion, '_probe_post_channel', 'all')
            if ch == 'occ':
                return comps['L_post_occ']
            if ch == 'vel':
                return comps['L_post_vel']
            if ch == 'z':
                return comps['L_post_z']
            if ch == 'rcs':
                return comps['L_post_rcs']
            return (comps['L_post_occ'] + comps['L_post_vel']
                    + comps['L_post_z'] + comps['L_post_rcs'])

        fusion.posterior_occ_loss = types.MethodType(
            _probe_post_loss, fusion)
    report['groups'] = {
        k: {'numel': v['numel'], 'n_params': v['n_params']}
        for k, v in groups.items()
    }

    # Capture the separately-owned loss producers (their returned tensors are
    # the exact ones inserted into the losses dict).
    captured = {}

    def wrap_capture(mod, attr, key):
        orig = getattr(mod, attr)

        def wrapper(*a, **k):
            r = orig(*a, **k)
            captured.setdefault(key, []).append(r)
            return r
        setattr(mod, attr, wrapper)

    if getattr(model, 'pts_bbox_head', None) is not None and \
            hasattr(model.pts_bbox_head, 'loss'):
        wrap_capture(model.pts_bbox_head, 'loss', 'L_det')
    for attr, key in (('proposal_layer_former', 'L_props_former'),
                      ('proposal_layer_latter', 'L_props_latter')):
        mod = getattr(model, attr, None)
        if mod is not None and hasattr(mod, 'get_bev_mask_loss'):
            wrap_capture(mod, 'get_bev_mask_loss', key)

    def captured_loss(key):
        total = None
        parts = {}
        for entry in captured.get(key, []):
            t, p = _dict_loss_sum(entry)
            if t is not None:
                total = t if total is None else total + t
            for kk, vv in p.items():
                parts[kk] = parts.get(kk, 0.0) + vv
        return total, parts

    def extract_terms(losses):
        terms = {}
        parts = {}
        for key, label in (
                ('loss_rssm_kl', 'L_KL'),
                ('loss_rssm_latent', 'L_rssm_latent'),
                ('loss_rssm_recon', 'L_recon'),
                ('loss_rssm_future_write', 'L_fw'),
                ('loss_rssm_forecast', 'L_forecast'),
                ('loss_rssm_post_recon', 'L_post_recon'),
                ('loss_rssm_prior_recon', 'L_prior_recon')):
            if losses.get(key) is None:
                continue
            t = _flat_mean(losses[key])
            if t is None:
                continue
            terms[label] = t
            parts[label] = float(t.detach().cpu())
        for key in ('L_det', 'L_props_former', 'L_props_latter'):
            t, p = captured_loss(key)
            if t is not None:
                terms[key] = t
                parts[key] = float(t.detach().cpu())
                for kk, vv in p.items():
                    parts['%s:%s' % (key, kk)] = vv
        # Split 3D head loss: pure detector losses (cls/bbox/dir) vs the
        # SGCB auxiliary (existence NLL + gate) which reads h/z directly.
        if 'L_det' in terms:
            box_total = None
            sgcb_total = None
            for entry in captured.get('L_det', []):
                if not isinstance(entry, dict):
                    continue
                for kk, vv in entry.items():
                    if not isinstance(kk, str) or 'loss' not in kk:
                        continue
                    tt = _flat_mean(vv)
                    if tt is None:
                        continue
                    if 'sgcb' in kk:
                        sgcb_total = tt if sgcb_total is None \
                            else sgcb_total + tt
                    else:
                        box_total = tt if box_total is None \
                            else box_total + tt
            if box_total is not None:
                terms['L_det_box'] = box_total
                parts['L_det_box'] = float(box_total.detach().cpu())
            if sgcb_total is not None:
                terms['L_det_sgcb'] = sgcb_total
                parts['L_det_sgcb'] = float(sgcb_total.detach().cpu())
        return terms, parts

    # Dataset + deterministic pair order (same for every config).
    ds = build_dataset(cfg.data.train)
    N = int(model.seq_len)
    order = np.random.RandomState(args.seed).permutation(len(ds))
    pos = 0
    scanned = 0
    skipped = 0
    per_batch = []
    required = ({'L_forecast', 'L_post_recon', 'L_KL'} if is_stageA
                else {'L_det', 'L_KL'})

    def prep_item(idx):
        d = unwrap(ds[idx])
        out = {}
        for k, v in d.items():
            if k == 'img_metas':
                out[k] = v
            else:
                out[k] = to_dev(v, dev)
        return out

    def make_batch(us):
        b = {
            'img': torch.stack([u['img'] for u in us], dim=0).to(dev),
            'img_metas': [u['img_metas'] for u in us],
            'points': [u['points'] for u in us],
            'gt_bboxes_3d': [u['gt_bboxes_3d'] for u in us],
            'gt_labels_3d': [u['gt_labels_3d'] for u in us],
            'gt_labels': [u.get('gt_labels') for u in us],
            'gt_bboxes': [u.get('gt_bboxes') for u in us],
            'gt_masks': [u.get('gt_masks') for u in us],
        }
        if 'gt_occluded' in us[0]:
            b['gt_occluded'] = [u['gt_occluded'] for u in us]
        if 'gt_truncated' in us[0]:
            b['gt_truncated'] = [u['gt_truncated'] for u in us]
        return b

    t_start = time.time()
    while len(per_batch) < args.batches and pos < len(order) \
            and scanned < args.scan_cap:
        items = []
        while len(items) < 2 and pos < len(order) and scanned < args.scan_cap:
            idx = int(order[pos])
            pos += 1
            scanned += 1
            u = prep_item(idx)
            if len(u.get('points', [])) != N:
                continue
            items.append((idx, u))
        if len(items) < 2:
            break
        batch = make_batch([u for _, u in items])
        seed_b = args.seed * 100000 + len(per_batch)
        t0 = time.time()

        def one_forward(channel=None):
            """Fresh, deterministic train-mode forward on the same batch + seed."""
            restore_bn()
            torch.manual_seed(seed_b)
            captured.clear()
            fusion._probe_post_channel = channel or 'all'
            return model.forward_train(**batch)

        # Discovery pass: learn which terms exist and their values/stats, then
        # drop the graph before any backward (retain_graph across terms OOMs
        # through the checkpointed backbone producers).
        losses = one_forward()
        terms, term_parts = extract_terms(losses)
        key_sets = set(terms.keys())
        if not required.issubset(key_sets):
            skipped += 1
            del losses, terms, term_parts
            captured.clear()
            model.zero_grad(set_to_none=True)
            clear_graph_stashes()
            torch.cuda.empty_cache()
            continue
        ref_losses = {k: _scalar(v) for k, v in terms.items()}
        if any(not math.isfinite(ref_losses[k]) for k in required):
            skipped += 1
            del losses, terms, term_parts
            captured.clear()
            model.zero_grad(set_to_none=True)
            clear_graph_stashes()
            torch.cuda.empty_cache()
            continue

        stats = _stats_from_losses(losses)
        loss_plain = {
            k: _scalar(v) for k, v in losses.items()
            if isinstance(k, str) and ('loss' in k or k.startswith('stat_'))
            and _scalar(v) is not None
        }
        term_names = list(terms.keys())
        if getattr(fusion, 'posterior_occ_cfg', None) is not None:
            for _ch in ('occ', 'vel', 'z', 'rcs'):
                term_names.append('L_post_%s' % _ch)
        del losses, terms
        captured.clear()
        clear_graph_stashes()
        gc.collect()
        torch.cuda.empty_cache()
        # Each term gets its own fresh forward + plain backward (no
        # retain_graph): peak memory stays at the ordinary training-step level
        # and the Stage A _FutureStateCheckpoint parameter side-grads are read
        # from p.grad exactly as the trainer accumulates them.
        per_term = {}
        for tname in term_names:
            channel = None
            lookup = tname
            if tname.startswith('L_post_') and tname != 'L_post_recon':
                channel = tname.split('_', 2)[2]
                lookup = 'L_post_recon'
            cur_losses = one_forward(channel)
            cur_terms, _ = extract_terms(cur_losses)
            t = cur_terms.get(lookup)
            # Drop references to the other loss tensors and their branches
            # before backward: otherwise Path C (prior_occ + dual readout)
            # keeps the full detection+RSSM graph alive while backpropagating
            # a single term and exceeds 24 GB.
            del cur_terms, cur_losses
            if not torch.is_tensor(t) or not t.requires_grad:
                per_term[tname] = {
                    'loss': _scalar(t) if t is not None else None,
                    'ref_loss': ref_losses.get(lookup),
                    'status': 'no_grad'}
                del t
                captured.clear()
                clear_graph_stashes()
                torch.cuda.empty_cache()
                continue
            model.zero_grad(set_to_none=True)
            captured.clear()
            clear_graph_stashes()
            torch.cuda.empty_cache()
            t.backward()
            grads = read_group_grads(groups)
            loss_val = _scalar(t)
            per_term[tname] = {
                'loss': loss_val,
                'ref_loss': ref_losses.get(lookup),
                'grads': grads,
            }
            model.zero_grad(set_to_none=True)
            del t
            captured.clear()
            clear_graph_stashes()
            gc.collect()
            torch.cuda.empty_cache()

        raw_kl = None
        if (not args.no_kl_raw) and ('L_KL' in per_term):
            free_orig = fusion.free_nats
            fusion.free_nats = 0.0
            try:
                restore_bn()
                torch.manual_seed(seed_b)
                captured.clear()
                fusion._probe_post_channel = 'all'
                losses2 = model.forward_train(**batch)
                t_raw = _flat_mean(losses2.get('loss_rssm_kl'))
                if t_raw is not None and t_raw.requires_grad:
                    model.zero_grad(set_to_none=True)
                    t_raw.backward()
                    raw_kl = {
                        'loss': _scalar(t_raw),
                        'grads': read_group_grads(groups),
                    }
                model.zero_grad(set_to_none=True)
                del losses2, t_raw
            finally:
                fusion.free_nats = free_orig
            captured.clear()
            clear_graph_stashes()
            gc.collect()
            torch.cuda.empty_cache()

        rec = {
            'batch_idx': len(per_batch),
            'sample_indices': [int(i) for i, _ in items],
            'losses': term_parts,
            'stats': stats,
            'plain_losses': loss_plain,
            'terms': per_term,
            'kl_raw': raw_kl,
            'seconds': time.time() - t0,
        }
        per_batch.append(rec)
        del term_parts, loss_plain, stats
        gc.collect()
        torch.cuda.empty_cache()
        peak = torch.cuda.max_memory_allocated() / (1024.0 ** 3)
        print('[gradprobe] batch %d/%d scanned=%d skipped=%d time=%.1fs '
              'peak=%.2fGiB terms=%s' % (
                  len(per_batch), args.batches, scanned, skipped,
                  time.time() - t0, peak, sorted(per_term.keys())),
              flush=True)

    report['scanned'] = scanned
    report['skipped'] = skipped
    report['batches_scored'] = len(per_batch)
    report['elapsed_sec'] = time.time() - t_start
    report['peak_memory_gib'] = torch.cuda.max_memory_allocated() / (
        1024.0 ** 3)
    report['batches'] = per_batch

    # ---- summaries: per term x group median/mean/min/max ----
    def agg(vals):
        vals = [v for v in vals if v is not None and math.isfinite(v)]
        if not vals:
            return None
        a = np.asarray(vals, dtype=float)
        return {'median': float(np.median(a)), 'mean': float(a.mean()),
                'min': float(a.min()), 'max': float(a.max()), 'n': len(a)}

    term_names = sorted({t for b in per_batch for t in b['terms']})
    summary = {'terms': {}, 'kl_clamp_stats': {}, 'ratios': {}}
    for tname in term_names:
        by_group = {}
        for gname in list(groups.keys()):
            norms, rmss = [], []
            for b in per_batch:
                g = b['terms'].get(tname, {}).get('grads', {}).get(gname)
                if g is not None:
                    norms.append(g['grad_norm'])
                    rmss.append(g['grad_rms'])
            by_group[gname] = {
                'grad_norm': agg(norms), 'grad_rms': agg(rmss)}
        summary['terms'][tname] = by_group

    # ratios requested for L_det + KL clamp suppression
    def median_ratio(num_fn, den_fn, bs):
        out = []
        for b in bs:
            n = num_fn(b)
            d = den_fn(b)
            if n is None or d is None or d <= 0:
                continue
            out.append(n / d)
        return agg(out)

    for tname in term_names:
        if not tname.startswith('L_det'):
            continue
        for num_g in ('transition', 'posterior_mu', 'posterior_logstd',
                      'encoder', 'prior_mu', 'prior_logstd'):
            summary['ratios']['%s:%s/output_proj' % (tname, num_g)] = \
                median_ratio(
                    lambda b, t=tname, g=num_g:
                    (b['terms'][t]['grads'][g]['grad_norm']
                     if b['terms'][t].get('grads') else None),
                    lambda b, t=tname:
                    (b['terms'][t]['grads']['output_proj']['grad_norm']
                     if b['terms'][t].get('grads') else None),
                    per_batch)
    if 'L_KL' in term_names:
        # KL clamped / raw suppression factor per module
        for g in ('prior_mu', 'prior_logstd', 'transition', 'encoder',
                  'posterior_mu', 'posterior_logstd'):
            summary['ratios']['L_KL:%s_clamped/raw' % g] = median_ratio(
                lambda b, g=g: (b['terms']['L_KL']['grads'][g]['grad_norm']
                                if b['terms']['L_KL'].get('grads') else None),
                lambda b, g=g: (b['kl_raw']['grads'][g]['grad_norm']
                                if b.get('kl_raw') else None),
                per_batch)
        summary['kl_clamp_stats'] = {
            k: agg([b['stats'].get(k) for b in per_batch])
            for k in ('stat_kl_raw_mean', 'stat_kl_effective_mean',
                      'stat_clamped_ratio', 'stat_mu_diff_sq',
                      'stat_posterior_std', 'stat_prior_std')}
        summary['kl_loss_clamped'] = agg([
            b['terms']['L_KL'].get('loss') for b in per_batch
            if b['terms']['L_KL'].get('loss') is not None])
        summary['kl_loss_raw'] = agg([
            b['kl_raw'].get('loss') for b in per_batch
            if b.get('kl_raw') and b['kl_raw'].get('loss') is not None])

    report['summary'] = summary

    # restore BN buffers to the loaded checkpoint state
    with torch.no_grad():
        for name, buf in model.named_buffers():
            if name in bn_snapshot and buf.shape == bn_snapshot[name].shape:
                buf.copy_(bn_snapshot[name])

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(report, f, indent=2)
    print('[gradprobe] DONE scored=%d skipped=%d elapsed=%.1fs -> %s' % (
        len(per_batch), skipped, time.time() - t_start, args.out))
    return 0 if len(per_batch) > 0 else 1


if __name__ == '__main__':
    sys.exit(main())
