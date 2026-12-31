#!/usr/bin/env python
"""StageB IGDR smoke: real train batch, memory + IGDR/RSSM gradients.

Read-only smoke: no checkpoint is written. Builds a StageB config (with
use_igdr=True), loads its StageA init, runs 1-2 real training forwards and
backwards, and records peak VRAM plus IGDR/RSSM gradient norms. The optimizer
is built and stepped once with lr=0 so AdamW state allocation is included in
the measured peak without changing the weights.
"""
import argparse
import gc
import json
import math
import os
import random
import sys
import time
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import torch  # noqa: E402

# Legacy box3d structures must be active before mmdet3d imports.
import training_old_version  # noqa: E402
training_old_version.use_old_version()
torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4')))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--ckpt', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--batches', type=int, default=2)
    p.add_argument('--batch-size', type=int, default=2)
    p.add_argument('--scan-cap', type=int, default=400)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--opt-step', action='store_true')
    p.add_argument('--freeze-rssm', action='store_true')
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


def flat_mean(v):
    if isinstance(v, (list, tuple)):
        total = None
        for x in v:
            y = flat_mean(x)
            if y is None:
                continue
            total = y if total is None else total + y
        return total
    if torch.is_tensor(v):
        return v.mean()
    return None


def scalar(v):
    if torch.is_tensor(v):
        if v.numel() == 1:
            return float(v.detach().cpu().reshape(()))
        return float(v.detach().float().mean().cpu())
    return None


def loss_sum(losses):
    total = None
    parts = {}
    for k, v in losses.items():
        if not isinstance(k, str) or 'loss' not in k:
            continue
        t = flat_mean(v)
        if t is None:
            continue
        parts[k] = scalar(t)
        total = t if total is None else total + t
    return total, parts


def clear_graph_stashes(model):
    fusion = getattr(model, 'temporal_fusion', None)
    if fusion is not None and hasattr(fusion, 'reset_state'):
        try:
            fusion.reset_state()
        except Exception:
            pass

    def has_graph_tensor(obj, depth=0, seen=None):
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
            return any(has_graph_tensor(x, depth + 1, seen)
                       for x in obj[:200])
        if isinstance(obj, dict):
            return any(has_graph_tensor(x, depth + 1, seen)
                       for x in list(obj.values())[:200])
        return False

    skip = {'_parameters', '_buffers', '_modules', '_forward_hooks',
            '_forward_pre_hooks', '_backward_hooks',
            '_backward_pre_hooks', '_state_dict_hooks',
            '_state_dict_pre_hooks', '_load_state_dict_pre_hooks',
            '_load_state_dict_post_hooks'}
    for m in model.modules():
        for attr, val in list(vars(m).items()):
            if attr in skip:
                continue
            if has_graph_tensor(val):
                setattr(m, attr, None)


def group_grads(model):
    groups = {
        'igdr_all': ('igdr_fusion.',),
        'igdr_conv_gamma': ('igdr_fusion.conv_gamma.',),
        'igdr_conv_beta': ('igdr_fusion.conv_beta.',),
        'igdr_gate_conv': ('igdr_fusion.gate_conv.',),
        'igdr_project_layer': ('igdr_fusion.project_layer.',),
        'rssm_all': ('temporal_fusion.',),
        'rssm_output_proj': ('temporal_fusion.output_proj.',),
        'rssm_posterior_mu': ('temporal_fusion.posterior_mu.',),
        'rssm_posterior_logstd': ('temporal_fusion.posterior_logstd.',),
        'rssm_encoder': ('temporal_fusion.encoder.',),
        'rssm_transition': ('temporal_fusion.transition.',),
        'rssm_prior_mu': ('temporal_fusion.prior_mu.',),
        'rssm_prior_logstd': ('temporal_fusion.prior_logstd.',),
        'rssm_history_gate': ('temporal_fusion.history_gate.',),
        'rssm_aligned_prior_readout': (
            'temporal_fusion.aligned_prior_readout.',),
        'rssm_aligned_prior_gate': ('temporal_fusion.aligned_prior_gate.',),
        'pts_bbox_head': ('pts_bbox_head.',),
        'img_rpn_head': ('img_rpn_head.',),
        'img_roi_head': ('img_roi_head.',),
    }
    params = list(model.named_parameters())
    out = {}
    for name, prefixes in groups.items():
        sq = 0.0
        n = 0
        nonzero = 0
        for pname, p in params:
            if not pname.startswith(prefixes):
                continue
            n += 1
            g = p.grad
            if g is None:
                continue
            v = float(g.detach().double().pow(2).sum().cpu())
            sq += v
            if v > 0:
                nonzero += 1
        out[name] = {
            'n_params': n,
            'n_grad_params': nonzero,
            'grad_norm': math.sqrt(sq),
        }
    return out


def make_batch(items):
    b = {
        'img': torch.stack([u['img'] for u in items], dim=0),
        'img_metas': [u['img_metas'] for u in items],
        'points': [u['points'] for u in items],
        'gt_bboxes_3d': [u['gt_bboxes_3d'] for u in items],
        'gt_labels_3d': [u['gt_labels_3d'] for u in items],
        'gt_labels': [u.get('gt_labels') for u in items],
        'gt_bboxes': [u.get('gt_bboxes') for u in items],
        'gt_masks': [u.get('gt_masks') for u in items],
    }
    if 'gt_occluded' in items[0]:
        b['gt_occluded'] = [u['gt_occluded'] for u in items]
    if 'gt_truncated' in items[0]:
        b['gt_truncated'] = [u['gt_truncated'] for u in items]
    return b


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    from mmcv import Config
    from mmcv.runner import build_optimizer
    from mmdet3d.models import build_model
    from mmdet3d.datasets import build_dataset

    cfg = Config.fromfile(args.config)
    cfg.model.update(meta_info={'figures_path': '/tmp/stageB_igdr_figures',
                                'project_name': 'TJ4D-stageB-igdr-smoke'})
    os.makedirs('/tmp/stageB_igdr_figures', exist_ok=True)
    model = build_model(cfg.model)
    if args.freeze_rssm and getattr(model, 'temporal_fusion', None) is not None:
        for p in model.temporal_fusion.parameters():
            p.requires_grad = False
    ckpt = torch.load(args.ckpt, map_location='cpu')
    sd = ckpt.get('state_dict', ckpt)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    missing = list(missing)
    unexpected = list(unexpected)
    igdr_missing = [k for k in missing if k.startswith('igdr_fusion.')]
    report = {
        'tool': 'tools/smoke_stageB_igdr_20261221.py',
        'config': args.config,
        'ckpt': args.ckpt,
        'seed': args.seed,
        'batch_size': args.batch_size,
        'load': {
            'n_missing': len(missing),
            'missing': missing[:80],
            'n_igdr_missing': len(igdr_missing),
            'igdr_missing': igdr_missing,
            'n_unexpected': len(unexpected),
            'unexpected': unexpected[:80],
        },
        'config_flags': {
            'use_igdr': bool(getattr(model, 'use_igdr', False)),
            'use_box3d_supervision': bool(
                getattr(model, 'use_box3d_supervision', False)),
            'use_msk2d_supervision': bool(
                getattr(model, 'use_msk2d_supervision', False)),
            'use_props_supervision': bool(
                getattr(model, 'use_props_supervision', False)),
            'use_depth_supervision': bool(
                getattr(model, 'use_depth_supervision', False)),
            'has_igdr_fusion': getattr(model, 'igdr_fusion', None) is not None,
            'seq_len': int(getattr(model, 'seq_len', -1)),
            'rssm_bptt_steps': int(
                getattr(model, 'rssm_bptt_steps', -1)),
        },
        'env': {
            'python': sys.version.split()[0],
            'torch': torch.__version__,
            'gpu': torch.cuda.get_device_name(0),
            'gpu_uuid': os.environ.get('CUDA_VISIBLE_DEVICES', ''),
            'omp_num_threads': os.environ.get('OMP_NUM_THREADS'),
        },
    }
    if (bool(getattr(model, 'use_igdr', False))
            and not report['config_flags']['has_igdr_fusion']):
        raise RuntimeError('use_igdr=True but igdr_fusion was not built')

    opt = build_optimizer(model, cfg.optimizer)
    if args.opt_step:
        for pg in opt.param_groups:
            pg['lr'] = 0.0
    # count named parameters present in optimizer
    opt_ids = {id(p) for pg in opt.param_groups for p in pg['params']}
    igdr_params = [(n, p) for n, p in model.named_parameters()
                   if n.startswith('igdr_fusion.')]
    report['optimizer'] = {
        'n_param_groups': len(opt.param_groups),
        'n_igdr_params_total': len(igdr_params),
        'n_igdr_params_in_opt': sum(
            1 for _, p in igdr_params if id(p) in opt_ids),
    }

    model.cuda().train()
    dev = next(model.parameters()).device
    fusion = model.temporal_fusion
    report['model'] = {
        'fusion_class': type(fusion).__name__,
        'igdr_class': type(model.igdr_fusion).__name__,
        'history_consumer_enabled': bool(
            getattr(fusion, 'history_consumer_enabled', False)),
        'aligned_prior_consumer': bool(
            getattr(fusion, 'aligned_prior_consumer_enabled', False)),
    }

    # Capture IGDR input/output statistics without retaining graph tensors.
    igdr_events = []
    if getattr(model, 'igdr_fusion', None) is not None:
        orig_igdr_forward = model.igdr_fusion.forward

        def igdr_forward(RC_BEV, E_features, S_BEV, *args, **kwargs):
            out = orig_igdr_forward(
                RC_BEV, E_features, S_BEV, *args, **kwargs)
            with torch.no_grad():
                rc_norm = float(RC_BEV.detach().float().norm().cpu())
                out_norm = float(out.detach().float().norm().cpu())
                diff_norm = float(
                    (out.detach().float() - RC_BEV.detach().float()).norm().cpu())
                s = S_BEV.detach()
                igdr_events.append({
                    'rc_shape': list(RC_BEV.shape),
                    'e_shape': list(E_features.shape),
                    's_shape': list(S_BEV.shape),
                    's_nonzero': int((s != 0).sum().item()),
                    's_sum': float(s.float().sum().item()),
                    's_max': float(s.float().max().item()),
                    'e_abs_mean': float(
                        E_features.detach().float().abs().mean().item()),
                    'out_requires_grad': bool(out.requires_grad),
                    'rc_norm': rc_norm,
                    'out_norm': out_norm,
                    'rel_diff_norm': diff_norm / max(rc_norm, 1e-12),
                })
            return out

        model.igdr_fusion.forward = igdr_forward

    ds = build_dataset(cfg.data.train)
    N = int(model.seq_len)
    order = np.random.RandomState(args.seed).permutation(len(ds))
    pos = 0
    scanned = 0
    batches = []

    def prep_item(idx):
        d = unwrap(ds[idx])
        out = {}
        for k, v in d.items():
            out[k] = v if k == 'img_metas' else to_dev(v, dev)
        return out

    while len(batches) < args.batches and pos < len(order) \
            and scanned < args.scan_cap:
        items = []
        bs = max(int(args.batch_size), 1)
        while len(items) < bs and pos < len(order) and scanned < args.scan_cap:
            idx = int(order[pos])
            pos += 1
            scanned += 1
            u = prep_item(idx)
            if len(u.get('points', [])) != N:
                continue
            items.append(u)
        if len(items) < bs:
            break
        b = make_batch(items)
        b['img'] = b['img'].to(dev)
        batches.append(b)
    if not batches:
        raise RuntimeError('no usable training batch found')
    report['n_batches'] = len(batches)
    report['scanned'] = scanned

    iter_reports = []
    for i, batch in enumerate(batches):
        model.zero_grad(set_to_none=True)
        opt.zero_grad(set_to_none=True)
        igdr_events.clear()
        torch.cuda.reset_peak_memory_stats()
        torch.manual_seed(args.seed + i)
        t0 = time.time()
        try:
            losses = model.forward_train(**batch)
            fwd_peak = torch.cuda.max_memory_allocated() / (1024.0 ** 3)
            total, parts = loss_sum(losses)
            if total is None:
                raise RuntimeError('no loss terms')
            total.backward()
            bwd_peak = torch.cuda.max_memory_allocated() / (1024.0 ** 3)
            grads = group_grads(model)
            if args.opt_step:
                opt.step()
            torch.cuda.synchronize()
            elapsed = time.time() - t0
            finite_vals = [x for x in parts.values() if x is not None]
            if scalar(total) is not None:
                finite_vals.append(scalar(total))
            entry = {
                'iter': i,
                'losses': parts,
                'total_loss': scalar(total),
                'all_finite': all(math.isfinite(x) for x in finite_vals),
                'forward_peak_gib': fwd_peak,
                'backward_peak_gib': bwd_peak,
                'post_opt_peak_gib': torch.cuda.max_memory_allocated() / (1024.0 ** 3),
                'reserved_gib': torch.cuda.memory_reserved() / (1024.0 ** 3),
                'seconds': elapsed,
                'igdr_events': list(igdr_events),
                'grads': grads,
            }
            iter_reports.append(entry)
            print('[iter %d] loss=%.4f finite=%s fwd_peak=%.2f backwards_peak=%.2f reserved=%.2f time=%.1fs' % (
                i, entry['total_loss'], entry['all_finite'], fwd_peak,
                bwd_peak, entry['reserved_gib'], elapsed), flush=True)
            print('  igdr_grad_norm=%.3g history_gate_grad=%.3g rssm_grad_norm=%.3g' % (
                grads['igdr_all']['grad_norm'],
                grads['rssm_history_gate']['grad_norm'],
                grads['rssm_all']['grad_norm']), flush=True)
        except Exception as e:
            report['error'] = {
                'type': type(e).__name__,
                'message': str(e),
                'traceback': traceback.format_exc(),
            }
            print('SMOKE_ERROR iter=%d: %s' % (i, e), flush=True)
            break
        finally:
            if 'losses' in locals():
                del losses
            gc.collect()
            clear_graph_stashes(model)
            torch.cuda.empty_cache()

    report['iterations'] = iter_reports
    report['all_iterations_ok'] = len(iter_reports) == len(batches) and 'error' not in report
    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(report, f, indent=2, sort_keys=True)
    print('[done] all_iterations_ok=%s out=%s' % (
        report['all_iterations_ok'], args.out), flush=True)
    return 0 if report['all_iterations_ok'] else 2


if __name__ == '__main__':
    sys.exit(main())
