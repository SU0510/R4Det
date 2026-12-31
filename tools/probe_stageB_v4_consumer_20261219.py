#!/usr/bin/env python
"""StageB v4 strong: 1-batch smoke + per-loss RSSM gradient attribution.

Read-only probe.  Loads a Stage B config and an external checkpoint (for the
current smoke: Stage A v4 epoch_2.pth), runs a real training-mode forward on
one dataset batch, and optionally isolates each loss term's parameter
gradients on the RSSM submodules.

Modes:
  smoke : forward + total backward, finite/memory/time/load checks.
  grad  : per-term fresh forward + plain backward (the bptt2
          _FutureStateCheckpoint side-grads are read from p.grad exactly as
          the trainer accumulates them).  Can optionally warm the zero-init
          history gate for N steps before the attribution pass.

No weights are persisted and no formal training is launched.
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

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import torch  # noqa: E402

# Legacy box3d structures must be active before mmdet3d imports (training path).
import training_old_version  # noqa: E402
training_old_version.use_old_version()

torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4')))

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
    'align_h_deform_conv',
    'align_z_deform_conv',
    'align_h_offset_mask',
    'align_z_offset_mask',
    'history_gate',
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
    p.add_argument('--mode', choices=['smoke', 'grad'], default='smoke')
    p.add_argument('--batches', type=int, default=1)
    p.add_argument('--batch-size', type=int, default=2)
    p.add_argument('--scan-cap', type=int, default=400)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--history-consumer', choices=['config', 'on', 'off'],
                   default='config')
    p.add_argument('--gate-warm-steps', type=int, default=0)
    p.add_argument('--gate-lr', type=float, default=0.05)
    p.add_argument('--stub-depth-loss', action='store_true')
    p.add_argument('--allow-missing-prefix', action='append', default=None)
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


def _scalar(v):
    if torch.is_tensor(v):
        if v.numel() == 1:
            return float(v.detach().cpu().reshape(()))
        return float(v.detach().float().mean().cpu())
    return None


def _dict_loss_sum(d):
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


def _stats_from_losses(losses):
    out = {}
    for k, v in losses.items():
        if isinstance(k, str) and k.startswith('stat_'):
            s = _scalar(v)
            if s is not None:
                out[k] = s
    return out


def build_groups(fusion):
    groups = {}
    mods = {}
    for name in MODULE_GROUPS:
        mod = getattr(fusion, name, None)
        if isinstance(mod, torch.nn.Module):
            mods[name] = mod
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


def clear_graph_stashes(model):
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


def main():
    args = parse_args()
    allowed_prefixes = list(args.allow_missing_prefix or [])
    # history_consumer's zero-init gate is intentionally new when warm-starting
    # from a Stage A checkpoint; its missing keys are initialized to zero.
    if 'temporal_fusion.history_gate.' not in allowed_prefixes:
        allowed_prefixes.append('temporal_fusion.history_gate.')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    from mmcv import Config
    from mmdet3d.models import build_model
    from mmdet3d.datasets import build_dataset

    cfg = Config.fromfile(args.config)
    tf_cfg = cfg.model.get('temporal_fusion', None)
    if tf_cfg is None:
        raise RuntimeError('config has no temporal_fusion')
    if args.history_consumer == 'on':
        tf_cfg['history_consumer'] = dict(
            enabled=True, norm='channel_rms', gate_activation='tanh')
    elif args.history_consumer == 'off':
        tf_cfg.pop('history_consumer', None)
    cfg.model.update(meta_info={'figures_path': '/tmp/stageB_v4_probe_figures',
                                'project_name': 'tj4d'})
    os.makedirs('/tmp/stageB_v4_probe_figures', exist_ok=True)
    model = build_model(cfg.model)
    ckpt = torch.load(args.ckpt, map_location='cpu')
    sd = ckpt.get('state_dict', ckpt)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    missing = list(missing)
    unexpected = list(unexpected)
    disallowed = [k for k in missing
                  if not any(k.startswith(p) for p in allowed_prefixes)]
    report = {
        'tool': 'tools/probe_stageB_v4_consumer_20261219.py',
        'mode': args.mode,
        'config': args.config,
        'ckpt': args.ckpt,
        'history_consumer_override': args.history_consumer,
        'config_sha256': sha256(args.config),
        'ckpt_sha256': sha256(args.ckpt),
        'load': {
            'missing': missing[:40], 'n_missing': len(missing),
            'missing_disallowed': disallowed[:40],
            'n_missing_disallowed': len(disallowed),
            'unexpected': unexpected[:40], 'n_unexpected': len(unexpected),
        },
        'env': {
            'python': sys.version.split()[0],
            'torch': torch.__version__,
            'cuda_device': torch.cuda.get_device_name(0),
            'gpu_uuid': os.environ.get('CUDA_VISIBLE_DEVICES', ''),
        },
    }
    if disallowed:
        raise RuntimeError('disallowed missing keys: %s' % disallowed[:10])

    fusion = model.temporal_fusion
    if fusion is None:
        raise RuntimeError('model.temporal_fusion is None')
    assert hasattr(fusion, 'strict_history_residual') or \
        not getattr(fusion, 'history_consumer_enabled', False)
    fusion.kl_scale = 1.0
    model.cuda().train()
    if args.batch_size < 2 and getattr(model, 'depth_net', None) is not None:
        # Mono_DepthNet has a BatchNorm1d over the per-image MLP vector
        # (1x33 at bs=1 -> PyTorch rejects train-mode BN).  Evaluate only
        # that module's BN/dropout in the bs=1 probe; gradients still flow
        # through its affine weights.  bs=2 smoke keeps train mode.
        model.depth_net.eval()
        report['depth_net_eval_for_bs1'] = True
    dev = next(model.parameters()).device
    report['model'] = {
        'fusion_class': type(fusion).__name__,
        'seq_len': int(model.seq_len),
        'rssm_bptt_steps': int(getattr(model, 'rssm_bptt_steps', -1)),
        'use_box3d_supervision': bool(
            getattr(model, 'use_box3d_supervision', False)),
        'use_depth_supervision': bool(
            getattr(model, 'use_depth_supervision', False)),
        'free_nats': float(fusion.free_nats),
        'kl_scale': float(fusion.kl_scale),
        'kl_beta_dyn': getattr(fusion, 'kl_beta_dyn', None),
        'kl_beta_rep': getattr(fusion, 'kl_beta_rep', None),
        'future_write': bool(getattr(fusion, 'future_write_cfg', None)),
        'has_forecast': getattr(fusion, 'forecast_cfg', None) is not None,
        'has_posterior_recon': getattr(fusion, 'posterior_occ_cfg', None)
        is not None,
        'history_consumer_enabled': bool(
            getattr(fusion, 'history_consumer_enabled', False)),
        'history_gate_params': sum(
            p.numel() for p in fusion.history_gate.parameters())
        if getattr(fusion, 'history_gate', None) is not None else 0,
    }

    if args.stub_depth_loss and getattr(model, 'depth_net', None) is not None:
        model.depth_net.get_depth_loss = lambda *a, **k: {}
        report['depth_loss_stubbed'] = True
    else:
        report['depth_loss_stubbed'] = False

    bn_snapshot = {}
    for name, buf in model.named_buffers():
        if 'running_' in name or name.endswith('num_batches_tracked'):
            bn_snapshot[name] = buf.detach().clone()

    def restore_bn():
        with torch.no_grad():
            for name, buf in model.named_buffers():
                if name in bn_snapshot and buf.shape == bn_snapshot[name].shape:
                    buf.copy_(bn_snapshot[name])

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
            items.append((idx, u))
        if len(items) < bs:
            break
        batches.append(([i for i, _ in items],
                        make_batch([u for _, u in items])))
    if not batches:
        raise RuntimeError('no usable training batch found')
    report['scanned'] = scanned
    report['n_batches'] = len(batches)

    if args.mode == 'smoke':
        idxs, batch = batches[0]
        restore_bn()
        model.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        torch.manual_seed(args.seed)
        t0 = time.time()
        losses = model.forward_train(**batch)
        loss_scalars = {
            k: _scalar(v) for k, v in losses.items()
            if isinstance(k, str) and 'loss' in k and _scalar(v) is not None
        }
        total = None
        for k, v in losses.items():
            if not isinstance(k, str) or 'loss' not in k:
                continue
            t = _flat_mean(v)
            if t is not None:
                total = t if total is None else total + t
        if total is None:
            raise RuntimeError('smoke forward produced no loss terms')
        total.backward()
        torch.cuda.synchronize()
        elapsed = time.time() - t0
        report['smoke'] = {
            'sample_indices': idxs,
            'losses': loss_scalars,
            'total_loss': _scalar(total),
            'all_finite': all(math.isfinite(x) for x in
                              list(loss_scalars.values()) +
                              [_scalar(total) or 0.0]),
            'peak_memory_gib': torch.cuda.max_memory_allocated() / (1024.0 ** 3),
            'seconds': elapsed,
            'history_consumer_stats': getattr(
                fusion, '_last_history_consumer_stats', None),
        }
        history_gate = getattr(fusion, 'history_gate', None)
        if history_gate is not None:
            gn = 0.0
            ng = 0
            for p in history_gate.parameters():
                if p.grad is not None:
                    ng += 1
                    gn += float(p.grad.detach().double().pow(2).sum().cpu())
            report['smoke']['history_gate_grad_norm'] = math.sqrt(gn)
            report['smoke']['history_gate_n_grad_params'] = ng
        report['smoke']['depth_loss_stubbed'] = report['depth_loss_stubbed']
        with open(args.out, 'w') as f:
            json.dump(report, f, indent=2)
        print('[smoke] done loss=%.4f finite=%s peak=%.2fGiB time=%.1fs missing=%d unexpected=%d' % (
            report['smoke']['total_loss'], report['smoke']['all_finite'],
            report['smoke']['peak_memory_gib'], elapsed,
            len(missing), len(unexpected)), flush=True)
        return

    # ---- split gradient attribution ---------------------------------------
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
                ('loss_rssm_post_recon', 'L_post_recon')):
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

    groups = build_groups(fusion)
    report['groups'] = {
        k: {'numel': v['numel'], 'n_params': v['n_params']}
        for k, v in groups.items()
    }
    required = {'L_det_box', 'L_KL', 'L_forecast', 'L_post_recon'}

    idxs, batch = batches[0]
    seed_b = args.seed * 100000
    capture_errors = []

    def one_forward():
        restore_bn()
        torch.manual_seed(seed_b)
        captured.clear()
        return model.forward_train(**batch)

    # gate warmup (probe-only; never persisted)
    gate_warm = []
    if getattr(fusion, 'history_gate', None) is not None and \
            args.gate_warm_steps > 0:
        for step in range(args.gate_warm_steps):
            losses = one_forward()
            terms, _ = extract_terms(losses)
            t = terms.get('L_det_box', terms.get('L_det'))
            if t is None:
                raise RuntimeError('gate warmup needs L_det_box')
            model.zero_grad(set_to_none=True)
            t.backward()
            gate_p = list(fusion.history_gate.parameters())
            gnorm = math.sqrt(sum(
                float(p.grad.detach().double().pow(2).sum().cpu())
                for p in gate_p if p.grad is not None))
            with torch.no_grad():
                for p in gate_p:
                    if p.grad is not None:
                        p.add_(p.grad, alpha=-args.gate_lr)
            model.zero_grad(set_to_none=True)
            gate_norm = math.sqrt(sum(
                float(p.detach().double().pow(2).sum().cpu())
                for p in gate_p))
            gate_warm.append({
                'step': step, 'loss': _scalar(t),
                'gate_grad_norm': gnorm, 'gate_param_norm_after': gate_norm,
            })
            del losses, terms, t
            captured.clear()
            clear_graph_stashes(model)
            gc.collect()
            torch.cuda.empty_cache()
    report['gate_warmup'] = gate_warm
    if getattr(fusion, 'history_gate', None) is not None:
        report['history_gate_param_norm'] = math.sqrt(sum(
            float(p.detach().double().pow(2).sum().cpu())
            for p in fusion.history_gate.parameters()))

    # strict branch leakage/invariance check (uses actual gate state)
    if getattr(fusion, 'history_consumer_enabled', False):
        with torch.no_grad():
            B, C, H, W = 1, int(fusion.channels), 4, 4
            h_dummy = torch.randn(B, int(fusion.h_dim), H, W, device=dev)
            z_dummy = torch.randn(B, int(fusion.latent_dim), H, W, device=dev)
            ref1 = torch.randn(B, C, H, W, device=dev)
            ref2 = ref1.flip(-1)
            r1 = fusion.strict_history_residual(h_dummy, z_dummy, ref1)
            r2 = fusion.strict_history_residual(h_dummy, z_dummy, ref2)
            report['history_consumer_invariance'] = {
                'available': r1 is not None,
                'max_abs_diff_current_feat_swap': (
                    float((r1 - r2).abs().max()) if r1 is not None else None),
                'residual_norm': (
                    float(r1.detach().float().pow(2).sum().sqrt())
                    if r1 is not None else None),
                'stats': getattr(fusion, '_last_history_consumer_stats', None),
            }
            del h_dummy, z_dummy, ref1, ref2, r1, r2
        clear_graph_stashes(model)
        torch.cuda.empty_cache()

    # discovery pass
    losses = one_forward()
    terms, term_parts = extract_terms(losses)
    if not required.issubset(set(terms.keys())):
        raise RuntimeError('missing required terms: %s (got %s)' % (
            sorted(required - set(terms.keys())), sorted(terms.keys())))
    ref_vals = {k: _scalar(v) for k, v in terms.items()}
    stats = _stats_from_losses(losses)
    plain_losses = {
        k: _scalar(v) for k, v in losses.items()
        if isinstance(k, str) and ('loss' in k or k.startswith('stat_'))
        and _scalar(v) is not None
    }
    term_names = list(terms.keys())
    del losses, terms, term_parts
    captured.clear()
    clear_graph_stashes(model)
    model.zero_grad(set_to_none=True)
    gc.collect()
    torch.cuda.empty_cache()

    per_term = {}
    t_start = time.time()
    for tname in term_names:
        cur_losses = one_forward()
        cur_terms, _ = extract_terms(cur_losses)
        t = cur_terms.get(tname)
        del cur_terms
        if not torch.is_tensor(t) or not t.requires_grad:
            per_term[tname] = {
                'loss': _scalar(t) if t is not None else None,
                'status': 'no_grad'}
            del t, cur_losses
            captured.clear()
            clear_graph_stashes(model)
            torch.cuda.empty_cache()
            continue
        model.zero_grad(set_to_none=True)
        t.backward()
        grads = read_group_grads(groups)
        per_term[tname] = {
            'loss': _scalar(t),
            'ref_loss': ref_vals.get(tname),
            'grads': grads,
        }
        model.zero_grad(set_to_none=True)
        print('[gradprobe] term=%s loss=%.5f prior_mu=%.6g transition=%.6g '
              'hist_gate=%.6g' % (
                  tname, per_term[tname]['loss'] or 0.0,
                  grads.get('prior_mu', {}).get('grad_norm', 0.0),
                  grads.get('transition', {}).get('grad_norm', 0.0),
                  grads.get('history_gate', {}).get('grad_norm', 0.0)),
              flush=True)
        del t, cur_losses
        captured.clear()
        clear_graph_stashes(model)
        gc.collect()
        torch.cuda.empty_cache()

    report['batch'] = {
        'sample_indices': idxs,
        'terms_losses': {k: ref_vals.get(k) for k in term_names},
        'stats': stats,
        'plain_losses': plain_losses,
    }
    report['terms'] = per_term
    report['elapsed_sec'] = time.time() - t_start
    report['peak_memory_gib'] = torch.cuda.max_memory_allocated() / (1024.0 ** 3)
    report['history_consumer_stats_last'] = getattr(
        fusion, '_last_history_consumer_stats', None)
    with open(args.out, 'w') as f:
        json.dump(report, f, indent=2)
    print('[gradprobe] done terms=%s peak=%.2fGiB elapsed=%.1fs' % (
        sorted(per_term.keys()), report['peak_memory_gib'],
        report['elapsed_sec']), flush=True)


if __name__ == '__main__':
    main()
