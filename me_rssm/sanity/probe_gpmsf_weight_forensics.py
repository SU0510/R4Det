#!/usr/bin/env python3
"""CPU-only, checkpoint-derived forensics for the GP-MSF geometry branch.

No GPU, no forward pass, no training artefact rewritten: reads the ``state_dict``
of existing checkpoints and reports (a) what the *new* branch parameters became
during training and (b) how far the *shared* detector parameters of a GP-MSF run
diverged from the same-seed baseline run.

Why these quantities
  * ``proj_r2c`` / ``proj_i2r`` are the only parameters of the geometry branch
    (both zero-initialised, design 6.5), so their spectral norm is the maximum
    amplification the learned branch can apply to a message, and their distance
    from zero is exactly "how far from the step-0 identity the checkpoint is".
  * ``gamma`` (softplus) is the non-negative coefficient multiplying the paired
    radar/image compatibility term.
  * ``null_rad`` / ``null_img`` are the learned "no evidence" logits that compete
    with every candidate; ``level_*_bias`` are the learned per-source-level
    preferences.  Together they say *what the trained matching attends to*.
  * ``offset_conv[2].bias`` is the residual of the bounded address generator on
    top of its structured init (centre / radial- / radial+ / tangential+); its
    movement measures how much the geometry pairing itself was retuned.

Usage
  python me_rssm/sanity/probe_gpmsf_weight_forensics.py \
    --pair bptt0_ep5=<cfg>:<ckpt> --pair bptt0_ep15=<cfg>:<ckpt> ... \
    --baseline base_s0_ep14=<cfg>:<ckpt> \
    --out work_dirs/.../gpmsf_weight_forensics.json
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

GP_MSF_NON_PERSISTENT = ('cross_attention.offset_bounds', 'cross_attention.z_refs',
                         'cross_attention._pos_enc')


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--pair', action='append', default=[],
                   help='label=config_path:checkpoint_path')
    p.add_argument('--out', required=True)
    p.add_argument('--spectral-iters', type=int, default=40)
    return p.parse_args()


def load_state(ckpt_path):
    ckpt = torch.load(ckpt_path, map_location='cpu')
    state = ckpt.get('state_dict', ckpt)
    state = {('.'.join(k.split('.')[1:]) if k.startswith('module.') else k): v
             for k, v in state.items()}
    meta = {k: v for k, v in ckpt.get('meta', {}).items()
            if k in ('epoch', 'iter', 'seed', 'time')}
    del ckpt
    return state, meta


def spectral_norm(mat, iters=40, seed=0):
    """Largest singular value by power iteration on a 2-D float64 matrix."""
    gen = torch.Generator().manual_seed(seed)
    v = torch.randn(mat.shape[1], generator=gen, dtype=torch.float64)
    v /= v.norm().clamp_min(1e-30)
    for _ in range(iters):
        u = mat @ v
        u /= u.norm().clamp_min(1e-30)
        v = mat.t() @ u
        v /= v.norm().clamp_min(1e-30)
    return float(u.norm())


def matrix_stats(weight):
    """Spectral / Frobenius / rank profile of a (out, in[, 1, 1]) projection."""
    if weight is None:
        return None
    mat = weight.detach().float().reshape(weight.shape[0], -1).double()
    fro = float(mat.norm())
    if fro == 0.0:
        return dict(frobenius=0.0, spectral=0.0, stable_rank=0.0,
                    per_out_norm_mean=0.0, per_out_norm_max=0.0,
                    n_out=int(mat.shape[0]), n_in=int(mat.shape[1]))
    sv = torch.linalg.svdvals(mat)
    energy = (sv ** 2).sum()
    return dict(
        frobenius=fro,
        spectral=float(sv[0]),
        stable_rank=float(energy / (sv[0] ** 2)),
        per_out_norm_mean=float(mat.norm(dim=1).mean()),
        per_out_norm_max=float(mat.norm(dim=1).max()),
        n_out=int(mat.shape[0]), n_in=int(mat.shape[1]))


def vec_norm(tensor):
    return None if tensor is None else float(tensor.detach().float().norm())


def gpmsf_metrics(state, iters):
    """All branch-specific readouts; None when the key is absent."""
    out = {}
    if 'cross_attention.proj_r2c.weight' not in state:
        return None

    for name in ('proj_r2c', 'proj_i2r', 'proj_cam', 'proj_rad'):
        out[name] = matrix_stats(state.get('cross_attention.%s.weight' % name))
        out[name + '_bias_norm'] = vec_norm(state.get('cross_attention.%s.bias' % name))

    for name in ('proj_rad_levels.0', 'proj_rad_levels.1', 'proj_rad_levels.2',
                 'proj_img_levels.0', 'proj_img_levels.1', 'proj_img_levels.2',
                 'offset_conv.0', 'offset_conv.2', 'geom_score.0', 'geom_score.2',
                 'depth_score.0', 'depth_score.2'):
        out['norm_' + name] = vec_norm(state.get('cross_attention.%s.weight' % name))

    for name in ('norm_cam', 'norm_rad'):
        out[name + '_weight_norm'] = vec_norm(state.get('cross_attention.%s.weight' % name))
        out[name + '_bias_norm'] = vec_norm(state.get('cross_attention.%s.bias' % name))

    for name in ('key_rad', 'key_img'):
        norms = [vec_norm(state.get('cross_attention.%s.%d.weight' % (name, i)))
                 for i in range(4)]
        out[name + '_norm_per_head'] = norms

    gamma_raw = state.get('cross_attention.gamma_raw')
    if gamma_raw is not None:
        out['gamma_raw'] = float(gamma_raw)
        out['gamma_softplus'] = float(torch.nn.functional.softplus(gamma_raw))

    for name in ('null_rad', 'null_img'):
        tensor = state.get('cross_attention.%s' % name)
        if tensor is not None:
            out[name + '_per_head'] = [float(x) for x in tensor]

    for name in ('level_rad_bias', 'level_img_bias'):
        tensor = state.get('cross_attention.%s' % name)
        if tensor is not None:
            out[name + '_per_head'] = [[float(x) for x in row] for row in tensor]
            out[name + '_argmax_per_head'] = [int(x) for x in tensor.argmax(dim=1)]

    # address-generator residual on top of the structured init
    bias = state.get('cross_attention.offset_conv.2.bias')
    if bias is not None:
        view = bias.view(4, 3, 2)
        init = torch.zeros_like(view)
        init[:, 0, 0] = -0.5493061443340549
        init[:, 1, 0] = 0.5493061443340549
        init[:, 2, 1] = 0.5493061443340549
        delta = (view - init).double()
        out['offset_bias_delta_norm'] = float(delta.norm())
        out['offset_bias_delta_per_head'] = [float(delta[h].norm()) for h in range(4)]

    pos = state.get('cross_attention._pos_enc')
    if pos is not None:
        out['pos_enc_norm'] = float(pos.detach().float().norm())
    out['offset_bounds'] = state.get('cross_attention.offset_bounds').tolist() \
        if state.get('cross_attention.offset_bounds') is not None else None
    out['z_refs'] = state.get('cross_attention.z_refs').tolist() \
        if state.get('cross_attention.z_refs') is not None else None
    return out


def module_of(key):
    """Top-level module bucket of a state_dict key."""
    return key.split('.')[0]


def top_level_summary(state, ref_state):
    """Per-top-level-module relative L2 distance of two same-seed runs."""
    buckets = {}
    ref_buckets = {}
    for key, value in state.items():
        if not torch.is_tensor(value) or value.dtype != torch.float32:
            continue
        buckets.setdefault(module_of(key), {})[key] = value
    for key, value in ref_state.items():
        if not torch.is_tensor(value) or value.dtype != torch.float32:
            continue
        ref_buckets.setdefault(module_of(key), {})[key] = value

    summary = {}
    for module, params in sorted(buckets.items()):
        ref = ref_buckets.get(module, {})
        shared = [k for k in params if k in ref and params[k].shape == ref[k].shape]
        if not shared:
            summary[module] = dict(shared_tensors=0,
                                   param_count=sum(params[k].numel() for k in params),
                                   rel_l2=None, max_abs=None)
            continue
        num = 0.0
        den = 0.0
        max_abs = 0.0
        count = 0
        for key in shared:
            diff = (params[key].double() - ref[key].double())
            num += float((diff ** 2).sum())
            den += float((ref[key].double() ** 2).sum())
            max_abs = max(max_abs, float(diff.abs().max()))
            count += int(params[key].numel())
        summary[module] = dict(
            shared_tensors=len(shared),
            param_count=count,
            rel_l2=math.sqrt(num / den) if den > 0 else None,
            max_abs=max_abs)
    return summary


def main():
    args = parse_args()
    pairs = []
    for spec in args.pair:
        label, _, rest = spec.partition('=')
        cfg_path, _, ckpt_path = rest.partition(':')
        if not label or not cfg_path or not ckpt_path:
            raise SystemExit('bad --pair spec: ' + spec)
        pairs.append((label, cfg_path, ckpt_path))
    if not pairs:
        raise SystemExit('at least one --pair is required')

    report = dict(pairs={}, head_to_head={}, notes=dict(
        role='CPU checkpoint forensics for the GP-MSF geometry branch',
        no_forward_pass=True))
    reference = pairs[0][0]
    ref_state = None
    for label, cfg_path, ckpt_path in pairs:
        state, meta = load_state(ckpt_path)
        entry = dict(config=cfg_path, checkpoint=ckpt_path, meta=meta,
                     has_gpmsf='cross_attention.proj_r2c.weight' in state,
                     gpmsf=gpmsf_metrics(state, args.spectral_iters),
                     state_tensors=len(state))
        if ref_state is None:
            ref_state, report['reference'] = state, label
        else:
            report['head_to_head']['%s_vs_%s' % (reference, label)] = dict(
                per_module=top_level_summary(ref_state, state))
            del state
        report['pairs'][label] = entry
        print('[%s] epoch=%s gpmsf=%s' % (label, meta.get('epoch'),
                                          entry['has_gpmsf']))
    with open(args.out, 'w') as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
    print('[json] %s' % args.out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
