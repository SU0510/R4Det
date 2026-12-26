#!/usr/bin/env python
"""P0 short probes for a strict history-only RSSM consumer (GPU5-ready).

Read-only probe.  No model weights are updated and no formal training is
launched.  Designed to run on a short subset of val frames after the GPU is
free.

Probes implemented:
  P0-1  strict history-only leakage audit
        S_hist = output_proj(prior_mu(transition(z_{t-1}, h_{t-1})))
        * uses pre-current history h/z only; identity alignment; NO current
          frame feat, NO posterior, NO deform-align offset from current feat
        * compares normal vs current-feat perturbation (S_hist must be
          unchanged) and normal vs history reset/transplant (S_hist must
          change)
  P0-3  dry-run gradient path with a probe-only Conv1x1 aux head on S_hist
        * gradient must reach transition / prior_mu / output_proj
        * encoder / posterior / align conv / prior_logstd must be unused
        * this is a graph-path test only, NOT an AP or target-quality claim
  P0-4  input-contract / normalization stats for S_hist vs current feat B
        (norm ratio, cos, orthogonal residual, channel RMS, common-mode,
         rank-1, own-RMS normalized candidate)

Not run here: P0-2 object-level target predictability/history-increment
feature probe (separate short probe; see docs/history_only_p0_probe_spec_20261217.md).
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

# Legacy box3d structures before mmdet3d imports (same as other probes).
import training_old_version  # noqa: E402
training_old_version.use_old_version()

torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4')))


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()


def qsum(vals):
    vals = [float(v) for v in vals if v is not None
            and math.isfinite(float(v))]
    if not vals:
        return None
    a = np.asarray(vals, dtype=np.float64)
    return {
        'n': int(len(a)),
        'mean': float(a.mean()),
        'median': float(np.median(a)),
        'p10': float(np.percentile(a, 10)),
        'p90': float(np.percentile(a, 90)),
        'min': float(a.min()),
        'max': float(a.max()),
    }


def _feature_stats(x, name):
    """Contract stats for a single (1,C,H,W) tensor."""
    out = {}
    with torch.no_grad():
        x = x.detach().float()
        if x.dim() != 4 or x.shape[0] != 1:
            return out
        _, C, H, W = x.shape
        eps = 1e-12
        x2 = x.pow(2)
        total = float(x2.sum().item()) + eps
        out[name + '_norm'] = math.sqrt(total)
        out[name + '_rms'] = math.sqrt(total / max(x.numel(), 1))
        mu_hw = x.mean(dim=(2, 3), keepdim=True)
        out['%s_spatial_dc_frac' % name] = float(
            (mu_hw.pow(2).sum().item() * H * W) / total)
        mu_c = x.mean(dim=1, keepdim=True)
        out['%s_channel_common_frac' % name] = float(
            (mu_c.pow(2).sum().item() * C) / total)
        gm = float(x.mean().item())
        out['%s_global_offset_frac' % name] = float(
            (gm * gm * x.numel()) / total)
        xm = x.reshape(C, H * W)
        G = xm @ xm.t()
        try:
            eig = torch.linalg.eigvalsh(G)
            out['%s_rank1_frac' % name] = float(
                eig[-1].item() / (float(G.trace().item()) + eps))
        except Exception:
            out['%s_rank1_frac' % name] = None
        rms_c = x2.mean(dim=(2, 3)).sqrt().reshape(-1)
        qs = torch.quantile(
            rms_c,
            torch.tensor([0.0, 0.1, 0.5, 0.9, 1.0], device=x.device))
        for qn, qv in zip(('min', 'p10', 'median', 'p90', 'max'), qs):
            out['%s_chan_rms_%s' % (name, qn)] = float(qv.item())
        out['%s_chan_rms_vec_cpu' % name] = rms_c.detach().cpu()
    return out


def _pair_stats(a, b, prefix):
    """Relative stats between two same-shape (1,C,H,W) tensors."""
    out = {}
    with torch.no_grad():
        a = a.detach().float()
        b = b.detach().float()
        if tuple(a.shape) != tuple(b.shape):
            return {prefix + '_shape_mismatch': [list(a.shape), list(b.shape)]}
        eps = 1e-12
        a2 = float(a.pow(2).sum().item()) + eps
        b2 = float(b.pow(2).sum().item()) + eps
        d = a - b
        out[prefix + '_rel_l2'] = float(
            math.sqrt(float(d.pow(2).sum().item()) / b2))
        out[prefix + '_cos'] = float(
            (a * b).sum().item() / math.sqrt(a2 * b2))
        out[prefix + '_norm_ratio_over_b'] = math.sqrt(a2 / b2)
    return out


def _own_rms_normalized(x):
    """Per-channel spatial-RMS normalisation (history-only, no current feat)."""
    x = x.detach().float()
    rms = x.pow(2).mean(dim=(2, 3), keepdim=True).sqrt().clamp_min(1e-8)
    return x / rms


def _summarize_contract(records):
    keys = [
        'b_norm', 's_hist_norm', 's_hist_over_b_norm', 'cos_s_hist_b',
        's_hist_orth_over_s', 's_hist_alpha_on_b',
        'b_spatial_dc_frac', 's_hist_spatial_dc_frac',
        'b_channel_common_frac', 's_hist_channel_common_frac',
        'b_rank1_frac', 's_hist_rank1_frac',
        'b_chan_rms_median', 's_hist_chan_rms_median',
        's_hist_chan_rms_over_b_chan_rms_median',
        's_hist_norm_vs_b_norm_own_rms',
    ]
    out = {}
    for k in keys:
        out[k] = qsum([r.get(k) for r in records])
    return out


def _group_params(fusion, aux_head):
    groups = {}
    for name in ('prior_mu', 'prior_logstd', 'transition', 'output_proj',
                 'encoder', 'posterior_mu', 'posterior_logstd',
                 'align_h_offset_mask', 'align_h_deform_conv',
                 'align_z_offset_mask', 'align_z_deform_conv'):
        mod = getattr(fusion, name, None)
        if mod is not None and hasattr(mod, 'parameters'):
            ps = [p for p in mod.parameters() if p.requires_grad]
            if ps:
                groups[name] = ps
    if aux_head is not None:
        ps = [p for p in aux_head.parameters() if p.requires_grad]
        if ps:
            groups['aux_head'] = ps
    return groups


def _grad_norms(loss, groups):
    flat, meta = [], []
    for name, ps in groups.items():
        for p in ps:
            flat.append(p)
            meta.append((name, p.numel()))
    grads = torch.autograd.grad(
        loss, flat, allow_unused=True, retain_graph=False)
    acc = {}
    for (name, numel), g in zip(meta, grads):
        d = acc.setdefault(name, {'sq': 0.0, 'numel': 0})
        d['numel'] += int(numel)
        if g is not None:
            d['sq'] += float(g.detach().float().pow(2).sum().item())
    out = {}
    for name, d in acc.items():
        norm = math.sqrt(d['sq'])
        out[name] = {
            'norm': norm,
            'rms': norm / math.sqrt(max(d['numel'], 1)),
            'numel': d['numel'],
        }
    return out


def run_probe(args):
    from mmcv import Config
    from mmcv.parallel import MMDataParallel
    from mmdet3d.apis import single_gpu_test
    from mmdet3d.datasets import build_dataloader, build_dataset
    from mmdet3d.models import build_model

    torch.manual_seed(0)
    np.random.seed(0)
    torch.cuda.manual_seed_all(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    cfg = Config.fromfile(args.config)
    project = os.path.splitext(os.path.basename(args.config))[0]
    figures_path = os.path.join('/tmp', 'history_only_p0_figures')
    os.makedirs(figures_path, exist_ok=True)
    cfg.model.update(meta_info={'figures_path': figures_path,
                                'project_name': project})
    model = build_model(cfg.model, train_cfg=cfg.get('train_cfg'),
                        test_cfg=cfg.get('test_cfg'))
    ckpt = torch.load(args.ckpt, map_location='cpu')
    sd = ckpt.get('state_dict', ckpt)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if len(missing):
        raise RuntimeError('missing keys: %s' % list(missing)[:10])
    model = model.cuda().eval()
    dev = next(model.parameters()).device
    fusion = model.temporal_fusion
    if fusion is None:
        raise RuntimeError('model.temporal_fusion is None')
    if not hasattr(fusion, 'transition') or not hasattr(fusion, 'prior_mu'):
        raise RuntimeError('fusion lacks transition/prior_mu for strict branch')

    dataset = build_dataset(cfg.data.val, dict(test_mode=True))
    order = np.random.RandomState(0).permutation(len(dataset))
    idxs = [int(i) for i in order[:min(int(args.frames), len(dataset))]]
    subset = torch.utils.data.Subset(dataset, idxs)

    state = {
        'scene': None,
        'sample_idx': 0,
        'current_active': False,
        'scene_records': [],
        'scene_hist': {},
        'normal_hist': {},
        'normal_contract': [],
        'grad_records': [],
        'donor': None,
        'donor_idx': None,
        'donor_used': [],
        'aux_head': None,
    }

    def strict_readout(h_prev, z_prev, ref_feat):
        B, _, H, W = ref_feat.shape
        if h_prev is None:
            h_prev = torch.zeros(B, fusion.h_dim, H, W,
                                 device=ref_feat.device, dtype=ref_feat.dtype)
        if z_prev is None:
            z_prev = torch.zeros(B, fusion.latent_dim, H, W,
                                 device=ref_feat.device, dtype=ref_feat.dtype)
        h_prev = h_prev.to(device=ref_feat.device, dtype=ref_feat.dtype)
        z_prev = z_prev.to(device=ref_feat.device, dtype=ref_feat.dtype)
        # Strict history-only: identity transition alignment; no current
        # feat, no encoder, no posterior, no deform-align offset.
        h_next = fusion.transition(z_prev, h_prev)
        mu_p = fusion.prior_mu(h_next)
        s_hist = fusion.output_proj(mu_p)
        return s_hist, mu_p, h_next

    def run_grad_probe(h_prev, z_prev, feat, sample_idx):
        with torch.enable_grad():
            s_hist, mu_p, h_next = strict_readout(h_prev, z_prev, feat)
            if state['aux_head'] is None:
                state['aux_head'] = nn.Conv2d(
                    s_hist.shape[1], 1, 1).to(s_hist.device)
            aux_logits = state['aux_head'](s_hist)
            target = torch.zeros_like(aux_logits)
            loss = F.mse_loss(aux_logits, target)
            groups = _group_params(fusion, state['aux_head'])
            gn = _grad_norms(loss, groups)
            # probe-only graph-edge checks
            zero_expected = ['encoder', 'posterior_mu', 'posterior_logstd',
                             'prior_logstd', 'align_h_offset_mask',
                             'align_h_deform_conv', 'align_z_offset_mask',
                             'align_z_deform_conv']
            rec = {
                'sample_idx': int(sample_idx),
                'aux_loss': float(loss.detach().item()),
                'groups': gn,
                'zero_expected_groups': {
                    k: gn.get(k, {}).get('norm', 0.0) for k in zero_expected
                },
                'notes': ('probe-only Conv1x1 aux head + MSE to zeros; '
                          'graph-path dry run, not target-quality/AP claim'),
            }
        return rec

    orig_fusion_forward = fusion.forward
    orig_extract = model.extract_feat

    def fusion_forward(feat, *fargs, **fkwargs):
        if not state['current_active']:
            return orig_fusion_forward(feat, *fargs, **fkwargs)
        idx = state['sample_idx']
        scene = state['scene']
        h_prev = (fusion.h_state.detach().clone()
                  if torch.is_tensor(fusion.h_state) else None)
        z_prev = (fusion.z_state.detach().clone()
                  if torch.is_tensor(fusion.z_state) else None)
        with torch.no_grad():
            s_hist, mu_p, h_next = strict_readout(h_prev, z_prev, feat)
        rec = {
            'sample_idx': idx,
            'b_norm': float(feat.detach().float().pow(2).sum().sqrt().item()),
            's_hist_norm': float(
                s_hist.detach().float().pow(2).sum().sqrt().item()),
            'fresh_history': bool(h_prev is None),
        }
        if scene == 'normal':
            cs = _feature_stats(feat, 'b')
            cs.update(_feature_stats(s_hist, 's_hist'))
            b_rms = cs.pop('b_chan_rms_vec_cpu')
            s_rms = cs.pop('s_hist_chan_rms_vec_cpu')
            cs.update(_pair_stats(s_hist, feat, 's_hist_vs_b'))
            # shape of _pair_stats keys is not used; add canonical contract keys
            bnorm = cs.get('b_norm', 1e-12)
            snorm = cs.get('s_hist_norm', 0.0)
            cs['s_hist_over_b_norm'] = snorm / max(bnorm, 1e-12)
            cs['cos_s_hist_b'] = cs.pop('s_hist_vs_b_cos', None)
            cs.pop('s_hist_vs_b_rel_l2', None)
            cs.pop('s_hist_vs_b_norm_ratio_over_b', None)
            b2 = float(feat.detach().float().pow(2).sum().item()) + 1e-12
            prod = float((s_hist * feat).sum().item())
            cs['s_hist_alpha_on_b'] = prod / b2
            cs['s_hist_orth_over_s'] = math.sqrt(max(
                0.0, 1.0 - (cs.get('cos_s_hist_b') or 0.0) ** 2))
            cs['s_hist_chan_rms_over_b_chan_rms_median'] = float(
                (s_rms / b_rms.clamp_min(1e-8)).median().item())
            s_norm = _own_rms_normalized(s_hist)
            cs['s_hist_norm_vs_b_norm_own_rms'] = float(
                s_norm.pow(2).sum().sqrt().item() / max(bnorm, 1e-12))
            state['normal_contract'].append(cs)
            state['normal_hist'][idx] = s_hist.detach().float().cpu()
            if idx < int(args.grad_frames):
                state['grad_records'].append(
                    run_grad_probe(h_prev, z_prev, feat, idx))
        elif scene in ('normal_repeat', 'reset', 'transplant',
                       'current_feat_perturb'):
            state['scene_hist'][idx] = s_hist.detach().float().cpu()
        # current-frame feature perturbation: strict branch already computed
        # from pre-current h/z; change only the ordinary current fusion input.
        feat_for_orig = feat
        if scene == 'current_feat_perturb':
            feat_for_orig = torch.flip(feat, dims=[-1])
            rec['b_perturb_rel_l2_vs_normal_ref'] = float(
                (feat_for_orig - feat).detach().float().pow(2).sum().sqrt()
                .item() / max(rec['b_norm'], 1e-12))
        out = orig_fusion_forward(feat_for_orig, *fargs, **fkwargs)
        if scene in ('reset', 'transplant'):
            rec['h_norm_out'] = (float(out[3].detach().float().pow(2)
                                      .sum().sqrt().item())
                                 if torch.is_tensor(out[3]) else None)
            rec['z_norm_out'] = (float(out[4].detach().float().pow(2)
                                      .sum().sqrt().item())
                                 if torch.is_tensor(out[4]) else None)
        state['scene_records'].append(rec)
        return out

    def extract_feat(*e_args, **e_kwargs):
        feat_or_dict = e_kwargs.get('feat_or_dict',
                                    e_args[4] if len(e_args) > 4 else 0)
        if int(feat_or_dict) != 1:
            return orig_extract(*e_args, **e_kwargs)
        idx = state['sample_idx']
        scene = state['scene']
        if scene == 'reset':
            fusion.reset_state()
            if hasattr(fusion, '_sgcb_aligned'):
                fusion._sgcb_aligned = None
        elif scene == 'transplant':
            donor = state['donor']
            if donor is not None and idx != state['donor_idx']:
                fusion.h_state = donor['h'].to(dev).clone()
                fusion.z_state = donor['z'].to(dev).clone()
                if hasattr(fusion, '_sgcb_aligned'):
                    fusion._sgcb_aligned = None
                state['donor_used'].append(idx)
            else:
                state['donor_used'].append(False)
        elif scene == 'normal':
            if state['donor'] is None and fusion.h_state is not None:
                state['donor'] = {
                    'h': fusion.h_state.detach().clone().cpu(),
                    'z': fusion.z_state.detach().clone().cpu(),
                }
                state['donor_idx'] = idx
        state['current_active'] = True
        try:
            out = orig_extract(*e_args, **e_kwargs)
        finally:
            state['current_active'] = False
        state['sample_idx'] += 1
        return out

    fusion.forward = fusion_forward
    model.extract_feat = extract_feat
    wrapped = MMDataParallel(model, device_ids=[0])

    def run_scene(scene):
        state['scene'] = scene
        state['sample_idx'] = 0
        state['scene_records'] = []
        state['scene_hist'] = {}
        state['donor_used'] = []
        loader = build_dataloader(subset, samples_per_gpu=1,
                                  workers_per_gpu=2, dist=False, shuffle=False)
        t0 = time.time()
        single_gpu_test(wrapped, loader)
        assert state['sample_idx'] == len(subset), (
            scene, state['sample_idx'], len(subset))
        return {
            'scene': scene,
            'seconds': time.time() - t0,
            'n_samples': len(subset),
            'records': state['scene_records'],
            'hist': dict(state['scene_hist']),
            'donor_used': list(state['donor_used']),
        }

    scenes = {}
    scenes['normal'] = run_scene('normal')
    normal_hist = state['normal_hist']
    if state['donor'] is None:
        raise RuntimeError(
            'normal pass captured no history state (donor is None); '
            'check seq_len / history valid flags')
    scenes['normal_repeat'] = run_scene('normal_repeat')
    scenes['current_feat_perturb'] = run_scene('current_feat_perturb')
    scenes['reset'] = run_scene('reset')
    scenes['transplant'] = run_scene('transplant')

    def compare_hist(scene_hist, skip=()):
        skip = set(skip)
        rel, cos, normr = [], [], []
        for idx, t_norm in normal_hist.items():
            if idx in skip:
                continue
            t_scene = scene_hist.get(idx)
            if t_scene is None or tuple(t_norm.shape) != tuple(t_scene.shape):
                continue
            a = t_norm.reshape(-1)
            b = t_scene.reshape(-1)
            eps = 1e-12
            na = float(a.pow(2).sum().sqrt().item())
            nb = float(b.pow(2).sum().sqrt().item())
            rel.append(float((a - b).pow(2).sum().sqrt().item() /
                             max(nb, eps)))
            cos.append(float(torch.dot(a, b).item() /
                             max(na * nb, eps)))
            normr.append(nb / max(na, eps))
        return {
            'n': len(rel),
            'rel_l2_vs_normal': qsum(rel),
            'cosine_vs_normal': qsum(cos),
            'norm_ratio_scene_over_normal': qsum(normr),
        }

    comparisons = {}
    for name in ('normal_repeat', 'current_feat_perturb', 'reset',
                 'transplant'):
        skip = {state['donor_idx']} if name == 'transplant' else ()
        comparisons[name] = compare_hist(scenes[name]['hist'], skip=skip)

    report = {
        'tool': 'tools/probe_history_only_p0_20261217.py',
        'config': args.config,
        'ckpt': args.ckpt,
        'config_sha256': sha256(args.config),
        'ckpt_sha256': sha256(args.ckpt),
        'frames_requested': int(args.frames),
        'load': {'missing': list(missing)[:20], 'n_missing': len(missing),
                 'unexpected': list(unexpected)[:20],
                 'n_unexpected': len(unexpected)},
        'strict_branch_definition': (
            'h_next=transition(z_prev,h_prev) [identity alignment]; '
            'mu_p=prior_mu(h_next); S_hist=output_proj(mu_p); '
            'inputs=h_prev,z_prev only (no current feat/posterior/deform align)'
        ),
        'contract_summary': _summarize_contract(state['normal_contract']),
        'normal_contract_records': state['normal_contract'],
        'scenes': {
            k: {
                'scene': v['scene'],
                'seconds': v['seconds'],
                'n_samples': v['n_samples'],
                'records': v['records'],
                'donor_used': v.get('donor_used'),
            }
            for k, v in scenes.items()
        },
        'comparisons': comparisons,
        'grad_records': state['grad_records'],
        'donor': {
            'idx': state['donor_idx'],
            'h_shape': list(state['donor']['h'].shape)
            if state['donor'] is not None else None,
            'z_shape': list(state['donor']['z'].shape)
            if state['donor'] is not None else None,
        },
        'total_seconds': None,
    }

    # Release GPU-side temporary tensors; no weights were updated.
    del normal_hist
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return report


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',
                   default=('configs/r4det/TJ4D-R4Det_official_parity_N3_18e_'
                            'rssm_bptt0_laca_sgcb_decodedkp_fw_n3pkg.py'))
    p.add_argument('--ckpt',
                   default=('/data/lurui/work_dirs/trunk_laca_sgcb_dkp_fwn3pkg_'
                            '18e_seed0_20261209/epoch_13.pth'))
    p.add_argument('--frames', type=int, default=8,
                   help='val samples for short probe (default 8; smoke=2)')
    p.add_argument('--grad-frames', type=int, default=1,
                   help='normal-scene samples for P0-3 dry-run grad path')
    p.add_argument('--out', default=None)
    return p.parse_args()


def main():
    args = parse_args()
    t0 = time.time()
    report = run_probe(args)
    report['total_seconds'] = time.time() - t0
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, 'w') as f:
            f.write(text)
    print('[history-p0] DONE seconds=%.2f' % report['total_seconds'])
    print('[history-p0] contract:', json.dumps(
        report['contract_summary'], ensure_ascii=False))
    print('[history-p0] comparisons:', json.dumps(
        report['comparisons'], ensure_ascii=False))
    print('[history-p0] grad groups:', json.dumps(
        report['grad_records'][:1], ensure_ascii=False)[:1200])


if __name__ == '__main__':
    main()
