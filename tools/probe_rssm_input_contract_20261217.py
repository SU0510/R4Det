#!/usr/bin/env python
"""Step-0 read-only probe: RSSM residual-vs-feature input contract + history baselines.

Questions:
  1. What is the actual input contract of the trained detector?
     B = current-frame BEV feature entering temporal_fusion (after RCFusion).
     S = output_proj(z_t) residual; O = B + S (main fusion output).
     Report ||S||/||B||, channel RMS stats, spatial-DC / channel-common-mode /
     global-offset / rank-1 energy fractions, cos(S,B), scalar projection
     residual.
  2. Baseline history-dependence probes on the same checkpoint/val subset:
     normal, deterministic repeat, history_reset (fusion state cleared right
     before current-frame fusion), and state_transplant (donor sample's history
     h/z state injected before current-frame fusion).  Compare head-input
     feature deltas, fusion output/state deltas and compact detection-output
     summaries.  This is a subset baseline, not a full-val AP run.

Read-only: monkeypatch wrappers only; model weights untouched; no checkpoint
written; eval mode.  Use:
  CUDA_VISIBLE_DEVICES=<uuid> OMP_NUM_THREADS=4 python tools/probe_rssm_input_contract_20261217.py \
      --config ... --ckpt ... --frames 24 --out ...
"""
import argparse
import copy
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

# Offline-eval rule: legacy box3d structures before mmdet3d imports.
import training_old_version  # noqa: E402
training_old_version.use_old_version()

torch.set_num_threads(4)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()


def qsum(vals):
    vals = [v for v in vals if v is not None and math.isfinite(float(v))]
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


def _feature_stats(X, name):
    """Per-sample (B=1) feature-contract statistics for X (1,C,H,W)."""
    out = {}
    with torch.no_grad():
        x = X.detach().float()
        if x.dim() != 4:
            return out
        B, C, H, W = x.shape
        if B != 1:
            return out
        eps = 1e-12
        x2 = x.pow(2)
        total = float(x2.sum().item()) + eps
        b_norm = math.sqrt(total)
        out[name + '_norm'] = b_norm
        out[name + '_rms'] = math.sqrt(total / max(x.numel(), 1))

        # Energy fractions of common-mode/DC components.
        # spatial DC: channel-wise mean over (H,W) held constant over space.
        mu_hw = x.mean(dim=(2, 3), keepdim=True)
        out['%s_spatial_dc_frac' % name] = float(
            (mu_hw.pow(2).sum().item() * H * W) / total)
        # channel-common map: mean over channels held constant over channels.
        mu_c = x.mean(dim=1, keepdim=True)
        out['%s_channel_common_frac' % name] = float(
            (mu_c.pow(2).sum().item() * C) / total)
        # global constant offset.
        gm = float(x.mean().item())
        out['%s_global_offset_frac' % name] = float(
            (gm * gm * x.numel()) / total)
        # Top singular direction energy fraction (raw, uncentered).
        xm = x.reshape(C, H * W)
        G = xm @ xm.t()
        try:
            eig = torch.linalg.eigvalsh(G)
            out['%s_rank1_frac' % name] = float(
                eig[-1].item() / (float(G.trace().item()) + eps))
        except Exception:
            out['%s_rank1_frac' % name] = None
        # Per-channel RMS quantiles.
        rms_c = x2.mean(dim=(2, 3)).sqrt().reshape(-1)
        qs = torch.quantile(
            rms_c,
            torch.tensor([0.0, 0.1, 0.5, 0.9, 1.0], device=x.device))
        for qn, qv in zip(('min', 'p10', 'median', 'p90', 'max'), qs):
            out['%s_chan_rms_%s' % (name, qn)] = float(qv.item())
    return out


def _relation_stats(B, S, O):
    out = {}
    with torch.no_grad():
        b = B.detach().float()
        s = S.detach().float()
        o = O.detach().float()
        eps = 1e-12
        b2 = float(b.pow(2).sum().item()) + eps
        s2 = float(s.pow(2).sum().item()) + eps
        o2 = float(o.pow(2).sum().item()) + eps
        out['b_norm'] = math.sqrt(b2)
        out['s_norm'] = math.sqrt(s2)
        out['o_norm'] = math.sqrt(o2)
        out['s_over_b_norm'] = math.sqrt(s2 / b2)
        out['o_over_b_norm'] = math.sqrt(o2 / b2)
        out['cos_s_b'] = float((s * b).sum().item() / math.sqrt(s2 * b2))
        alpha = float((s * b).sum().item() / b2)
        out['scalar_projection_alpha'] = alpha
        out['s_orth_residual_over_s'] = float(
            (s - alpha * b).pow(2).sum().item() / s2) ** 0.5
        out['o_minus_b_minus_s_rel'] = float(
            (o - b - s).pow(2).sum().item() / o2) ** 0.5
    return out


def _pred_summary(result):
    pb = result.get('pts_bbox', {}) if isinstance(result, dict) else {}
    if not isinstance(pb, dict):
        return {'n_boxes': 0, 'score_sum': 0.0, 'score_max': 0.0}
    sc = pb.get('scores_3d')
    if sc is None:
        return {'n_boxes': 0, 'score_sum': 0.0, 'score_max': 0.0}
    if hasattr(sc, 'detach'):
        sc = sc.detach().cpu().float().reshape(-1)
        n = int(sc.numel())
        return {
            'n_boxes': n,
            'score_sum': float(sc.sum().item()) if n else 0.0,
            'score_max': float(sc.max().item()) if n else 0.0,
        }
    try:
        arr = np.asarray(sc, dtype=np.float64).reshape(-1)
        return {
            'n_boxes': int(arr.size),
            'score_sum': float(arr.sum()) if arr.size else 0.0,
            'score_max': float(arr.max()) if arr.size else 0.0,
        }
    except Exception:
        return {'n_boxes': 0, 'score_sum': 0.0, 'score_max': 0.0}


def run_probe(args):
    from mmcv import Config
    from mmcv.parallel import MMDataParallel
    from mmdet3d.apis import single_gpu_test
    from mmdet3d.datasets import build_dataloader, build_dataset
    from mmdet3d.models import build_model

    torch.manual_seed(0)
    np.random.seed(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    cfg = Config.fromfile(args.config)
    project = os.path.splitext(os.path.basename(args.config))[0]
    figures_path = os.path.join('/tmp', 'rssm_input_contract_probe_figures')
    os.makedirs(figures_path, exist_ok=True)
    cfg.model.update(meta_info={'figures_path': figures_path,
                                'project_name': project})
    model = build_model(cfg.model,
                        train_cfg=cfg.get('train_cfg'),
                        test_cfg=cfg.get('test_cfg'))
    ckpt = torch.load(args.ckpt, map_location='cpu')
    sd = ckpt.get('state_dict', ckpt)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    report = {
        'config': args.config,
        'ckpt': args.ckpt,
        'config_sha256': sha256(args.config),
        'ckpt_sha256': sha256(args.ckpt),
        'frames_requested': args.frames,
        'load': {'missing': list(missing)[:20],
                 'n_missing': len(missing),
                 'unexpected': list(unexpected)[:20],
                 'n_unexpected': len(unexpected)},
    }
    if len(missing):
        raise RuntimeError('missing keys: %s' % list(missing)[:10])
    model = model.cuda().eval()
    dev = next(model.parameters()).device
    fusion = model.temporal_fusion
    assert fusion is not None

    dataset = build_dataset(cfg.data.val, dict(test_mode=True))
    order = np.random.RandomState(0).permutation(len(dataset))
    idxs = [int(i) for i in order[:min(int(args.frames), len(dataset))]]
    subset = torch.utils.data.Subset(dataset, idxs)

    # ---------------- hooks / wrappers (probe-only) ----------------
    state = {
        'scene': None,
        'sample_idx': 0,
        'current_active': False,
        'fusion_calls_current': 0,
        'contract_records': [],
        'fusion_records': [],
        'donor': None,
        'donor_idx': None,
        'donor_used': [],
    }
    op_outputs = []
    orig_op_forward = fusion.output_proj.forward

    def op_hook(module, inp, out):
        op_outputs.append(out.detach())

    op_handle = fusion.output_proj.register_forward_hook(op_hook)

    orig_fusion_forward = fusion.forward
    orig_extract = model.extract_feat

    def fusion_forward(feat, *fargs, **fkwargs):
        op_outputs.clear()
        out = orig_fusion_forward(feat, *fargs, **fkwargs)
        if not state['current_active']:
            return out
        state['fusion_calls_current'] += 1
        O = out[0]
        S = op_outputs[-1] if op_outputs else None
        rd = {
            'sample_idx': state['sample_idx'],
            'n_op_outputs': len(op_outputs),
            'b_norm': float(feat.detach().float().pow(2).sum().sqrt().item()),
            'o_norm': float(O.detach().float().pow(2).sum().sqrt().item()),
            'h_norm': (float(out[3].detach().float().pow(2).sum().sqrt().item())
                       if torch.is_tensor(out[3]) else None),
            'z_norm': (float(out[4].detach().float().pow(2).sum().sqrt().item())
                       if torch.is_tensor(out[4]) else None),
        }
        # SGCB side channel (not part of the main O=B+S feature readout):
        # aligned h/z states published by MotionAlignedRSSMFusion.
        sg = getattr(fusion, '_sgcb_aligned', None)
        if isinstance(sg, (tuple, list)) and len(sg) >= 2:
            if torch.is_tensor(sg[0]):
                rd['sgcb_h_norm'] = float(
                    sg[0].detach().float().pow(2).sum().sqrt().item())
            if torch.is_tensor(sg[1]):
                rd['sgcb_z_norm'] = float(
                    sg[1].detach().float().pow(2).sum().sqrt().item())
        if S is not None:
            rel = _relation_stats(feat, S, O)
            rd.update(rel)
            if state['scene'] == 'normal':
                cm = _feature_stats(feat, 'b')
                cm.update(_feature_stats(S, 's'))
                cm.update(rel)
                state['contract_records'].append(cm)
            # if multiple calls in one current extract, note it in record
            if len(op_outputs) != 1:
                rd['note'] = 'multiple output_proj calls in current frame'
        state['fusion_records'].append(rd)
        return out

    def extract_feat(*e_args, **e_kwargs):
        feat_or_dict = e_kwargs.get('feat_or_dict',
                                    e_args[4] if len(e_args) > 4 else 0)
        is_current = (int(feat_or_dict) == 1)
        if not is_current:
            return orig_extract(*e_args, **e_kwargs)

        idx = state['sample_idx']
        scene = state['scene']
        # ---- scene manipulation BEFORE the current-frame fusion ----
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
            elif idx == state['donor_idx']:
                state['donor_used'].append(False)
        elif scene == 'normal':
            if state['donor'] is None and fusion.h_state is not None:
                state['donor'] = {
                    'h': fusion.h_state.detach().clone().cpu(),
                    'z': fusion.z_state.detach().clone().cpu(),
                }
                state['donor_idx'] = idx
                state['donor_source_record'] = {
                    'idx': idx,
                    'h_norm': float(fusion.h_state.detach().float().pow(2)
                                    .sum().sqrt().item()),
                    'z_norm': float(fusion.z_state.detach().float().pow(2)
                                    .sum().sqrt().item()),
                }

        state['current_active'] = True
        state['fusion_calls_current'] = 0
        try:
            out = orig_extract(*e_args, **e_kwargs)
        finally:
            state['current_active'] = False
        if isinstance(out, dict) and idx < len(dataset):
            pts = out.get('pts_feats')
            if pts is not None and len(pts) > 0:
                t = pts[0].detach().float().cpu().clone()
                state.setdefault('head_inputs', {})[idx] = t
        state['sample_idx'] += 1
        return out

    fusion.forward = fusion_forward
    model.extract_feat = extract_feat
    wrapped = MMDataParallel(model, device_ids=[0])

    def run_scene(scene, store_inputs=True):
        state['scene'] = scene
        state['sample_idx'] = 0
        state['contract_records'] = []
        state['fusion_records'] = []
        state['fusion_calls_current'] = 0
        state['donor_used'] = []
        state['head_inputs'] = {}
        loader = build_dataloader(subset, samples_per_gpu=1,
                                  workers_per_gpu=2, dist=False, shuffle=False)
        t0 = time.time()
        results = single_gpu_test(wrapped, loader)
        assert len(results) == len(subset), (len(results), len(subset))
        assert state['sample_idx'] == len(subset), (
            scene, state['sample_idx'], len(subset))
        preds = [_pred_summary(r) for r in results]
        rec = {
            'scene': scene,
            'seconds': time.time() - t0,
            'n_samples': len(subset),
            'preds': preds,
            'fusion_records': state['fusion_records'],
            'contract_records': state['contract_records'] if scene == 'normal'
            else None,
            'donor_used': list(state['donor_used']) if scene == 'transplant'
            else None,
        }
        return rec, state['head_inputs']

    def compare_inputs(normal_inputs, scene_inputs, skip_indices=()):
        """Compare current-frame head-input features (pts_feats[0])."""
        rel_l2, cos, norm_ratio, max_abs = [], [], [], []
        skip_indices = set(skip_indices)
        for idx, t_norm in normal_inputs.items():
            if idx in skip_indices:
                continue
            t_scene = scene_inputs.get(idx)
            if t_scene is None or tuple(t_norm.shape) != tuple(t_scene.shape):
                continue
            a = t_norm.reshape(-1)
            b = t_scene.reshape(-1)
            na = float(a.pow(2).sum().sqrt().item())
            nb = float(b.pow(2).sum().sqrt().item())
            eps = 1e-12
            d = (a - b)
            rel_l2.append(float(d.pow(2).sum().sqrt().item() /
                                max(na, eps)))
            cos.append(float(torch.dot(a, b).item() /
                             max(na * nb, eps)))
            norm_ratio.append(nb / max(na, eps))
            max_abs.append(float(d.abs().max().item()))
        return {
            'n': len(rel_l2),
            'rel_l2': qsum(rel_l2),
            'cosine': qsum(cos),
            'norm_ratio_scene_over_normal': qsum(norm_ratio),
            'max_abs_delta': qsum(max_abs),
        }

    t_all = time.time()
    scenes = {}
    # Normal first: also captures donor history state + input contract stats.
    scenes['normal'], normal_inputs = run_scene('normal')
    if state['donor'] is None:
        raise RuntimeError('no donor history state captured in normal pass')

    scenes['normal_repeat'], scene_inputs = run_scene('normal_repeat')
    repeat_input_compare = compare_inputs(normal_inputs, scene_inputs)
    del scene_inputs
    scenes['reset'], scene_inputs = run_scene('reset')
    reset_input_compare = compare_inputs(normal_inputs, scene_inputs)
    del scene_inputs
    scenes['transplant'], scene_inputs = run_scene('transplant')
    transplant_input_compare = compare_inputs(
        normal_inputs, scene_inputs, skip_indices={state['donor_idx']})
    del scene_inputs
    op_handle.remove()
    fusion.forward = orig_fusion_forward
    model.extract_feat = orig_extract

    report['env'] = {
        'python': sys.version.split()[0],
        'torch': torch.__version__,
        'cuda_device': torch.cuda.get_device_name(0),
        'gpu_uuid': os.environ.get('CUDA_VISIBLE_DEVICES', ''),
    }
    report['model'] = {
        'fusion_class': type(fusion).__name__,
        'seq_len': int(model.seq_len),
        'rssm_bptt_steps': int(getattr(model, 'rssm_bptt_steps', -1)),
    }
    report['dataset'] = {
        'len': len(dataset),
        'subset_indices': idxs,
        'subset_size': len(idxs),
    }
    report['donor'] = {
        'idx': state['donor_idx'],
        'source': state.get('donor_source_record'),
        'h_shape': list(state['donor']['h'].shape),
        'z_shape': list(state['donor']['z'].shape),
    }
    report['head_input_comparisons'] = {
        'normal_repeat': repeat_input_compare,
        'reset': reset_input_compare,
        'transplant': transplant_input_compare,
    }
    report['scenes'] = scenes
    report['seconds'] = time.time() - t_all

    # aggregate input-contract records
    cr = scenes['normal']['contract_records']
    keys = sorted({k for r in cr for k in r if isinstance(r[k], (int, float))})
    report['contract_summary'] = {k: qsum([r.get(k) for r in cr])
                                  for k in keys}
    # comparisons vs normal
    norm_preds = scenes['normal']['preds']
    norm_fr = scenes['normal']['fusion_records']
    for sc in ('normal_repeat', 'reset', 'transplant'):
        preds = scenes[sc]['preds']
        fr = scenes[sc]['fusion_records']
        p_delta = []
        for i in range(len(preds)):
            p_delta.append({
                'n_boxes_delta': preds[i]['n_boxes'] -
                norm_preds[i]['n_boxes'],
                'score_sum_delta': preds[i]['score_sum'] -
                norm_preds[i]['score_sum'],
                'score_max_delta': preds[i]['score_max'] -
                norm_preds[i]['score_max'],
            })
        # fusion stats deltas per sample (normal indexed by current idx)
        norm_by_idx = {r['sample_idx']: r for r in norm_fr}
        fr_delta = []
        for r in fr:
            i = r['sample_idx']
            n = norm_by_idx.get(i)
            if n is None:
                continue
            d = {'sample_idx': i}
            for key in ('s_over_b_norm', 'o_over_b_norm', 'cos_s_b',
                        'h_norm', 'z_norm', 'o_norm',
                        'sgcb_h_norm', 'sgcb_z_norm'):
                if key in r and key in n and r[key] is not None \
                        and n[key] is not None:
                    d[key + '_delta'] = r[key] - n[key]
            fr_delta.append(d)
        report['comparisons_' + sc] = {
            'pred_delta_summary': {
                'n_boxes_delta_abs_mean': float(np.mean(
                    [abs(x['n_boxes_delta']) for x in p_delta])),
                'score_sum_delta_abs_mean': float(np.mean(
                    [abs(x['score_sum_delta']) for x in p_delta])),
                'score_max_delta_abs_mean': float(np.mean(
                    [abs(x['score_max_delta']) for x in p_delta])),
            },
            'fusion_delta_summary': {
                k: qsum([d.get(k) for d in fr_delta])
                for k in sorted({k for d in fr_delta for k in d
                                 if k != 'sample_idx'})
            },
        }

    # store normal head input summary (not tensors)
    if normal_inputs:
        hs = {}
        for idx, t in normal_inputs.items():
            t2 = t.float()
            hs[str(idx)] = {
                'shape': list(t.shape),
                'norm': float(t2.pow(2).sum().sqrt().item()),
                'mean': float(t2.mean().item()),
                'rms': float(t2.pow(2).mean().sqrt().item()),
            }
        report['normal_head_inputs'] = hs
    report['elapsed_sec_total'] = time.time() - t_all

    with open(args.out, 'w') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print('[contractprobe] DONE', args.out,
          'samples=', len(idxs), 'seconds=', report['seconds'],
          'donor=', report['donor']['idx'], flush=True)
    # concise stdout
    cs = report['contract_summary']
    for k in ('s_over_b_norm', 'cos_s_b', 'scalar_projection_alpha',
              's_orth_residual_over_s', 'b_spatial_dc_frac',
              's_spatial_dc_frac', 'b_channel_common_frac',
              's_channel_common_frac', 'b_rank1_frac', 's_rank1_frac'):
        if k in cs and cs[k]:
            print('[contractprobe] %-30s median=%.6g mean=%.6g' % (
                k, cs[k]['median'], cs[k]['mean']), flush=True)
    for sc in ('normal_repeat', 'reset', 'transplant'):
        c = report['comparisons_' + sc]
        print('[contractprobe] %-14s pred_abs: nbox=%.3f score_sum=%.3f '
              'score_max=%.3f' % (
                  sc,
                  c['pred_delta_summary']['n_boxes_delta_abs_mean'],
                  c['pred_delta_summary']['score_sum_delta_abs_mean'],
                  c['pred_delta_summary']['score_max_delta_abs_mean']),
              flush=True)
        hc = report['head_input_comparisons'][sc]
        if hc['rel_l2']:
            print('[contractprobe] %-14s head_input rel_l2 median=%.6g '
                  'cos median=%.6g' % (
                      sc, hc['rel_l2']['median'],
                      hc['cosine']['median']), flush=True)
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--ckpt', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--frames', type=int, default=24)
    a = p.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    run_probe(a)


if __name__ == '__main__':
    main()
