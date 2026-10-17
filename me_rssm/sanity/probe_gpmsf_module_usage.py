#!/usr/bin/env python3
"""CPU in-situ probe of the GP-MSF module on a REAL captured frame.

Why: the weight forensics (``probe_gpmsf_weight_forensics.py``) shows *what the
numbers in the checkpoint are* (1/5.5 amplitude residual, level/address biases
barely moved from their init).  It cannot show *what the trained module does to
real features*.  This probe closes that gap without a GPU: it replays a real
TJ4D frame captured from a live forward pass (``real_frame_ep4_capture.pt``,
batch 2) through the module in eval/no-grad mode and records, per arm:

  * level softmax usage (radar 3 levels / image 3 levels), per head, plus the
    null-candidate weight (how often the module refuses the evidence),
  * learned metric address displacement ``disp`` (m) per head and per candidate,
    trained vs fresh init,
  * message amplitudes ||m_r||, ||m_i|| against the base query amplitudes
    ||proj_cam(img_bev)||, ||proj_rad(radar_bev)|| and the raw BEV norms,
  * the injected residual ||proj_r2c(m_r)||, ||proj_i2r(m_i)|| and their
    range / lateral profile on the BEV canvas (cells are metric: bev_origin +
    bev_cell), so "where on the ground does the branch act" is answered in
    metres rather than by assertion,
  * counterfactual amplitudes: the fused-BEV delta caused by removing the
    radar->camera term, the image->radar term and both (both == the plain
    ConcatConv baseline path).

Arms:
  trained       checkpoint as-is
  no_r2c        proj_r2c output forced to zero   (radar->camera term removed)
  no_i2r        proj_i2r output forced to zero   (image->radar term removed)
  zero_both     both forced to zero              (== baseline ConcatConv path)
  fresh         new parameters re-initialised with the module's own init
                (address generator back to its structured prior)

Read-only: no training, no weight write, no AP claim.  The frame's *upstream*
features come from an ep4 vintage run (documented in the meta of the capture),
so the probe is evidence about the module, not about the mature end-to-end
detector; that distinction is stated in the generated report.

Usage::

  python me_rssm/sanity/probe_gpmsf_module_usage.py \
    --config <gpmsf cfg> --checkpoint <ckpt | -> \
    --capture work_dirs/gpmsf_ops/real_frame_ep4_capture.pt \
    --out work_dirs/gpmsf_ops/module_usage_<tag>.json [--threads 32]
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# keys the GP-MSF module deliberately keeps out of the checkpoint
NON_PERSISTENT = ('cross_attention.offset_bounds', 'cross_attention.z_refs',
                  'cross_attention._pos_enc')

RANGE_EDGES = (0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 1e9)
RANGE_NAMES = ('00_10m', '10_20m', '20_30m', '30_40m', '40_50m', '50_60m', '60m_plus')


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', required=True)
    ap.add_argument('--checkpoint', default=None, help='"-" = fresh init only')
    ap.add_argument('--capture', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--arms', default='trained,no_r2c,no_i2r,zero_both,fresh')
    ap.add_argument('--threads', type=int, default=32)
    ap.add_argument('--query-chunk', type=int, default=4096)
    ap.add_argument('--out-dir-label', default=None)
    return ap.parse_args()


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, default=float) + '\n')
    os.replace(tmp, path)


def main():
    args = parse_args()
    torch.set_num_threads(int(args.threads))
    torch.set_grad_enabled(False)

    from mmcv import Config
    from mmcv.runner import load_checkpoint
    from mmdet3d.models import build_model
    import me_rssm  # noqa: F401
    try:
        from mmdet.utils import compat_cfg
    except ImportError:
        from mmdet3d.utils import compat_cfg

    out_path = Path(args.out)
    report = dict(status='running', config=os.path.abspath(args.config),
                  checkpoint=None if args.checkpoint in (None, '-') else os.path.abspath(args.checkpoint),
                  capture=os.path.abspath(args.capture), device='cpu',
                  threads=int(args.threads), arms_requested=list(args.arms.split(',')),
                  no_ap_claim=True, no_weights_written=True,
                  caveat=('upstream features of the captured frame come from an ep4 '
                          'vintage run; statements are about the module, not about the '
                          'mature end-to-end detector'))
    save = lambda: write_json(out_path, report)  # noqa: E731
    save()

    cfg = compat_cfg(Config.fromfile(args.config))
    cfg.model.meta_info = dict(project_name=Path(args.config).stem,
                               figures_path=str(out_path.parent))
    model = build_model(cfg.model, train_cfg=None, test_cfg=cfg.get('test_cfg'))
    model.init_weights()
    if args.checkpoint not in (None, '-'):
        load_checkpoint(model, args.checkpoint, map_location='cpu', strict=False)
        ck = torch.load(args.checkpoint, map_location='cpu')
        sd = ck.get('state_dict', ck)
        report['checkpoint_meta'] = dict(epoch=ck.get('meta', {}).get('epoch'),
                                         keys_unexpected_expected=NON_PERSISTENT)
    fusion = model.cross_attention
    fusion.eval()
    fusion.collect_stats = True
    fusion.query_chunk = int(args.query_chunk)
    fusion.active_cells_only = True
    fusion.require_geo = False
    report['module'] = dict(bev_shape=list(fusion.bev_shape), bev_origin=list(fusion.bev_origin),
                            bev_cell=float(fusion.bev_cell), embed_dim=int(fusion.embed_dim),
                            num_heads=int(fusion.num_heads), head_dim=int(fusion.head_dim),
                            num_offsets=int(fusion.num_offsets),
                            num_rad_levels=int(fusion.num_rad_levels),
                            num_image_levels=int(fusion.image_num_levels),
                            num_heights=int(fusion.num_heights),
                            active_cells_only=True, eval_mode=True)

    dump = torch.load(args.capture, map_location='cpu')
    img = dump['img'].detach()
    radar = dump['radar'].detach()
    geo = {}
    for k, v in dump['geo'].items():
        if k in ('img_feats', 'radar_levels', 'points'):
            geo[k] = [x.detach() if torch.is_tensor(x) else x for x in v]
        elif torch.is_tensor(v):
            geo[k] = v.detach()
        else:
            geo[k] = v
    b = img.shape[0]
    report['frame'] = dict(batch=int(b), img=list(img.shape), radar=list(radar.shape),
                           capture_meta=dump.get('meta', {}))
    save()

    # ---- metric cell coordinates (BEV canvas -> metres) -------------------
    h, w = int(fusion.bev_shape[0]), int(fusion.bev_shape[1])
    xs = fusion.bev_origin[0] + (torch.arange(w, dtype=torch.float32) + 0.5) * fusion.bev_cell
    ys = fusion.bev_origin[1] + (torch.arange(h, dtype=torch.float32) + 0.5) * fusion.bev_cell
    rr = torch.sqrt(xs[None, :] ** 2 + ys[:, None] ** 2)
    range_mask = [(rr >= lo) & (rr < hi) for lo, hi in zip(RANGE_EDGES[:-1], RANGE_EDGES[1:])]
    report['range_bins'] = dict(names=list(RANGE_NAMES),
                                cells=[int(m.sum()) for m in range_mask],
                                note='distance of BEV cell centre from sensor origin, metres')

    # ---- instrumentation ---------------------------------------------------
    state = {}
    hooks = []

    # address recorder: wrap _addresses once, tag read from state['_tag']
    original_addresses = fusion._addresses

    def addresses_spy(f_cat_c, cell_xy, e_r, e_t):
        addr, disp = original_addresses(f_cat_c, cell_xy, e_r, e_t)
        tag = state['_tag']
        rec = state.setdefault(tag, {})
        d = disp.detach()                                   # (B, Hd, qc, K, 2)
        per_head = []
        for hd_i in range(d.shape[1]):
            dh = d[:, hd_i]                                 # (B, qc, K, 2)
            per_head.append(dict(
                norm_mean=float(dh.norm(dim=-1).mean()),
                parallel_mean=float(dh[..., 0].mean()),
                tangent_mean=float(dh[..., 1].mean()),
                per_candidate_norm=[float(dh[..., k, :].norm(dim=-1).mean())
                                    for k in range(dh.shape[2])],
                per_candidate_radial_mean=[float(dh[..., k, 0].mean())
                                           for k in range(dh.shape[2])]))
        rec.setdefault('addr_per_head', []).append(per_head)
        rec.setdefault('addr_calls', 0)
        rec['addr_calls'] += 1
        rec.setdefault('addr_norm_samples', []).append(
            float(d.norm(dim=-1).mean()))
        return addr, disp

    fusion._addresses = addresses_spy

    # softmax recorder: level mixing + null weights, call-order tagged
    import mmdet3d.models.fusion_layers.geometry_multiscale_fusion as gm
    original_softmax = gm._masked_softmax

    HIST_BINS = [0, .05, .1, .25, .5, .75, .9, 1.0001]

    def cond_stats(res, mask, name, tag, cand=False):
        """Row-weighted accumulators for one masked softmax call.

        Canvas means of a masked softmax are diluted by rows whose mask is
        empty (an all-False row softmaxes to exactly uniform), and chunk sizes
        differ inside one forward, so everything is accumulated as sums plus
        row counts instead of per-chunk means.
        """
        with torch.no_grad():
            rec = state.setdefault(tag, {})
            acc = rec.setdefault('acc', {}).setdefault(name, dict(
                rows=0, valid_rows=0, level_sum=None, cond_level_sum=None,
                cond_null_sum=0.0, cond_n=0, hist=[0] * (len(HIST_BINS) - 1),
                entropy_sum=0.0, head_level_sum=None, head_count=None,
                cand_rows=0, cand_null_sum=0.0, cand_n=0,
                cand_hist=[0] * (len(HIST_BINS) - 1), cand_level_sum=None))
            L = int(res.shape[-1])
            if acc['level_sum'] is None:
                acc['level_sum'] = [0.0] * L
                acc['cond_level_sum'] = [0.0] * L
                acc['cand_level_sum'] = [0.0] * L
                acc['head_level_sum'] = [[0.0] * L for _ in range(res.shape[1])]
                acc['head_count'] = [0] * res.shape[1]
            anyv = mask.any(dim=-1)
            n_rows, n_val = int(anyv.numel()), int(anyv.sum())
            acc['rows'] += n_rows
            acc['valid_rows'] += n_val
            ls = res.sum(dim=tuple(range(res.dim() - 1)))
            for i in range(L):
                acc['level_sum'][i] += float(ls[i])
            if n_val:
                sub = res[anyv]
                col = sub.sum(0)
                for i in range(L):
                    acc['cond_level_sum'][i] += float(col[i])
                acc['cond_null_sum'] += float(sub[..., -1].sum())
                acc['cond_n'] += int(sub.shape[0])
                acc['hist'] = (np.asarray(acc['hist']) + np.histogram(
                    sub[..., -1].detach().flatten().numpy(), bins=HIST_BINS)[0]).tolist()
                acc['entropy_sum'] += float(
                    (-(sub.clamp_min(1e-12).log() * sub).sum(-1)).sum())
                for hd_i in range(res.shape[1]):
                    v = anyv[:, hd_i]
                    if int(v.sum()):
                        m = res[:, hd_i][v]
                        c = m.sum(0)
                        for i in range(L):
                            acc['head_level_sum'][hd_i][i] += float(c[i])
                        acc['head_count'][hd_i] += int(m.shape[0])
            if cand:
                hc = mask[..., :-1].any(dim=-1)
                acc['cand_rows'] += int(hc.sum())
                if int(hc.sum()):
                    sc = res[hc]
                    col = sc.sum(0)
                    for i in range(L):
                        acc['cand_level_sum'][i] += float(col[i])
                    acc['cand_null_sum'] += float(sc[..., -1].sum())
                    acc['cand_n'] += int(sc.shape[0])
                    acc['cand_hist'] = (np.asarray(acc['cand_hist']) + np.histogram(
                        sc[..., -1].detach().flatten().numpy(), bins=HIST_BINS)[0]).tolist()

    def softmax_spy(scores, mask, dim):
        res = original_softmax(scores, mask, dim)
        tag = state['_tag']
        rec = state.setdefault(tag, {})
        last = int(res.shape[-1])
        if last == fusion.num_rad_levels and rec.get('await') == 'rad_levels':
            cond_stats(res, mask, 'beta_rad', tag)
            rec['await'] = 'img_levels'
        elif last == fusion.image_num_levels and rec.get('await') == 'img_levels':
            cond_stats(res, mask, 'beta_img', tag)
            rec['await'] = 'rad_cand'
        elif last == fusion.num_offsets + 1 and rec.get('await') == 'rad_cand':
            cond_stats(res, mask, 'w_rad', tag, cand=True)
            rec['await'] = 'img_cand'
        elif last == fusion.num_offsets * fusion.num_heights + 1 and rec.get('await') == 'img_cand':
            cond_stats(res, mask, 'w_img', tag, cand=True)
            rec['await'] = 'rad_levels'
        return res

    gm._masked_softmax = softmax_spy

    def install(tag):
        clear()
        state['_tag'] = tag
        state[tag] = {'await': 'rad_levels'}
        hooks.append(fusion.proj_cam.register_forward_hook(post_keep_for(tag, 'proj_cam')))
        hooks.append(fusion.proj_rad.register_forward_hook(post_keep_for(tag, 'proj_rad')))

    def clear():
        for hk in hooks:
            hk.remove()
        del hooks[:]

    def post_keep_for(tag, name):
        def fn(module, inputs, output):
            out = output.detach()
            state[tag]['out_%s_rms' % name] = float(out.pow(2).mean().sqrt())
            state[tag]['out_%s_cell_norm_mean' % name] = float(out.pow(2).sum(dim=1).mean().sqrt())
            return output
        return fn

    def pre_in_for(tag, name):
        def fn(module, inputs):
            t = inputs[0].detach()
            state[tag]['in_%s_rms' % name] = float(t.pow(2).mean().sqrt())
            state[tag]['in_%s_cell_norm_mean' % name] = float(t.pow(2).sum(dim=1).mean().sqrt())
            state[tag]['in_%s_norm_p50' % name] = float(t.norm(dim=1).flatten().median())
            state[tag]['in_%s_norm_p99' % name] = float(t.norm(dim=1).flatten().quantile(0.99))
        return fn

    def zero_out_for(tag, name):
        def fn(module, inputs, output):
            out = output.detach()
            cell = out.pow(2).sum(dim=1).mean(dim=0)
            state[tag]['res_%s_rms' % name] = float(out.pow(2).mean().sqrt())
            state[tag]['res_%s_cell_rms_mean' % name] = float(cell.mean().sqrt())
            state[tag]['res_%s_cell_rms_p99' % name] = float(cell.flatten().quantile(0.99).sqrt())
            state[tag]['res_%s_cell_rms_max' % name] = float(cell.max().sqrt())
            state[tag]['res_%s_energy_by_range' % name] = [
                float(out[:, :, m].pow(2).sum(dim=(0, 1)).mean()) if m.any() else 0.0
                for m in range_mask]
            state[tag]['res_%s_energy_total' % name] = float(out.pow(2).sum(dim=(0, 1)).mean())
            state[tag]['res_%s_energy_per_cell_by_range' % name] = [
                float(out[:, :, m].pow(2).sum(dim=(0, 1)).mean() / max(int(m.sum()), 1))
                for m in range_mask]
            return torch.zeros_like(output)
        return fn

    def keep_for(tag, name):
        def fn(module, inputs, output):
            out = output.detach()
            cell = out.pow(2).sum(dim=1).mean(dim=0)
            state[tag]['res_%s_rms' % name] = float(out.pow(2).mean().sqrt())
            state[tag]['res_%s_cell_rms_mean' % name] = float(cell.mean().sqrt())
            state[tag]['res_%s_cell_rms_p99' % name] = float(cell.flatten().quantile(0.99).sqrt())
            state[tag]['res_%s_cell_rms_max' % name] = float(cell.max().sqrt())
            state[tag]['res_%s_energy_by_range' % name] = [
                float(out[:, :, m].pow(2).sum(dim=(0, 1)).mean()) if m.any() else 0.0
                for m in range_mask]
            state[tag]['res_%s_energy_total' % name] = float(out.pow(2).sum(dim=(0, 1)).mean())
            state[tag]['res_%s_energy_per_cell_by_range' % name] = [
                float(out[:, :, m].pow(2).sum(dim=(0, 1)).mean() / max(int(m.sum()), 1))
                for m in range_mask]
            return output
        return fn

    trained_state = {k: v.detach().clone() for k, v in fusion.state_dict().items()}

    def run_arm(tag, zero_r2c=False, zero_i2r=False):
        for hk in hooks:
            hk.remove()
        del hooks[:]
        state['_tag'] = tag
        state[tag] = {'await': 'rad_levels'}
        hooks.append(fusion.proj_cam.register_forward_hook(keep_for(tag, 'proj_cam')))
        hooks.append(fusion.proj_rad.register_forward_hook(keep_for(tag, 'proj_rad')))
        hooks.append(fusion.proj_r2c.register_forward_pre_hook(pre_in_for(tag, 'm_r')))
        hooks.append(fusion.proj_i2r.register_forward_pre_hook(pre_in_for(tag, 'm_i')))
        hooks.append(fusion.proj_r2c.register_forward_hook(
            zero_out_for(tag, 'r2c') if zero_r2c else keep_for(tag, 'r2c')))
        hooks.append(fusion.proj_i2r.register_forward_hook(
            zero_out_for(tag, 'i2r') if zero_i2r else keep_for(tag, 'i2r')))
        state[tag]['img_bev_rms'] = float(img.pow(2).mean().sqrt())
        state[tag]['radar_bev_rms'] = float(radar.pow(2).mean().sqrt())
        for nm, t in (('img_bev', img), ('radar_bev', radar)):
            state[tag]['%s_energy_per_cell_by_range' % nm] = [
                float(t[:, :, m].pow(2).sum(dim=(0, 1)).mean() / max(int(m.sum()), 1))
                for m in range_mask]
        out = fusion(img, radar, geo=geo)
        state[tag]['fused_rms'] = float(out.pow(2).mean().sqrt())
        state[tag]['fused_energy_total'] = float(out.pow(2).sum(dim=(0, 1)).mean())
        state[tag]['fused_energy_by_range'] = [
            float(out[:, :, m].pow(2).sum(dim=(0, 1)).mean()) if m.any() else 0.0
            for m in range_mask]
        state[tag]['fused_energy_per_cell_by_range'] = [
            float(out[:, :, m].pow(2).sum(dim=(0, 1)).mean() / max(int(m.sum()), 1))
            for m in range_mask]
        state[tag]['last_stats'] = dict(fusion.last_stats or {})
        state[tag]['out_tensor'] = out.detach().clone()
        print('[arm %s] fused rms %.6f  null_rad %.4f null_img %.4f  lv_rad %s' % (
            tag, state[tag]['fused_rms'],
            state[tag]['last_stats'].get('null_rad_weight', float('nan')),
            state[tag]['last_stats'].get('null_img_weight', float('nan')),
            [round(x, 4) for x in state[tag]['last_stats'].get('level_rad_weight', [])]),
            flush=True)
        return out

    arms = [a.strip() for a in args.arms.split(',') if a.strip()]
    order = []
    try:
        for arm in arms:
            if arm == 'trained':
                fusion.load_state_dict(trained_state)
                run_arm('trained')
            elif arm == 'no_r2c':
                fusion.load_state_dict(trained_state)
                run_arm('no_r2c', zero_r2c=True)
            elif arm == 'no_i2r':
                fusion.load_state_dict(trained_state)
                run_arm('no_i2r', zero_i2r=True)
            elif arm == 'zero_both':
                fusion.load_state_dict(trained_state)
                run_arm('zero_both', zero_r2c=True, zero_i2r=True)
            elif arm == 'fresh':
                fusion.load_state_dict(trained_state)
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(0)
                    fusion._build_new_params(gamma_init=1.0, null_score_init=0.0)
                run_arm('fresh')
            else:
                raise SystemExit('unknown arm %r' % arm)
            order.append(arm)
    finally:
        for hk in hooks:
            hk.remove()
        fusion._addresses = original_addresses
        gm._masked_softmax = original_softmax

    report['arms_run'] = order

    # ---- aggregate the records --------------------------------------------
    def merge_addr(rec):
        calls = rec.pop('addr_calls', 0)
        samples = rec.pop('addr_norm_samples', [])
        per_head = rec.pop('addr_per_head', [])
        if samples:
            rec['addr_norm_mean_over_chunks'] = float(np.mean(samples))
            rec['addr_norm_n_chunks'] = calls
        if per_head:
            nh = len(per_head[0])
            rec['addr_per_head_mean'] = []
            for i in range(nh):
                rec['addr_per_head_mean'].append(dict(
                    norm_mean=float(np.mean([p[i]['norm_mean'] for p in per_head])),
                    parallel_mean=float(np.mean([p[i]['parallel_mean'] for p in per_head])),
                    tangent_mean=float(np.mean([p[i]['tangent_mean'] for p in per_head])),
                    per_candidate_norm=[float(np.mean([p[i]['per_candidate_norm'][k]
                                                       for p in per_head]))
                                        for k in range(len(per_head[0][i]['per_candidate_norm']))],
                    per_candidate_radial_mean=[float(np.mean(
                        [p[i]['per_candidate_radial_mean'][k] for p in per_head]))
                        for k in range(len(per_head[0][i]['per_candidate_radial_mean']))]))
        return rec

    def merge_softmax(rec):
        acc = rec.pop('acc', {})
        for name, a in acc.items():
            rows = max(a['rows'], 1)
            n = max(a['cond_n'], 1)
            cn = max(a['cand_n'], 1)
            rec[name + '_valid_row_frac'] = a['valid_rows'] / rows
            rec[name + '_cand_row_frac'] = a['cand_rows'] / rows
            rec[name + '_canvas_mean_by_level'] = [x / rows for x in a['level_sum']]
            rec[name + '_cond_mean_by_level'] = [x / n for x in a['cond_level_sum']]
            rec[name + '_cond_null_mean'] = a['cond_null_sum'] / n
            rec[name + '_cond_entropy'] = a['entropy_sum'] / n
            rec[name + '_cond_hist_last'] = a['hist']
            rec[name + '_cond_per_head_by_level'] = [
                [x / max(a['head_count'][i], 1) for x in a['head_level_sum'][i]]
                for i in range(len(a['head_count']))]
            rec[name + '_cand_null_mean'] = a['cand_null_sum'] / cn
            rec[name + '_cand_mean_by_level'] = [x / cn for x in a['cand_level_sum']]
            rec[name + '_cand_hist_last'] = a['cand_hist']
        rec.pop('await', None)
        return rec

    outputs = {tag: state[tag].pop('out_tensor') for tag in order}
    stats = {tag: merge_softmax(merge_addr(dict(state[tag]))) for tag in order}
    fused_vals = {tag: stats[tag].pop('fused_energy_by_range') for tag in order}
    report['arms'] = stats

    # ---- counterfactual deltas vs the trained arm -------------------------
    if 'trained' in outputs:
        ref = outputs['trained']
        deltas = {}
        for tag in order:
            if tag == 'trained':
                continue
            diff = outputs[tag] - ref
            per_range = [float(diff[:, :, m].pow(2).mean().sqrt()) if m.any() else 0.0
                         for m in range_mask]
            cell = diff.pow(2).mean(dim=1).mean(dim=0)
            deltas[tag] = dict(
                rel_l2=float(diff.norm() / ref.norm()),
                rms=float(diff.pow(2).mean().sqrt()),
                max_abs=float(diff.abs().max()),
                cell_rms_mean=float(cell.mean().sqrt()),
                cell_rms_max=float(cell.max().sqrt()),
                rms_by_range=per_range,
                enabled_cells=report['range_bins']['cells'])
        report['delta_vs_trained'] = deltas

    report['energy_by_range'] = fused_vals
    report['range_energy_note'] = ('per-bin mean squared channel value over the canvas; '
                                   'comparable across arms because every arm keeps '
                                   'canvas shape fixed')
    report['status'] = 'ok'
    save()
    print('[probe] wrote %s' % out_path)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
