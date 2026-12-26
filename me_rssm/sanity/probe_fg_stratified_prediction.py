#!/usr/bin/env python3
"""P0-1: is the RSSM prior better than persistence ON FOREGROUND CELLS?

Read-only, single-GPU, no training.  The five recorded prior-prediction
probes (PPR / KL-balanced / predictive / drop-pred / controls) all measured
prior-vs-persistence on the WHOLE BEV and returned PRIOR_BELOW_PERSISTENCE.
But fg cells are only ~0.27% of the grid while the latent's sample-specific
content is ~4.3x concentrated on fg (§69), so a real local advantage could be
diluted into invisibility by the background.  This probe re-runs the
established next-frame axis metric machinery (probe_prior_prediction.py:
specific R2, elementwise win-rate, pre-registered margins) restricted to
per-cell foreground strata built from GT boxes:

  a_union  fg in source frame t or target frame t+1
  a_both   fg in both                (persistent foreground)
  a_new    fg in t+1 only            (where prediction must ADD value)
  a_gone   fg in t only              (disappeared foreground)
  bg       background everywhere
  cyc      cyclist GT boxes of the target frame (recurring failure class)

Predictors (identical to the recorded next_frame axis, target mu_q(t+1)):
  prior          mu_p(h_t)      model forecast from history only
  posterior_now  mu_q(t)        persistence rival (PRIMARY rival)
  linear         2*mu_q(t) - mu_q(t-1)   first-order extrapolation rival
  mean           calibration mean map    sanity check (R2 = 0 by construction)

A secondary READOUT-space axis repeats the same strata on
output_proj(mu_p) vs output_proj(mu_q) against output_proj(mu_q(t+1)) --
the detection-facing view of the same comparison.

Verdicts use the pre-registered margins of probe_prior_prediction.py
(R2_MARGIN = 0.02, WIN_RATE_MARGIN = 0.55), applied per stratum.  The
pre-registered H_fg test is the a_new stratum (and a_union as the robust
companion): H_fg HOLDS iff prior beats posterior_now there.

Also reported: per-stratum share of target-specific variance (leverage --
a stratum can only matter for AP if it carries variance) and per-class box
displacement between consecutive frames (is foreground even moving?).

Usage:
  CUDA_VISIBLE_DEVICES=5 python me_rssm/sanity/probe_fg_stratified_prediction.py \
    --config configs/r4det/TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0.py \
    --checkpoint /data/lurui/work_dirs/fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed0_20261022/epoch_18.pth \
    --out /data/lurui/work_dirs/fg_stratified_prediction_ep18_seed0_20261031/report.json

Smoke (wiring only):
  ... --num-samples 16 --calibration-count 8
"""

import argparse
import json
import os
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

from me_rssm.sanity.probe_history_necessity import (  # noqa: E402
    fingerprint, sha256_file,
)
from me_rssm.sanity.fg_probe_common import (  # noqa: E402
    GTMaskCache, sequence_frame_index, mask_pair_strata, bev_pair_stats,
)
from me_rssm.sanity.probe_prior_prediction import (  # noqa: E402
    R2_MARGIN, WIN_RATE_MARGIN, MIN_PER_SPLIT, MIN_USABLE,
    calibration_split, subsample,
)

STRATA = ('a_union', 'a_both', 'a_new', 'a_gone', 'bg')


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--num-samples', type=int, default=192)
    parser.add_argument('--calibration-count', type=int, default=48)
    parser.add_argument('--spatial-stride', type=int, default=4,
                        help='latent-space subsample stride')
    parser.add_argument('--readout-stride', type=int, default=8,
                        help='readout-space subsample stride')
    parser.add_argument('--samples-per-gpu', type=int, default=1)
    parser.add_argument('--workers', type=int, default=2)
    return parser.parse_args()


class IndexSubset(torch.utils.data.Dataset):
    """Same contract as probe_prior_prediction.IndexSubset."""

    def __init__(self, dataset, indices):
        self.dataset = dataset
        self.indices = list(indices)
        self.CLASSES = dataset.CLASSES
        self.flag = np.zeros(len(self.indices), dtype=np.uint8)
        self.test_mode = getattr(dataset, 'test_mode', True)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        return self.dataset[self.indices[index]]


def stratum_metrics(rows, strata_masks, names):
    """Per-stratum specific errors / R2 / win-rate over stacked rows.

    rows: dict of (N, C, H, W) float64 tensors with keys target, prior,
    posterior_now, linear.  strata_masks: dict name -> (N, H, W) bool;
    masks broadcast across channels, so per-stratum statistics pool
    C x cells errors per row.  n_cells counts spatial cells x rows
    (channels excluded).

    var_share is the stratum's share of the total target-specific energy:
    sum(dev^2 in stratum) / sum(dev^2 everywhere) -- the leverage number.
    """
    out = {}
    target = rows['target']
    target_mean = target.mean(dim=0, keepdim=True)
    target_dev = target - target_mean
    energy_total = float(target_dev.pow(2).sum())
    predictors = ('prior', 'posterior_now', 'linear')
    err = {}
    for name in predictors:
        if name not in rows or rows[name] is None:
            err[name] = None
            continue
        mean = rows[name].mean(dim=0, keepdim=True)
        err[name] = ((rows[name] - mean) - target_dev).abs()
    for sname in names:
        m = strata_masks[sname]
        n = int(m.sum())
        if n == 0:
            out[sname] = dict(n_cells=0)
            continue
        sel = m[:, None].expand_as(target)
        dev_s = target_dev[sel]
        var_s = float(dev_s.pow(2).mean())
        entry = dict(
            n_cells=n,
            target_var=var_s,
            var_share=(float(dev_s.pow(2).sum()) / energy_total
                       if energy_total > 0 else None),
            target_specific_rms=float(var_s ** 0.5))
        for pname in predictors:
            if err.get(pname) is None:
                continue
            e_p = err[pname][sel]
            entry['mse_' + pname] = float(e_p.mean())
            if var_s > 0:
                entry['r2_' + pname] = 1.0 - float(
                    e_p.pow(2).mean()) / var_s
        if err.get('prior') is not None and err.get(
                'posterior_now') is not None:
            p = err['prior'][sel]
            r = err['posterior_now'][sel]
            entry['win_rate_prior_vs_posterior_now'] = float(
                (p < r).double().mean())
            entry['cell_gain_prior_vs_posterior_now'] = float(
                (r - p).mean())
        if err.get('prior') is not None and err.get('linear') is not None:
            p = err['prior'][sel]
            r = err['linear'][sel]
            entry['win_rate_prior_vs_linear'] = float((p < r).double().mean())
        out[sname] = entry
    return out


def stratum_verdict(entry, rival='posterior_now'):
    """Pre-registered rule of probe_prior_prediction applied to a stratum."""
    if entry.get('n_cells', 0) == 0:
        return dict(verdict='EMPTY')
    key_p, key_r = 'r2_prior', 'r2_' + rival
    if key_p not in entry or key_r not in entry:
        return dict(verdict='INCOMPLETE')
    gap = entry[key_p] - entry[key_r]
    win = entry.get('win_rate_prior_vs_' + rival)
    if gap > R2_MARGIN and win is not None and win > WIN_RATE_MARGIN:
        label = 'PRIOR_BEATS_PERSISTENCE'
    elif abs(gap) <= R2_MARGIN:
        label = 'PRIOR_AT_PERSISTENCE'
    elif gap > R2_MARGIN:
        label = 'PRIOR_MIXED'
    else:
        label = 'PRIOR_BELOW_PERSISTENCE'
    return dict(verdict=label, r2_gap=gap, win_rate=win,
                thresholds=dict(r2_margin=R2_MARGIN,
                                win_rate_margin=WIN_RATE_MARGIN))


def main():
    args = parse_args()
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if visible not in ('5', '6', '7'):
        raise SystemExit('set CUDA_VISIBLE_DEVICES to exactly one of 5,6,7')

    import training_old_version
    training_old_version.use_old_version()
    import mmcv
    from mmcv import Config
    from mmcv.parallel import MMDataParallel
    from mmcv.runner import load_checkpoint
    from mmdet3d.datasets import build_dataset, build_dataloader
    from mmdet3d.models import build_model
    try:
        from mmdet.utils import compat_cfg, setup_multi_processes
    except ImportError:
        from mmdet3d.utils import compat_cfg, setup_multi_processes

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    raw_cfg = Config.fromfile(args.config)
    raw_workers = raw_cfg.data.get('val', {}).get(
        'workers_per_gpu', raw_cfg.data.get('workers_per_gpu', 2))
    cfg = compat_cfg(raw_cfg)
    setup_multi_processes(cfg)
    cfg.model.pretrained, cfg.model.train_cfg = None, None
    cfg.data.val.test_mode = True
    dataset = build_dataset(cfg.data.val)
    infos = dataset.data_infos
    total = len(dataset)
    step = max(1, total // args.num_samples)
    seeds = list(range(0, total, step))[:args.num_samples]
    seq_len = int(cfg.model.seq_len)
    print('[subset] %d/%d val sequences (evenly spaced), seq_len=%d'
          % (len(seeds), total, seq_len))

    cfg.model.meta_info = dict(
        project_name=Path(args.config).stem,
        figures_path='/tmp/r4det_fg_stratified_figures')
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    # same safe-to-skip rules as probe_prior_prediction.py (non-persistent
    # GP-MSF geometry buffers + hardcoded FRPN loss pos_weight)
    GP_MSF_NON_PERSISTENT_KEYS = frozenset({
        'cross_attention.offset_bounds',
        'cross_attention.z_refs',
        'cross_attention._pos_enc'})
    LOSS_POS_WEIGHT_KEYS = frozenset({
        'proposal_layer_former.ce_loss.pos_weight',
        'rangeview_foreground.ce_loss.pos_weight'})
    SAFE_TO_SKIP = GP_MSF_NON_PERSISTENT_KEYS | LOSS_POS_WEIGHT_KEYS
    ckpt = torch.load(args.checkpoint, map_location='cpu')
    raw_state = ckpt.get('state_dict', ckpt)
    raw_state = {('.'.join(k.split('.')[1:]) if k.startswith('module.')
                  else k): v for k, v in raw_state.items()}
    result = model.load_state_dict(raw_state, strict=False)
    if result.missing_keys:
        raise RuntimeError('missing keys: %s' % sorted(result.missing_keys))
    extra = set(result.unexpected_keys) - SAFE_TO_SKIP
    if extra:
        raise RuntimeError('unexpected keys: %s' % sorted(extra))
    model.CLASSES = dataset.CLASSES
    model.eval()
    parallel = MMDataParallel(model, device_ids=[0])
    parallel.cuda(0).eval()

    fusion = model.temporal_fusion
    from mmdet3d.models.fusion_layers.rssm_fusion import \
        MotionAlignedRSSMFusion as _MARF
    if type(fusion).__name__ != 'MotionAlignedRSSMFusion':
        raise ValueError(
            'MotionAlignedRSSMFusion expected, got %s' % type(fusion).__name__)
    state_sha = fingerprint(model.state_dict())
    sources = {str(Path(p).resolve()): sha256_file(p) for p in (
        args.config, args.checkpoint, __file__,
        ROOT / 'me_rssm/sanity/fg_probe_common.py',
        ROOT / 'me_rssm/sanity/probe_prior_prediction.py',
        ROOT / 'mmdet3d/models/detectors/R4Det.py',
        ROOT / 'mmdet3d/models/fusion_layers/rssm_fusion.py')}

    stride = max(1, args.spatial_stride)
    rstride = max(1, args.readout_stride)
    masks = GTMaskCache(model, dataset)
    cyclist_id = dataset.CLASSES.index('Cyclist')

    records = {}   # records[index][frame] = {name: (C,h,w) float32 cpu}
    cold = set()   # (index, frame) with no warm history
    book = dict(frame=0, offset=0, mu_q=None, mu_p=None, z_prev=None,
                reset_rows=set())

    def hook_mu_q(_m, _i, output):
        if getattr(fusion, 'posterior_struct', 'standard') == 'innovation':
            if book['mu_p'] is not None:
                book['mu_q'] = book['mu_p'] + output
                return
        book['mu_q'] = output

    def hook_mu_p(_m, _i, output):
        book['mu_p'] = output

    handle_q = fusion.posterior_mu.register_forward_hook(hook_mu_q)
    handle_p = fusion.prior_mu.register_forward_hook(hook_mu_p)
    orig_forward = fusion.forward
    orig_reset = fusion.reset_for_samples

    def reset_wrapped(mask):
        book['reset_rows'].update(
            int(i) for i in torch.nonzero(mask).flatten().tolist())
        return orig_reset(mask)

    def forward_wrapped(feat, **kwargs):
        book['mu_q'] = book['mu_p'] = None
        z_prev = fusion.z_state
        book['z_prev'] = None if z_prev is None else z_prev.detach()
        out = orig_forward(feat, **kwargs)
        batch = feat.shape[0]
        for i in range(batch):
            position = book['offset'] + i
            if position >= len(seeds):
                continue
            prev = book['z_prev']
            is_cold = (prev is None or bool(
                prev[i].abs().sum().item() == 0.0)
                or i in book['reset_rows'])
            entry = dict(
                mu_q=subsample(book['mu_q'].detach(), stride)[i].float().cpu(),
                prior=subsample(book['mu_p'].detach(), stride)[i].float().cpu(),
                r_q=subsample(
                    fusion.output_proj(book['mu_q'].detach()),
                    rstride)[i].float().cpu(),
                r_prior=subsample(
                    fusion.output_proj(book['mu_p'].detach()),
                    rstride)[i].float().cpu())
            records.setdefault(position, {})[book['frame']] = entry
            if is_cold:
                cold.add((position, book['frame']))
        book['frame'] += 1
        return out

    fusion.forward = forward_wrapped
    fusion.reset_for_samples = reset_wrapped

    # records are keyed by LOADER POSITION (same convention as
    # probe_prior_prediction.py); seeds[position] is the dataset index.
    loader_dataset = IndexSubset(dataset, seeds)
    loader = build_dataloader(
        loader_dataset, samples_per_gpu=args.samples_per_gpu,
        workers_per_gpu=args.workers or raw_workers, dist=False,
        shuffle=False, seed=0)
    started = time.time()
    progress = mmcv.ProgressBar(len(loader_dataset))
    batch_offset = 0
    try:
        for data in loader:
            book['offset'] = batch_offset
            book['frame'] = 0
            book['reset_rows'] = set()
            with torch.no_grad():
                results = parallel(return_loss=False, rescale=True, **data)
            batch_offset += len(results)
            progress.update(len(results))
    finally:
        handle_q.remove()
        handle_p.remove()
        del fusion.__dict__['forward']
        del fusion.__dict__['reset_for_samples']

    if fingerprint(model.state_dict()) != state_sha:
        raise SystemExit('probe mutated model weights; aborting')

    # ---- per-class box displacement between consecutive frames ----------
    class_names = list(dataset.CLASSES)
    displacement = {}
    pair_indices = [i for i in seeds
                    if i - 1 >= 0
                    and image_index_pair(infos, i)]
    for i in pair_indices:
        displacement[str(i)] = bev_pair_stats(
            dataset, model, i - 1, i, class_names=class_names)

    # ---- strata per (position, frame) ------------------------------------
    def strata_for(position, frame_src, frame_tgt, stride_in, cyclist=False):
        dataset_index = seeds[position]
        j_src = sequence_frame_index(dataset_index, seq_len, frame_src)
        j_tgt = sequence_frame_index(dataset_index, seq_len, frame_tgt)
        if j_src < 0 or j_tgt >= len(infos):
            return None
        cid = cyclist_id if cyclist else None
        m_src = masks.get_subsampled(j_src, stride_in, class_id=cid)
        m_tgt = masks.get_subsampled(j_tgt, stride_in, class_id=cid)
        return mask_pair_strata(m_src, m_tgt)

    usable = sorted(
        index for index, frames in records.items()
        if any(f >= 1 for f in frames))
    if len(usable) < MIN_USABLE:
        raise SystemExit(
            'need >=%d usable sequences, got %d; raise --num-samples'
            % (MIN_USABLE, len(usable)))
    calibration, evaluation = calibration_split(
        usable, min(args.calibration_count, len(usable) // 2))

    all_frames = sorted({f for i in usable for f in records[i]})
    next_rows = {}   # frame -> list of (index, row dict)

    for index in usable:
        for frame in all_frames:
            if frame + 1 not in records[index] or (index, frame) in cold:
                continue  # next_frame axis needs a warm source frame
            entry = records[index][frame]
            if 'mu_q' not in entry:
                continue
            prev = records[index].get(frame - 1)
            row = dict(
                prior=entry['prior'].double(),
                posterior_now=entry['mu_q'].double(),
                target=records[index][frame + 1]['mu_q'].double(),
                r_prior=entry['r_prior'].double(),
                r_posterior_now=entry['r_q'].double(),
                r_target=records[index][frame + 1]['r_q'].double())
            if prev is not None:
                row['linear'] = (
                    entry['mu_q'].double()
                    + (entry['mu_q'].double() - prev['mu_q'].double()))
            st = strata_for(index, frame, frame + 1, stride)
            st_r = strata_for(index, frame, frame + 1, rstride)
            st_cyc = strata_for(index, frame, frame + 1, stride,
                                cyclist=True)
            st_cyc_r = strata_for(index, frame, frame + 1, rstride,
                                  cyclist=True)
            if st is None or st_r is None:
                continue
            row['_strata_latent'] = st
            row['_strata_readout'] = st_r
            row['_strata_cyc_latent'] = st_cyc
            row['_strata_cyc_readout'] = st_cyc_r
            next_rows.setdefault(frame, []).append((index, row))

    def aggregate(space):
        prefix = '' if space == 'latent' else 'r_'
        strata_key = '_strata_' + space
        cyc_key = '_strata_cyc_' + space
        results = {}
        cal_set, ev_set = set(calibration), set(evaluation)
        for frame, items in sorted(next_rows.items()):
            cal = [(i, r) for i, r in items if i in cal_set]
            ev = [(i, r) for i, r in items if i in ev_set]
            if len(cal) < MIN_PER_SPLIT or len(ev) < MIN_PER_SPLIT:
                results[str(frame)] = dict(
                    skipped='insufficient rows (cal=%d, eval=%d)'
                            % (len(cal), len(ev)))
                continue

            def stack(sel, key):
                return torch.stack([r[key] for _i, r in sel])

            def stack_strata(sel, key):
                return {sname: torch.stack(
                    [r[key][sname] for _i, r in sel])
                    for sname in STRATA}

            rows = dict(
                target=stack(ev, prefix + 'target'),
                prior=stack(ev, prefix + 'prior'),
                posterior_now=stack(ev, prefix + 'posterior_now'))
            if space == 'latent':
                lin = [r['linear'] for _i, r in ev if 'linear' in r]
                if len(lin) == len(ev):
                    rows['linear'] = torch.stack(lin)
            frame_res = stratum_metrics(
                rows, stack_strata(ev, strata_key), STRATA)
            cyc_only = dict(cyc=stack_strata(ev, cyc_key)['a_union'])
            cyc_res = stratum_metrics(rows, cyc_only, ('cyc',))
            frame_res['cyc'] = cyc_res['cyc']
            frame_res['n_rows'] = len(ev)
            frame_res['verdicts'] = {
                sname: stratum_verdict(frame_res[sname])
                for sname in STRATA + ('cyc',)}
            results[str(frame)] = frame_res
        return results

    latent = aggregate('latent')
    readout = aggregate('readout')

    def h_fg_verdict(agg):
        scored = [v for v in agg.values() if 'verdicts' in v]
        if not scored:
            return dict(verdict='NO_SCORED_FRAME')
        last = max(scored, key=lambda v: v['n_rows'])
        return dict(
            a_new=last['verdicts']['a_new'],
            a_union=last['verdicts']['a_union'],
            bg=last['verdicts']['bg'],
            frame_rows=last['n_rows'])

    payload = dict(
        meta=dict(
            config=str(Path(args.config).resolve()),
            checkpoint=str(Path(args.checkpoint).resolve()),
            probe=str(Path(__file__).resolve()),
            cuda_visible_devices=visible,
            spatial_stride=stride, readout_stride=rstride,
            num_samples_requested=args.num_samples,
            num_sequences_usable=len(usable),
            seq_len=seq_len,
            calibration_indices=[seeds[i] for i in calibration],
            evaluation_indices=[seeds[i] for i in evaluation],
            state_sha=state_sha,
            state_sha_unchanged=True,
            sources=sources,
            seconds=time.time() - started),
        metric_note=(
            'Specific errors remove each predictor\'s own calibration mean '
            'map (per-element over calibration rows) and the target\'s; '
            'r2 = 1 - mse/var(target specific, restricted to the stratum). '
            'Margins inherited from probe_prior_prediction.py: '
            'R2_MARGIN=0.02, WIN_RATE_MARGIN=0.55. Primary rival is '
            'posterior_now (persistence).'),
        h_fg_verdict=dict(
            latent=h_fg_verdict(latent),
            readout=h_fg_verdict(readout)),
        frames=dict(latent=latent, readout=readout),
        box_displacement=dict(
            note=('per-class consecutive-frame GT box stats: is foreground '
                  'even moving between paired frames'),
            per_sample=displacement),
    )
    with open(out, 'w') as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)

    for space, agg in (('latent', latent), ('readout', readout)):
        print('[%s]' % space)
        for frame, res in sorted(agg.items(), key=lambda kv: int(kv[0])):
            if 'verdicts' not in res:
                print('  frame %s: %s' % (frame, res.get('skipped')))
                continue
            print('  frame %s (rows=%d)' % (frame, res['n_rows']))
            for sname, entry in res.items():
                if sname in ('verdicts', 'n_rows'):
                    continue
                if entry.get('n_cells', 0) == 0:
                    print('    %-8s EMPTY' % sname)
                    continue
                print('    %-8s n=%-6d r2_prior=%s r2_persist=%s win=%s '
                      'var_share=%s -> %s' % (
                          sname, entry['n_cells'],
                          _fmt(entry.get('r2_prior')),
                          _fmt(entry.get('r2_posterior_now')),
                          _fmt(entry.get('win_rate_prior_vs_posterior_now')),
                          _fmt(entry.get('var_share')),
                          res['verdicts'][sname]['verdict']))
    print('[json] %s' % out)
    return 0


def _fmt(value):
    return 'n/a' if value is None else format(value, '+.4f')


def image_index_pair(infos, index):
    """True iff `index-1` and `index` are consecutive captured frames."""
    if index < 1 or index >= len(infos):
        return False
    try:
        return (int(infos[index]['image']['image_idx'])
                - int(infos[index - 1]['image']['image_idx']) == 1)
    except (KeyError, TypeError, ValueError):
        return False


if __name__ == '__main__':
    raise SystemExit(main())
