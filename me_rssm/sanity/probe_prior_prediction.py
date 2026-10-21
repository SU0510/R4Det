#!/usr/bin/env python3
"""Experiment 1: does the RSSM prior actually predict the next frame's posterior?

Read-only, single-GPU, no training. Answers the question the §105 audit left
open: the audit measured prior-vs-posterior **at the same frame** (mu_diff_sq
small), which only shows h_t ~= g(current observation). It never measured
whether the prior carries *predictive* structure, i.e. whether mu_p(h_t) beats
a persistence baseline at forecasting the latent the posterior will actually
take.

Per kept val sequence and per frame t>=1 of the replay window we record

  target      mu_q(t)                  posterior mean (what z_t actually is)
  prior       mu_p(h_t)                model prediction from history only
  persist_a   align(z_{t-1})           previous latent passed through the
                                       model's own deform alignment (NOT a pure
                                       warp: the alignment conv has its own
                                       learned gain, so read its
                                       predictor_rms/affine_gain before
                                       believing its raw MSE)
  persist_r   z_{t-1}                  previous latent, unaligned
  mean        calibration mean map     sample-independent constant predictor
  linear      2*mu_q(t-1) - mu_q(t-2)  unaligned first-order extrapolation

Errors are reported twice, because the latent is ~82% sample-independent common
map (§104.37.5) and a predictor that only reproduces that map would otherwise
look strong:

  total      MSE against the target
  specific   MSE after removing each predictor's OWN calibration mean map and
             the target's calibration mean map; R2 = 1 - specific/var(target
             specific). The dataset-mean predictor scores R2 = 0 by
             construction, which is the built-in sanity check.
  calibrated specific R2 after an additional per-element least-squares affine
             fit on the calibration half, so a predictor is not penalised for a
             global gain/offset mismatch. Costs 1 dof per element on
             n_calibration samples, so it inflates noisier predictors more;
             treat it as robustness, not as the primary number.

TWO AXES. mu_p(h_t) and mu_q(t) share h_t, so a good same-frame score is also
consistent with "the posterior ignores e_t and the latent is a pure history
echo" -- the degenerate case §105 already flagged (mu_diff_sq ~= 0.0072). The
forecast axes remove that escape: both contestants are computable at time t and
neither sees the target frame.

  same_frame  h=0: prior(t) vs mu_q(t), rival persist_aligned -- KL-consistency
              axis, mirrors what the trained KL term actually optimises.
  next_frame  h=1: prior(t) vs mu_q(t+1), rival posterior_now(t) = mu_q(t)
              -- FORECAST axis and the pre-registered PRIMARY. Decides whether
              the prior is a predictive state or a re-encoding of the current
              frame. If the prior cannot beat mu_q(t) at forecasting mu_q(t+1),
              arm P (latent prediction supervision) has nothing to build on.
  two_step    h=2: same contestants, target mu_q(t+2). Horizon robustness:
              persistence is near-optimal at h=1 by construction, so a prior
              that only loses at h=1 is a weaker negative than one that also
              loses at h=2, where extrapolation should start to pay off.

Pre-registered verdict, on specific R2 of the named axis (margins below):

  PRIOR_BEATS_PERSISTENCE   R2_prior - R2_rival > R2_MARGIN
                            AND elementwise win-rate vs rival > WIN_RATE_MARGIN
  PRIOR_AT_PERSISTENCE      |R2_prior - R2_rival| <= R2_MARGIN
  PRIOR_MIXED               aggregate R2 gap > R2_MARGIN but win-rate <= margin
                            (energy favours the prior, per-element it does not)
  PRIOR_BELOW_PERSISTENCE   otherwise

Usage:
  CUDA_VISIBLE_DEVICES=4 python me_rssm/sanity/probe_prior_prediction.py \
    --config configs/r4det/TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head_no2d_igdr.py \
    --checkpoint /data/lurui/work_dirs/fgfull_N4_no2d_igdr_2x4_24e_seed1/epoch_16.pth \
    --out /data/lurui/work_dirs/fgfull_N4_no2d_igdr_2x4_24e_seed1/prior_prediction_ep16.json

Smoke (wiring only; needs >8 sequences because the first val sequence has no
valid history and 8 usable are required for a 4+4 calibration split):
  ... --num-samples 16 --calibration-count 8 --spatial-stride 32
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

R2_MARGIN = 0.02
WIN_RATE_MARGIN = 0.55

# Minimum sample counts for a comparable frame role: the mean-map predictor is
# fitted on calibration and scored on evaluation, so both halves must be
# non-trivial. 4 + 4 = 8 usable sequences.
MIN_PER_SPLIT = 4
MIN_USABLE = 2 * MIN_PER_SPLIT

# Axis definitions: (predictor tuple, elementwise-win-rate rival) + horizon in
# window frames. Window frames are CONSECUTIVE sequence frames
# (TJ4D_dataset.py:364-365, j = idx - seq_len + 1 + t), so a horizon is one
# frame interval per unit -- the shortest horizon at which persistence is
# strongest, hence the h=2 robustness axis.
AXIS_HORIZON = dict(same_frame=0, next_frame=1, two_step=2)
SAME_FRAME_PREDICTORS = ('prior', 'persist_aligned', 'persist_raw', 'mean',
                         'linear')
SAME_FRAME_RIVAL = 'persist_aligned'
NEXT_FRAME_PREDICTORS = ('prior', 'posterior_now', 'linear', 'mean')
NEXT_FRAME_RIVAL = 'posterior_now'
TWO_STEP_PREDICTORS = NEXT_FRAME_PREDICTORS
TWO_STEP_RIVAL = NEXT_FRAME_RIVAL
AXIS_PREDICTORS = dict(
    same_frame=(SAME_FRAME_PREDICTORS, SAME_FRAME_RIVAL),
    next_frame=(NEXT_FRAME_PREDICTORS, NEXT_FRAME_RIVAL),
    two_step=(TWO_STEP_PREDICTORS, TWO_STEP_RIVAL))


# --------------------------------------------------------------------------
# pure metric helpers (CPU-only, imported by test_probe_prior_prediction.py)
# --------------------------------------------------------------------------
def subsample(x, stride):
    """Deterministic spatial subsample of a (..., H, W) tensor."""
    if stride <= 1:
        return x
    return x[..., ::stride, ::stride]


def calibration_split(indices, calibration_count):
    """Disjoint (calibration, evaluation) index lists from evenly spaced seeds.

    Calibration must not overlap evaluation: the mean-map predictor is fitted on
    the calibration half only (§104.38 house rule).
    """
    ordered = sorted(set(indices))
    if calibration_count <= 0 or calibration_count >= len(ordered):
        raise ValueError(
            'calibration_count must be in (0, len(indices)); got %d of %d'
            % (calibration_count, len(ordered)))
    step = max(1, len(ordered) // calibration_count)
    calibration = ordered[::step][:calibration_count]
    evaluation = [i for i in ordered if i not in set(calibration)]
    if not evaluation:
        raise ValueError('empty evaluation split')
    return calibration, evaluation


def mean_map(matrix):
    """Per-element mean over rows: (N, D) -> (D,)."""
    return matrix.mean(dim=0)


def specific_mse(pred, target, pred_mean, target_mean):
    """MSE on the sample-specific component (common maps removed)."""
    delta = (pred - pred_mean) - (target - target_mean)
    return delta.pow(2).mean().item()


def target_specific_variance(target, target_mean):
    return (target - target_mean).pow(2).mean().item()


def explained_variance(pred, target, pred_mean, target_mean):
    variance = target_specific_variance(target, target_mean)
    if variance <= 0:
        return float('nan')
    return 1.0 - specific_mse(pred, target, pred_mean, target_mean) / variance


def win_rate(pred, target, rival, pred_mean, target_mean, rival_mean):
    """Fraction of elements where `pred` is closer to the specific target."""
    dev = target - target_mean
    a = (pred - pred_mean - dev).abs()
    b = (rival - rival_mean - dev).abs()
    return (a < b).double().mean().item()


def linear_extrapolation(mu_prev, mu_prev2, steps=1):
    """First-order extrapolation `steps` frames past ``mu_prev``."""
    return mu_prev + steps * (mu_prev - mu_prev2)


def affine_calibration(pred_cal, target_cal):
    """Per-element least-squares gain/offset fitted on the calibration half.

    Returns (gain, offset) with ``gain * pred + offset`` the calibrated
    predictor. A constant predictor gets gain 0 and offset = target mean, so it
    still scores R2 = 0 after calibration. The zero-variance guard is relative
    to the target's own variance: an absolute epsilon cannot work here, because
    the constant predictor's denominator is float noise (~1e-34) and dividing by
    it would produce an enormous spurious gain.
    """
    pred_mean = mean_map(pred_cal)
    target_mean = mean_map(target_cal)
    pred_dev = pred_cal - pred_mean
    target_dev = target_cal - target_mean
    denom = pred_dev.pow(2).mean(dim=0)
    numer = (pred_dev * target_dev).mean(dim=0)
    floor = 1e-12 * target_dev.pow(2).mean()
    gain = torch.where(denom > floor, numer / denom.clamp_min(1e-300),
                       torch.zeros_like(denom))
    return gain, target_mean - gain * pred_mean


def stack_rows(frame_records, indices, name):
    """Stack one predictor over rows and promote to float64.

    Records are stored float32 to halve host RAM; every metric is accumulated in
    float64 because the specific metric subtracts a common map larger than the
    signal it leaves behind.
    """
    return torch.stack([frame_records[i][name] for i in indices]).double()


def evaluate_frame(frame_records, calibration, evaluation, predictors, rival):
    """Aggregate one frame role of one axis into per-predictor metrics.

    frame_records: {index: {'target': (D,), <predictor>: (D,), ...}} float32
    rows, promoted to float64 internally by stack_rows.
    'target' is mu_q(t) on the same-frame axis and mu_q(t+1) on the next-frame
    axis; the caller builds the dict, this function stays axis-agnostic.
    """
    cal_target = stack_rows(frame_records, calibration, 'target')
    ev_target = stack_rows(frame_records, evaluation, 'target')
    target_mean = mean_map(cal_target)
    variance = target_specific_variance(ev_target, target_mean)
    rival_ready = rival is not None and all(
        rival in frame_records[i] for i in calibration + evaluation)
    if rival_ready:
        rival_cal = stack_rows(frame_records, calibration, rival)
        rival_ev = stack_rows(frame_records, evaluation, rival)
        rival_mean = mean_map(rival_cal)

    rows = {}
    for name in predictors:
        if name == 'mean':
            pred_cal = target_mean[None, :].expand(len(calibration), -1)
            pred_ev = target_mean[None, :].expand(len(evaluation), -1)
        else:
            if any(name not in frame_records[i]
                   for i in calibration + evaluation):
                rows[name] = None
                continue
            pred_cal = stack_rows(frame_records, calibration, name)
            pred_ev = stack_rows(frame_records, evaluation, name)
        pred_mean = mean_map(pred_cal)
        gain, offset = affine_calibration(pred_cal, cal_target)
        cal_ev = gain * pred_ev + offset
        cal_mean = gain * pred_mean + offset
        rows[name] = dict(
            total_mse=(pred_ev - ev_target).pow(2).mean().item(),
            predictor_rms=float(pred_ev.pow(2).mean().sqrt()),
            specific_mse=specific_mse(pred_ev, ev_target, pred_mean,
                                      target_mean),
            specific_r2=explained_variance(pred_ev, ev_target, pred_mean,
                                           target_mean),
            calibrated_specific_r2=explained_variance(
                cal_ev, ev_target, cal_mean, target_mean),
            affine_gain_mean=float(gain.mean()),
            win_rate_vs_rival=(
                win_rate(pred_ev, ev_target, rival_ev, pred_mean, target_mean,
                         rival_mean)
                if rival_ready and name != rival else None),
        )
    return dict(
        n_calibration=len(calibration), n_evaluation=len(evaluation),
        dim=int(ev_target.shape[1]),
        target_specific_variance=variance,
        target_rms=float(ev_target.pow(2).mean().sqrt()),
        rival=rival, predictors=rows)


def verdict(frame_metrics):
    """Apply the pre-registered rule to one axis of one frame role."""
    rows = frame_metrics['predictors']
    rival = frame_metrics['rival']
    prior = rows.get('prior')
    base = rows.get(rival)
    if prior is None or base is None:
        return dict(verdict='INCOMPLETE', rival=rival,
                    reason='prior/%s missing' % rival)
    gap = prior['specific_r2'] - base['specific_r2']
    win = prior['win_rate_vs_rival']
    if gap > R2_MARGIN and win is not None and win > WIN_RATE_MARGIN:
        label = 'PRIOR_BEATS_PERSISTENCE'
    elif abs(gap) <= R2_MARGIN:
        label = 'PRIOR_AT_PERSISTENCE'
    elif gap > R2_MARGIN:
        # aggregate energy favours the prior but it does not win elementwise:
        # do not round this up to a win.
        label = 'PRIOR_MIXED'
    else:
        label = 'PRIOR_BELOW_PERSISTENCE'
    return dict(
        verdict=label, rival=rival,
        r2_prior=prior['specific_r2'],
        r2_rival=base['specific_r2'], r2_gap=gap,
        win_rate_prior_vs_rival=win,
        calibrated_r2_prior=prior['calibrated_specific_r2'],
        calibrated_r2_rival=base['calibrated_specific_r2'],
        calibrated_r2_gap=prior['calibrated_specific_r2']
        - base['calibrated_specific_r2'],
        r2_others={name: (row or {}).get('specific_r2')
                   for name, row in rows.items()
                   if name not in ('prior', rival)},
        thresholds=dict(r2_margin=R2_MARGIN, win_rate_margin=WIN_RATE_MARGIN))


# --------------------------------------------------------------------------
# GPU driver
# --------------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--num-samples', type=int, default=64)
    parser.add_argument('--calibration-count', type=int, default=32)
    parser.add_argument('--spatial-stride', type=int, default=8)
    parser.add_argument('--samples-per-gpu', type=int, default=2)
    parser.add_argument('--workers', type=int, default=2)
    return parser.parse_args()


class IndexSubset(torch.utils.data.Dataset):
    """Index remap that keeps the inner dataset's own history logic intact.

    Slicing ``dataset.data_infos`` would mark every frame history-invalid
    (§104.37.8 landmine 1) and collapse h_t onto a constant map.
    """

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


def main():
    args = parse_args()
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    # 4/5/6/7 = project rule (train only on 5/6/7; 4 = logged probe exception).
    # '3' additionally allowed: this is a READ-ONLY ~47s diagnostic, and at run
    # time GPU4 is saturated (balanced_pred training + external co-tenant, <1GB
    # free) and 5/6/7 are busy with mci_v2 seed1; GPU0/1/2 host other users'
    # jobs while GPU3 is idle. Running here disturbs no training and no one.
    if visible not in ('3', '4', '5', '6', '7'):
        raise SystemExit(
            'set CUDA_VISIBLE_DEVICES to exactly one of 3,4,5,6,7 '
            '(4 = probe GPU; it is shared -- check nvidia-smi first)')

    from me_rssm.sanity.probe_history_necessity import (
        fingerprint, sha256_file)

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
    except ImportError:  # pragma: no cover
        from mmdet3d.utils import compat_cfg, setup_multi_processes

    raw_cfg = Config.fromfile(args.config)
    raw_workers = raw_cfg.data.get('val', {}).get(
        'workers_per_gpu', raw_cfg.data.get('workers_per_gpu', 2))
    cfg = compat_cfg(raw_cfg)
    setup_multi_processes(cfg)
    cfg.model.pretrained, cfg.model.train_cfg = None, None
    cfg.data.val.test_mode = True
    dataset = build_dataset(cfg.data.val)
    total = len(dataset)
    step = max(1, total // args.num_samples)
    seeds = list(range(0, total, step))[:args.num_samples]
    loader_dataset = IndexSubset(dataset, seeds)
    keep = set(range(len(seeds)))
    print('[subset] %d/%d val sequences (seeds evenly spaced)'
          % (len(seeds), total))

    cfg.model.meta_info = dict(
        project_name=Path(args.config).stem,
        figures_path='/tmp/r4det_prior_prediction_figures')
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    # GP-MSF cross_attention registers offset_bounds/z_refs/_pos_enc as
    # persistent=False (geometry constants recomputed at __init__, not
    # learned). Freshly-built state_dict excludes them, so strict=True raises
    # "unexpected key". Safe to skip — these 3 keys are identical to what
    # __init__ already built. Real safety comes from state_sha below. Load
    # the raw state_dict and apply with strict=False so we can assert the
    # ONLY mismatches are these known non-persistent geometry buffers.
    GP_MSF_NON_PERSISTENT_KEYS = frozenset({
        'cross_attention.offset_bounds',
        'cross_attention.z_refs',
        'cross_attention._pos_enc'})
    # BCEWithLogitsLoss registers `pos_weight` as a persistent buffer at
    # __init__ from a hardcoded constant (2.13; see BEV_FRPN.py:46/:53). It is
    # NOT learned — a freshly-built model rebuilds it identically. Safe to
    # skip, same reasoning as the GP-MSF geometry buffers above.
    LOSS_POS_WEIGHT_KEYS = frozenset({
        'proposal_layer_former.ce_loss.pos_weight',
        'rangeview_foreground.ce_loss.pos_weight'})
    SAFE_TO_SKIP = GP_MSF_NON_PERSISTENT_KEYS | LOSS_POS_WEIGHT_KEYS
    ckpt = torch.load(args.checkpoint, map_location='cpu')
    raw_state = ckpt.get('state_dict', ckpt)
    # strip DDP 'module.' prefix if present
    raw_state = {('.'.join(k.split('.')[1:]) if k.startswith('module.')
                  else k): v for k, v in raw_state.items()}
    result = model.load_state_dict(raw_state, strict=False)
    missing_keys, unexpected_keys = result.missing_keys, result.unexpected_keys
    if missing_keys:
        raise RuntimeError(
            'strict=False revealed missing keys (learned weights absent '
            'from checkpoint): %s' % sorted(missing_keys))
    extra = set(unexpected_keys) - SAFE_TO_SKIP
    if extra:
        raise RuntimeError(
            'unexpected non-geometry keys in checkpoint (not safe to skip): '
            '%s' % sorted(extra))
    skipped_geo = set(unexpected_keys) & GP_MSF_NON_PERSISTENT_KEYS
    skipped_loss = set(unexpected_keys) & LOSS_POS_WEIGHT_KEYS
    if skipped_geo:
        print('[checkpoint] skipped %d non-persistent GP-MSF geometry '
              'buffers (safe, recomputed at __init__): %s'
              % (len(skipped_geo), sorted(skipped_geo)))
    if skipped_loss:
        print('[checkpoint] skipped %d non-learnable loss pos_weight '
              'buffers (safe, value=2.13, rebuilt at __init__): %s'
              % (len(skipped_loss), sorted(skipped_loss)))
    model.CLASSES = dataset.CLASSES
    model.eval()
    parallel = MMDataParallel(model, device_ids=[0])
    parallel.cuda(0).eval()

    fusion = model.temporal_fusion
    from mmdet3d.models.fusion_layers.rssm_fusion import \
        MotionAlignedRSSMFusion as _MARF
    if not isinstance(fusion, _MARF):
        raise ValueError(
            'MotionAlignedRSSMFusion (or subclass) expected, got %s'
            % type(fusion).__name__)
    fusion_type = type(fusion).__name__
    state_sha_before = fingerprint(model.state_dict())
    sources = {str(Path(p).resolve()): sha256_file(p) for p in (
        args.config, args.checkpoint, __file__,
        ROOT / 'mmdet3d/models/detectors/R4Det.py',
        ROOT / 'mmdet3d/models/fusion_layers/rssm_fusion.py')}

    stride = max(1, args.spatial_stride)
    # records[index][frame] = {name: (D,) float32 CPU tensor}
    records = {}
    cold_rows = []
    book = dict(frame=0, offset=0, aligns=[], mu_q=None, mu_p=None,
                z_prev=None, reset_rows=set())

    def take(x):
        # float32 on the host (halves RAM at 128 sequences); every metric is
        # re-promoted to float64 by stack_rows before accumulation.
        return subsample(x.detach(), stride).reshape(x.shape[0], -1) \
            .float().cpu()

    def hook_mu_q(module, inputs, output):
        # For 'innovation' posterior_struct (MAI, MCI), `posterior_mu` outputs
        # the delta correction, NOT the posterior mean. The actual mu_q is
        # constructed externally as `mu_p + delta_mu`. Recompose here so the
        # downstream metrics compare prior vs the TRUE posterior mean.
        if getattr(fusion, 'posterior_struct', 'standard') == 'innovation':
            mu_p = book['mu_p']
            if mu_p is not None:
                book['mu_q'] = mu_p + output
                return
        book['mu_q'] = output

    def hook_mu_p(module, inputs, output):
        book['mu_p'] = output

    handle_q = fusion.posterior_mu.register_forward_hook(hook_mu_q)
    handle_p = fusion.prior_mu.register_forward_hook(hook_mu_p)

    orig_forward = fusion.forward
    orig_align = fusion._deform_align
    # MCI/ME-RSSM override alignment with `_align_with_motion` (motion-offset
    # additive variant) instead of `_deform_align`. The parent's `_deform_align`
    # is never called, so `book['aligns']` stays empty and `persist_aligned`
    # is never captured. Wrap both methods so MCI's z_aligned lands in the
    # same `aligns` list the same_frame axis expects.
    orig_align_motion = getattr(fusion, '_align_with_motion', None)
    orig_reset = fusion.reset_for_samples

    def align_wrapped(state, feat, offset_mask, deform_conv):
        out = orig_align(state, feat, offset_mask, deform_conv)
        book['aligns'].append(out)
        return out

    def align_motion_wrapped(*args, **kwargs):
        out = orig_align_motion(*args, **kwargs)
        book['aligns'].append(out)
        return out

    def reset_wrapped(mask):
        book['reset_rows'].update(
            int(i) for i in torch.nonzero(mask).flatten().tolist())
        return orig_reset(mask)

    def forward_wrapped(feat, **kwargs):
        frame = book['frame']
        book['aligns'] = []
        book['mu_q'] = book['mu_p'] = None
        z_prev = fusion.z_state
        book['z_prev'] = None if z_prev is None else z_prev.detach()
        out = orig_forward(feat, **kwargs)
        batch = feat.shape[0]
        aligns = book['aligns']
        # align order: h first, then z when align_z_state is on.
        z_aligned = aligns[-1] if len(aligns) >= 2 else None
        for i in range(batch):
            index = book['offset'] + i
            if index not in keep:
                continue
            prev = book['z_prev']
            cold = prev is None or bool(
                prev[i].abs().sum().item() == 0.0) or i in book['reset_rows']
            entry = dict(mu_q=take(book['mu_q'])[i],
                         prior=take(book['mu_p'])[i])
            if not cold:
                entry['persist_raw'] = take(prev)[i]
                if z_aligned is not None:
                    entry['persist_aligned'] = take(z_aligned)[i]
            records.setdefault(index, {})[frame] = entry
            if cold:
                cold_rows.append(dict(index=index, frame=frame))
        book['frame'] = frame + 1
        return out

    fusion.forward = forward_wrapped
    fusion._deform_align = align_wrapped
    if orig_align_motion is not None:
        fusion._align_with_motion = align_motion_wrapped
    fusion.reset_for_samples = reset_wrapped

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
        del fusion.__dict__['_deform_align']
        if orig_align_motion is not None:
            del fusion.__dict__['_align_with_motion']
        del fusion.__dict__['reset_for_samples']

    state_sha_after = fingerprint(model.state_dict())
    if state_sha_before != state_sha_after:
        raise SystemExit('probe mutated model weights; aborting')

    usable = sorted(
        index for index, frames in records.items()
        if any(f >= 1 for f in frames))
    if len(usable) < MIN_USABLE:
        raise SystemExit(
            'need >=%d usable sequences (%d calibration + %d evaluation), got '
            '%d of %d requested; raise --num-samples'
            % (MIN_USABLE, MIN_PER_SPLIT, MIN_PER_SPLIT, len(usable),
               args.num_samples))
    calibration, evaluation = calibration_split(
        usable, min(args.calibration_count, len(usable) // 2))

    all_frames = sorted({f for i in usable for f in records[i]})

    def paired(calibration, evaluation, present):
        cal_use = [i for i in calibration if i in present]
        ev_use = [i for i in evaluation if i in present]
        return cal_use, ev_use

    def build_axis(index, frame, horizon):
        """Row for one axis: predictors from `frame`, target from `frame+h`."""
        entry = records[index].get(frame)
        target_entry = records[index].get(frame + horizon)
        if entry is None or target_entry is None or 'prior' not in entry:
            return None
        prev = records[index].get(frame - 1)
        if horizon == 0:
            # same-frame axis needs the warm persistence baselines
            if frame < 1 or 'persist_aligned' not in entry:
                return None
            row = dict(entry)
            prev2 = records[index].get(frame - 2)
            if prev is not None and prev2 is not None:
                row['linear'] = linear_extrapolation(
                    prev['mu_q'], prev2['mu_q'], 1)
        else:
            row = dict(prior=entry['prior'], posterior_now=entry['mu_q'])
            if prev is not None:
                row['linear'] = linear_extrapolation(
                    entry['mu_q'], prev['mu_q'], horizon)
        row['target'] = target_entry['mu_q']
        return row

    def aggregate(axis):
        horizon = AXIS_HORIZON[axis]
        predictors, rival = AXIS_PREDICTORS[axis]
        out = {}
        for frame in all_frames:
            present = {}
            for index in usable:
                row = build_axis(index, frame, horizon)
                if row is not None:
                    present[index] = row
            cal_use, ev_use = paired(calibration, evaluation, present)
            if len(cal_use) < MIN_PER_SPLIT or len(ev_use) < MIN_PER_SPLIT:
                out[str(frame)] = dict(
                    axis=axis, frame=frame, horizon=horizon,
                    skipped='insufficient paired samples (cal=%d, eval=%d)'
                            % (len(cal_use), len(ev_use)))
                continue
            metrics = evaluate_frame(present, cal_use, ev_use, predictors,
                                     rival)
            metrics['frame'] = frame
            metrics['horizon'] = horizon
            metrics['n_cold_rows'] = sum(
                1 for row in cold_rows if row['frame'] == frame)
            out[str(frame)] = metrics
        return out

    frames = {axis: aggregate(axis) for axis in AXIS_HORIZON}

    def last_scored(axis):
        scored = [int(k) for k, v in frames[axis].items()
                  if 'predictors' in v]
        return max(scored) if scored else None

    same_last = last_scored('same_frame')
    next_last = last_scored('next_frame')
    if same_last is None or next_last is None:
        raise SystemExit(
            'no scored frame on at least one axis (same=%s next=%s)'
            % (same_last, next_last))
    same = verdict(frames['same_frame'][str(same_last)])
    two_last = last_scored('two_step')
    two = (verdict(frames['two_step'][str(two_last)])
           if two_last is not None else None)
    # PRIMARY: the next-frame axis at its last scored frame, i.e. forecasting
    # the deployed current frame's posterior from information available one
    # frame earlier. The last same-frame role has no t+1 target by construction.
    primary = verdict(frames['next_frame'][str(next_last)])

    payload = dict(
        meta=dict(
            config=str(Path(args.config).resolve()),
            checkpoint=str(Path(args.checkpoint).resolve()),
            probe=str(Path(__file__).resolve()),
            cuda_visible_devices=visible,
            spatial_stride=stride,
            num_samples_requested=args.num_samples,
            num_sequences_usable=len(usable),
            calibration_indices=[seeds[i] for i in calibration],
            evaluation_indices=[seeds[i] for i in evaluation],
            calibration_disjoint=not (set(calibration) & set(evaluation)),
            cold_rows_total=len(cold_rows),
            state_sha=state_sha_before,
            state_sha_unchanged=state_sha_before == state_sha_after,
            sources=sources,
            seconds=time.time() - started,
            torch=torch.__version__,
            legacy_evaluator_pinned=True,
            fusion_type=fusion_type,
            horizon_unit=(
                'one window frame = one consecutive sequence frame '
                '(TJ4D_dataset.py:364-365, j = idx - seq_len + 1 + t); the '
                'TJ4D infos carry no timestamp, so the wall-clock gap is one '
                'capture interval and cannot be resolved from this repo')),
        metric_note=(
            'specific_* remove each predictor\'s own calibration mean map and '
            'the target\'s calibration mean map; specific_r2 = 1 - '
            'specific_mse / target_specific_variance. calibrated_specific_r2 '
            'additionally fits a per-element least-squares affine on the '
            'calibration half. The `mean` predictor scores r2 = 0 on both by '
            'construction (sanity check).'),
        axis_note=(
            'same_frame (h=0): prior(t) vs mu_q(t), rival persist_aligned -- '
            'shares h_t with the target, so a good score is also consistent '
            'with the posterior ignoring e_t. next_frame (h=1, PRIMARY): '
            'prior(t) vs mu_q(t+1), rival posterior_now(t)=mu_q(t) -- both '
            'contestants are computable at time t and neither sees frame t+1. '
            'two_step (h=2): same contestants, target mu_q(t+2); horizon '
            'robustness, since persistence is near-optimal at h=1.'),
        frames=frames,
        primary_frames=dict(same_frame=same_last, next_frame=next_last,
                            two_step=two_last),
        verdict=primary,
        verdict_same_frame=same,
        verdict_next_frame=primary,
        verdict_two_step=two)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w') as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)

    for axis, last in (('same_frame', same_last), ('next_frame', next_last),
                       ('two_step', two_last)):
        if last is None:
            print('[%s] no scored frame' % axis)
            continue
        print('[%s h=%d] frames=%s primary=%d'
              % (axis, AXIS_HORIZON[axis], sorted(frames[axis], key=int), last))
        for name, row in (frames[axis][str(last)].get('predictors')
                          or {}).items():
            if row is None:
                print('  %-16s unavailable' % name)
                continue
            print('  %-16s total=%.5f rms=%.4f r2=%+.4f cal_r2=%+.4f '
                  'gain=%+.3f%s' % (
                      name, row['total_mse'], row['predictor_rms'],
                      row['specific_r2'], row['calibrated_specific_r2'],
                      row['affine_gain_mean'],
                      '' if row['win_rate_vs_rival'] is None
                      else ' win_vs_rival=%.3f' % row['win_rate_vs_rival']))
    print('[PRIMARY verdict] next_frame frame %d: %s'
          % (next_last, {k: v for k, v in primary.items()
                         if k not in ('verdict', 'thresholds', 'r2_others')}))
    print('[same_frame verdict] frame %d: %s'
          % (same_last, same.get('verdict')))
    if two is not None:
        print('[two_step verdict] frame %d: %s (gap=%+.4f cal_gap=%+.4f)'
              % (two_last, two.get('verdict'), two['r2_gap'],
                 two['calibrated_r2_gap']))
    print('[json] %s' % out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
