#!/usr/bin/env python3
"""Scale-attribution diagnostics for the prior-prediction probe.

This is a read-only wrapper around ``probe_prior_prediction.py``.  It preserves
that probe's frozen verdict and adds only diagnostic fields:

* raw and affine-calibrated specific RMSE ratios;
* bootstrap CIs over the evaluation sequences;
* predictor/target cosine after removing calibration means;
* a shuffled-sequence prior control;
* target/common/specific variance decomposition;
* channel-macro normalized errors, which remove per-channel amplitude scale.

The original probe remains the source of the preregistered verdict.  Nothing in
this wrapper can turn MO-1's UNRESOLVED result into PASS/PARTIAL.
"""

import json
import os
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from me_rssm.sanity import probe_prior_prediction as probe  # noqa: E402

_ORIGINAL_EVALUATE_FRAME = probe.evaluate_frame
AUDIT_VERSION = 'prior-scale-attribution-v1'
CHANNELS = int(os.environ.get('R4DET_AUDIT_CHANNELS', '256'))
N_BOOTSTRAP = int(os.environ.get('R4DET_AUDIT_BOOTSTRAP', '1000'))


def _cosine(a, b):
    denom = a.square().sum().sqrt() * b.square().sum().sqrt()
    if float(denom) <= 0.0:
        return None
    return float((a * b).sum() / denom)


def _quantiles(x, qs=(0.0, 0.1, 0.5, 0.9, 1.0)):
    if x.numel() == 0:
        return []
    return [float(v) for v in torch.quantile(x, torch.tensor(qs, dtype=x.dtype))]


def _specific_rmse(mse):
    return float(torch.tensor(mse, dtype=torch.float64).sqrt())


def _safe_ratio(numerator, denominator):
    return float(numerator) / max(float(denominator), 1e-300)


def _row_sse(pred_dev, target_dev):
    return (pred_dev - target_dev).square().sum(dim=1)


def _bootstrap_ratio_ci(numer_rows, denom_rows, n_boot=N_BOOTSTRAP, seed=0):
    """CI for sqrt(sum(numer)/sum(denom)) over independent sequence rows."""
    if n_boot <= 0 or numer_rows.numel() == 0:
        return None
    gen = torch.Generator().manual_seed(seed)
    draws = []
    n = numer_rows.numel()
    for _ in range(n_boot):
        idx = torch.randint(0, n, (n,), generator=gen)
        num = numer_rows[idx].sum()
        den = denom_rows[idx].sum().clamp_min(1e-300)
        draws.append(float((num / den).sqrt()))
    values = torch.tensor(draws, dtype=torch.float64)
    return _quantiles(values, qs=(0.025, 0.5, 0.975))


def _bootstrap_mean_ci(rows, n_boot=N_BOOTSTRAP, seed=1):
    rows = rows.double()
    if n_boot <= 0 or rows.numel() == 0:
        return None
    gen = torch.Generator().manual_seed(seed)
    draws = []
    n = rows.numel()
    for _ in range(n_boot):
        idx = torch.randint(0, n, (n,), generator=gen)
        draws.append(float(rows[idx].mean()))
    return _quantiles(
        torch.tensor(draws, dtype=torch.float64), qs=(0.025, 0.5, 0.975))


def _channel_metrics(pred_dev, target_dev, rival_dev, channels=CHANNELS):
    """Macro channel-normalized errors and target-scale concentration.

    A channel is one filter in the RSSM latent.  Normalizing each channel by
    its own target variance prevents one high-amplitude filter from dominating
    the conclusion.
    """
    n, dim = target_dev.shape
    if channels <= 0 or dim % channels:
        return dict(available=False, channels=channels, dim=dim)
    spatial = dim // channels
    t = target_dev.reshape(n, channels, spatial)
    p = pred_dev.reshape(n, channels, spatial)
    r = rival_dev.reshape(n, channels, spatial)
    target_var = t.square().mean(dim=(0, 2))
    prior_mse = (p - t).square().mean(dim=(0, 2))
    rival_mse = (r - t).square().mean(dim=(0, 2))
    floor = 1e-12 * target_var.mean().clamp_min(1e-300)
    valid = target_var > floor
    if not bool(valid.any()):
        return dict(available=False, channels=channels, dim=dim)
    var_valid = target_var[valid]
    prior_nrmse = (prior_mse[valid] / var_valid).sqrt()
    rival_nrmse = (rival_mse[valid] / var_valid).sqrt()

    def channel_cosine(pred, target):
        dot = (pred * target).sum(dim=2)
        denom = pred.square().sum(dim=2).sqrt() *             target.square().sum(dim=2).sqrt()
        cosine = torch.where(denom > 0, dot / denom.clamp_min(1e-300),
                             torch.zeros_like(denom))
        return cosine[:, valid]

    prior_r2 = 1.0 - prior_mse[valid] / var_valid
    rival_r2 = 1.0 - rival_mse[valid] / var_valid
    channel_ratio = prior_nrmse / rival_nrmse.clamp_min(1e-300)
    energy = var_valid.square().sum()
    top = torch.sort(var_valid, descending=True).values
    top1 = float(top[:1].sum() / var_valid.sum())
    top5 = float(top[:5].sum() / var_valid.sum())
    return dict(
        available=True,
        channels=channels,
        spatial_elements=spatial,
        valid_channels=int(valid.sum()),
        target_variance_quantiles=_quantiles(target_var),
        target_variance_cv=float(target_var.std(unbiased=False)
                                / target_var.mean().clamp_min(1e-300)),
        target_variance_participation_ratio=float(
            var_valid.sum().square() / energy.clamp_min(1e-300)),
        target_variance_top1_fraction=top1,
        target_variance_top5_fraction=top5,
        prior_macro_normalized_rmse=float(prior_nrmse.mean()),
        rival_macro_normalized_rmse=float(rival_nrmse.mean()),
        prior_to_rival_macro_normalized_rmse_ratio=float(
            prior_nrmse.mean() / rival_nrmse.mean().clamp_min(1e-300)),
        prior_to_rival_channelwise_normalized_rmse_ratio_mean=float(
            channel_ratio.mean()),
        prior_macro_channel_cosine=float(channel_cosine(p, t).mean()),
        rival_macro_channel_cosine=float(channel_cosine(r, t).mean()),
        prior_macro_channel_r2=float(prior_r2.mean()),
        rival_macro_channel_r2=float(rival_r2.mean()),
        prior_macro_channel_r2_gap=float((prior_r2 - rival_r2).mean()),
    )


def scale_attribution(frame_records, calibration, evaluation, predictors, rival,
                      channels=CHANNELS, n_bootstrap=N_BOOTSTRAP):
    """Compute diagnostic-only scale attribution for one frame role."""
    cal_target = probe.stack_rows(frame_records, calibration, 'target')
    ev_target = probe.stack_rows(frame_records, evaluation, 'target')
    target_mean = probe.mean_map(cal_target)
    target_dev = ev_target - target_mean
    target_var = probe.target_specific_variance(ev_target, target_mean)
    common_energy = float(target_mean.square().mean())
    total_energy = common_energy + target_var

    arrays = {}
    audit_rows = {}
    for name in predictors:
        if name == 'mean':
            pred_cal = target_mean[None, :].expand(len(calibration), -1)
            pred_ev = target_mean[None, :].expand(len(evaluation), -1)
        else:
            if any(name not in frame_records[i]
                   for i in calibration + evaluation):
                audit_rows[name] = None
                continue
            pred_cal = probe.stack_rows(frame_records, calibration, name)
            pred_ev = probe.stack_rows(frame_records, evaluation, name)
        pred_mean = probe.mean_map(pred_cal)
        pred_dev = pred_ev - pred_mean
        gain, offset = probe.affine_calibration(pred_cal, cal_target)
        cal_dev = gain * pred_dev
        raw_mse = probe.specific_mse(
            pred_ev, ev_target, pred_mean, target_mean)
        cal_mse = probe.specific_mse(
            gain * pred_ev + offset, ev_target, gain * pred_mean + offset,
            target_mean)
        arrays[name] = dict(
            pred_dev=pred_dev, cal_dev=cal_dev, raw_mse=raw_mse,
            cal_mse=cal_mse, gain=gain)
        audit_rows[name] = dict(
            specific_rmse=_specific_rmse(raw_mse),
            calibrated_specific_mse=cal_mse,
            calibrated_specific_rmse=_specific_rmse(cal_mse),
            specific_cosine=_cosine(pred_dev, target_dev),
            calibrated_specific_cosine=_cosine(cal_dev, target_dev),
            predictor_specific_rms=float(pred_dev.square().mean().sqrt()),
            target_specific_rms=float(target_dev.square().mean().sqrt()),
            predictor_to_target_rms_ratio=float(
                pred_dev.square().mean().sqrt()
                / target_dev.square().mean().sqrt().clamp_min(1e-300)),
            affine_gain_quantiles=_quantiles(gain),
            affine_gain_abs_error_mean=float((gain - 1.0).abs().mean()),
            affine_negative_fraction=float((gain < 0).double().mean()),
        )

    rival_ready = rival in arrays and 'prior' in arrays
    comparison = None
    if rival_ready:
        r = arrays[rival]
        rival_dev = r['pred_dev']
        raw_ratio = _safe_ratio(
            _specific_rmse(arrays['prior']['raw_mse']),
            _specific_rmse(r['raw_mse']))
        cal_ratio = _safe_ratio(
            _specific_rmse(arrays['prior']['cal_mse']),
            _specific_rmse(r['cal_mse']))
        raw_win_counts = (
            (arrays['prior']['pred_dev'] - target_dev).abs()
            < (rival_dev - target_dev).abs()).sum(dim=1)
        cal_win_counts = (
            (arrays['prior']['cal_dev'] - target_dev).abs()
            < (r['cal_dev'] - target_dev).abs()).sum(dim=1)
        comparison = dict(
            prior_specific_rmse_ratio_vs_rival=raw_ratio,
            prior_specific_rmse_ratio_vs_rival_ci95=_bootstrap_ratio_ci(
                _row_sse(arrays['prior']['pred_dev'], target_dev),
                _row_sse(rival_dev, target_dev), n_bootstrap, seed=10),
            prior_calibrated_rmse_ratio_vs_rival=cal_ratio,
            prior_calibrated_rmse_ratio_vs_rival_ci95=_bootstrap_ratio_ci(
                _row_sse(arrays['prior']['cal_dev'], target_dev),
                _row_sse(r['cal_dev'], target_dev), n_bootstrap, seed=11),
            prior_win_rate_vs_rival=float(
                raw_win_counts.sum() / (len(evaluation) * target_dev.shape[1])),
            prior_win_rate_vs_rival_ci95=_bootstrap_mean_ci(
                raw_win_counts / target_dev.shape[1], n_bootstrap, seed=12),
            prior_calibrated_win_rate_vs_rival=float(
                cal_win_counts.sum() / (len(evaluation) * target_dev.shape[1])),
            prior_calibrated_win_rate_vs_rival_ci95=_bootstrap_mean_ci(
                cal_win_counts / target_dev.shape[1], n_bootstrap, seed=13),
            prior_specific_cosine=audit_rows['prior']['specific_cosine'],
            rival_specific_cosine=audit_rows[rival]['specific_cosine'],
            prior_calibrated_specific_cosine=audit_rows['prior'][
                'calibrated_specific_cosine'],
            rival_calibrated_specific_cosine=audit_rows[rival][
                'calibrated_specific_cosine'],
            persistence_residual_variance=float(r['raw_mse']),
            persistence_residual_fraction_of_target_variance=float(
                r['raw_mse'] / max(target_var, 1e-300)),
            channel_metrics_raw=_channel_metrics(
                arrays['prior']['pred_dev'], target_dev, rival_dev, channels),
            channel_metrics_calibrated=_channel_metrics(
                arrays['prior']['cal_dev'], target_dev, r['cal_dev'], channels),
        )

        # Sequence-shuffle null: retain the prior's marginal predictions but
        # break their pairing with the target sequence.
        gen = torch.Generator().manual_seed(14)
        perm = torch.randperm(len(evaluation), generator=gen)
        shuffled = arrays['prior']['pred_dev'][perm]
        shuffled_mse = float((shuffled - target_dev).square().mean())
        shuffled_rmse = _specific_rmse(shuffled_mse)
        comparison.update(
            shuffled_prior_specific_mse=shuffled_mse,
            shuffled_prior_specific_rmse=shuffled_rmse,
            shuffled_prior_rmse_ratio_vs_rival=_safe_ratio(
                shuffled_rmse, _specific_rmse(r['raw_mse'])),
            shuffled_prior_specific_cosine=_cosine(shuffled, target_dev),
            shuffled_prior_channel_metrics=_channel_metrics(
                shuffled, target_dev, rival_dev, channels),
        )

    return dict(
        metric_note=(
            'Diagnostic only; does not modify the preregistered verdict. '
            'Channel-macro metrics normalize each latent channel by its own '
            'target variance. Calibrated metrics use the original probe\'s '
            'calibration-half per-element affine fit. CIs bootstrap over '
            'independent evaluation sequences.'),
        audit_version=AUDIT_VERSION,
        target_common_mean_energy=common_energy,
        target_specific_variance=target_var,
        target_specific_fraction=float(target_var / max(total_energy, 1e-300)),
        predictor_audit=audit_rows,
        rival_comparison=comparison,
    )


def evaluate_frame_with_audit(frame_records, calibration, evaluation,
                              predictors, rival):
    metrics = _ORIGINAL_EVALUATE_FRAME(
        frame_records, calibration, evaluation, predictors, rival)
    try:
        metrics['scale_attribution'] = scale_attribution(
            frame_records, calibration, evaluation, predictors, rival)
    except Exception as exc:  # diagnostics must not destroy frozen verdict
        metrics['scale_attribution'] = dict(
            audit_version=AUDIT_VERSION,
            available=False,
            error='%s: %s' % (type(exc).__name__, exc))
    return metrics


def _arg_value(flag):
    argv = sys.argv[1:]
    for i, value in enumerate(argv):
        if value == flag and i + 1 < len(argv):
            return argv[i + 1]
        if value.startswith(flag + '='):
            return value.split('=', 1)[1]
    return None


def _sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    started = time.time()
    probe.evaluate_frame = evaluate_frame_with_audit
    rc = probe.main()
    out = _arg_value('--out')
    if out is None:
        raise SystemExit('--out missing')
    path = Path(out)
    payload = json.loads(path.read_text())
    payload.setdefault('meta', {})['scale_attribution'] = dict(
        version=AUDIT_VERSION,
        channels=CHANNELS,
        bootstrap_draws=N_BOOTSTRAP,
        audit_probe=str(Path(__file__).resolve()),
        seconds=time.time() - started,
    )
    payload['meta'].setdefault('sources', {})[str(Path(__file__).resolve())] = \
        _sha256(__file__)
    payload['scale_attribution_note'] = (
        'Added by probe_prior_scale_attribution.py; original verdict fields '
        'remain those produced by probe_prior_prediction.py.')
    path.write_text(json.dumps(payload, indent=2, sort_keys=True))
    print('[scale-attribution json] %s' % path)
    return rc


if __name__ == '__main__':
    raise SystemExit(main())
