"""CPU tests for prior scale-attribution diagnostics (no GPU, no mmdet3d)."""

import pytest
import torch

from me_rssm.sanity import probe_prior_prediction as probe
from me_rssm.sanity.probe_prior_scale_attribution import (
    _bootstrap_mean_ci, _bootstrap_ratio_ci, _channel_metrics, _cosine,
    evaluate_frame_with_audit, scale_attribution)


def make_records(n_cal=6, n_eval=8, dim=16, seed=0):
    gen = torch.Generator().manual_seed(seed)
    common = torch.randn(dim, generator=gen) * 3.0
    records = {}
    indices = list(range(n_cal + n_eval))
    for index in indices:
        target = common + torch.randn(dim, generator=gen)
        noise = torch.randn(dim, generator=gen)
        records[index] = dict(
            target=target,
            prior=target.clone(),
            posterior_now=target + 0.75 * noise,
        )
    return records, indices[:n_cal], indices[n_cal:]


def test_cosine_handles_parallel_orthogonal_and_zero_vectors():
    assert _cosine(torch.tensor([1.0, 2.0]), torch.tensor([2.0, 4.0])) \
        == pytest.approx(1.0)
    assert _cosine(torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0])) \
        == pytest.approx(0.0)
    assert _cosine(torch.zeros(2), torch.ones(2)) is None


def test_bootstrap_cis_are_stable_for_constant_ratios_and_means():
    numer = torch.full((12,), 4.0, dtype=torch.float64)
    denom = torch.ones(12, dtype=torch.float64)
    assert _bootstrap_ratio_ci(numer, denom, n_boot=50, seed=2) == \
        pytest.approx([2.0, 2.0, 2.0])
    rows = torch.full((12,), 0.25, dtype=torch.float32)
    assert _bootstrap_mean_ci(rows, n_boot=50, seed=3) == \
        pytest.approx([0.25, 0.25, 0.25])


def test_channel_macro_metrics_are_invariant_to_global_rescaling():
    gen = torch.Generator().manual_seed(5)
    target = torch.randn(10, 4, 3, generator=gen, dtype=torch.float64)
    target = target.reshape(10, 12)
    prior = target + 0.4 * torch.randn_like(target)
    rival = target + 0.8 * torch.randn_like(target)
    base = _channel_metrics(prior, target, rival, channels=4)
    scaled = _channel_metrics(7.0 * prior, 7.0 * target, 7.0 * rival,
                              channels=4)
    for key in (
            'prior_macro_normalized_rmse',
            'rival_macro_normalized_rmse',
            'prior_to_rival_macro_normalized_rmse_ratio',
            'prior_to_rival_channelwise_normalized_rmse_ratio_mean',
            'prior_macro_channel_r2',
            'rival_macro_channel_r2',
            'prior_macro_channel_r2_gap'):
        assert scaled[key] == pytest.approx(base[key]), key


def test_channel_metrics_declare_unavailable_when_channels_do_not_divide_dim():
    target = torch.randn(4, 10, dtype=torch.float64)
    result = _channel_metrics(target, target, target, channels=4)
    assert result == dict(available=False, channels=4, dim=10)


def test_perfect_prior_has_zero_raw_and_calibrated_rmse_ratio():
    records, cal, ev = make_records()
    audit = scale_attribution(
        records, cal, ev, ('prior', 'posterior_now'), 'posterior_now',
        channels=4, n_bootstrap=20)
    comparison = audit['rival_comparison']
    assert comparison['prior_specific_rmse_ratio_vs_rival'] == \
        pytest.approx(0.0, abs=1e-12)
    assert comparison['prior_calibrated_rmse_ratio_vs_rival'] == \
        pytest.approx(0.0, abs=1e-12)
    assert comparison['prior_specific_cosine'] == pytest.approx(1.0)


def test_prior_equal_to_rival_has_unit_raw_and_calibrated_ratio():
    records, cal, ev = make_records(seed=2)
    for row in records.values():
        row['prior'] = row['posterior_now'].clone()
    audit = scale_attribution(
        records, cal, ev, ('prior', 'posterior_now'), 'posterior_now',
        channels=4, n_bootstrap=20)
    comparison = audit['rival_comparison']
    assert comparison['prior_specific_rmse_ratio_vs_rival'] == \
        pytest.approx(1.0, abs=1e-12)
    assert comparison['prior_calibrated_rmse_ratio_vs_rival'] == \
        pytest.approx(1.0, abs=1e-12)


def test_sequence_shuffle_destroys_a_perfectly_paired_prior():
    records, cal, ev = make_records(seed=4)
    audit = scale_attribution(
        records, cal, ev, ('prior', 'posterior_now'), 'posterior_now',
        channels=4, n_bootstrap=20)
    comparison = audit['rival_comparison']
    assert comparison['shuffled_prior_specific_mse'] > \
        comparison['persistence_residual_variance']
    assert comparison['shuffled_prior_rmse_ratio_vs_rival'] > 1.0


def test_audit_wrapper_does_not_recurse_after_probe_monkeypatch(monkeypatch):
    records, cal, ev = make_records(seed=7)
    predictors = ('prior', 'posterior_now')
    rival = 'posterior_now'
    original = probe.evaluate_frame
    monkeypatch.setattr(probe, 'evaluate_frame', evaluate_frame_with_audit)
    audited = evaluate_frame_with_audit(records, cal, ev, predictors, rival)
    assert audited['predictors'] == original(records, cal, ev, predictors,
                                              rival)['predictors']
    assert 'scale_attribution' in audited


def test_audit_wrapper_preserves_the_original_frame_metrics_and_verdict():
    records, cal, ev = make_records(seed=6)
    for row in records.values():
        row['prior'] = row['posterior_now'] + 2.0 * torch.randn_like(
            row['posterior_now'])
    predictors = ('prior', 'posterior_now')
    rival = 'posterior_now'
    original = probe.evaluate_frame(records, cal, ev, predictors, rival)
    audited = evaluate_frame_with_audit(records, cal, ev, predictors, rival)
    assert audited['predictors'] == original['predictors']
    assert audited['target_specific_variance'] == \
        pytest.approx(original['target_specific_variance'])
    assert audited['scale_attribution']['audit_version'] == \
        'prior-scale-attribution-v1'
    assert probe.verdict(audited) == probe.verdict(original)
