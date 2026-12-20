"""CPU tests for probe_prior_prediction metric math (no GPU, no mmdet3d)."""

import pytest
import torch

from me_rssm.sanity.probe_prior_prediction import (
    AXIS_HORIZON, AXIS_PREDICTORS, NEXT_FRAME_PREDICTORS, NEXT_FRAME_RIVAL,
    R2_MARGIN, SAME_FRAME_PREDICTORS, SAME_FRAME_RIVAL, WIN_RATE_MARGIN,
    affine_calibration, calibration_split, evaluate_frame, explained_variance,
    linear_extrapolation, mean_map, specific_mse, subsample, verdict)


def make_records(n_cal=6, n_eval=6, dim=8, prior_mode='perfect', seed=0):
    """Synthetic same-frame records; prior_mode shapes the prior's quality."""
    gen = torch.Generator().manual_seed(seed)
    common = torch.randn(dim, generator=gen) * 5.0
    indices = list(range(n_cal + n_eval))
    records = {}
    for index in indices:
        specific = torch.randn(dim, generator=gen)
        target = common + specific
        noise = torch.randn(dim, generator=gen)
        if prior_mode == 'perfect':
            prior = target.clone()
        elif prior_mode == 'persistence':
            prior = target + noise * 0.0
        elif prior_mode == 'bad':
            prior = common + noise * 3.0
        persist = target + noise * 0.5
        records[index] = dict(
            target=target, prior=prior, persist_aligned=persist,
            persist_raw=persist + noise * 0.25,
            linear=linear_extrapolation(target, target))
    calibration = indices[:n_cal]
    evaluation = indices[n_cal:]
    return records, calibration, evaluation


def make_next_records(n_cal=6, n_eval=6, dim=8, prior_mode='perfect', seed=1):
    """Synthetic next-frame records: rival is posterior_now, not persistence."""
    gen = torch.Generator().manual_seed(seed)
    common = torch.randn(dim, generator=gen) * 5.0
    indices = list(range(n_cal + n_eval))
    records = {}
    for index in indices:
        future = common + torch.randn(dim, generator=gen)
        now = common + torch.randn(dim, generator=gen)
        noise = torch.randn(dim, generator=gen)
        prior = future.clone() if prior_mode == 'perfect' \
            else common + noise * 3.0
        records[index] = dict(
            target=future, prior=prior, posterior_now=now,
            linear=linear_extrapolation(now, now))
    return records, indices[:n_cal], indices[n_cal:]


def same(records, cal, ev):
    return evaluate_frame(records, cal, ev, SAME_FRAME_PREDICTORS,
                          SAME_FRAME_RIVAL)


def nxt(records, cal, ev):
    return evaluate_frame(records, cal, ev, NEXT_FRAME_PREDICTORS,
                          NEXT_FRAME_RIVAL)


def test_perfect_prior_scores_r2_one():
    records, cal, ev = make_records(prior_mode='perfect')
    metrics = same(records, cal, ev)
    assert metrics['predictors']['prior']['specific_r2'] == pytest.approx(1.0)
    assert metrics['predictors']['prior'][
        'win_rate_vs_rival'] == pytest.approx(1.0)


def test_prior_equal_to_persistence_is_at_persistence():
    records, cal, ev = make_records()
    for row in records.values():
        row['prior'] = row['persist_aligned'].clone()
    metrics = same(records, cal, ev)
    gap = (metrics['predictors']['prior']['specific_r2']
           - metrics['predictors']['persist_aligned']['specific_r2'])
    assert abs(gap) < 1e-12
    assert verdict(metrics)['verdict'] == 'PRIOR_AT_PERSISTENCE'
    # strict `<` comparison: identical predictors win nothing
    assert metrics['predictors']['prior'][
        'win_rate_vs_rival'] == pytest.approx(0.0)


def test_mean_predictor_scores_zero_r2_by_construction():
    records, cal, ev = make_records()
    row = same(records, cal, ev)['predictors']['mean']
    assert row['specific_r2'] == pytest.approx(0.0, abs=1e-9)
    # affine calibration cannot rescue a constant predictor either
    assert row['calibrated_specific_r2'] == pytest.approx(0.0, abs=1e-9)
    assert row['affine_gain_mean'] == pytest.approx(0.0, abs=1e-12)
    # the constant map still gets an honest win-rate against the rival
    assert 0.0 <= row['win_rate_vs_rival'] <= 1.0


def test_rival_is_never_scored_against_itself():
    metrics = same(*make_records()[:3])
    assert metrics['rival'] == SAME_FRAME_RIVAL
    assert metrics['predictors'][SAME_FRAME_RIVAL][
        'win_rate_vs_rival'] is None
    assert nxt(*make_next_records()[:3])['predictors'][NEXT_FRAME_RIVAL][
        'win_rate_vs_rival'] is None


def test_prior_worse_than_persistence_is_below():
    records, cal, ev = make_records(prior_mode='bad')
    result = verdict(same(records, cal, ev))
    assert result['verdict'] == 'PRIOR_BELOW_PERSISTENCE'
    assert result['r2_gap'] < -R2_MARGIN


def test_beats_requires_both_margins():
    """A big R2 gap with a weak win-rate must NOT be called a win."""
    records, cal, ev = make_records()
    metrics = same(records, cal, ev)
    metrics['predictors']['prior']['specific_r2'] += 0.5
    metrics['predictors']['prior']['win_rate_vs_rival'] = 0.51
    assert verdict(metrics)['verdict'] == 'PRIOR_MIXED'
    metrics['predictors']['prior']['win_rate_vs_rival'] = (
        WIN_RATE_MARGIN + 0.1)
    assert verdict(metrics)['verdict'] == 'PRIOR_BEATS_PERSISTENCE'


def test_specific_metric_is_invariant_to_a_shared_common_map():
    """A sample-independent offset in the target changes total_mse but not
    specific_r2 -- the whole point of the two-track metric. Uses a noisy prior
    so total_mse is non-zero to begin with."""
    records, cal, ev = make_records(prior_mode='bad')
    base = same(records, cal, ev)
    assert base['predictors']['prior']['total_mse'] > 0
    shift = torch.full((8,), 3.0)
    for row in records.values():
        row['target'] = row['target'] + shift
    shifted = same(records, cal, ev)
    # `linear` is excluded: it is built from neighbouring frames' mu_q, which
    # this fixture does not shift together with the current frame.
    # Tolerance is relative: the specific metric subtracts a large common
    # component, so float64 cancellation costs ~1e-7 relative precision.
    for name in ('prior', 'persist_aligned', 'persist_raw', 'mean'):
        assert shifted['predictors'][name]['specific_r2'] == pytest.approx(
            base['predictors'][name]['specific_r2'], rel=1e-6), name
    assert shifted['predictors']['prior']['total_mse'] != pytest.approx(
        base['predictors']['prior']['total_mse'], abs=1e-6)


def test_affine_calibration_recovers_a_known_gain_and_offset():
    gen = torch.Generator().manual_seed(3)
    target = torch.randn(10, 6, generator=gen, dtype=torch.float64)
    pred = 3.0 * target + 2.0
    gain, offset = affine_calibration(pred[:4], target[:4])
    assert torch.allclose(
        gain, torch.full((6,), 1.0 / 3.0, dtype=torch.float64), atol=1e-12)
    assert torch.allclose(
        offset, torch.full((6,), -2.0 / 3.0, dtype=torch.float64), atol=1e-12)
    assert torch.allclose(gain * pred + offset, target, atol=1e-12)


def test_affine_gain_guard_is_scale_robust_for_a_constant_predictor():
    """A constant predictor's denominator is pure float noise, so an absolute
    epsilon would divide by it and return an enormous spurious gain."""
    gen = torch.Generator().manual_seed(5)
    target = torch.randn(12, 4, generator=gen, dtype=torch.float64)
    for scale in (1e-8, 1.0, 1e8):
        pred = torch.full_like(target, 0.37 * scale)
        gain, offset = affine_calibration(pred, target)
        assert torch.equal(gain, torch.zeros(4, dtype=torch.float64)), scale
        assert torch.allclose(offset, mean_map(target), atol=1e-9), scale


def test_calibrated_r2_neutralises_a_gain_mismatched_predictor():
    """The deform alignment is not a pure warp, so a predictor can lose on raw
    MSE purely through scale. Calibration must expose that."""
    records, cal, ev = make_records()
    for row in records.values():
        row['persist_aligned'] = 4.0 * row['target']
    metrics = same(records, cal, ev)
    rival = metrics['predictors']['persist_aligned']
    assert rival['specific_r2'] < 0.0
    assert rival['calibrated_specific_r2'] == pytest.approx(1.0)
    assert rival['affine_gain_mean'] == pytest.approx(0.25)


def test_calibrated_r2_is_reported_for_the_next_frame_axis():
    records, cal, ev = make_next_records(prior_mode='perfect')
    metrics = nxt(records, cal, ev)
    assert metrics['rival'] == 'posterior_now'
    assert metrics['predictors']['prior']['specific_r2'] == pytest.approx(1.0)
    assert metrics['predictors']['prior'][
        'calibrated_specific_r2'] == pytest.approx(1.0)
    assert verdict(metrics)['verdict'] == 'PRIOR_BEATS_PERSISTENCE'


def test_next_frame_verdict_is_below_when_the_prior_is_noise():
    records, cal, ev = make_next_records(prior_mode='bad')
    result = verdict(nxt(records, cal, ev))
    assert result['verdict'] == 'PRIOR_BELOW_PERSISTENCE'
    assert result['rival'] == 'posterior_now'


def test_linear_extrapolation_is_exact_on_a_linear_sequence():
    a = torch.arange(6, dtype=torch.float64)
    b = a + 2.0
    assert torch.allclose(linear_extrapolation(b, a), b + 2.0)
    # h=2 continues the same line two steps past `b`
    assert torch.allclose(linear_extrapolation(b, a, 2), b + 4.0)


def test_axis_tables_are_consistent():
    """Every axis must name a rival it actually scores, plus prior and mean."""
    assert set(AXIS_HORIZON) == set(AXIS_PREDICTORS)
    assert AXIS_HORIZON['same_frame'] == 0
    assert AXIS_HORIZON['next_frame'] == 1
    assert AXIS_HORIZON['two_step'] == 2
    for axis, (predictors, rival) in AXIS_PREDICTORS.items():
        assert rival in predictors, axis
        assert 'prior' in predictors, axis
        assert 'mean' in predictors, axis
        assert rival != 'prior', axis


def test_missing_predictor_row_is_reported_not_crashing():
    records, cal, ev = make_records()
    for row in records.values():
        row.pop('linear')
    metrics = same(records, cal, ev)
    assert metrics['predictors']['linear'] is None
    assert metrics['predictors']['prior'] is not None


def test_missing_rival_makes_the_verdict_incomplete():
    records, cal, ev = make_records()
    for row in records.values():
        row.pop('persist_aligned')
    metrics = same(records, cal, ev)
    assert metrics['predictors']['persist_aligned'] is None
    assert verdict(metrics)['verdict'] == 'INCOMPLETE'


def test_calibration_split_is_disjoint_and_covers():
    indices = list(range(20))
    cal, ev = calibration_split(indices, 8)
    assert not (set(cal) & set(ev))
    assert len(cal) == 8
    assert set(cal) | set(ev) == set(indices)
    with pytest.raises(ValueError):
        calibration_split(indices, 0)
    with pytest.raises(ValueError):
        calibration_split(indices, len(indices))


def test_subsample_is_deterministic_and_strided():
    x = torch.arange(2 * 4 * 6, dtype=torch.float32).reshape(2, 4, 6)
    out = subsample(x, 2)
    assert out.shape == (2, 2, 3)
    assert torch.equal(out, x[..., ::2, ::2])
    assert torch.equal(subsample(x, 1), x)


def test_explained_variance_matches_manual_formula():
    target = torch.randn(5, 7, dtype=torch.float64)
    pred = target + torch.randn(5, 7, dtype=torch.float64) * 0.1
    t_mean = mean_map(target[:2])
    p_mean = mean_map(pred[:2])
    expected = 1.0 - specific_mse(pred[2:], target[2:], p_mean, t_mean) / (
        (target[2:] - t_mean).pow(2).mean().item())
    assert explained_variance(
        pred[2:], target[2:], p_mean, t_mean) == pytest.approx(expected)


def test_all_predictor_names_are_covered_on_both_axes():
    records, cal, ev = make_records()
    assert set(same(records, cal, ev)['predictors']) == set(
        SAME_FRAME_PREDICTORS)
    records, cal, ev = make_next_records()
    assert set(nxt(records, cal, ev)['predictors']) == set(
        NEXT_FRAME_PREDICTORS)
