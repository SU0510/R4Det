import math

from me_rssm.sanity.probe_lagged_ego_motion import (
    decide_verdict,
    finite_summary,
    pair_metrics,
)


def _metrics(median, q90, angle_q90, n=10):
    return {
        'vector_error_mps': {
            'n': n,
            'median': median,
            'q90': q90,
        },
        'angle_error_deg': {'n': n, 'q90': angle_q90},
    }


def test_pair_metrics_reports_vector_angle_and_displacement():
    result = pair_metrics([1.0, 0.0], [0.0, 1.0], 0.1)
    assert math.isclose(result['vector_error_mps'], math.sqrt(2.0))
    assert math.isclose(result['angle_error_deg'], 90.0)
    assert math.isclose(
        result['displacement_error_m'], math.sqrt(2.0) * 0.1)


def test_finite_summary_ignores_nonfinite_values():
    result = finite_summary([0.0, 1.0, float('nan'), float('inf')])
    assert result['n'] == 2
    assert result['median'] == 0.5


def test_verdict_contract_has_pass_partial_and_fail_bands():
    pass_metrics = _metrics(0.08, 0.20, 4.0)
    partial_metrics = _metrics(0.15, 0.50, 8.0)
    fail_metrics = _metrics(0.50, 1.00, 20.0)
    assert decide_verdict(pass_metrics, 0.99) == 'LAG_ACTION_PASS'
    assert decide_verdict(partial_metrics, 0.95) == 'LAG_ACTION_PARTIAL'
    assert decide_verdict(fail_metrics, 0.99) == 'LAG_ACTION_FAIL'
    assert decide_verdict(pass_metrics, 0.50) == 'LAG_ACTION_FAIL'
