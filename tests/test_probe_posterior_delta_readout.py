"""Pure metric contracts for the posterior-delta readout probe."""

import pytest
import torch

from me_rssm.sanity.probe_posterior_delta_readout import (
    delta_metrics,
    public_record,
)


def test_exact_delta_prediction_has_zero_error_and_full_cosine():
    target = torch.tensor([1.0, -2.0, 0.5])
    metrics = delta_metrics(target, target, alpha=0.25)
    assert metrics['ratio'] == pytest.approx(0.0)
    assert metrics['cosine'] == pytest.approx(1.0)
    assert metrics['future_win'] is True


def test_zero_delta_is_persistence_baseline():
    target = torch.tensor([1.0, -2.0, 0.5])
    metrics = delta_metrics(torch.zeros_like(target), target, alpha=0.25)
    assert metrics['ratio'] == pytest.approx(1.0)
    assert metrics['cosine'] == pytest.approx(0.0)
    assert metrics['future_win'] is False


def test_delta_metrics_rejects_bad_shape_and_alpha():
    target = torch.ones(2, 3)
    with pytest.raises(ValueError, match='shape mismatch'):
        delta_metrics(torch.ones(2, 4), target, alpha=0.25)
    with pytest.raises(ValueError, match='alpha'):
        delta_metrics(target, target, alpha=1.1)


def test_public_record_drops_internal_sums():
    record = public_record({
        'ratio': 0.5,
        '_target_sq': 10.0,
        '_pred_sq': 3.0,
    })
    assert record == {'ratio': 0.5}
