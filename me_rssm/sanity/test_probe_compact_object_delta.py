import numpy as np

from me_rssm.sanity.probe_compact_object_delta import (
    _background_cells,
    _center_indices,
    _ridge_fit,
    _ridge_predict,
    _verdict,
    binary_auc,
    displacement_metrics,
    sample_roi,
    sample_roi_energy,
)


PC_RANGE = [0.0, -4.0, -1.0, 8.0, 4.0, 2.0]


def test_center_indices_and_roi_sampling():
    x, y, inside = _center_indices(
        [[1.0, -3.0], [7.9, 3.9], [8.0, 0.0]], PC_RANGE, (4, 4))
    assert inside.tolist() == [True, True, False]
    assert x.tolist()[:2] == [0, 3]
    assert y.tolist()[:2] == [0, 3]

    feature = np.arange(2 * 4 * 4, dtype=np.float32).reshape(2, 4, 4)
    values, centre_inside = sample_roi(feature, [[1.0, -3.0]], PC_RANGE)
    assert centre_inside.tolist() == [True]
    np.testing.assert_allclose(values[0], feature[:, :2, :2].mean(axis=(1, 2)))
    energy, _ = sample_roi_energy(
        np.ones((2, 4, 4), dtype=np.float32), [[1.0, -3.0]], PC_RANGE)
    assert abs(float(energy[0]) - np.sqrt(2.0)) < 1e-6


def test_background_cells_avoid_foreground():
    cells = _background_cells(
        [[1.0, -3.0]], PC_RANGE, (4, 4), 5,
        rng=np.random.default_rng(0), min_distance=2)
    assert len(cells) == 5
    assert all(np.linalg.norm(np.asarray(cell) - [0, 0]) >= 2 for cell in cells)


def test_binary_auc_handles_ties():
    assert binary_auc([3.0, 2.0, 1.0, 0.0], [1, 1, 0, 0]) == 1.0
    assert binary_auc([1.0, 1.0, 1.0, 1.0], [1, 0, 1, 0]) == 0.5


def test_ridge_readout_recovers_linear_signal():
    rng = np.random.default_rng(4)
    features = rng.normal(size=(120, 6))
    targets = np.stack([2.0 * features[:, 0], -features[:, 1]], axis=1)
    readout = _ridge_fit(features[:80], targets[:80])
    prediction = _ridge_predict(readout, features[80:])
    assert np.mean(np.linalg.norm(prediction - targets[80:], axis=1)) < 0.05


def test_displacement_metrics_and_verdict():
    metrics = displacement_metrics(
        [[1.0, 0.0], [0.5, 0.0]], [[1.0, 0.0], [0.0, 0.0]])
    assert metrics['mae'] == 0.25
    assert metrics['cosine'] == 1.0

    verdict_metrics = dict(
        improvement_vs_zero=0.12,
        improvement_vs_shuffle=0.11,
        improvement_vs_mu_q=0.04,
        delta=dict(cosine=0.30),
        moving_static_auc=0.55,
        foreground_background_auc=0.52,
    )
    assert _verdict(verdict_metrics) == 'PASS'
