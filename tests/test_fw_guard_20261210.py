"""Unit tests for the fw v2 class-gradient guard (me_rssm/fw_guard.py).

Run:  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest \
        tests/test_fw_guard_20261210.py -q
"""

import sys

import numpy as np
import pytest

sys.path.insert(0, '.')  # repo root; pure-python module, no heavy deps

from me_rssm.fw_guard import ClassGradientGuard  # noqa: E402


# ----------------------------------------------------------------------
# construction / validation
# ----------------------------------------------------------------------

def test_invalid_mode_rejected():
    with pytest.raises(ValueError):
        ClassGradientGuard(mode='equalize')


def test_invalid_params_rejected():
    with pytest.raises(ValueError):
        ClassGradientGuard(w_min=0.0)
    with pytest.raises(ValueError):
        ClassGradientGuard(share_max=-1)
    with pytest.raises(ValueError):
        ClassGradientGuard(ema_gamma=1.0)
    with pytest.raises(ValueError):
        ClassGradientGuard(measure_every=0, warmup_iters=-1)


# ----------------------------------------------------------------------
# measurement gating
# ----------------------------------------------------------------------

def test_measure_gating_warmup_and_stride():
    g = ClassGradientGuard(num_classes=2, measure_every=10, warmup_iters=5)
    assert not g.should_measure(0)
    assert not g.should_measure(4)
    assert g.should_measure(5)      # first measure right after warmup
    g.observe(5, [0.5, 0.5], [0.5, 0.5])
    assert not g.should_measure(6)
    assert not g.should_measure(14)
    assert g.should_measure(15)     # stride 10 after the measure at 5


# ----------------------------------------------------------------------
# share_cap semantics
# ----------------------------------------------------------------------

def test_share_cap_binds_only_overbudget_class():
    g = ClassGradientGuard(num_classes=4, mode='share_cap', share_max=0.4,
                           w_min=0.05, ema_gamma=0.0)
    # Cyclist (idx 1) holds 80% of the write gradient
    g.observe(0, [0.05, 0.80, 0.10, 0.05], [0.25, 0.25, 0.25, 0.25])
    w = g.w
    assert w[1] == pytest.approx(0.4 / 0.8)     # = 0.5, pressed to budget
    assert w[0] == 1.0 and w[2] == 1.0 and w[3] == 1.0  # untouched


def test_share_cap_respects_w_min():
    g = ClassGradientGuard(num_classes=2, mode='share_cap', share_max=0.01,
                           w_min=0.05, ema_gamma=0.0)
    g.observe(0, [0.99, 0.01], [0.5, 0.5])
    assert g.w[0] == pytest.approx(0.05)        # clamped, not 1/99


def test_share_cap_neutral_when_all_within_budget():
    g = ClassGradientGuard(num_classes=4, mode='share_cap', share_max=0.4,
                           ema_gamma=0.0)
    g.observe(0, [0.25, 0.25, 0.25, 0.25], [0.25] * 4)
    assert np.allclose(g.w, 1.0)


# ----------------------------------------------------------------------
# amp_cap semantics: the section-1.4b pathology
# ----------------------------------------------------------------------

def test_amp_cap_binds_amplified_rare_class():
    # neg_class_balance pathology: Cyclist has a TINY loss share but a
    # large gradient share (amplified negatives) -> amp_cap must bind on
    # Cyclist, not on Car.
    g = ClassGradientGuard(num_classes=4, mode='amp_cap', amp_kappa=2.0,
                           ema_gamma=0.0)
    grad = [0.10, 0.70, 0.15, 0.05]
    loss = [0.40, 0.05, 0.50, 0.05]
    g.observe(0, grad, loss)
    w = g.w
    assert w[1] < 1.0                      # amplified rare class pressed
    # ratio for class 1: 0.70 / (2.0 * 0.05) = 7.0 -> w = 1/7
    assert w[1] == pytest.approx(1.0 / 7.0, rel=1e-3)
    # class 0: 0.10 / (2.0*0.40) = 0.125 < 1 -> untouched
    assert w[0] == 1.0
    # class 3: 0.05 / (2.0*0.05) = 0.5 < 1 -> untouched
    assert w[3] == 1.0


def test_amp_cap_guard_floor_against_tiny_loss_share():
    # a class with essentially zero loss share must not drive w -> 0
    g = ClassGradientGuard(num_classes=2, mode='amp_cap', amp_kappa=2.0,
                           w_min=0.05, ema_gamma=0.0)
    g.observe(0, [0.999, 0.001], [1.0, 1e-12])
    assert g.w[1] >= 0.05


# ----------------------------------------------------------------------
# det_ratio_cap semantics
# ----------------------------------------------------------------------

def test_det_ratio_cap_uses_pessimistic_band():
    band_hi = 1.0 / 13.0
    # share 0.5 -> r = 0.5/13 = 0.0385 < tau=0.1 -> no bind
    g = ClassGradientGuard(num_classes=2, mode='det_ratio_cap', tau=0.1,
                           ema_gamma=0.0)
    g.observe(0, [0.5, 0.5], [0.5, 0.5])
    assert np.allclose(g.w, 1.0)
    # share 0.9 -> r = 0.9/13 = 0.0692 < 0.1 -> still no bind
    g2 = ClassGradientGuard(num_classes=2, mode='det_ratio_cap', tau=0.05,
                            ema_gamma=0.0)
    g2.observe(0, [0.9, 0.1], [0.5, 0.5])
    assert g2.w[0] == pytest.approx(max(0.05 / (0.9 * band_hi), 0.05),
                                    rel=1e-3)


# ----------------------------------------------------------------------
# EMA + iteration accounting
# ----------------------------------------------------------------------

def test_ema_smooths_and_history_records():
    g = ClassGradientGuard(num_classes=2, mode='share_cap', share_max=0.4,
                           ema_gamma=0.9, warmup_iters=0, measure_every=1)
    g.observe(0, [0.8, 0.2], [0.5, 0.5])
    first = g.ema_share.copy()
    g.observe(1, [0.2, 0.8], [0.5, 0.5])
    second = g.ema_share
    assert second[0] == pytest.approx(0.9 * 0.8 + 0.1 * 0.2)
    assert len(g.history) == 2
    assert g.n_measures == 2
    assert first[0] == pytest.approx(0.8)


def test_zero_total_norm_is_noop():
    g = ClassGradientGuard(num_classes=2, ema_gamma=0.0)
    w_before = g.w.copy()
    g.observe(0, [0.0, 0.0], [0.5, 0.5])
    assert np.allclose(g.w, w_before)
    assert g.ema_share is None


def test_row_weights_maps_classes():
    g = ClassGradientGuard(num_classes=4, mode='share_cap', share_max=0.4,
                           ema_gamma=0.0)
    g.observe(0, [0.1, 0.7, 0.1, 0.1], [0.25] * 4)
    import torch
    ids = torch.tensor([1, 1, 2, 0])
    rw = g.row_weights(ids)
    assert rw.shape == (4,)
    assert rw[0] == rw[1] == pytest.approx(g.w[1])
    assert rw[2] == pytest.approx(1.0)


# ----------------------------------------------------------------------
# state round-trip (resume correctness)
# ----------------------------------------------------------------------

def test_state_dict_round_trip():
    g = ClassGradientGuard(num_classes=2, mode='share_cap', share_max=0.4,
                           ema_gamma=0.5, warmup_iters=0, measure_every=1)
    g.observe(0, [0.8, 0.2], [0.5, 0.5])
    g.iters = 1234
    sd = g.state_dict()
    g2 = ClassGradientGuard(num_classes=2, mode='share_cap', share_max=0.4,
                            ema_gamma=0.5, warmup_iters=0, measure_every=1)
    g2.load_state_dict(sd)
    assert np.allclose(g2.w, g.w)
    assert np.allclose(g2.ema_share, g.ema_share)
    assert g2.iters == 1234 and g2.n_measures == 1
