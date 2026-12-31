"""Unit tests for fw v2 component D2 (MissWeight).

Pure-math gates, no GPU: weight formula, mean preservation, clip,
fallbacks, and the difficulty sampler's grid convention (against a
hand-built conv_cls map).  Run with
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1.
"""
import math
import sys
import os

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from me_rssm.fw_miss_weight import MissWeight  # noqa: E402


# ----------------------------------------------------------------------
# construction / validation
# ----------------------------------------------------------------------
def test_invalid_tilt_rejected():
    with pytest.raises(ValueError):
        MissWeight(tilt=1.5)
    with pytest.raises(ValueError):
        MissWeight(tilt=-0.1)


def test_invalid_clip_rejected():
    with pytest.raises(ValueError):
        MissWeight(w_lo=0.0)
    with pytest.raises(ValueError):
        MissWeight(w_lo=1.5)          # w_lo must be <= 1
    with pytest.raises(ValueError):
        MissWeight(w_hi=0.9)          # w_hi must be >= 1
    with pytest.raises(ValueError):
        MissWeight(num_classes=0)


# ----------------------------------------------------------------------
# row weights
# ----------------------------------------------------------------------
def test_tilt_zero_is_uniform():
    mw = MissWeight(tilt=0.0)
    scores = torch.tensor([0.9, 0.2, 0.7, 0.5])
    labels = torch.tensor([1., 1., 0., 1.])
    w = mw.row_weights(scores, labels)
    assert torch.allclose(w, torch.ones(4))


def test_hard_positive_gets_higher_weight():
    mw = MissWeight(tilt=1.0, w_lo=0.1, w_hi=10.0)
    # one easy positive (s=0.99 -> d=0.01), one hard (s=0.09 -> d=0.91)
    scores = torch.tensor([0.99, 0.09])
    labels = torch.tensor([1., 1.])
    w = mw.row_weights(scores, labels)
    assert w[1] > w[0]
    # mean preservation over positives
    assert abs(float(w.mean()) - 1.0) < 1e-6


def test_negatives_untouched():
    mw = MissWeight(tilt=1.0, w_lo=0.1, w_hi=10.0)
    scores = torch.tensor([0.1, 0.1, 0.99, 0.2])
    labels = torch.tensor([0., 0., 1., 1.])
    w = mw.row_weights(scores, labels)
    assert float(w[0]) == 1.0 and float(w[1]) == 1.0
    assert w[3] > w[2]


def test_clip_binds_and_renorm_keeps_mean():
    mw = MissWeight(tilt=1.0, w_lo=0.5, w_hi=2.0)
    # extreme spread: pre-renorm values clip at [0.5, 2]; the mean-1
    # renormalisation then rescales both -- mean 1 is the hard invariant,
    # the clip band is soft under renormalisation
    scores = torch.tensor([1.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    labels = torch.tensor([1., 1., 1., 1., 1., 1.])
    w = mw.row_weights(scores, labels)
    assert abs(float(w.mean()) - 1.0) < 1e-5
    assert w[0] < w[2]  # ordering preserved through clip + renorm


def test_invalid_rows_weight_one():
    mw = MissWeight(tilt=1.0, w_lo=0.1, w_hi=10.0)
    scores = torch.tensor([0.9, 0.1, 0.5])
    labels = torch.tensor([1., 1., 1.])
    valid = torch.tensor([True, True, False])
    w = mw.row_weights(scores, labels, valid=valid)
    assert float(w[2]) == 1.0
    assert abs(float(w[:2].mean()) - 1.0) < 1e-6


def test_none_scores_fallback_uniform():
    mw = MissWeight(tilt=1.0)
    labels = torch.tensor([1., 0., 1.])
    w = mw.row_weights(None, labels)
    assert torch.allclose(w, torch.ones(3))
    assert mw.last_fallback is False  # None scores is the honest fallback


def test_degenerate_confident_head_uniform():
    mw = MissWeight(tilt=1.0)
    scores = torch.tensor([1.0, 1.0, 1.0])  # mean_d == 0 exactly
    labels = torch.tensor([1., 1., 1.])
    w = mw.row_weights(scores, labels)
    assert torch.allclose(w, torch.ones(3))


def test_score_length_mismatch_falls_back():
    mw = MissWeight(tilt=1.0, w_lo=0.1, w_hi=10.0)
    scores = torch.tensor([0.1, 0.9])  # labels has 3 rows
    labels = torch.tensor([1., 0., 1.])
    w = mw.row_weights(scores, labels)
    assert torch.allclose(w, torch.ones(3))
    assert mw.last_fallback is True


# ----------------------------------------------------------------------
# difficulty sampler (grid convention vs sample_object_states)
# ----------------------------------------------------------------------
class _FakeConvCls:
    def __init__(self, weight):
        self.weight = weight
        self.in_channels = weight.shape[1]

    def __call__(self, x):
        # 1x1 conv equivalent: (B, out, H, W)
        b, c, h, w = x.shape
        out = self.weight.shape[0]
        xf = x.reshape(b, c, h * w)
        wf = self.weight.reshape(out, c)
        return torch.einsum('oc,bch->boh', wf, xf).reshape(b, out, h, w)


def _make_target(centers, sample_ids, cls_ids):
    return dict(
        centers=torch.as_tensor(centers, dtype=torch.float32),
        sample_ids=torch.as_tensor(sample_ids, dtype=torch.long),
        labels_cls=torch.as_tensor(cls_ids, dtype=torch.long),
        point_cloud_range=[0., -40., -1., 70.4, 40., 1.],
        labels=torch.ones(len(centers)), valid=torch.ones(len(centers), dtype=torch.bool))


def test_difficulty_sampler_grid_and_class_channel():
    # 1 sample, 2x2 grid, 2 classes, 1 anchor.  conv_cls weight picks a
    # constant per class channel: class0 -> logit 2 (s=0.881), class1
    # -> logit -2 (s=0.119).  feat is all-ones so every pixel carries
    # the same logit; centers sit exactly on pixel centers
    # (align_corners=False, W=2 -> pixel centers at grid -0.5/+0.5) so
    # no zero-padding dilution.
    n_c = 2
    weight = torch.zeros(n_c, 3)  # out=2, in=3
    weight[0, :] = 2.0 / 3
    weight[1, :] = -2.0 / 3
    head = type('H', (), {})()
    head.conv_cls = _FakeConvCls(weight)
    feat = torch.ones(1, 3, 2, 2)
    # x=17.6 -> grid_y=-0.5 ; y=-20 -> grid_x=-0.5 (pixel (0,0) center)
    target = _make_target([[17.6, -20.0, 0.], [17.6, -20.0, 0.]],
                          [0, 0], [0, 1])
    mw = MissWeight(num_classes=2)
    s = mw.difficulty(head, feat, target)
    assert s.shape == (2,)
    assert abs(float(s[0]) - 0.881) < 5e-3   # sigmoid(2)
    assert abs(float(s[1]) - 0.119) < 5e-3   # sigmoid(-2)
    assert not mw.last_fallback


def test_difficulty_max_over_anchor_slots():
    # 2 anchors: class channel logit differs per slot; the max must win.
    weight = torch.zeros(2, 1)   # out = a*n_c = 2, in = 1
    weight[0, 0] = 0.0           # sigmoid -> 0.5
    weight[1, 0] = 4.0           # sigmoid -> 0.982
    head = type('H', (), {})()
    head.conv_cls = _FakeConvCls(weight)
    feat = torch.ones(1, 1, 2, 2)
    target = _make_target([[17.6, -20.0, 0.]], [0], [0])
    mw = MissWeight(num_classes=1)
    s = mw.difficulty(head, feat, target)
    assert abs(float(s[0]) - 0.982) < 5e-3  # amax over anchor slots


def test_difficulty_channel_mismatch_falls_back():
    head = type('H', (), {})()
    head.conv_cls = _FakeConvCls(torch.zeros(4, 7))
    feat = torch.rand(1, 3, 2, 2)  # in_channels 3 != 7
    target = _make_target([[0.5, -39.5, 0.]], [0], [0])
    mw = MissWeight(num_classes=4)
    assert mw.difficulty(head, feat, target) is None
    assert mw.last_fallback is True


def test_difficulty_empty_rows():
    head = type('H', (), {})()
    head.conv_cls = _FakeConvCls(torch.zeros(4, 3))
    feat = torch.rand(1, 3, 2, 2)
    target = _make_target([[]], [], [])  # no centers
    target['centers'] = torch.zeros((0, 3))
    target['sample_ids'] = torch.zeros((0,), dtype=torch.long)
    target['labels_cls'] = torch.zeros((0,), dtype=torch.long)
    mw = MissWeight(num_classes=4)
    s = mw.difficulty(head, feat, target)
    assert s.shape == (0,)


def test_row_weights_empty_batch_records_identity():
    # Regression (runs doc §306): n==0 made _record call .min() on an
    # empty tensor and killed the run twice in production.
    mw = MissWeight(num_classes=4)
    labels = torch.zeros((0,))
    w = mw.row_weights(None, labels)
    assert w.shape == (0,)
    assert mw.last_mean == 1.0 and mw.last_min == 1.0 and mw.last_max == 1.0
    assert mw.last_fallback is False


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__, '-v']))
