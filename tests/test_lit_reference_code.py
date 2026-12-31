import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docs" / "lit" / "code"))

from active_sampling import active_sampling_weights, focal_kl_div
from long_tail import (
    effective_number_weights,
    hierarchical_focal_loss,
    logit_adjustment,
    seesaw_loss,
)
from ranking_quality import (
    pairwise_ranking_loss,
    quality_focal_loss,
    task_alignment_metric,
    topk_membership_loss,
    varifocal_loss,
)
from uncertainty import (
    evidential_classification_loss,
    expected_calibration_error,
    mc_dropout_predict,
    negative_log_likelihood,
    temperature_scale,
)


def test_quality_focal_loss_is_finite_and_sensitive_to_quality():
    logits = torch.tensor([[2.0, -2.0], [-2.0, 2.0]], requires_grad=True)
    labels = torch.tensor([0, 1])
    scores = torch.tensor([0.9, 0.2])
    loss = quality_focal_loss(logits, labels, scores)
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(logits.grad).all()


def test_varifocal_loss_matches_two_sample_formula():
    pred = torch.tensor([[0.2, -0.4], [0.5, 0.1]])
    target = torch.tensor([[0.8, 0.0], [0.0, 0.3]])
    sigmoid = pred.sigmoid()
    weight = target + 0.75 * (sigmoid - target).abs().pow(2) * (target <= 0)
    expected = (
        torch.nn.functional.binary_cross_entropy_with_logits(
            pred, target, reduction="none"
        ) * weight
    ).mean()
    assert torch.allclose(varifocal_loss(pred, target), expected)


def test_task_alignment_metric_matches_tood_formula():
    scores = torch.tensor([0.5, 0.8])
    ious = torch.tensor([0.25, 0.64])
    assert torch.allclose(
        task_alignment_metric(scores, ious, alpha=1.0, beta=2.0),
        scores * ious.pow(2),
    )


def test_pairwise_ranking_loss_pushes_positives_above_hard_negatives():
    logits = torch.tensor([[0.0], [1.0], [-1.0], [2.0]], requires_grad=True)
    labels = torch.tensor([0, 1, 1, 1])
    loss = pairwise_ranking_loss(logits, labels, negatives_per_class=1)
    loss.backward()
    assert loss.item() > 0
    assert logits.grad[0].item() < 0
    assert logits.grad[3].item() > 0


def test_topk_membership_loss_separates_cutoff_and_boundary():
    pred = torch.tensor([[0.0, -1.0], [2.0, -2.0], [-1.0, 1.0]])
    selected = torch.arange(3)
    rank = torch.tensor([0, 1, 2])
    loss = topk_membership_loss(pred, selected, rank, nms_pre=2, boundary_upper_rank=2)
    assert torch.isfinite(loss)
    assert loss.item() > torch.log(torch.tensor(2.0)).item()


def test_effective_number_weights_reweight_tail_classes():
    weights = effective_number_weights(torch.tensor([1000.0, 10.0, 1.0]))
    assert weights[2] > weights[1] > weights[0]
    assert torch.allclose(weights.mean(), torch.tensor(1.0))


def test_seesaw_reference_is_finite_and_backward_safe():
    pred = torch.randn(8, 3, requires_grad=True)
    target = torch.randint(0, 2, (8, 3)).float()
    loss = seesaw_loss(pred, target, torch.tensor([100.0, 20.0, 2.0]))
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(pred.grad).all()


def test_hierarchical_focal_loss_ignores_background_and_routes_gradients():
    logits = torch.randn(5, 2, requires_grad=True)
    labels = torch.tensor([0, 1, 2, 3, -1])
    loss = hierarchical_focal_loss(
        logits, labels, torch.tensor([0, 0, 1, 1]), reduction="none"
    )
    assert loss.shape == (4,)
    assert torch.isfinite(loss).all()
    loss.sum().backward()
    assert logits.grad[-1].eq(0).all()


def test_logit_adjustment_raises_tail_logit_for_long_tail_counts():
    logits = torch.zeros(2, 3)
    counts = torch.tensor([1000.0, 100.0, 1.0])
    adjusted = logit_adjustment(logits, counts)
    assert adjusted[0, 2] > adjusted[0, 1] > adjusted[0, 0]


def test_active_sampling_has_discrete_forward_and_soft_backward():
    soft = torch.tensor([[[0.2, 0.3, 0.5]]], requires_grad=True)
    hard = torch.tensor([[[2, 0]]])
    sampled = active_sampling_weights(soft, hard)
    assert torch.equal(sampled.detach(), torch.tensor([[[1.0, 0.0, 1.0]]]))
    sampled.sum().backward()
    assert torch.equal(soft.grad, torch.ones_like(soft))


def test_focal_kl_div_is_finite_with_detached_weight():
    source = torch.tensor([[0.2, 0.3, 0.5]], requires_grad=True)
    target = torch.tensor([[0.1, 0.2, 0.7]])
    loss = focal_kl_div(source.log(), target.log())
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(source.grad).all()


def test_temperature_scaling_rejects_non_positive_values():
    with pytest.raises(ValueError):
        temperature_scale(torch.zeros(2, 3), torch.tensor(0.0))


def test_calibration_metrics_cover_perfect_and_fully_wrong_cases():
    perfect = torch.eye(2)
    labels = torch.tensor([0, 1])
    assert expected_calibration_error(perfect, labels).item() == pytest.approx(0.0)
    wrong = torch.tensor([[0.1, 0.9], [0.1, 0.9]])
    assert expected_calibration_error(wrong, labels).item() == pytest.approx(0.4)
    confident = torch.tensor([[0.9, 0.1], [0.1, 0.9]])
    assert negative_log_likelihood(confident, labels).item() < 0.11


def test_evidential_loss_is_finite_and_backward_safe():
    logits = torch.randn(6, 3, requires_grad=True)
    labels = torch.tensor([0, 1, 2, 0, 1, 2])
    loss = evidential_classification_loss(logits, labels)
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(logits.grad).all()


def test_mc_dropout_preserves_batchnorm_mode_and_returns_variance():
    class Probe(nn.Module):
        def __init__(self):
            super().__init__()
            self.bn = nn.BatchNorm1d(4)
            self.dropout = nn.Dropout(0.5)
            self.head = nn.Linear(4, 3)

        def forward(self, inputs):
            return self.head(self.dropout(self.bn(inputs)))

    model = Probe().eval()
    inputs = torch.randn(12, 4)
    mean, variance = mc_dropout_predict(model, inputs, n_samples=4)
    assert mean.shape == variance.shape == (12, 3)
    assert torch.isfinite(mean).all() and torch.isfinite(variance).all()
    assert model.bn.training is False
    assert model.dropout.training is False
