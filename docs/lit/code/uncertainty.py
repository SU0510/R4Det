"""Clean-room PyTorch references for calibration and predictive uncertainty."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def temperature_scale(logits, temperature):
    """Apply a strictly positive scalar or per-class temperature."""
    if (temperature <= 0).any():
        raise ValueError("temperature must be positive")
    return logits / temperature


def expected_calibration_error(probabilities, labels, n_bins=15):
    """Confidence-binned ECE for a single-label classifier."""
    if n_bins < 1:
        raise ValueError("n_bins must be positive")
    if probabilities.ndim == 2:
        confidence, prediction = probabilities.max(dim=1)
    elif probabilities.ndim == 1:
        confidence, prediction = probabilities, (probabilities >= 0.5).long()
    else:
        raise ValueError("probabilities must be [N] or [N,C]")
    if labels.shape != confidence.shape:
        raise ValueError("labels must have shape [N]")
    if (confidence < 0).any() or (confidence > 1).any():
        raise ValueError("probabilities must lie in [0,1]")
    correct = (prediction == labels).to(confidence.dtype)
    bins = torch.linspace(0, 1, n_bins + 1, device=confidence.device)
    bin_ids = torch.bucketize(confidence, bins[1:-1], right=True)
    ece = confidence.new_zeros(())
    for bin_id in range(n_bins):
        mask = bin_ids == bin_id
        if mask.any():
            ece = ece + mask.sum() * (
                confidence[mask].mean() - correct[mask].mean()
            ).abs()
    return ece / confidence.numel()


def negative_log_likelihood(probabilities, labels, eps=1e-8):
    """Clipped multiclass negative log likelihood."""
    if probabilities.ndim != 2 or labels.shape != (probabilities.size(0),):
        raise ValueError("expected probabilities [N,C] and labels [N]")
    picked = probabilities.gather(1, labels.long()[:, None]).squeeze(1)
    return -picked.clamp_min(eps).log().mean()


def evidential_classification_loss(
    logits,
    labels,
    num_classes=None,
    regularizer=1.0,
):
    """Dirichlet evidence loss with disagreement and uncertainty penalties."""
    if logits.ndim != 2:
        raise ValueError("logits must have shape [N,C]")
    num_classes = logits.size(1) if num_classes is None else num_classes
    if num_classes != logits.size(1):
        raise ValueError("num_classes must match logits")
    if regularizer < 0:
        raise ValueError("regularizer must be non-negative")
    labels = labels.long()
    if (labels < 0).any() or (labels >= num_classes).any():
        raise ValueError("labels must lie in [0,C)")
    target = F.one_hot(labels, num_classes=num_classes).to(logits.dtype)
    alpha = F.relu(logits) + 1
    strength = alpha.sum(dim=1, keepdim=True)
    prob = alpha / strength
    disagreement = ((target - prob).pow(2) * alpha).sum(dim=1)
    variance = (
        prob * (1 - prob) / (strength + 1)
    ).sum(dim=1)
    evidence_penalty = alpha.mean(dim=1)
    return (disagreement + variance + regularizer * evidence_penalty).mean()


@torch.no_grad()
def mc_dropout_predict(model, inputs, n_samples=8):
    """Mean and variance over dropout passes without changing BatchNorm modes."""
    if n_samples < 2:
        raise ValueError("n_samples must be at least 2")
    dropout_states = []
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            dropout_states.append((module, module.training))
            module.train()
    predictions = []
    try:
        for _ in range(n_samples):
            logits = model(inputs)
            if logits.ndim != 2:
                raise ValueError("model must return [N,C] logits")
            predictions.append(logits.softmax(dim=1))
    finally:
        for module, training in dropout_states:
            module.train(training)
    stacked = torch.stack(predictions)
    return stacked.mean(dim=0), stacked.var(dim=0, unbiased=False)
