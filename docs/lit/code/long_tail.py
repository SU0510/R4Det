"""Clean-room PyTorch references for long-tailed and hierarchical detection."""

import torch
import torch.nn.functional as F


def effective_number_weights(counts, beta=0.999, normalize=True):
    """Class-balanced weights from effective sample counts (1-beta^n)/(1-beta)."""
    counts = counts.to(dtype=torch.float32)
    if counts.ndim != 1 or (counts < 0).any() or beta < 0 or beta >= 1:
        raise ValueError("counts must be non-negative and beta must be in [0,1)")
    effective = (1 - torch.as_tensor(beta, dtype=counts.dtype).pow(counts)) / (1 - beta)
    weights = effective.reciprocal()
    if normalize:
        weights = weights / weights.mean()
    return weights


def seesaw_loss(
    pred,
    target,
    cumulative_counts,
    p=0.8,
    q=2.0,
    eps=1e-2,
):
    """MMDetection Seesaw reference for one-hot [N,C] targets and cumulative counts."""
    if pred.shape != target.shape or target.ndim != 2:
        raise ValueError("pred and target must have the same [N,C] shape")
    cumulative_counts = cumulative_counts.to(dtype=pred.dtype, device=pred.device)
    if cumulative_counts.shape != (pred.size(1),):
        raise ValueError("cumulative_counts must have shape [C]")
    if p < 0 or q < 0 or eps <= 0:
        raise ValueError("p/q must be non-negative and eps must be positive")
    labels = target.argmax(dim=1)
    rows = torch.arange(pred.size(0), device=pred.device)
    sample_ratio = cumulative_counts[None, :] / cumulative_counts[:, None].clamp_min(1)
    sample_weights = sample_ratio.pow(p) * (sample_ratio < 1) + (sample_ratio >= 1)
    mitigation = sample_weights[labels]
    scores = pred.detach().softmax(dim=1)
    self_scores = scores[rows, labels].clamp_min(eps)
    score_ratio = scores / self_scores[:, None]
    compensation = score_ratio.pow(q) * (score_ratio > 1) + (score_ratio <= 1)
    weights = mitigation * compensation
    adjusted = pred + weights.clamp_min(eps).log() * (1 - target)
    return F.cross_entropy(adjusted, labels)


def hierarchical_focal_loss(
    logits,
    labels,
    class_to_group,
    alpha=0.25,
    gamma=2.0,
    reduction="mean",
):
    """Train-only coarse-group focal loss with ignored background labels."""
    if logits.ndim != 2 or labels.ndim != 1 or logits.size(0) != labels.size(0):
        raise ValueError("expected logits [N,G] and labels [N]")
    class_to_group = class_to_group.to(device=logits.device, dtype=torch.long)
    if class_to_group.ndim != 1 or logits.size(1) <= int(class_to_group.max()):
        raise ValueError("class_to_group is incompatible with logits")
    valid = labels >= 0
    if not valid.any():
        return logits.sum() * 0
    labels = labels[valid].long()
    group_labels = class_to_group[labels]
    group_target = F.one_hot(group_labels, num_classes=logits.size(1)).to(logits.dtype)
    logits = logits[valid]
    prob = logits.sigmoid()
    alpha_t = alpha * group_target + (1 - alpha) * (1 - group_target)
    p_t = prob * group_target + (1 - prob) * (1 - group_target)
    loss = -alpha_t * (1 - p_t).pow(gamma) * (
        group_target * F.logsigmoid(logits) + (1 - group_target) * F.logsigmoid(-logits)
    )
    loss = loss.sum(dim=1)
    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    if reduction == "none":
        return loss
    raise ValueError("reduction must be none, sum, or mean")


def logit_adjustment(logits, class_counts, tau=1.0):
    """Subtract tau*log(class prior) from logits for long-tailed classification."""
    if class_counts.shape != (logits.size(1),):
        raise ValueError("class_counts must have shape [C]")
    if tau < 0:
        raise ValueError("tau must be non-negative")
    counts = class_counts.to(dtype=logits.dtype, device=logits.device).clamp_min(1)
    log_prior = counts.log() - torch.logsumexp(counts.log(), dim=0)
    return logits - tau * log_prior[None, :]
