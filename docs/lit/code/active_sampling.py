"""Clean-room PyTorch references for AS-Det-style active point sampling."""

import math

import torch
import torch.nn.functional as F


def active_sampling_weights(soft_weights, hard_indices):
    """Return hard-soft.detach()+soft weights for differentiable top-k selection."""
    if soft_weights.ndim != 3 or hard_indices.ndim != 3:
        raise ValueError("soft_weights [B,S,N] and hard_indices [B,S,K] are required")
    if soft_weights.shape[:2] != hard_indices.shape[:2]:
        raise ValueError("batch and segment dimensions must match")
    if hard_indices.size(2) > soft_weights.size(2):
        raise ValueError("cannot select more points than exist")
    if not soft_weights.is_floating_point():
        raise TypeError("soft_weights must be floating point")
    hard = torch.zeros_like(soft_weights).scatter_(
        -1, hard_indices.long(), 1.0
    )
    return hard - soft_weights.detach() + soft_weights


def focal_kl_div(input_log_prob, target_log_prob, eps=1e-8, reduction="mean"):
    """Detached focal weighting around KL(input || target) for log-probabilities."""
    if input_log_prob.shape != target_log_prob.shape:
        raise ValueError("input and target log-probabilities must have the same shape")
    if eps <= 0:
        raise ValueError("eps must be positive")
    ratio = (target_log_prob.exp() - input_log_prob.exp()) / eps
    weight = torch.log(torch.relu(ratio) + math.e).detach()
    loss = F.kl_div(
        input_log_prob,
        target_log_prob,
        log_target=True,
        reduction="none",
    ) * weight
    if reduction == "none":
        return loss
    if reduction == "sum":
        return loss.sum()
    if reduction == "mean":
        return loss.mean()
    raise ValueError("reduction must be none, sum, or mean")
