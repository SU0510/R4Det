"""Clean-room PyTorch references for ranking and quality losses."""

import torch
import torch.nn.functional as F


def _reduce(loss, reduction):
    if reduction == "none":
        return loss
    if reduction == "sum":
        return loss.sum()
    if reduction == "mean":
        return loss.mean()
    raise ValueError("reduction must be none, sum, or mean")


def quality_focal_loss(pred, labels, scores, beta=2.0, reduction="mean"):
    """QFL for dense logits [N,C], class labels [-1,C-1], and IoU targets [N]."""
    if beta <= 0:
        raise ValueError("beta must be positive")
    if pred.ndim != 2 or labels.shape != (pred.size(0),) or scores.shape != labels.shape:
        raise ValueError("expected pred [N,C], labels [N], scores [N]")
    sigmoid = pred.sigmoid()
    negative = F.binary_cross_entropy_with_logits(
        pred, torch.zeros_like(pred), reduction="none"
    ) * sigmoid.pow(beta)
    positive_mask = labels >= 0
    if positive_mask.any():
        rows = positive_mask.nonzero(as_tuple=False).squeeze(1)
        cols = labels[rows].long()
        target = scores[rows].to(pred.dtype)
        positive = F.binary_cross_entropy_with_logits(
            pred[rows, cols], target, reduction="none"
        )
        positive = positive * (target - sigmoid[rows, cols]).abs().pow(beta)
        negative[rows, cols] = positive
    return _reduce(negative.sum(dim=1), reduction)


def varifocal_loss(pred, target, alpha=0.75, gamma=2.0, iou_weighted=True):
    """Varifocal loss for aligned soft classification-quality targets."""
    if pred.shape != target.shape:
        raise ValueError("pred and target must have the same shape")
    if alpha < 0 or gamma < 0:
        raise ValueError("alpha and gamma must be non-negative")
    sigmoid = pred.sigmoid()
    target = target.to(pred.dtype)
    positive = (target > 0).to(pred.dtype)
    if iou_weighted:
        positive_weight = target
    else:
        positive_weight = positive
    weight = positive_weight * positive + alpha * (
        sigmoid - target
    ).abs().pow(gamma) * (1 - positive)
    return (F.binary_cross_entropy_with_logits(pred, target, reduction="none") * weight).mean()


def task_alignment_metric(class_scores, ious, alpha=1.0, beta=6.0):
    """TOOD's score^alpha * IoU^beta alignment metric."""
    if class_scores.shape != ious.shape:
        raise ValueError("class_scores and ious must have the same shape")
    if alpha < 0 or beta < 0:
        raise ValueError("alpha and beta must be non-negative")
    return class_scores.clamp_min(0).pow(alpha) * ious.clamp_min(0).pow(beta)


def pairwise_ranking_loss(
    pred,
    labels,
    negatives_per_class=64,
    margin=1.0,
    precision_power=1.0,
):
    """Class-macro AP-style ranking over all positives and detached hard negatives."""
    if pred.ndim != 2 or labels.ndim != 1 or pred.size(0) != labels.size(0):
        raise ValueError("expected pred [N,C] and labels [N]")
    if negatives_per_class < 1 or precision_power < 0:
        raise ValueError("invalid negatives_per_class or precision_power")
    losses = []
    for class_id in range(pred.size(1)):
        positive = (labels == class_id).nonzero(as_tuple=False).squeeze(1)
        negative = (labels != class_id).nonzero(as_tuple=False).squeeze(1)
        if positive.numel() == 0 or negative.numel() == 0:
            continue
        negative_scores = pred[negative, class_id].detach()
        hard_count = min(negatives_per_class, negative.numel())
        hard = negative[negative_scores.topk(hard_count).indices]
        positive_order = pred[positive, class_id].detach().argsort(descending=True)
        positive = positive[positive_order]
        pos_scores = pred[positive, class_id]
        neg_scores = pred[hard, class_id]
        pair_loss = F.relu(margin + neg_scores[:, None] - pos_scores[None, :])
        ranks = torch.arange(1, positive.numel() + 1, device=pred.device, dtype=pred.dtype)
        precision_weight = ranks.pow(-precision_power)
        losses.append((pair_loss * precision_weight[None, :]).mean())
    if not losses:
        return pred.sum() * 0
    return torch.stack(losses).mean()


def topk_membership_loss(
    pred,
    selected,
    selected_rank,
    nms_pre,
    boundary_upper_rank,
    ring_only=True,
    margin=1.0,
):
    """Differentiable selected-vs-boundary membership surrogate."""
    if pred.ndim != 2:
        raise ValueError("pred must have shape [N,C]")
    if nms_pre < 0 or boundary_upper_rank < nms_pre:
        raise ValueError("invalid rank window")
    selected = selected.long()
    selected_rank = selected_rank.to(pred.device)
    positive = selected_rank < nms_pre
    if ring_only:
        negative = (selected_rank >= nms_pre) & (selected_rank <= boundary_upper_rank)
    else:
        negative = torch.ones_like(positive)
    if not positive.any() or not negative.any():
        return pred.sum() * 0
    positive_scores = pred[selected[positive]].max(dim=1).values
    negative_scores = pred[selected[negative]].max(dim=1).values
    return F.softplus(margin + negative_scores[:, None] - positive_scores[None, :]).mean()
