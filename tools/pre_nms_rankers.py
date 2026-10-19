#!/usr/bin/env python3
"""Preserve per-class topK quotas while reranking within selected classes."""
from __future__ import annotations

CLASS_NAMES = ('Pedestrian', 'Cyclist', 'Car', 'Truck')
RANKER_MODES = (
    'quota_sqrt_car_truck',
    'quota_quality_car_truck',
    'quota_sqrt_truck',
    'quota_quality_truck',
)


def _uses_quality(mode, class_id):
    if mode == 'quota_sqrt_car_truck':
        return class_id in (2, 3)
    if mode == 'quota_quality_car_truck':
        return class_id in (2, 3)
    if mode == 'quota_sqrt_truck':
        return class_id == 3
    if mode == 'quota_quality_truck':
        return class_id == 3
    raise ValueError(f'unknown ranker mode: {mode}')


def quality_quota_topk(scores, quality, nms_pre, mode):
    """Rerank within the baseline per-class quotas.

    The baseline score topK defines how many slots each argmax class owns.
    Those quotas stay fixed.  For selected classes, candidates inside that
    class are ranked by quality or sqrt(class_score * quality); every other
    class remains score-ranked.  Therefore this cannot improve AP by shifting
    the candidate class mix.  These are raw per-level selection indices.
    """
    import torch
    if mode not in RANKER_MODES:
        raise ValueError(f'unknown ranker mode: {mode}')
    if scores.ndim != 2 or quality.ndim != 1:
        raise ValueError('scores must be [N,C] and quality must be [N]')
    if scores.shape[0] != quality.shape[0]:
        raise ValueError('score/quality count mismatch')
    count = scores.shape[0]
    if nms_pre <= 0 or count <= nms_pre:
        indices = torch.arange(count, device=scores.device)
        return indices, dict(quotas=[0] * len(CLASS_NAMES), replaced=0, overlap=1.0)
    max_scores = scores.max(dim=1).values
    labels = scores.argmax(dim=1)
    baseline = max_scores.topk(nms_pre).indices
    quotas = torch.bincount(labels[baseline], minlength=len(CLASS_NAMES))
    chosen = torch.zeros(count, dtype=torch.bool, device=scores.device)
    for class_id in range(len(CLASS_NAMES)):
        class_ids = torch.nonzero(labels == class_id, as_tuple=False).squeeze(1)
        take = min(int(quotas[class_id]), int(class_ids.numel()))
        if take <= 0:
            continue
        if _uses_quality(mode, class_id):
            if 'sqrt' in mode:
                rank = (scores[class_ids, class_id].clamp_min(0.) * quality[class_ids].clamp_min(0.)).sqrt()
            else:
                rank = quality[class_ids]
        else:
            rank = scores[class_ids, class_id]
        local = rank.topk(take).indices
        chosen[class_ids[local]] = True
    selected = torch.nonzero(chosen, as_tuple=False).squeeze(1)
    if selected.numel() != nms_pre or torch.unique(selected).numel() != nms_pre:
        raise AssertionError('quota-preserving rerank changed topK cardinality')
    overlap_count = int(torch.isin(selected, baseline).sum().item())
    overlap = overlap_count / nms_pre
    return selected, dict(quotas=[int(x) for x in quotas.detach().cpu()],
                          replaced=int(nms_pre - overlap_count), overlap=float(overlap))
