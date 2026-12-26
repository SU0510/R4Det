#!/usr/bin/env python3
"""Shared helpers for the foreground-gating probe family (P0-1/2/3).

Everything here is read-only utilities on top of the deployed detector:
GT BEV mask rasterization that matches the training-time FRPN supervision
exactly (R4Det.generate_bev_mask, occ_threshold=0.3, DontCare removed),
sequence-frame index mapping, mask dilation, and stratum bookkeeping.

The mask convention is x -> row (H = bev_grid_shape[0]), y -> col (W =
bev_grid_shape[1]) -- the same convention the FRPN losses are trained
against (R4Det.py:2474-2479), so predicted FRPN logits, GT masks and BEV
feature maps are directly comparable cell-for-cell.
"""

import numpy as np  # noqa: E402
import torch  # noqa: E402

from me_rssm.sanity.probe_history_necessity import (  # noqa: E402,F401
    fingerprint, sha256_file,
)

OCC_THRESHOLD = 0.3  # matches the training-time FRPN GT call (R4Det.py:2478)


def sequence_frame_index(sample_index, seq_len, frame):
    """Dataset index of window frame `frame` of sequence ending at
    `sample_index` (TJ4D_dataset.py:364-365: j = idx - seq_len + 1 + t)."""
    return sample_index - seq_len + 1 + frame


class GTMaskCache:
    """Lazily rasterize and cache GT BEV masks for dataset indices.

    Uses dataset.get_ann_info (already removes DontCare and converts boxes
    to lidar box_mode_3d) plus the model's own generate_bev_mask, filtered
    by label != -1 exactly like the training call (R4Det.py:2476-2478).
    """

    def __init__(self, model, dataset):
        self.model = model
        self.dataset = dataset
        self._all = {}
        self._per_class = {}

    def get(self, index, class_id=None):
        """Bool (H, W) CPU tensor for one dataset index.

        class_id=None -> every non-DontCare box (the training-time fg
        definition); otherwise only boxes of that class.
        """
        if class_id is None:
            cache = self._all
        else:
            cache = self._per_class.setdefault(class_id, {})
        if index in cache:
            return cache[index]
        ann = self.dataset.get_ann_info(index)
        boxes, labels = ann['gt_bboxes_3d'], ann['gt_labels_3d']
        if class_id is None:
            keep = labels != -1
        else:
            keep = labels == class_id
        boxes = boxes[keep]
        mask = self.model.generate_bev_mask(
            [boxes], 1, torch.device('cpu'), occ_threshold=OCC_THRESHOLD)
        mask = mask[0, 0].to(torch.bool)
        cache[index] = mask
        return mask

    def get_subsampled(self, index, stride, class_id=None):
        mask = self.get(index, class_id=class_id)
        if stride > 1:
            mask = mask[::stride, ::stride]
        return mask


def dilate_mask(mask, radius):
    """Square structuring-element max-pool dilation of a bool (H, W) map."""
    if radius <= 0:
        return mask
    m = mask.to(torch.float32)[None, None]
    k = 2 * radius + 1
    return torch.nn.functional.max_pool2d(
        m, kernel_size=k, stride=1, padding=radius)[0, 0] > 0.5


def mask_pair_strata(mask_src, mask_tgt):
    """Cell strata for a (source frame, target frame) mask pair.

    Returns dict of bool (H, W) masks:
      a_union  fg in source or target   (all foreground-relevant cells)
      a_both   fg in both               (persistent foreground)
      a_new    fg in target only        (where the prediction must ADD value)
      a_gone   fg in source only        (disappeared foreground)
      bg       background everywhere
    """
    a_union = mask_src | mask_tgt
    a_both = mask_src & mask_tgt
    a_new = mask_tgt & ~mask_src
    a_gone = mask_src & ~mask_tgt
    bg = ~a_union
    return dict(a_union=a_union, a_both=a_both, a_new=a_new,
                a_gone=a_gone, bg=bg)


def stratified_errors(err_prior, err_rival, stratum):
    """Mean errors / win-rate of one stratum from per-cell error maps.

    err_prior, err_rival: (N, H, W) float64 per-cell absolute specific errors
    of the two predictors; stratum: (H, W) bool.
    """
    sel = stratum[None].expand_as(err_prior)
    n = int(sel.sum())
    if n == 0:
        return dict(n_cells=0)
    p = err_prior[sel]
    r = err_rival[sel]
    return dict(
        n_cells=n,
        mse_prior=float(p.mean()),
        mse_rival=float(r.mean()),
        win_rate=float((p < r).double().mean()),
        cell_prior_gain=float((r - p).mean()),
    )


def mask_average_precision(prob, gt):
    """Cell-level average precision of a soft (H, W) prob map vs bool GT.

    VOC-style all-point interpolation.
    """
    prob = prob.reshape(-1).astype(np.float64)
    gt = gt.reshape(-1).astype(np.int64)
    n_pos = int(gt.sum())
    if n_pos == 0:
        return None
    order = np.argsort(-prob, kind='stable')
    hits = gt[order].astype(np.float64)
    tp = np.cumsum(hits)
    prec = tp / np.arange(1, len(hits) + 1)
    rec = tp / n_pos
    mrec = np.concatenate([[0.0], rec, [rec[-1]]])
    mpre = np.concatenate([[0.0], prec, [0.0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.flatnonzero(mrec[1:] != mrec[:-1])
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def bev_pair_stats(dataset, model, index_src, index_tgt, class_names=None):
    """Box-level displacement stats between two consecutive frames.

    Returns per-class and overall: number of target-frame boxes, mean/median
    BEV center displacement (meters), and rotated-BEV IoU against the best
    same-class source box (NaN when the class is absent in the source frame).
    """
    ann_s = dataset.get_ann_info(index_src)
    ann_t = dataset.get_ann_info(index_tgt)
    labels_t = ann_t['gt_labels_3d']
    boxes_t = ann_t['gt_bboxes_3d']
    labels_s = ann_s['gt_labels_3d']
    boxes_s = ann_s['gt_bboxes_3d']
    classes = (class_names if class_names is not None
               else list(range(int(labels_t.max()) + 1 if len(labels_t) else 0)))
    per_class = {}
    for c in classes:
        cid = dataset.CLASSES.index(c) if isinstance(c, str) else c
        sel_t = labels_t == cid
        sel_s = labels_s == cid
        n = int(sel_t.sum())
        if n == 0:
            per_class[str(c)] = dict(n_boxes=0)
            continue
        bt = boxes_t[sel_t].tensor.numpy()
        if int(sel_s.sum()) == 0:
            per_class[str(c)] = dict(n_boxes=n, no_source_class=True)
            continue
        bs = boxes_s[sel_s].tensor.numpy()
        iou, disp = _rotated_pair_stats(bt[:, :2], bt, bs[:, :2], bs)
        row = dict(
            n_boxes=n,
            center_disp_mean=float(np.mean(disp)),
            center_disp_median=float(np.median(disp)))
        if iou is not None:
            row['iou_max_mean'] = float(np.mean(iou))
            row['iou_max_median'] = float(np.median(iou))
        per_class[str(c)] = row
    return per_class


def _rotated_pair_stats(center_t, boxes_t, center_s, boxes_s):
    """Max rotated-BEV IoU + center displacement for each target box.

    Returns (iou_max_or_None, disp_min); IoU is None when mmcv.ops is
    unavailable so callers never mistake 0.0 for "no overlap".
    """
    disps = np.linalg.norm(
        center_t[:, None, :] - center_s[None, :, :], axis=2).min(axis=1)
    try:
        from mmcv.ops import box_iou_rotated
        # (N, 5): x, y, w, l, theta; LiDARInstance3DBoxes tensor is
        # [x, y, z, w, l, h, yaw] (gravity-aligned lidar boxes).
        bt = np.concatenate([
            boxes_t[:, 0:2], boxes_t[:, 3:5], boxes_t[:, 6:7]], axis=1)
        bs = np.concatenate([
            boxes_s[:, 0:2], boxes_s[:, 3:5], boxes_s[:, 6:7]], axis=1)
        iou = box_iou_rotated(
            torch.from_numpy(bt).float(),
            torch.from_numpy(bs).float()).numpy().max(axis=1)
    except Exception:  # pragma: no cover - mmcv.ops missing
        iou = None
    return iou, disps
