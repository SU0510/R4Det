"""DPx: post-NMS decision-point dual-head module (Head-Q + Head-G).

Prereg: docs/evidence/r1_dpx_prereg_20261201.json (design frozen).
Nothing here touches the frozen base; heads consume detached pooled features
dumped by ``tools/dump_dpx_features_20261201.py`` and are trained on cache by
``tools/train_dpx_cached_20261201.py``.
"""
from me_rssm.dpx.fusion import DPxModule, fuse_scores_sqrt
from me_rssm.dpx.heads import (DPxHeads, HeadG, HeadQ, MAX_HIDDEN,
                               assert_no_gate)
from me_rssm.dpx.targets import (DEFAULT_CLAMP, DEFAULT_NEG_THRESHOLDS,
                                 DEFAULT_POS_THRESHOLDS, POS_CENTER_DIST_M,
                                 POS_IOU_THRESHOLD, bin_soft_targets,
                                 box_geom_feats, clamp_residual,
                                 decode_canonical_residual,
                                 encode_canonical_residual, match_positives,
                                 pairwise_bev_iou_rotated, sin_diff)

__all__ = [
    'DPxModule', 'DPxHeads', 'HeadQ', 'HeadG', 'MAX_HIDDEN',
    'assert_no_gate', 'fuse_scores_sqrt',
    'DEFAULT_CLAMP', 'DEFAULT_POS_THRESHOLDS', 'DEFAULT_NEG_THRESHOLDS',
    'POS_IOU_THRESHOLD', 'POS_CENTER_DIST_M',
    'bin_soft_targets', 'box_geom_feats', 'clamp_residual',
    'decode_canonical_residual', 'encode_canonical_residual',
    'match_positives', 'pairwise_bev_iou_rotated', 'sin_diff',
]
