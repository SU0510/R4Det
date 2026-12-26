"""DPx decision-point fusion (prereg docs/evidence/r1_dpx_prereg_20261201.json).

Structure (``design_locked.structure``): refine (Head-G) -> Head-Q scores the
refined box -> ``sqrt(s * q)`` fusion -> NO second NMS. The sqrt fusion
reuses the verified ``fuse_iou3d_scores`` from
``mmdet3d/models/dense_heads/iou3d_quality.py`` (never re-implemented here).
Per-class fusion switches (``per_class_gating``: Ped 2D-loose oracle was
negative, so per-class enable/disable is part of the deployed contract).
"""
import torch
from torch import nn

from me_rssm.dpx.heads import DPxHeads, assert_no_gate


def fuse_scores_sqrt(scores, quality, foreground_classes, selected_classes):
    """Thin wrapper keeping the ``fuse_iou3d_scores`` signature intact.

    Imported lazily so the dpx package stays importable without the full
    mmdet3d dense-head registry in lightweight contexts.
    """
    from mmdet3d.models.dense_heads.iou3d_quality import fuse_iou3d_scores
    return fuse_iou3d_scores(scores, quality, foreground_classes,
                             selected_classes)


class DPxModule(nn.Module):
    """Post-NMS decision-point dual-head module.

    Forward order (prereg ``structure``):
      1. Head-G residual decode onto the candidate (identity at init);
      2. Head-Q consumes the refined box (geometry features appended);
      3. caller applies :meth:`fuse_scores` (sqrt(s*q), no second NMS).

    Args:
        feat_dim: pooled-feature width dumped by
            ``tools/dump_dpx_features_20261201.py`` (the caller concatenates
            box geometry and cls score onto it before this module).
        fused_classes: per-class fusion switch; only these foreground class
            columns are modified by the sqrt fusion.
    """

    def __init__(self, feat_dim, num_foreground_classes=4,
                 fused_classes=(0, 1, 2, 3), hidden=128, head_hidden=64,
                 consume_refined_geom=True, clamp='default'):
        super().__init__()
        if len(set(fused_classes)) != len(fused_classes) or any(
                not 0 <= int(c) < num_foreground_classes
                for c in fused_classes):
            raise ValueError('invalid per-class fusion switch')
        self.num_foreground_classes = int(num_foreground_classes)
        self.fused_classes = tuple(int(c) for c in fused_classes)
        self.heads = DPxHeads(
            feat_dim, hidden=hidden, head_hidden=head_hidden,
            consume_refined_geom=consume_refined_geom, clamp=clamp)

    def forward(self, feat, cand_boxes):
        """feat [N, feat_dim], cand_boxes [N, 7+] -> (q [N], refined [N, 7])."""
        return self.heads(feat, cand_boxes)

    def fuse_scores(self, scores, quality):
        """sqrt(s*q) on the enabled classes; other columns untouched.

        Background/extra columns beyond ``num_foreground_classes`` are
        preserved by ``fuse_iou3d_scores``.
        """
        return fuse_scores_sqrt(scores, quality,
                                self.num_foreground_classes,
                                list(self.fused_classes))

    def refine_then_score(self, feat, cand_boxes, scores):
        """Convenience: refine -> q -> fused score matrix (no second NMS)."""
        q, refined = self.forward(feat, cand_boxes)
        return self.fuse_scores(scores, q), q, refined


assert_no_gate(DPxModule(feat_dim=8))   # import-time guard (prereg: no gate)
