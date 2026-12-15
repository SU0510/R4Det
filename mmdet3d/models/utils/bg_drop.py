"""Training-time BEV background drop (A1 BG-Drop, aug prereg R2 2026-12-14).

Per training sample with probability ``prob``, zero out the cells of the
fused BEV feature (the detection head's main channel input) that fall
outside GT boxes dilated by ``margin`` meters. Validation/inference is never
perturbed. This is the training-side counterpart of the oracle probe in
docs/training_runs_full.md §315 (zero mode): background cells store
train-split-specific memory and are a net-negative asset on val.

Coordinate mapping is NOT hand-derived: cell centers are read back from the
head's own ``anchor_generator.grid_anchors`` at the observed feature-map
size (convention verified by asserts, same as the §315 probe: featmap
dim-2 (H) indexes y, dim-3 (W) indexes x).
"""

import numpy as np
import torch


class BackgroundDrop(object):
    """Zero BEV background cells outside dilated GT boxes, per sample, w.p. prob.

    Args:
        prob (float): Probability of dropping one sample's background.
        margin (float): Dilation (m) added around each GT box before masking.
        num_classes (int): Reserved for label-range sanity (labels are
            pre-filtered upstream); kept for config symmetry with prereg.
        seed (int): Seed of the dedicated RNG stream (independent of the
            data-pipeline augmentation RNG).
    """

    def __init__(self, prob=0.5, margin=1.0, num_classes=4, seed=0):
        assert 0.0 <= prob <= 1.0
        self.prob = prob
        self.margin = float(margin)
        self.num_classes = num_classes
        self.enabled = True
        self.gen = torch.Generator()
        self.gen.manual_seed(seed)
        # cached cell-center grid: single entry, feature shape is static
        self._grid_cache = None
        # running stats for smoke gates / training log
        self.stats = dict(n_seen=0, n_dropped=0, fg_frac=[], empty_gt=0)

    # ---- coordinate mapping from the head's own anchors -------------------
    def _cell_centers(self, head, H, W, device):
        key = (H, W, str(device))
        if self._grid_cache is not None and self._grid_cache[0] == key:
            return self._grid_cache[1], self._grid_cache[2]
        anchors = head.anchor_generator.grid_anchors([(H, W)], device='cpu')[0]
        dim = anchors.shape[-1]
        a = anchors.reshape(H, W, -1, dim)  # [H, W, n_anchor, dim]
        cx = a[:, :, 0, 0].numpy().astype(np.float64)  # [H, W]
        cy = a[:, :, 0, 1].numpy().astype(np.float64)
        # convention check (§315): H indexes y, W indexes x
        assert np.allclose(cx[0], cx[-1]), 'x varies along H — convention flipped?'
        assert np.allclose(cy[:, 0], cy[:, -1]), 'y varies along W — convention flipped?'
        xs, ys = cx[0], cy[:, 0]
        assert np.all(np.diff(xs) > 0) and np.all(np.diff(ys) > 0)
        X = torch.from_numpy(np.meshgrid(xs, ys)[0]).to(device)  # [H, W]
        Y = torch.from_numpy(np.meshgrid(xs, ys)[1]).to(device)
        self._grid_cache = (key, X, Y)
        return X, Y

    # ---- per-sample foreground mask ---------------------------------------
    def _foreground_mask(self, gt_bboxes, X, Y):
        """AABB of the rotated box corners + margin, per §315 probe."""
        fg = torch.zeros(X.shape, dtype=torch.bool, device=X.device)
        if gt_bboxes is None or len(gt_bboxes) == 0:
            return fg
        corners = gt_bboxes.corners.to(X.device)  # [n, 8, 3] lidar frame
        yaw = gt_bboxes.tensor[:, 6].to(X.device)
        for j in range(corners.shape[0]):
            px, py = corners[j, :, 0], corners[j, :, 1]
            bx, by = px.mean(), py.mean()
            c, s = torch.cos(yaw[j]), torch.sin(yaw[j])
            du = (px - bx) * c + (py - by) * s      # extent along heading
            dv = -(px - bx) * s + (py - by) * c     # extent across heading
            hu = du.abs().max() + self.margin
            hv = dv.abs().max() + self.margin
            fg |= ((X - bx).abs() <= hu) & ((Y - by).abs() <= hv)
        return fg

    def __call__(self, feats, gt_bboxes_3d, head):
        """Return (feats', drop_mask[B] or None) with background zeroed for
        selected samples.

        feats: list of tensors; only feats[0] ([B, C, H, W]) is perturbed,
        on cloned rows so other consumers of the tensor are unaffected.
        """
        if not self.enabled:
            return feats, None
        t = feats[0]
        B, _, H, W = t.shape
        X, Y = self._cell_centers(head, H, W, t.device)
        drop = (torch.rand(B, generator=self.gen) < self.prob).to(t.device)
        dropped_idx = drop.nonzero(as_tuple=True)[0].tolist()
        out = t
        for i in dropped_idx:
            gt = gt_bboxes_3d[i] if gt_bboxes_3d is not None else None
            fg = self._foreground_mask(gt, X, Y)
            if gt is None or len(gt) == 0:
                self.stats['empty_gt'] += 1
            else:
                self.stats['fg_frac'].append(float(fg.float().mean().item()))
            if out is t:
                out = t.clone()
            out[i] = t[i].masked_fill(~fg.unsqueeze(0), 0.0)
        self.stats['n_seen'] += B
        self.stats['n_dropped'] += len(dropped_idx)
        return [out] + list(feats[1:]), drop

    def pop_stats(self):
        s = dict(self.stats)
        frac = s.pop('fg_frac', [])
        s['fg_frac_mean'] = float(np.mean(frac)) if frac else float('nan')
        s['fg_frac_max'] = float(np.max(frac)) if frac else float('nan')
        s['drop_rate'] = (s['n_dropped'] / s['n_seen']) if s['n_seen'] else float('nan')
        self.stats = dict(n_seen=0, n_dropped=0, fg_frac=[], empty_gt=0)
        return s
