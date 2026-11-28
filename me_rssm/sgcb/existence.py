"""Class-agnostic existence head for SGCBAnchor3DHead.

One-point, zero-init residual on the existing class logits.  It reads the
current head feature x, the published aligned RSSM h/z (transposed to the head
layout), and radar occupancy; it predicts a single existence logit per BEV
location.  The logit is broadcast to every anchor/class channel:

    cls_score <- cls_score + existence_logit

The last conv is zero-initialised, so a new arm is bit-identical to its
baseline at init.  The training target is class-agnostic: a location is
positive if any anchor there is assigned to any GT class, negative if all
anchors are background with non-zero weight, and ignored otherwise.  Focal
loss + high-score background upweighting targets the AP operating region
without changing inference structure.

This module is intentionally small and self-contained; the owner head passes
`labels`/`label_weights`/`cls_score` from its normal loss_single call.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ExistenceHead(nn.Module):
    def __init__(self, in_channels, ctx_channels=256, hidden_dims=128,
                 use_hz=True, use_current_hz=True, use_radar=True,
                 detach_cls=True, loss_weight=0.1, focal_alpha=0.25,
                 focal_gamma=2.0, hard_neg_beta=2.0, hard_neg_thr=0.1,
                 num_classes=4, num_anchors=8):
        super().__init__()
        self.use_hz = bool(use_hz)
        self.use_current_hz = bool(use_current_hz)
        self.use_radar = bool(use_radar)
        # Keep the main classification loss out of the existence head and
        # its h_cur/z_cur inputs.  The existence loss still sees the live
        # residual; only the cls_score path is cut.  Set False for the
        # deliberately mixed end-to-end-gradient arm.
        self.detach_cls = bool(detach_cls)
        self.loss_weight = float(loss_weight)
        self.focal_alpha = float(focal_alpha)
        self.focal_gamma = float(focal_gamma)
        self.hard_neg_beta = float(hard_neg_beta)
        self.hard_neg_thr = float(hard_neg_thr)
        self.num_classes = int(num_classes)
        self.num_anchors = int(num_anchors)
        in_ch = int(in_channels)
        if self.use_hz:
            in_ch += 2 * int(ctx_channels)
        if self.use_radar:
            in_ch += 1
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, int(hidden_dims), 1),
            nn.BatchNorm2d(int(hidden_dims)),
            nn.ReLU(inplace=True),
            nn.Conv2d(int(hidden_dims), 1, 1),
        )
        self.init_weights()

    def init_weights(self):
        last = self.net[-1]
        nn.init.constant_(last.weight, 0.0)
        nn.init.constant_(last.bias, 0.0)

    @staticmethod
    def _match_layout(t, ref):
        if t.shape[-2:] != ref.shape[-2:]:
            # Published RSSM states are [C, x, y]; the head trunk is [y, x].
            t = t.permute(0, 1, 3, 2)
        return t

    def forward(self, x, ctx):
        if ctx is None:
            raise RuntimeError('existence head requires set_sgcb_ctx()')
        parts = [x]
        if self.use_hz:
            h = ctx.get('h_cur') if self.use_current_hz else None
            z = ctx.get('z_cur') if self.use_current_hz else None
            if h is None:
                h = ctx['h']
            if z is None:
                z = ctx['z']
            parts.append(self._match_layout(h, x))
            parts.append(self._match_layout(z, x))
        if self.use_radar:
            parts.append(self._match_layout(ctx['radar_occ'], x))
        return self.net(torch.cat(parts, dim=1))

    def loss(self, logit, labels, label_weights, cls_score):
        """Class-agnostic focal loss at BEV-location granularity.

        logit: (B,1,H,W); labels/label_weights: (B, H*W*A); cls_score:
        (B, H*W*A, C).  A location is positive if any anchor is positive.
        """
        B, _, H, W = logit.shape
        n_loc = H * W
        a = self.num_anchors
        if labels.numel() != B * n_loc * a:
            raise ValueError('existence label layout mismatch: %s vs %s' % (
                tuple(labels.shape), (B, n_loc, a)))
        labels = labels.view(B, n_loc, a)
        weights = label_weights.view(B, n_loc, a)
        c = self.num_classes
        pos = ((labels >= 0) & (labels < c)).any(dim=-1)
        neg = ((labels == c).all(dim=-1)) & (weights > 0).any(dim=-1)
        valid = pos | neg
        if int(valid.sum()) == 0:
            return logit.sum() * 0.0
        logit_flat = logit.permute(0, 2, 3, 1).reshape(-1)
        target = pos.reshape(-1).to(logit_flat.dtype)
        valid_flat = valid.reshape(-1)
        ce = F.binary_cross_entropy_with_logits(
            logit_flat, target, reduction='none')
        p = torch.sigmoid(logit_flat)
        pt = p * target + (1.0 - p) * (1.0 - target)
        alpha_t = self.focal_alpha * target + \
            (1.0 - self.focal_alpha) * (1.0 - target)
        loss = alpha_t * (1.0 - pt).pow(self.focal_gamma) * ce
        if self.hard_neg_beta > 0:
            with torch.no_grad():
                maxp = cls_score.permute(0, 2, 3, 1).reshape(
                    B, n_loc, a, c).sigmoid().amax(dim=(-1, -2)).reshape(-1)
            hard = 1.0 + self.hard_neg_beta * (maxp > self.hard_neg_thr)
            w = torch.where(target > 0.5, torch.ones_like(hard), hard)
            loss = loss * w
        return self.loss_weight * loss[valid_flat].sum() / valid_flat.sum()
