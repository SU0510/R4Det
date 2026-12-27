"""EID integration layer: wires the three EID components into the R4Det
forward without touching any existing file's behaviour (all hooks are
getattr-opt-in, mirroring the rssm_quality_proj pattern).

Design (prereg §2):
  - an ``EIDManager`` is constructed by the detector when
    ``model.eid.enable=True``; it owns the IdentityField (stateful),
    the IdentityAuxHead and the ContrastiveClsReadout;
  - per frame, AFTER temporal_fusion produced z_t and BEFORE the head:
      1. field, tgt, stats = identity_field(canvas_on_grid, feat)
      2. aux_loss = aux_head(z_t, tgt)                     (B, w_ident)
      3. cls residual is computed against the head's cls logits and
         injected through the head's existing cls_logit_residual path
         (anchor3d_head.forward_single already accepts it) -- the
         manager exposes ``make_cls_logit_residual(field, cls)`` for
         the detector to call with the pre-head feature;
  - the field state follows the SAME sequence contract as
    temporal_fusion (reset when the fusion state resets).

This file is import-safe without mmdet3d (pure torch) so the invariant
tests do not pay the framework import cost.
"""

import torch
import torch.nn as nn

try:
    from . import (ContrastiveClsReadout, IdentityAuxHead,  # noqa: F401
                   IdentityField)
except ImportError:                                  # direct-file import
    from me_rssm.eid import (ContrastiveClsReadout,  # noqa: F401
                             IdentityAuxHead, IdentityField)

try:
    from me_rssm.modality_bus import ModalityContext
except Exception:                                    # pragma: no cover
    ModalityContext = None


class EIDManager(nn.Module):
    """Owns the three EID components; called once per frame."""

    def __init__(self, pc_range, latent_channels, cls_channels,
                 tau_static=1.0, lam=0.8, s0=0.1, w_ident=0.1,
                 enable_aux=True, enable_readout=True, delta_t=0.0945):
        super().__init__()
        self.identity_field = IdentityField(
            pc_range, tau_static=tau_static, lam=lam)
        self.enable_aux = enable_aux
        self.enable_readout = enable_readout
        self.aux = (IdentityAuxHead(latent_channels, weight=w_ident)
                    if enable_aux else None)
        self.readout = (ContrastiveClsReadout(cls_channels, s0=s0)
                        if enable_readout else None)
        self.delta_t = delta_t
        self.pending_aux_loss = None
        self.last_stats = {}

    @staticmethod
    def canvas_to_grid(canvas, feat):
        """velocity_bev canvas -> feature grid (avg-pool 2 + xy swap)."""
        if canvas is None or canvas.dim() != 4:
            return None
        B, _, H, W = feat.shape
        if canvas.shape[0] != B:
            return None
        c = torch.nn.functional.avg_pool2d(
            canvas.float(), kernel_size=2)
        c = c.permute(0, 1, 3, 2)
        if c.shape[-2:] != (H, W):
            c = torch.nn.functional.interpolate(
                c, size=(H, W), mode='bilinear', align_corners=False)
        return c.to(device=feat.device, dtype=feat.dtype)

    def reset(self):
        self.identity_field.reset()
        self.pending_aux_loss = None

    @torch.no_grad()
    def step_field(self, feat):
        """Update the identity field from the bus canvas; returns field."""
        if ModalityContext is None:
            return None
        canvas = ModalityContext.get('velocity_bev')
        c = self.canvas_to_grid(canvas, feat)
        if c is None:
            return None
        field, tgt, stats = self.identity_field(c, feat, self.delta_t)
        self.last_stats = {k: float(v) for k, v in stats.items()}
        self._last_tgt = tgt
        return field

    def step_aux(self, z_t):
        """CE loss of the aux head against the last identity target."""
        if (self.aux is None or z_t is None
                or getattr(self, '_last_tgt', None) is None):
            return None
        if z_t.shape[-2:] != self._last_tgt.shape[-2:]:
            return None
        loss = self.aux(z_t.detach(), self._last_tgt)
        self.pending_aux_loss = loss
        return loss

    def make_cls_logit_residual(self, cls_logits, field):
        """Bounded readout residual (or unchanged logits when off)."""
        if self.readout is None or field is None:
            return cls_logits
        return self.readout(cls_logits, field)
