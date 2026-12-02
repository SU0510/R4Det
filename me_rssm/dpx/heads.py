"""DPx dual heads (prereg docs/evidence/r1_dpx_prereg_20261201.json).

``HeadQ``  — binned-soft-target quality head, sigmoid output q in [0, 1].
``HeadG``  — canonical residual regression head with a ZERO-INITIALIZED
             output layer (identity start; precedent
             ``me_rssm/sgcb/quality.py`` ``nn.init.zeros_(self.out...)`` and
             ``anchor3d_head.py`` rssm-quality residual).
No gate anywhere (prereg ``excluded_inputs``: SGCB gate measured
near-constant p95=0.016, no information) — enforced structurally by
:mfunc:`assert_no_gate` and by the unit tests.
"""
import torch
from torch import nn

MAX_HIDDEN = 256   # exploration_matrix allows hidden in {64, 128, 256};
                    # design_locked frozen config stays at 128
MAX_HEAD_HIDDEN = 128


class HeadQ(nn.Module):
    """Quality head: input -> hidden -> sigmoid q in [0, 1]."""

    def __init__(self, in_dim, hidden=64):
        super().__init__()
        if not 0 < hidden <= MAX_HEAD_HIDDEN:
            raise ValueError('HeadQ hidden must be in (0, %d]' % MAX_HEAD_HIDDEN)
        self.fc = nn.Linear(in_dim, hidden)
        self.act = nn.ReLU(inplace=True)
        self.out = nn.Linear(hidden, 1)
        nn.init.normal_(self.fc.weight, std=0.01)
        nn.init.zeros_(self.fc.bias)
        nn.init.normal_(self.out.weight, std=0.01)
        nn.init.zeros_(self.out.bias)

    def forward(self, feat):
        """feat [N, in_dim] -> q [N] in [0, 1]."""
        return self.out(self.act(self.fc(feat))).squeeze(-1).sigmoid()


class HeadG(nn.Module):
    """Canonical residual head with zero-initialized output layer.

    At initialization the decoded residual is exactly zero, so the refined
    box equals the candidate (identity start, prereg ``head_G``). Positives-
    only training is enforced by the loss weights, not by the head.
    """

    NUM_OUT = 7   # [dx, dy, dz, dw, dl, dh, sin(dyaw)] canonical

    def __init__(self, in_dim, hidden=64):
        super().__init__()
        if not 0 < hidden <= MAX_HEAD_HIDDEN:
            raise ValueError('HeadG hidden must be in (0, %d]' % MAX_HEAD_HIDDEN)
        self.fc = nn.Linear(in_dim, hidden)
        self.act = nn.ReLU(inplace=True)
        self.out = nn.Linear(hidden, self.NUM_OUT)
        nn.init.normal_(self.fc.weight, std=0.01)
        nn.init.zeros_(self.fc.bias)
        # Identity start: zero output layer => residual exactly zero.
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, feat):
        """feat [N, in_dim] -> canonical residual [N, 7] (zero at init)."""
        return self.out(self.act(self.fc(feat)))


class DPxHeads(nn.Module):
    """Shared trunk + HeadQ + HeadG (one shared trunk, per code simplicity).

    ``forward`` enforces the prereg structure "refine -> Head-Q consumes the
    refined box": HeadG decodes the residual onto the candidate first, and
    HeadQ receives the refined-box geometry features appended to the trunk
    features.
    """

    GEOM_DIM = 6   # box_geom_feats: z, w, l, h, sin(yaw), cos(yaw)

    def __init__(self, feat_dim, hidden=MAX_HIDDEN, head_hidden=64,
                 consume_refined_geom=True, clamp='default'):
        super().__init__()
        if not 0 < hidden <= MAX_HIDDEN:
            raise ValueError('trunk hidden must be in (0, %d]' % MAX_HIDDEN)
        self.consume_refined_geom = bool(consume_refined_geom)
        self.clamp = clamp
        q_in = hidden + (self.GEOM_DIM if self.consume_refined_geom else 0)
        self.trunk = nn.Sequential(
            nn.Linear(feat_dim, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden), nn.ReLU(inplace=True))
        self.head_q = HeadQ(q_in, head_hidden)
        self.head_g = HeadG(hidden, head_hidden)

    def forward(self, feat, cand_boxes):
        """Args: feat [N, feat_dim], cand_boxes [N, 7+] (detached).

        Returns:
            (q [N] in [0,1], refined [N, 7] refined boxes)
        """
        from me_rssm.dpx.targets import (box_geom_feats,
                                         decode_canonical_residual)
        h = self.trunk(feat)
        residual = self.head_g(h)
        clamp = None
        if self.clamp == 'default':
            from me_rssm.dpx.targets import DEFAULT_CLAMP
            clamp = DEFAULT_CLAMP
        elif self.clamp is not None:
            clamp = self.clamp
        refined = decode_canonical_residual(cand_boxes, residual,
                                            clamp=clamp)
        if self.consume_refined_geom:
            q = self.head_q(torch.cat(
                [h, box_geom_feats(refined)], dim=-1))
        else:
            q = self.head_q(h)
        return q, refined


def assert_no_gate(module):
    """Structural check: no gate parameter or submodule anywhere.

    Prereg ``excluded_inputs``: the SGCB gate is banned from DPx; this guards
    against a silent SGCB-style gate resurgence in any future edit.
    """
    offenders = [name for name, _ in module.named_parameters()
                 if 'gate' in name.lower()]
    offenders += [name for name, _ in module.named_modules()
                  if 'gate' in name.lower()]
    if offenders:
        raise AssertionError('gate parameters found in DPx: %s' % offenders)
    return True
