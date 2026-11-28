"""State-Guided Contextual Box (SGCB) refinement head.

A drop-in wrapper around ``Anchor3DHead``: the parent produces the usual
``(cls_score, bbox_pred, dir_cls_preds)`` and the SGCB refiner rewrites
``bbox_pred`` only. The refinement is a *bounded, per-anchor residual on the
decoded physical boxes*, so at initialisation (zero last layer of the delta
head + gate bias -4) the head is bit-identical (eps level) to
``Anchor3DHead`` and the pretrained ``Anchor3DHead`` weights hot-start
unchanged.

Per-anchor granularity
----------------------
Every anchor gets its OWN context readout and its OWN
``(delta, logvar, gate)``. The sampling stays memory-bounded through one
structural fact of ``Anchor3DRangeGenerator``: the 8 anchors per grid
location are 4 sizes x 2 rotations, and the 9 BEV keypoint offsets of a
footprint (centre, 4 corners, 4 edge midpoints) depend only on the anchor's
own (size, rot) -- so the whole grid has exactly 8 constant offset patterns.
A keypoint position is ``decoded centre (per anchor) + constant pattern
offset (per mode)``; the mode id of each anchor is recovered by matching its
(w, l, h, rot) against the generator's sizes x rotations table (layout
agnostic).

Gradient discipline
-------------------
* Sampling (grid_sample of level_feat / h / z / radar_occ) is a pure feature
  readout under ``torch.no_grad()``: no gradient flows into the box
  positions or the source maps from the readout. SGCB parameter gradients
  flow only through ``pooled context -> MLP -> delta/logvar/gate``.
* The main head's gradients flow only through the refinement chain
  ``decode -> + gate*delta -> encode`` (identical to the previous revision).
* The per-anchor pipeline is executed in chunks (``sample_chunk_anchors``,
  default 8192 anchors) wrapped in ``torch.utils.checkpoint(...,
  use_reentrant=False)``: the forward keeps only the chunk outputs and the
  backward recomputes chunk-local sampling + MLP. ``use_reentrant=False`` is
  required because chunks share input tensors; the reentrant implementation
  double-frees shared buffers.

Layout conventions (verified against the snapshot):
* The head input / level features are ``[C, y, x]`` (rows span
  ``anchor_generator.ranges[0][1:5:2]`` y-range, columns span the x-range) —
  the ``Anchor3DRangeGenerator`` maps x-centres over feature columns and
  y-centres over rows.
* The published h/z states keep the fusion input layout ``[C, x, y]``
  (bev_feats after RCFusion is permuted to ``shape[2] == bev_h_`` = x-extent
  before temporal fusion), so h/z sampling swaps the grid axes.
"""

import math
import os
from functools import partial

import torch
import torch.nn.functional as F
from mmcv.runner import force_fp32
from mmcv.utils import print_log
from torch import nn as nn
from torch.utils import checkpoint as cp

from mmdet3d.models.builder import HEADS
from mmdet3d.models.dense_heads.anchor3d_head import Anchor3DHead

from me_rssm.cbm.cbm_memory import CandidateBeliefMemory
from .existence import ExistenceHead
from .quality import (DenseQualityHead, StateQualityResidual,
                      boundary_ranking_loss, metric_quality_targets,
                      select_basq_candidates, select_quality_candidates,
                      select_scqr_candidates, semantic_hierarchy_focal_loss,
                      soft_quality_focal_loss, topk_membership_loss)

LOGVAR_MIN, LOGVAR_MAX = -6.0, 4.0

# 9 BEV keypoints in the box frame, as multipliers of the half extents:
# centre, 4 corners (+-w/2, +-l/2), 4 edge midpoints (+-w/2, 0), (0, +-l/2).
_KEYPOINT_LOCAL_UNITS = (
    (0.0, 0.0),
    (1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0),
    (1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0),
)


class SGCBRefiner(nn.Module):
    """Bounded, gate-controlled per-anchor residual refinement of 3D boxes.

    Args:
        in_channels_level (int): Channels of the per-level feature map fed to
            the head (the head's ``in_channels``).
        ctx_channels (int): Channels of each published RSSM state (h and z).
            Must match the temporal fusion's ``out_channels``/``latent_dim``
            (both 256 in the LACA+SGCB config).
        hidden_dims (int): Hidden width of the shared MLP trunk.
        box_code_size (int): Box code size (7 for ``DeltaXYZWLHRBBoxCoder``).
        max_delta_trans (float): Bound (metres) for the translation deltas
            (dims 0-2 of the decoded box).
        max_delta_size (float): Bound (metres) for the size deltas (dims 3-5).
        max_delta_yaw (float): Bound (radians) for the yaw delta (dim 6).
        detach_ctx (bool): Detach h/z/radar_occ before sampling (sampling is
            no-grad regardless; this also detaches the stored references).
        min_refined_size (float): Numerical guard: clamp refined box sizes to
            at least this value before ``bbox_coder.encode`` (which takes
            ``log(size)``). Inactive unless a decoded size collapses below
            the guard (anchor sizes here are >= 0.6 m).
        sample_chunk_anchors (int): Chunk width (in anchors) for the
            no-grad sampling + checkpointed MLP pipeline. Bounds the peak
            transient; 8192 anchors ~ 150 MiB per source per chunk at the
            official 248x216x8 grid.
        canvas_ctx_channels (int): Channels of the optional canvas context
            map (``canvas_ctx`` key of ``set_sgcb_ctx``, published by
            CanvasDynamicsRSSMFusion as h_c^post.detach()). 0 (default)
            keeps the trunk input exactly the pre-canvas v1 layout; with
            the key absent the canvas columns of the trunk input are zero,
            so they contribute exactly zero regardless of the learned
            weights (prereg M5: key absent -> bit-identical behaviour).
        cbm_ctx_channels (int): Width of the optional CBM context columns
            (the CandidateBeliefMemory card projection, me_rssm/cbm).
            0 (default) keeps the trunk input exactly the pre-CBM v1
            layout; with no CBM payload the cbm columns of the trunk input
            are zero, so they contribute exactly zero regardless of the
            learned weights (identity clause, same as canvas above).
        keypoints (str): ``'center_4corners_4mids'`` (default, frozen v1)
            or ``'decoded_4corners_4mids'`` (v2 port, §230): the 8
            non-centre keypoint offsets come from the decoded footprint
            (clamped to the anchor +-max_delta_size / +-max_delta_yaw)
            instead of the anchor constant mode table.
    """

    def __init__(self,
                 in_channels_level,
                 ctx_channels=256,
                 hidden_dims=256,
                 box_code_size=7,
                 max_delta_trans=2.0,
                 max_delta_size=1.0,
                 max_delta_yaw=0.5,
                 detach_ctx=True,
                 min_refined_size=0.1,
                 sample_chunk_anchors=8192,
                 canvas_ctx_channels=0,
                 cbm_ctx_channels=0,
                 sample_norecompute=False,
                 keypoints='center_4corners_4mids',
                 fused_sampling=False):
        super().__init__()
        self.in_channels_level = in_channels_level
        self.ctx_channels = ctx_channels
        self.hidden_dims = hidden_dims
        self.box_code_size = box_code_size
        self.max_delta_trans = float(max_delta_trans)
        self.max_delta_size = float(max_delta_size)
        self.max_delta_yaw = float(max_delta_yaw)
        self.detach_ctx = bool(detach_ctx)
        self.min_refined_size = float(min_refined_size)
        self.sample_chunk_anchors = int(sample_chunk_anchors)
        self.canvas_ctx_channels = int(canvas_ctx_channels)
        self.cbm_ctx_channels = int(cbm_ctx_channels)
        # Keypoint placement (§230 decoded-kp isolation arm, ported from the
        # v2 snapshot me_rssm/sgcb/sgcb_head.py). 'center_4corners_4mids'
        # (default) is the frozen v1 behaviour: decoded centre + per-mode
        # CONSTANT anchor-size/rot offsets. 'decoded_4corners_4mids' uses
        # the decoded (w, l, yaw) -- clamped to anchor +-max_delta_size /
        # +-max_delta_yaw -- for the 8 non-centre keypoint offsets. Only
        # this is ported: NOT the v2 cand channel / decoupled residual /
        # distill_init / gate_bias change. Default value and default code
        # path are untouched (config without the key stays bit-identical).
        if keypoints not in ('center_4corners_4mids',
                             'decoded_4corners_4mids'):
            raise ValueError(
                f"keypoints must be 'center_4corners_4mids' or "
                f"'decoded_4corners_4mids', got {keypoints!r}")
        self.keypoints = keypoints
        self.register_buffer(
            '_kpt_units',
            torch.tensor(_KEYPOINT_LOCAL_UNITS),   # (9, 2) local unit offsets
            persistent=False)
        # Split the chunk into no-grad sampling (run once, outputs kept)
        # + checkpointed MLP: kills the checkpoint backward's wasteful
        # recompute of the gradient-free grid_sample pass. Values are
        # bit-identical to the fused path (deterministic ops, no BN);
        # costs ~25 MB per 4096-anchor chunk of retained sampled context.
        # Default False keeps every frozen prereg's behaviour untouched.
        self.sample_norecompute = bool(sample_norecompute)
        self.fused_sampling = bool(fused_sampling)

        # level_feat + h + z + radar occupancy scalar (+ optional canvas
        # context + optional CBM card projection), per anchor
        in_dim = (in_channels_level + 2 * ctx_channels + 1
                  + self.canvas_ctx_channels + self.cbm_ctx_channels)
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, hidden_dims),
            nn.GELU(),
            nn.Linear(hidden_dims, hidden_dims),
            nn.GELU(),
        )
        self.delta_head = nn.Linear(hidden_dims, box_code_size)
        self.logvar_head = nn.Linear(hidden_dims, box_code_size)
        self.gate_head = nn.Linear(hidden_dims, 1)
        self._init_refiner_heads()

    def _init_refiner_heads(self):
        """Identity-at-init: zero delta head; gate ~= 0.018 (bias -4)."""
        nn.init.zeros_(self.delta_head.weight)
        nn.init.zeros_(self.delta_head.bias)
        nn.init.normal_(self.logvar_head.weight, std=0.01)
        nn.init.zeros_(self.logvar_head.bias)
        nn.init.normal_(self.gate_head.weight, std=0.01)
        nn.init.constant_(self.gate_head.bias, -4.0)

    def init_weights(self):
        """Re-apply the exact refiner init after any outer init pass."""
        self._init_refiner_heads()

    # ------------------------------------------------------------------
    # anchor geometry: 8 constant keypoint-offset modes
    # ------------------------------------------------------------------
    @staticmethod
    def _mode_table(head):
        """(M, 4) table of per-mode (w, l, h, rot) anchor geometry."""
        gen = head.anchor_generator
        sizes = torch.tensor(gen.sizes, dtype=torch.float32).reshape(-1, 3)
        rots = torch.tensor(gen.rotations, dtype=torch.float32).reshape(-1)
        rows = []
        for s in sizes:
            for r in rots:
                rows.append(torch.stack([s[0], s[1], s[2], r]))
        return torch.stack(rows, dim=0)              # (S*R, 4)

    def _mode_ids(self, head, anchors, device):
        """Mode id of every anchor by exact (w, l, h, rot) matching."""
        table = self._mode_table(head).to(device)          # (M, 4)
        geo = anchors[:, 3:7]                              # (N, 4)
        dist = (geo.unsqueeze(1) - table.unsqueeze(0)).abs().sum(-1)
        ids = dist.argmin(dim=1)
        assert bool((dist.gather(1, ids[:, None]).squeeze(1) < 1e-3).all()), \
            'anchor geometry does not match the sizes x rotations table'
        return ids

    def _mode_offsets_norm(self, head, device):
        """(M, 9, 2) normalised BEV keypoint offsets per (size, rot) mode.

        Local half-extent offsets are rotated by the mode's anchor rotation
        and divided by the world extent (axis-aligned normalisation keeps
        them constant across the grid).
        """
        gen = head.anchor_generator
        sizes = torch.tensor(gen.sizes, dtype=torch.float32).reshape(-1, 3)
        rots = torch.tensor(gen.rotations, dtype=torch.float32).reshape(-1)
        pc = head.anchor_generator.ranges[0]
        extent = torch.tensor([pc[3] - pc[0], pc[4] - pc[1]],
                              dtype=torch.float32)
        rows = []
        for s in sizes:
            for r in rots:
                hw, hl = s[0] * 0.5, s[1] * 0.5
                local = torch.tensor(_KEYPOINT_LOCAL_UNITS) \
                    * torch.tensor([hw, hl])               # (9, 2)
                cos, sin = torch.cos(r), torch.sin(r)
                wx = local[:, 0] * cos - local[:, 1] * sin
                wy = local[:, 0] * sin + local[:, 1] * cos
                rows.append(torch.stack([wx, wy], dim=-1))
        offsets = torch.stack(rows, dim=0)                 # (M, 9, 2) metres
        return (offsets / extent).to(device)               # (M, 9, 2) norm

    def _anchor_context(self, head, featmap_size, device):
        """Cached (anchors, mode_ids, offsets_norm) for one feature grid."""
        cache = getattr(head, '_sgcb_anchor_cache', None)
        if cache is not None and cache[0] == featmap_size \
                and cache[1].device == device:
            return cache[1], cache[2], cache[3]
        anchors = head.anchor_generator.grid_anchors(
            [featmap_size], device=device)[0]
        anchors = anchors.reshape(-1, anchors.size(-1))    # (N, 7)
        mode_ids = self._mode_ids(head, anchors, device)
        offsets_norm = self._mode_offsets_norm(head, device)
        head._sgcb_anchor_cache = (featmap_size, anchors, mode_ids,
                                   offsets_norm)
        return anchors, mode_ids, offsets_norm

    # ------------------------------------------------------------------
    # per-anchor chunk: no-grad sampling -> checkpointed MLP
    # ------------------------------------------------------------------
    def _anchor_chunk(self, level_feat, h, z, radar_occ, canvas, pos,
                      offsets_norm, mode_ids, kpt_params=None, extent=None,
                      cbm=None, cbm_proj=None, start=0, end=None,
                      fused_source=None):
        """One chunk of the per-anchor pipeline.

        Sampling runs under ``torch.no_grad()`` (pure feature readout); the
        MLP/heads are differentiable w.r.t. their parameters only. Grids are
        built per chunk from the persistent per-anchor centres + the mode
        offset table, so no full-grid tensor is ever materialised. Called
        normally at eval and through ``cp.checkpoint`` at train time.

        ``canvas`` is the optional canvas_ctx map (``[C, x, y]`` layout like
        the published h/z, pooled with the swapped grid); ``None`` (or
        ``canvas_ctx_channels == 0``) keeps the trunk input exactly the
        pre-canvas v1 layout — with the channels configured but the key
        absent the canvas columns are zero, contributing exactly zero.

        ``cbm`` is the optional sparse CBM consumption payload
        ``(flat_idx, cards)`` from ``CandidateBeliefMemory.step_and_gather``
        (flat anchor indices into ``B*N`` and detached card rows); the
        chunk scatters the cards of its anchor range into a dense (B, chunk,
        card_dim) block and projects them through ``cbm_proj`` (the
        memory's trainable ``ctx_proj``, zero-initialised). The projection
        and its cat run OUTSIDE the no_grad block: they are the only
        gradient-carrying stage of the CBM path. ``None`` (or
        ``cbm_ctx_channels == 0``) keeps the cbm columns exactly zero.
        """
        x = self._anchor_sample_chunk(
            level_feat, h, z, radar_occ, canvas, pos, offsets_norm,
            mode_ids, kpt_params, extent, start, end, fused_source)
        return self._anchor_mlp_chunk(x, cbm, cbm_proj, start, end,
                                      pos.size(1))

    def _anchor_sample_chunk(self, level_feat, h, z, radar_occ, canvas,
                             pos, offsets_norm, mode_ids, kpt_params=None,
                             extent=None, start=0, end=None,
                             fused_source=None):
        """No-grad keypoint sampling for one chunk (pure feature readout).

        Split out of ``_anchor_chunk`` for ``sample_norecompute=True``:
        the sampling is deterministic and gradient-free, so recomputing it
        inside the checkpoint backward is pure waste; running it once and
        keeping the sampled context (~25 MB per 4096-anchor chunk) lets
        the checkpoint cover only the MLP. Values are bit-identical to
        the fused path (same ops, no RNG, no BN).
        """
        B = level_feat.size(0)
        with torch.no_grad():
            if kpt_params is not None:
                # decoded footprint (v2 port, §230): per-anchor
                # (half_w, half_l, cos, sin); offsets from the decoded
                # size/yaw instead of the anchor constant mode table.
                prm = kpt_params[:, start:end]             # (B, c, 4)
                local = self._kpt_units * prm[..., :2].unsqueeze(-2)
                cos, sin = prm[..., 2:3], prm[..., 3:4]
                wx = local[..., 0] * cos - local[..., 1] * sin
                wy = local[..., 0] * sin + local[..., 1] * cos
                off = torch.stack([wx, wy], dim=-1) / extent  # (B, c, 9, 2)
                kpt = pos[:, start:end].unsqueeze(-2) + off
            else:
                off = offsets_norm[mode_ids[start:end]]    # (c, 9, 2)
                kpt = pos[:, start:end].unsqueeze(-2) \
                    + off.unsqueeze(0)                     # (B, c, 9, 2)
            # [y, x] maps (level_feat, radar_occ): grid = (x, y);
            # [x, y] maps (published h/z / canvas_ctx): grid = (y, x).
            gy = torch.stack(
                [2.0 * kpt[..., 0] - 1.0, 2.0 * kpt[..., 1] - 1.0], dim=-1)
            gxy = gy.flip(-1)                              # chunk-sized copy
            gc = gy[..., 0:1, :]                           # (B, c, 1, 2)

            if fused_source is not None:
                grid = torch.cat([gy, gc], dim=-2).reshape(B, -1, 1, 2)
                sampled = F.grid_sample(
                    fused_source, grid, mode='bilinear',
                    padding_mode='zeros', align_corners=False)
                sampled = sampled.reshape(
                    B, fused_source.size(1), end - start, 10)
                channel = 0
                c_level = level_feat.size(1)
                c_h = h.size(1)
                c_z = z.size(1)
                feat_level = sampled[
                    :, channel:channel + c_level, :, :9].mean(
                        dim=-1).permute(0, 2, 1)
                channel += c_level
                feat_h = sampled[
                    :, channel:channel + c_h, :, :9].mean(
                        dim=-1).permute(0, 2, 1)
                channel += c_h
                feat_z = sampled[
                    :, channel:channel + c_z, :, :9].mean(
                        dim=-1).permute(0, 2, 1)
                channel += c_z
                occ = sampled[:, channel:channel + 1, :, 9].permute(0, 2, 1)
                ctx_feats = [feat_level, feat_h, feat_z, occ]
                if self.canvas_ctx_channels > 0:
                    if canvas is not None:
                        c_canvas = canvas.size(1)
                        ctx_feats.append(sampled[
                            :, channel + 1:channel + 1 + c_canvas, :, :9
                        ].mean(dim=-1).permute(0, 2, 1))
                    else:
                        ctx_feats.append(feat_level.new_zeros(
                            feat_level.size(0), feat_level.size(1),
                            self.canvas_ctx_channels))
                x = torch.cat(ctx_feats, dim=-1)
            else:
                def pool(feat, grid):
                    n_kpts = grid.size(-2)
                    out = F.grid_sample(
                        feat, grid.reshape(grid.size(0), -1, 1, 2),
                        mode='bilinear', padding_mode='zeros',
                        align_corners=False)
                    out = out.reshape(out.size(0), out.size(1), -1, n_kpts)
                    return out.mean(dim=-1).permute(0, 2, 1)

                feat_level = pool(level_feat, gy)
                feat_h = pool(h, gxy)
                feat_z = pool(z, gxy)
                occ = F.grid_sample(
                    radar_occ, gc, mode='bilinear', padding_mode='zeros',
                    align_corners=False).reshape(B, -1, 1)
                ctx_feats = [feat_level, feat_h, feat_z, occ]
                if self.canvas_ctx_channels > 0:
                    if canvas is not None:
                        ctx_feats.append(pool(canvas, gxy))
                    else:
                        ctx_feats.append(feat_level.new_zeros(
                            feat_level.size(0), feat_level.size(1),
                            self.canvas_ctx_channels))
                x = torch.cat(ctx_feats, dim=-1)
        return x

    def _anchor_mlp_chunk(self, x, cbm, cbm_proj, start, end, n_loc):
        """CBM card columns + trunk/heads for one chunk (checkpointed).

        ``x`` is the sampled context from ``_anchor_sample_chunk``. The
        CBM scatter runs OUTSIDE ``no_grad`` on purpose: the value copy
        must carry the autograd edge from the cards (whose emb columns
        come from the trainable ``emb_proj``) into the rows; a no_grad
        scatter would sever the emb_proj chain entirely. The index
        tensors are plain longs (no graph).
        """
        B, c = x.size(0), x.size(1)
        # CBM card columns (me_rssm/cbm): scatter this chunk's matched
        # cards, project through the memory's trainable ctx_proj. With no
        # payload the columns are exactly zero (identity clause, mirrors
        # canvas).
        if self.cbm_ctx_channels > 0:
            N = n_loc
            if cbm is not None and cbm_proj is not None:
                flat_idx, cards = cbm
                b_ids = torch.div(flat_idx, N, rounding_mode='floor')
                a_ids = flat_idx - b_ids * N
                m = (a_ids >= start) & (a_ids < end)
                rows = cards.new_zeros(B, end - start, cards.size(-1))
                rows[b_ids[m], a_ids[m] - start] = cards[m]
                proj = cbm_proj(rows)                  # (B, c, cbm channels)
            else:
                proj = x.new_zeros(B, end - start,
                                   self.cbm_ctx_channels)
            x = torch.cat([x, proj], dim=-1)
        hidden = self.trunk(x)                             # (B, c, hidden)
        bounds = hidden.new_tensor([
            self.max_delta_trans, self.max_delta_trans, self.max_delta_trans,
            self.max_delta_size, self.max_delta_size, self.max_delta_size,
            self.max_delta_yaw,
        ])
        delta = torch.tanh(self.delta_head(hidden)) * bounds
        logvar = self.logvar_head(hidden).clamp(LOGVAR_MIN, LOGVAR_MAX)
        gate = torch.sigmoid(self.gate_head(hidden))       # (B, c, 1)
        return delta, logvar, gate

    # ------------------------------------------------------------------
    # forward
    # ------------------------------------------------------------------
    def forward(self, head, level_feat, level_index, bbox_pred, cbm=None):
        """Refine one level's ``bbox_pred`` anchor-by-anchor.

        Args:
            head (SGCBAnchor3DHead): Owning head (anchor generator, bbox
                coder, published context, aux storage).
            level_feat (torch.Tensor): ``(B, C, H, W)`` single-level BEV
                feature (the map the parent convs consumed), ``[y, x]``.
            level_index (int): Feature level index.
            bbox_pred (torch.Tensor): ``(B, num_anchors*7, H, W)`` parent
                regression output in code space.
            cbm (tuple | None): Optional sparse CBM consumption payload
                ``(flat_idx, cards)`` computed by the head BEFORE this
                call (me_rssm/cbm); ``None`` keeps the cbm trunk columns
                exactly zero (identity clause).

        Returns:
            torch.Tensor: Refined ``bbox_pred``, same shape/layout.
        """
        B, C, H, W = level_feat.shape
        device = level_feat.device
        featmap_size = (H, W)

        anchors, mode_ids, offsets_norm = self._anchor_context(
            head, featmap_size, device)
        n_loc = anchors.size(0)                            # N = H*W*8

        flat = bbox_pred.permute(0, 2, 3, 1).reshape(
            B, n_loc, self.box_code_size)                  # (B, N, 7)
        # Differentiable decode into physical box space.
        decoded = head.bbox_coder.decode(anchors, flat)     # (B, N, 7)

        ctx = head.sgcb_ctx
        if ctx is None:
            raise RuntimeError(
                'SGCBAnchor3DHead.use_sgcb=True but set_sgcb_ctx() was never '
                'called for this frame; the detector must publish the '
                'aligned RSSM states before the head forward.')
        h, z, radar_occ = ctx['h'], ctx['z'], ctx['radar_occ']
        # Optional canvas context (CanvasDynamicsRSSMFusion h_c^post). The
        # key is absent for every non-canvas config -> canvas stays None and
        # the pipeline is bit-identical to the pre-canvas head.
        canvas = ctx.get('canvas_ctx', None)
        if self.canvas_ctx_channels == 0:
            canvas = None
        if self.detach_ctx:
            h = h.detach()
            z = z.detach()
            radar_occ = radar_occ.detach()
            if canvas is not None:
                canvas = canvas.detach()

        # Keypoint positions: decoded centre (per anchor) + constant pattern
        # offset (per size/rot mode). Pure readout: no autograd anywhere in
        # the sampling grid, so the main regression is never touched by it.
        # Only the per-anchor centres are kept persistent; the full-grid
        # tensors are built (and freed) per chunk inside _anchor_chunk.
        # v2 port (§230): 'decoded_4corners_4mids' derives the 8
        # non-centre offsets from the decoded (w, l, yaw) -- clamped to
        # anchor +-max_delta_size / +-max_delta_yaw so an early-training
        # garbage box cannot place keypoints wildly off the anchor
        # footprint -- instead of the anchor constant mode table.
        with torch.no_grad():
            pc = head.anchor_generator.ranges[0]
            u = (decoded[..., 0].detach() - pc[0]) / (pc[3] - pc[0])
            v = (decoded[..., 1].detach() - pc[1]) / (pc[4] - pc[1])
            pos = torch.stack([u, v], dim=-1)              # (B, N, 2) in [0,1]
            extent = None
            kpt_params = None
            if self.keypoints == 'decoded_4corners_4mids':
                extent = torch.tensor(
                    [pc[3] - pc[0], pc[4] - pc[1]], device=device)
                a_w, a_l, a_rot = anchors[:, 3], anchors[:, 4], anchors[:, 6]
                ms, my = self.max_delta_size, self.max_delta_yaw
                eff_w = (decoded[..., 3].detach() - a_w).clamp(-ms, ms) + a_w
                eff_l = (decoded[..., 4].detach() - a_l).clamp(-ms, ms) + a_l
                eff_yaw = \
                    (decoded[..., 6].detach() - a_rot).clamp(-my, my) + a_rot
                kpt_params = torch.stack([
                    eff_w * 0.5, eff_l * 0.5,
                    torch.cos(eff_yaw), torch.sin(eff_yaw)], dim=-1)

        # Per-anchor context -> delta/logvar/gate, chunked. Training wraps
        # each chunk in a non-reentrant checkpoint so only the chunk outputs
        # stay alive (the sampling is recomputed in backward).
        cbm_proj = None
        if self.cbm_ctx_channels > 0 and cbm is not None:
            memory = getattr(head, 'cbm_memory', None)
            if memory is None:
                raise RuntimeError(
                    'cbm payload provided but the owning head has no '
                    'cbm_memory; the head must be built with cbm=dict(...)')
            cbm_proj = memory.project_ctx
        fused_source = None
        if self.fused_sampling:
            sources = [level_feat, h.transpose(-1, -2),
                       z.transpose(-1, -2), radar_occ]
            if canvas is not None:
                sources.append(canvas.transpose(-1, -2))
            fused_source = torch.cat(sources, dim=1)
        deltas, logvars, gates = [], [], []
        chunk = max(1, self.sample_chunk_anchors)
        for start in range(0, n_loc, chunk):
            end = min(start + chunk, n_loc)
            if (self.training and torch.is_grad_enabled()
                    and self.sample_norecompute):
                # Sampling once (kept, ~25 MB/chunk); checkpoint covers
                # only the MLP — no gradient-free recompute in backward.
                with torch.no_grad():
                    x_ctx = self._anchor_sample_chunk(
                        level_feat, h, z, radar_occ, canvas, pos,
                        offsets_norm, mode_ids, kpt_params, extent,
                        start, end, fused_source)
                work = partial(self._anchor_mlp_chunk, cbm=cbm,
                               cbm_proj=cbm_proj, start=start, end=end,
                               n_loc=n_loc)
                d, lv, g = cp.checkpoint(work, x_ctx, use_reentrant=False)
            else:
                work = partial(self._anchor_chunk, cbm=cbm,
                               cbm_proj=cbm_proj, start=start, end=end,
                               fused_source=fused_source)
                if self.training and torch.is_grad_enabled():
                    d, lv, g = cp.checkpoint(
                        work, level_feat, h, z, radar_occ, canvas, pos,
                        offsets_norm, mode_ids, kpt_params, extent,
                        use_reentrant=False)
                else:
                    d, lv, g = work(level_feat, h, z, radar_occ, canvas,
                                    pos, offsets_norm, mode_ids,
                                    kpt_params, extent,
                                    fused_source=fused_source)
            deltas.append(d)
            logvars.append(lv)
            gates.append(g)
        delta = torch.cat(deltas, dim=1)                   # (B, N, 7)
        logvar = torch.cat(logvars, dim=1)                 # (B, N, 7)
        gate = torch.cat(gates, dim=1)                     # (B, N, 1)

        # Bounded physical residual, gated per anchor.
        refined = decoded + gate * delta
        if refined[..., 3:6].min() < self.min_refined_size:
            refined = torch.cat([
                refined[..., :3],
                refined[..., 3:6].clamp(min=self.min_refined_size),
                refined[..., 6:],
            ], dim=-1)
        new_flat = head.bbox_coder.encode(anchors, refined)  # (B, N, 7)

        new_bbox_pred = new_flat.reshape(B, H, W, -1).permute(
            0, 3, 1, 2).contiguous()

        # Live aux for the loss, aligned with the (B*N) pos-index layout
        # used by loss_single. Genuinely per-anchor now.
        head._sgcb_aux[level_index] = dict(
            logvar=logvar.reshape(B * n_loc, self.box_code_size),
            gate=gate.reshape(B * n_loc, 1),
        )
        return new_bbox_pred


@HEADS.register_module()
class SGCBAnchor3DHead(Anchor3DHead):
    """Anchor3DHead + state-guided contextual per-anchor box refinement.

    Args:
        sgcb (dict | None): Refiner settings; see :class:`SGCBRefiner`.
            ``keypoints`` supports ``'center_4corners_4mids'`` (frozen v1
            default) and ``'decoded_4corners_4mids'`` (v2 port, §230).
            All other head args are inherited unchanged from
            :class:`Anchor3DHead`.
        canvas_ctx_channels (int): Channels of the optional canvas context
            (``canvas_ctx`` published by CanvasDynamicsRSSMFusion).
            Default 0 keeps the v1 trunk input layout exactly; the trunk
            widens only when this is > 0 (prereg M5: 769 -> 897 with 128).
        cbm (dict | None): Optional CandidateBeliefMemory settings
            (me_rssm/cbm). ``None`` (default and the behaviour of every
            existing config) keeps the head exactly the pre-CBM SGCB-v1
            head; with a dict the head owns a memory, runs one memory
            update per head forward on the decoded candidates, and injects
            the projected belief cards into the refiner trunk. The CBM
            projections are zero-initialised, so a CBM-enabled head is
            bit-identical to the v1 head at init.
        quality (dict | None): Optional SGCB-Q class-conditioned quality
            residual. It never changes box geometry and is incompatible
            with ``existence`` because both would write class scores.
        state_quality (dict | None): Opt-in SCQR-E posterior-state adapter.
            Requires quality, forbids existence, and keeps the base quality
            head state-free. State inputs are detached unless the explicit
            future ``train_rssm`` flag is enabled.
        quality_mode (str): ``qoff``, ``qonly``, ``zero``, ``shift`` or
            ``real``. It affects inference only; training always computes
            both decoupled quality losses when SCQR-E is enabled.
    """

    def __init__(self, sgcb=None, canvas_ctx_channels=0, cbm=None,
                 existence=None, quality=None, hierarchy=None, safe_band=None,
                 *args, state_quality=None, quality_mode=None, **kwargs):
        self.hierarchy_cfg = dict(hierarchy or {})
        self.use_hierarchy = hierarchy is not None and bool(
            self.hierarchy_cfg.get('enabled', True))
        hierarchy_groups = self.hierarchy_cfg.get('groups', [[0, 1], [2, 3]])
        self._num_hierarchy_groups = len(hierarchy_groups)
        self.safe_band_cfg = dict(safe_band or {})
        self.state_quality_cfg = dict(state_quality or {})
        self.use_state_quality = state_quality is not None and bool(
            self.state_quality_cfg.get('enabled', True))
        super().__init__(*args, **kwargs)
        sgcb = dict(sgcb or {})
        keypoints = sgcb.get('keypoints', 'center_4corners_4mids')
        if keypoints not in ('center_4corners_4mids',
                             'decoded_4corners_4mids'):
            raise ValueError(
                "sgcb.keypoints must be 'center_4corners_4mids' or "
                f"'decoded_4corners_4mids', got {keypoints!r}")
        self.use_sgcb = True
        self.sgcb_cfg = sgcb
        self.canvas_ctx_channels = int(canvas_ctx_channels)
        # ---- CandidateBeliefMemory integration (me_rssm/cbm) ----------
        self.use_cbm = cbm is not None
        self._cbm_active = self.use_cbm
        self._cbm_sparse = None
        if self.use_cbm:
            cbm_cfg = dict(cbm)
            self.cbm_memory = CandidateBeliefMemory(
                k_slots=cbm_cfg.get('k_slots', 256),
                ctx_channels=sgcb.get('ctx_channels', 256),
                emb_dim=cbm_cfg.get('emb_dim', 128),
                score_tau=cbm_cfg.get('score_tau', 0.3),
                match_dist=cbm_cfg.get('match_dist', 1.5),
                sigma_obs=cbm_cfg.get('sigma_obs', 0.3),
                pc_range=self.anchor_generator.ranges[0])
            # History-frame probe schedule (see R4Det
            # _cbm_observe_history_frame): 'last' = only frame N-2 (frozen
            # v1 default; memory lifetime = one predict->correct step into
            # the scoring frame), 'all' = every history frame.
            self.cbm_probe_frames = str(cbm_cfg.get('probe_frames', 'last'))
            if self.cbm_probe_frames not in ('last', 'all'):
                raise ValueError(
                    "cbm.probe_frames must be 'last' or 'all', got "
                    f"{self.cbm_probe_frames!r}")
            cbm_ctx_channels = self.cbm_memory.emb_dim
        else:
            self.cbm_memory = None
            cbm_ctx_channels = 0
        # ---- class-agnostic existence residual (one-point, zero-init) ----
        self.use_existence = existence is not None and bool(
            dict(existence or {}).get('enabled', True))
        self.existence_cfg = dict(existence or {})
        self.existence = None
        self._existence_logits = []
        self._existence_loss_level = 0
        self._existence_losses = []
        if self.use_existence:
            ex = self.existence_cfg
            self.existence = ExistenceHead(
                in_channels=self.in_channels,
                ctx_channels=int(ex.get('ctx_channels', sgcb.get('ctx_channels', 256))),
                hidden_dims=int(ex.get('hidden_dims', 128)),
                use_hz=bool(ex.get('use_hz', True)),
                use_current_hz=bool(ex.get('use_current_hz', True)),
                use_radar=bool(ex.get('use_radar', True)),
                detach_cls=bool(ex.get('detach_cls', True)),
                loss_weight=float(ex.get('loss_weight', 0.1)),
                focal_alpha=float(ex.get('focal_alpha', 0.25)),
                focal_gamma=float(ex.get('focal_gamma', 2.0)),
                hard_neg_beta=float(ex.get('hard_neg_beta', 2.0)),
                hard_neg_thr=float(ex.get('hard_neg_thr', 0.1)),
                num_classes=self.num_classes,
                num_anchors=self.num_anchors,
            )
        self.use_quality = quality is not None and bool(
            dict(quality or {}).get('enabled', True))
        if self.use_quality and self.use_existence:
            raise ValueError('SGCB-Q and ExistenceHead cannot be enabled together')
        if self.use_state_quality and not self.use_quality:
            raise ValueError('SCQR-E state quality requires quality.enabled=True')
        if self.use_state_quality and self.use_existence:
            raise ValueError('SCQR-E state quality requires existence disabled')
        if quality_mode is not None and not self.use_quality:
            raise ValueError('quality_mode requires the quality head')
        self.quality_mode = str(
            quality_mode if quality_mode is not None
            else ('real' if self.use_state_quality else 'qonly'))
        if self.quality_mode not in ('qoff', 'qonly', 'zero', 'shift', 'real'):
            raise ValueError(f'unknown quality_mode {self.quality_mode!r}')
        self.quality_cfg = dict(quality or {})
        self.quality = None
        self.state_quality = None
        self._state_quality_loss_weight = 0.0
        self._state_quality_train_rssm = False
        self._quality_deltas = []
        self._state_quality_deltas = []
        self._state_quality_losses = []
        self._quality_cls_refs = ()
        self._quality_bbox_refs = ()
        self._quality_loss_level = 0
        self._quality_losses = []
        self._quality_metrics = []
        self._quality_gt_bboxes = None
        self._quality_gt_labels = None
        if self.use_quality:
            q = self.quality_cfg
            thresholds = [float(v) for v in q.get(
                'class_thresholds', [0.25, 0.25, 0.5, 0.5])]
            if len(thresholds) != self.num_classes:
                raise ValueError('SGCB-Q class_thresholds must match num_classes')
            self.register_buffer(
                '_quality_thresholds', torch.tensor(thresholds))
            self._quality_temperature = float(q.get('target_temperature', 0.05))
            self._quality_qfl_beta = float(q.get('qfl_beta', 2.0))
            self._quality_loss_weight = float(q.get('loss_weight', 0.25))
            self._quality_pool_per_class = int(q.get('pool_per_class', 256))
            self._quality_geometry_pool_size = int(q.get(
                'geometry_pool_size', 512))
            self._quality_iou_chunk_size = int(q.get('iou_chunk_size', 128))
            self._quality_candidate_mining = str(
                q.get('candidate_mining', 'legacy'))
            if self._quality_candidate_mining not in (
                    'legacy', 'deployment', 'scqr_e'):
                raise ValueError('unknown SGCB-Q candidate mining mode')
            if (self._quality_candidate_mining == 'scqr_e'
                    and not self.use_state_quality):
                raise ValueError(
                    'SCQR-E candidate mining requires state_quality.enabled=True')
            deployment = self._quality_candidate_mining == 'deployment'
            self._quality_use_uncertainty = bool(
                q.get('use_sgcb_uncertainty', False))
            self._quality_nms_pre = int(q.get('nms_pre', 1000))
            self._quality_boundary_lower_ratio = float(
                q.get('boundary_lower_ratio', 0.8))
            self._quality_boundary_upper_ratio = float(
                q.get('boundary_upper_ratio', 1.2))
            self._quality_tail_classes = tuple(
                int(v) for v in q.get('tail_classes', [0, 3]))
            self._quality_tail_per_class = int(q.get('tail_per_class', 64))
            self._quality_per_class_quota = int(q.get('per_class_quota', 64))
            self._quality_rank_weight = float(
                q.get('rank_weight', 0.2 if deployment else 0.0))
            self._quality_rank_margin = float(q.get('rank_margin', 1.0))
            self._quality_rank_negatives_per_class = int(
                q.get('rank_negatives_per_class', 64))
            self._quality_topk_weight = float(
                q.get('topk_weight', 0.05 if deployment else 0.0))
            self._quality_topk_ring_only = bool(
                q.get('topk_ring_only', True))
            if (self._quality_temperature <= 0 or self._quality_qfl_beta <= 0
                    or self._quality_loss_weight < 0
                    or self._quality_iou_chunk_size <= 0
                    or self._quality_nms_pre <= 0
                    or self._quality_boundary_lower_ratio < 0
                    or self._quality_boundary_upper_ratio < 1.0
                    or self._quality_tail_per_class < 0
                    or self._quality_per_class_quota < 0
                    or self._quality_rank_weight < 0
                    or self._quality_rank_margin < 0
                    or self._quality_rank_negatives_per_class <= 0
                    or self._quality_topk_weight < 0):
                raise ValueError('invalid SGCB-Q loss settings')
            if any(not 0 <= class_id < self.num_classes
                   for class_id in self._quality_tail_classes):
                raise ValueError('SGCB-Q tail class is out of range')
            class_mask = q.get('class_mask')
            if class_mask is not None:
                if (not isinstance(class_mask, (list, tuple))
                        or len(class_mask) != self.num_classes):
                    raise ValueError(
                        'quality class_mask must be a per-class list')
                class_mask = [bool(v) for v in class_mask]
                if not any(class_mask):
                    raise ValueError('quality class_mask must enable one class')
            self._quality_class_mask = class_mask
            self._quality_target_mode = str(
                q.get('target_mode', 'threshold_soft'))
            if self._quality_target_mode not in ('threshold_soft', 'real_iou'):
                raise ValueError(
                    f'unknown quality target_mode '
                    f'{self._quality_target_mode!r}')
            # Masked classes drop out of the quality loss entirely; enabled
            # classes share one target scale. persistent=False keeps the
            # checkpoint layout identical to the legacy head.
            self.register_buffer(
                '_quality_class_weights',
                torch.tensor(
                    [1.0 if (class_mask is None or enable) else 0.0
                     for enable in (class_mask
                                    if class_mask is not None
                                    else [True] * self.num_classes)]),
                persistent=False)
            self.quality = DenseQualityHead(
                in_channels=self.in_channels,
                num_classes=self.num_classes,
                num_anchors=self.num_anchors,
                box_code_size=self.box_code_size,
                ctx_channels=int(q.get(
                    'ctx_channels', 2 * sgcb.get('ctx_channels', 256))),
                radar_channels=int(q.get('radar_channels', 1)),
                hidden_dims=int(q.get('hidden_dims', 128)),
                uncertainty_channels=(self.box_code_size + 1
                                      if self._quality_use_uncertainty
                                      else 0),
                state_free=(True if self.use_state_quality
                            else bool(q.get('state_free', False))),
                delta_clamp=q.get('delta_clamp'),
                class_mask=class_mask)
            if self.use_state_quality:
                state_cfg = self.state_quality_cfg
                state_ctx_channels = int(state_cfg.get(
                    'ctx_channels',
                    q.get('ctx_channels', 2 * sgcb.get('ctx_channels', 256))))
                self.state_quality = StateQualityResidual(
                    ctx_channels=state_ctx_channels,
                    num_classes=self.num_classes,
                    num_anchors=self.num_anchors,
                    hidden_dims=int(state_cfg.get(
                        'hidden_dims', q.get('hidden_dims', 128))),
                    delta_clamp=state_cfg.get('delta_clamp'))
                self._state_quality_loss_weight = float(
                    state_cfg.get('loss_weight', self._quality_loss_weight))
                self._state_quality_train_rssm = bool(
                    state_cfg.get('train_rssm', False))
                if self._state_quality_loss_weight < 0:
                    raise ValueError('SCQR-E state loss weight must be non-negative')
        self._sgcb_nll_weight = float(sgcb.get('loss_nll_weight', 0.05))
        self._sgcb_gate_weight = float(sgcb.get('loss_gate_weight', 0.01))
        self._sgcb_debug_identity = (
            os.environ.get('SGCB_IDENTITY_CHECK', '0') == '1')
        self._sgcb_identity_logged = False
        self.sgcb_ctx = None
        self._sgcb_aux = {}
        self._sgcb_level_counter = 0
        self._sgcb_loss_level = 0
        self._sgcb_level_nll = []
        self._sgcb_level_gate = []
        self._sgcb_anchor_cache = None
        self.sgcb_refiner = SGCBRefiner(
            in_channels_level=self.in_channels,
            ctx_channels=sgcb.get('ctx_channels', 256),
            hidden_dims=sgcb.get('hidden_dims', 256),
            box_code_size=self.box_code_size,
            max_delta_trans=sgcb.get('max_delta_trans', 2.0),
            max_delta_size=sgcb.get('max_delta_size', 1.0),
            max_delta_yaw=sgcb.get('max_delta_yaw', 0.5),
            detach_ctx=sgcb.get('detach_ctx', True),
            min_refined_size=sgcb.get('min_refined_size', 0.1),
            sample_chunk_anchors=sgcb.get('sample_chunk_anchors', 8192),
            sample_norecompute=sgcb.get('sample_norecompute', False),
            keypoints=keypoints,
            fused_sampling=sgcb.get('fused_sampling', False),
            canvas_ctx_channels=self.canvas_ctx_channels,
            cbm_ctx_channels=cbm_ctx_channels)
        self._hierarchy_logits = []
        self._hierarchy_losses = []
        self._hierarchy_loss_weight = 0.0
        self._hierarchy_focal_alpha = 0.25
        self._hierarchy_focal_gamma = 2.0
        if self.use_hierarchy:
            if not self.use_quality:
                raise ValueError('BASQ hierarchy requires the quality head')
            groups = self.hierarchy_cfg.get('groups', [[0, 1], [2, 3]])
            flat = [int(class_id) for group in groups for class_id in group]
            if sorted(flat) != list(range(self.num_classes)):
                raise ValueError(
                    'BASQ hierarchy groups must cover every fine class once')
            mapping = torch.empty(self.num_classes, dtype=torch.long)
            for group_id, group in enumerate(groups):
                for class_id in group:
                    mapping[int(class_id)] = group_id
            self.register_buffer('_hierarchy_class_to_group', mapping)
            self._hierarchy_loss_weight = float(
                self.hierarchy_cfg.get('loss_weight', 0.1))
            self._hierarchy_focal_alpha = float(
                self.hierarchy_cfg.get('focal_alpha', 0.25))
            self._hierarchy_focal_gamma = float(
                self.hierarchy_cfg.get('focal_gamma', 2.0))
            if (self._hierarchy_loss_weight < 0
                    or not 0.0 < self._hierarchy_focal_alpha < 1.0
                    or self._hierarchy_focal_gamma < 0):
                raise ValueError('invalid BASQ hierarchy loss settings')
        else:
            self._hierarchy_class_to_group = None
        if self.safe_band_cfg.get('enabled', False):
            if float(self.safe_band_cfg.get('weight', 0.1)) < 0:
                raise ValueError('BASQ safe-band weight must be non-negative')
            for class_id, bounds in self.safe_band_cfg.get(
                    'class_ranges', {}).items():
                if (not 0 <= int(class_id) < self.num_classes
                        or len(bounds) != 2
                        or not 0.0 <= float(bounds[0]) < float(bounds[1]) <= 1.0):
                    raise ValueError('invalid BASQ safe-band class range')
        self._safe_band_count = 0
        self._basq_last_metrics = {}

    def _init_layers(self):
        super()._init_layers()
        if self.use_hierarchy:
            self.conv_hier = nn.Conv2d(
                self.feat_channels,
                self.num_anchors * self._num_hierarchy_groups,
                kernel_size=1)

    # ------------------------------------------------------------------
    # context interface (called by the detector)
    # ------------------------------------------------------------------
    def set_sgcb_ctx(self, ctx):
        """Publish this frame's detached context (h, z, radar_occ [, canvas_ctx]).

        ``canvas_ctx`` (the CanvasDynamicsRSSMFusion h_c^post map) is
        OPTIONAL: when the key is absent the refiner runs the pre-canvas v1
        pipeline bit-identically (zero canvas columns when
        ``canvas_ctx_channels > 0``).
        """
        if ctx is None:
            self.sgcb_ctx = None
            return
        for key in ('h', 'z', 'radar_occ'):
            if key not in ctx:
                raise KeyError(f'SGCB context missing {key!r}')
        self.sgcb_ctx = ctx

    # ------------------------------------------------------------------
    # CBM integration (me_rssm/cbm)
    # ------------------------------------------------------------------
    def set_cbm_active(self, active):
        """Eval-time on/off pairing switch (the cbm-off eval instrument).

        ``False`` skips every memory query AND update and feeds no CBM
        payload to the refiner, so the cbm trunk columns are exactly zero
        and the head reproduces the pre-CBM SGCB-v1 behaviour bit-for-bit
        regardless of the (trained) projection weights. ``True`` restores
        the CBM path. Memory STATE is left untouched by the switch, so an
        off->on->off sequence inside one eval sweep is well-defined.
        """
        self._cbm_active = bool(active)

    def cbm_observe(self, bev_feats, ctx, sample_valid=None):
        """Burn-in frame candidate observation (called by the detector).

        Runs the PARENT ``Anchor3DHead.forward_single`` under no_grad on
        this frame's fused BEV feature (the same input layout the scoring
        frame head would consume), decodes the candidates and feeds them
        to the memory. Pure observation: no refinement, no consumption, no
        graph. With CBM inactive this is a no-op (cbm-off eval).

        NOTE on input distribution: for LACA configs the scoring frame's
        head input is the backward-projection-refined feature while this
        hook sees the plain fused feature (the backward projection runs
        current-frame only). The candidate set therefore differs slightly
        between burn-in and scoring frames; the association gate (1.5 m)
        absorbs the drift. Frozen v1 approximation.
        """
        if self.cbm_memory is None or not self._cbm_active:
            return
        with torch.no_grad():
            cls_score, bbox_pred, _ = Anchor3DHead.forward_single(
                self, bev_feats)
            B, _, H, W = bev_feats.shape
            anchors, _, _ = self.sgcb_refiner._anchor_context(
                self, (H, W), bev_feats.device)
            n_loc = anchors.size(0)
            flat = bbox_pred.permute(0, 2, 3, 1).reshape(
                B, n_loc, self.box_code_size)
            decoded = self.bbox_coder.decode(anchors, flat)  # (B, N, 7)
            # per-anchor max-class sigmoid probability: the conv channel
            # axis is [anchor * num_classes + class] (mmdet3d layout), so
            # (B, H, W, A*nc) -> (B, H*W*A, nc) is a pure reinterpretation
            n_cls = self.cls_out_channels // self.num_anchors
            prob = cls_score.permute(0, 2, 3, 1).reshape(
                B, n_loc, n_cls).sigmoid().max(dim=-1).values  # (B, N)
            self.cbm_memory.observe(
                decoded, prob, ctx, sample_valid=sample_valid)

    def _cbm_level(self, x, cls_score, bbox_pred, level_index):
        """Scoring-frame memory update + per-anchor card payload.

        Runs INSIDE ``forward_single`` before the refiner: predict ->
        associate -> correct -> newborn -> soft death on this frame's
        decoded candidates (the parent output BEFORE SGCB refinement),
        then gathers the matched cards. The memory update happens once per
        head forward (level 0); deeper levels of a multi-level head
        consume the same post-update payload. Card inputs are detached;
        only the memory's projections are trainable.
        """
        if self.cbm_memory is None or not self._cbm_active \
                or self.sgcb_refiner.cbm_ctx_channels == 0:
            return None
        ctx = self.sgcb_ctx
        if ctx is None:
            raise RuntimeError(
                'cbm=True but set_sgcb_ctx() was never called for this '
                'frame; the detector must publish the aligned RSSM states '
                'before the head forward.')
        with torch.no_grad():
            B, _, H, W = x.shape
            anchors, _, _ = self.sgcb_refiner._anchor_context(
                self, (H, W), x.device)
            n_loc = anchors.size(0)
            flat = bbox_pred.permute(0, 2, 3, 1).reshape(
                B, n_loc, self.box_code_size)
            decoded = self.bbox_coder.decode(anchors, flat)  # (B, N, 7)
            # per-anchor max-class sigmoid probability (channel = anchor *
            # num_classes + class, mmdet3d layout; see cbm_observe)
            n_cls = self.cls_out_channels // self.num_anchors
            prob = cls_score.permute(0, 2, 3, 1).reshape(
                B, n_loc, n_cls).sigmoid().max(dim=-1).values  # (B, N)
        # NOTE: step_and_gather runs OUTSIDE the no_grad block ON PURPOSE:
        # its consumption gather applies the trainable emb_proj to the
        # stored card features, and that output must carry the autograd
        # edge into the trunk columns (a no_grad gather would make
        # emb_proj dead code -- the SS208.8 trap). The memory UPDATE
        # itself stays no_grad inside step_and_gather.
        if level_index == 0:
            self._cbm_sparse = self.cbm_memory.step_and_gather(
                decoded, prob, ctx)
        return self._cbm_sparse

    # ------------------------------------------------------------------
    # forward
    # ------------------------------------------------------------------
    def init_weights(self):
        super().init_weights()
        # init_cfg sweeps every Conv2d; the refiner is Linear-based but
        # re-assert the identity-at-init contract explicitly (same pattern
        # as the Truck branches above).
        self.sgcb_refiner.init_weights()
        if self.cbm_memory is not None:
            # Same discipline for the CBM projections: zero-init identity
            # (the whole CBM contribution is exactly zero at init).
            self.cbm_memory.init_weights()
        if self.existence is not None:
            self.existence.init_weights()
        if self.quality is not None:
            self.quality.init_weights()
        if self.state_quality is not None:
            self.state_quality.init_weights()
        if self.use_hierarchy:
            nn.init.normal_(self.conv_hier.weight, std=0.01)
            nn.init.zeros_(self.conv_hier.bias)

    def forward(self, feats, cls_logit_residual=None):
        self._sgcb_level_counter = 0
        self._sgcb_aux = {}
        self._existence_logits = []
        self._quality_deltas = []
        self._state_quality_deltas = []
        self._hierarchy_logits = []
        outputs = super().forward(feats, cls_logit_residual)
        if self.use_quality:
            if len(self._quality_deltas) != len(outputs[0]):
                raise RuntimeError('SGCB-Q level count does not match forward')
            if (self.use_state_quality
                    and len(self._state_quality_deltas) != len(outputs[0])):
                raise RuntimeError('SCQR-E level count does not match forward')
            self._quality_cls_refs = tuple(outputs[0])
            self._quality_bbox_refs = tuple(outputs[1])
        return outputs

    def forward_single(self, x, cls_logit_residual=None):
        if self.use_hierarchy and self.training:
            self._hierarchy_logits.append(self.conv_hier(x))
        cls_score, bbox_pred, dir_cls_preds = super().forward_single(
            x, cls_logit_residual)
        level_index = None
        if self.use_existence:
            ex = self.existence(x, self.sgcb_ctx)
            self._existence_logits.append(ex)
            # The existence loss backprops through the live residual into
            # h_cur/z_cur and the RSSM.  The main cls loss must NOT take the
            # same path: detach_cls=True makes the residual a fixed additive
            # bias for the classification objective, so this arm's only new
            # RSSM gradient is the existence objective.
            cls_score = cls_score + (
                ex.detach() if self.existence.detach_cls else ex)
        if self.use_sgcb and bbox_pred is not None:
            level_index = self._sgcb_level_counter
            self._sgcb_level_counter += 1
            pre_refine = bbox_pred
            # CBM consumption payload (me_rssm/cbm): memory update on this
            # frame's decoded candidates + matched-card gather, BEFORE the
            # refiner (the trunk consumes the payload as extra columns).
            # None for every non-CBM config and for cbm-off eval.
            cbm = self._cbm_level(x, cls_score, bbox_pred, level_index)
            bbox_pred = self.sgcb_refiner(self, x, level_index, bbox_pred,
                                          cbm=cbm)
            if self._sgcb_debug_identity and not self._sgcb_identity_logged:
                max_abs = float(
                    (bbox_pred.detach() - pre_refine.detach()).abs().max())
                print_log(
                    f'SGCB identity check (level {level_index}, first '
                    f'forward): max |refined - baseline bbox_pred| = '
                    f'{max_abs:.3e}', logger='mmdet')
                self._sgcb_identity_logged = True
        if self.use_quality:
            quality_ctx = self.sgcb_ctx
            if self._quality_use_uncertainty:
                if level_index is None or level_index not in self._sgcb_aux:
                    raise RuntimeError('SGCB-Q uncertainty level is missing')
                quality_ctx = dict(self.sgcb_ctx)
                quality_ctx['sgcb_aux'] = self._sgcb_aux[level_index]
            self._quality_deltas.append(self.quality(
                x, cls_score, bbox_pred, quality_ctx))
            if self.use_state_quality:
                state_ctx = self.sgcb_ctx
                if not self._state_quality_train_rssm:
                    state_ctx = dict(state_ctx)
                    for key in ('h_cur', 'z_cur'):
                        if state_ctx.get(key) is not None:
                            state_ctx[key] = state_ctx[key].detach()
                self._state_quality_deltas.append(self.state_quality(
                    state_ctx, x.shape[-2:]))
        return cls_score, bbox_pred, dir_cls_preds

    # ------------------------------------------------------------------
    # loss
    # ------------------------------------------------------------------
    @force_fp32(apply_to=('cls_scores', 'bbox_preds', 'dir_cls_preds'))
    def loss(self, cls_scores, bbox_preds, dir_cls_preds, gt_bboxes,
             gt_labels, input_metas, bev_semantic_mask=None,
             gt_bboxes_ignore=None):
        self._sgcb_loss_level = 0
        self._sgcb_level_nll = []
        self._sgcb_level_gate = []
        self._existence_loss_level = 0
        self._existence_losses = []
        self._quality_loss_level = 0
        self._quality_losses = []
        self._state_quality_losses = []
        self._quality_metrics = []
        self._hierarchy_losses = []
        self._safe_band_count = 0
        self._quality_gt_bboxes = gt_bboxes
        self._quality_gt_labels = gt_labels
        if self.use_quality and len(self._quality_deltas) != len(cls_scores):
            raise RuntimeError('SGCB-Q side-channel does not match this loss')
        if (self.use_state_quality
                and len(self._state_quality_deltas) != len(cls_scores)):
            raise RuntimeError('SCQR-E side-channel does not match this loss')
        losses = super().loss(
            cls_scores, bbox_preds, dir_cls_preds, gt_bboxes, gt_labels,
            input_metas, bev_semantic_mask=bev_semantic_mask,
            gt_bboxes_ignore=gt_bboxes_ignore)
        if self.use_existence and losses is not None and self._existence_losses:
            losses['loss_existence'] = torch.stack(
                self._existence_losses).mean()
        if self.use_sgcb and losses is not None:
            if self._sgcb_nll_weight > 0 and self._sgcb_level_nll:
                losses['loss_sgcb_nll'] = list(self._sgcb_level_nll)
            if self._sgcb_gate_weight > 0 and self._sgcb_level_gate:
                losses['loss_sgcb_gate'] = torch.stack(
                    self._sgcb_level_gate).mean()
        if self.use_quality and losses is not None and self._quality_losses:
            base_quality_loss = self._quality_loss_weight * torch.stack(
                self._quality_losses).mean()
            if self.use_state_quality:
                losses['loss_sgcb_q_base'] = base_quality_loss
                if self._state_quality_losses:
                    losses['loss_sgcb_q_state'] = (
                        self._state_quality_loss_weight * torch.stack(
                            self._state_quality_losses).mean())
            else:
                losses['loss_sgcb_q'] = base_quality_loss
        if self.use_hierarchy and losses is not None and self._hierarchy_losses:
            losses['loss_basq_hier'] = (
                self._hierarchy_loss_weight * torch.stack(
                    self._hierarchy_losses).mean())
        if self._quality_metrics:
            self._basq_last_metrics = {
                key: sum(float(metrics[key]) for metrics in self._quality_metrics)
                / len(self._quality_metrics)
                for key in self._quality_metrics[0]
            }
            self._basq_last_metrics['safe_band_count'] = self._safe_band_count
            if self.use_quality and losses is not None and self._quality_deltas:
                # Plain-Q observability (SCQR-E parity): delta magnitude and
                # supervised-candidate counts, log-only keys (no 'loss'
                # substring) so _parse_losses records but never sums them.
                donor = None
                for key in ('loss_sgcb_q', 'loss_sgcb_q_base', 'loss_cls'):
                    candidate = losses.get(key)
                    if torch.is_tensor(candidate):
                        donor = candidate
                        break
                flat = torch.cat([d.reshape(-1) for d in self._quality_deltas])
                if donor is None:
                    donor = flat
                losses['stat_sgcb_q_delta_absmax'] = donor.new_tensor(
                    float(flat.abs().max()))
                losses['stat_sgcb_q_delta_rms'] = donor.new_tensor(
                    float(flat.pow(2).mean().sqrt()))
                losses['stat_sgcb_q_candidates'] = donor.new_tensor(
                    sum(m['candidates'] for m in self._quality_metrics))
            if self.use_state_quality and losses is not None:
                for key in ('base_delta_absmax', 'base_delta_rms',
                            'state_delta_absmax', 'state_delta_rms'):
                    losses[f'stat_sgcb_q_{key}'] = losses[
                        'loss_sgcb_q_base'].new_tensor(
                            self._basq_last_metrics[key])
        # Use-once: never let aux tensors pin an old graph.
        self._sgcb_aux = {}
        self._sgcb_level_nll = []
        self._sgcb_level_gate = []
        self._quality_losses = []
        self._state_quality_losses = []
        self._quality_metrics = []
        self._hierarchy_losses = []
        self._hierarchy_logits = []
        self._quality_deltas = []
        self._state_quality_deltas = []
        self._quality_gt_bboxes = None
        self._quality_gt_labels = None
        return losses

    def loss_single(self, cls_score, bbox_pred, dir_cls_preds, labels,
                    label_weights, bbox_targets, bbox_weights, dir_targets,
                    dir_weights, iou_pred, anchors, num_total_samples,
                    **kwargs):
        losses = super().loss_single(
            cls_score, bbox_pred, dir_cls_preds, labels, label_weights,
            bbox_targets, bbox_weights, dir_targets, dir_weights, iou_pred,
            anchors, num_total_samples, **kwargs)
        if self.use_existence:
            level_index = self._existence_loss_level
            self._existence_loss_level += 1
            if level_index < len(self._existence_logits):
                loss_ex = self.existence.loss(
                    self._existence_logits[level_index], labels,
                    label_weights, cls_score)
                self._existence_losses.append(loss_ex)
        if self.use_sgcb:
            level_index = self._sgcb_loss_level
            self._sgcb_loss_level += 1
            aux = self._sgcb_aux.get(level_index)
            if aux is not None:
                nll, gate_mean = self._sgcb_aux_losses(
                    bbox_pred, bbox_targets, labels, anchors, aux)
                self._sgcb_level_nll.append(nll)
                self._sgcb_level_gate.append(gate_mean)
        if self.use_quality:
            level_index = self._quality_loss_level
            self._quality_loss_level += 1
            if level_index >= len(self._quality_deltas):
                raise RuntimeError('SGCB-Q loss is missing a forward level')
            if self.use_state_quality:
                if level_index >= len(self._state_quality_deltas):
                    raise RuntimeError(
                        'SCQR-E loss is missing a forward state level')
                base_loss, state_loss, metrics = self._scqr_e_loss(
                    self._quality_deltas[level_index],
                    self._state_quality_deltas[level_index], cls_score,
                    bbox_pred, labels, label_weights, anchors,
                    self._quality_gt_bboxes, self._quality_gt_labels)
                self._quality_losses.append(base_loss)
                self._state_quality_losses.append(state_loss)
                self._quality_metrics.append(metrics)
            else:
                hier_logit = None
                if self.use_hierarchy:
                    if level_index >= len(self._hierarchy_logits):
                        raise RuntimeError(
                            'BASQ hierarchy is missing a forward level')
                    hier_logit = self._hierarchy_logits[level_index]
                quality_loss, hierarchy_loss, metrics = self._quality_loss(
                    self._quality_deltas[level_index], cls_score, bbox_pred,
                    labels, label_weights, anchors, self._quality_gt_bboxes,
                    self._quality_gt_labels, hier_logit=hier_logit)
                self._quality_losses.append(quality_loss)
                self._quality_metrics.append(metrics)
                if self.use_hierarchy:
                    self._hierarchy_losses.append(hierarchy_loss)
        return losses

    def _scqr_e_loss(self, base_delta, state_delta, cls_score, bbox_pred,
                     labels, label_weights, anchors, gt_bboxes, gt_labels):
        """One-stage, two-readout SCQR-E losses on one fixed candidate set."""
        labels_flat = labels.reshape(-1)
        label_weights_flat = label_weights.reshape(-1)
        cls_flat = cls_score.permute(0, 2, 3, 1).reshape(
            -1, self.num_anchors * self.num_classes).reshape(
                -1, self.num_classes)
        base_flat = base_delta.permute(0, 2, 3, 1).reshape(
            -1, self.num_anchors * self.num_classes).reshape(
                -1, self.num_classes)
        state_flat = state_delta.permute(0, 2, 3, 1).reshape(
            -1, self.num_anchors * self.num_classes).reshape(
                -1, self.num_classes)
        if base_flat.shape != cls_flat.shape or state_flat.shape != cls_flat.shape:
            raise ValueError('SCQR-E quality delta and class layouts differ')
        bbox_flat = bbox_pred.permute(0, 2, 3, 1).reshape(
            -1, self.box_code_size)
        anchors_flat = anchors.reshape(-1, self.box_code_size)
        anchors_per_image = anchors_flat.size(0)
        if anchors_per_image == 0 or labels_flat.numel() % anchors_per_image:
            raise ValueError('SCQR-E anchor/image layout mismatch')
        if label_weights_flat.shape != labels_flat.shape:
            raise ValueError('SCQR-E label weights do not match labels')
        batch_size = labels_flat.numel() // anchors_per_image
        base_losses, state_losses, metrics = [], [], []
        for image_id in range(batch_size):
            start = image_id * anchors_per_image
            end = start + anchors_per_image
            image_labels = labels_flat[start:end]
            image_weights = label_weights_flat[start:end]
            raw_logits = cls_flat[start:end].detach()
            image_base = base_flat[start:end]
            image_state = state_flat[start:end]
            safe_band_mask = torch.zeros_like(image_labels, dtype=torch.bool)
            if self.safe_band_cfg.get('enabled', False):
                safe_weight = float(self.safe_band_cfg.get('weight', 0.1))
                safe_band_mask = (
                    (image_labels == self.num_classes)
                    & (image_weights > 0)
                    & (image_weights == image_weights.new_tensor(safe_weight)))
            selected, candidate_weights, _ = select_scqr_candidates(
                image_labels, raw_logits, image_weights, safe_band_mask,
                nms_pre=self._quality_nms_pre,
                boundary_lower_ratio=self._quality_boundary_lower_ratio,
                boundary_upper_ratio=self._quality_boundary_upper_ratio,
                per_class_quota=self._quality_per_class_quota)
            if not selected.numel():
                base_losses.append(image_base.sum() * 0.0)
                state_losses.append(image_state.sum() * 0.0)
                zero_metrics = dict(
                    base_qfl=0.0, state_qfl=0.0, candidates=0,
                    safe_band_count=0, state_residual_mean=0.0,
                    state_residual_std=0.0, state_residual_pos_neg_gap=0.0,
                    base_delta_absmax=0.0, base_delta_rms=0.0,
                    state_delta_absmax=0.0, state_delta_rms=0.0)
                for class_id in range(self.num_classes):
                    zero_metrics[f'target_positive_mass_{class_id}'] = 0.0
                metrics.append(zero_metrics)
                continue
            global_indices = selected + start
            with torch.no_grad():
                candidates = self.bbox_coder.decode(
                    anchors_flat[selected], bbox_flat[global_indices])
            target = metric_quality_targets(
                candidates, gt_bboxes[image_id], gt_labels[image_id],
                self._quality_thresholds, self._quality_temperature,
                self._quality_iou_chunk_size)
            s0 = raw_logits + image_base
            base_logits = s0[selected]
            state_logits = s0.detach()[selected] + image_state[selected]
            base_loss = soft_quality_focal_loss(
                base_logits, target, self._quality_qfl_beta,
                weights=candidate_weights)
            state_loss = soft_quality_focal_loss(
                state_logits, target, self._quality_qfl_beta,
                weights=candidate_weights)
            base_losses.append(base_loss)
            state_losses.append(state_loss)

            selected_labels = image_labels[selected]
            selected_state = image_state[selected]
            state_mean = selected_state.mean()
            state_std = (selected_state.std(unbiased=False)
                         if selected_state.numel() > 1 else selected_state.new_zeros(()))
            positives = ((selected_labels >= 0)
                         & (selected_labels < self.num_classes))
            hard_negatives = ((selected_labels == self.num_classes)
                              & ~safe_band_mask[selected])
            gap = selected_state.new_zeros(())
            if positives.any() and hard_negatives.any():
                state_score = selected_state.max(dim=1).values
                gap = (state_score[positives].mean()
                       - state_score[hard_negatives].mean())
            positive_mass = target.sum(dim=0)
            image_metrics = dict(
                base_qfl=float(base_loss.detach()),
                state_qfl=float(state_loss.detach()),
                candidates=selected.numel(),
                safe_band_count=int(safe_band_mask[selected].sum()),
                state_residual_mean=float(state_mean.detach()),
                state_residual_std=float(state_std.detach()),
                state_residual_pos_neg_gap=float(gap.detach()),
                base_delta_absmax=float(image_base.detach().abs().max()),
                base_delta_rms=float(image_base.detach().square().mean().sqrt()),
                state_delta_absmax=float(image_state.detach().abs().max()),
                state_delta_rms=float(
                    image_state.detach().square().mean().sqrt()))
            for class_id in range(self.num_classes):
                image_metrics[f'target_positive_mass_{class_id}'] = float(
                    positive_mass[class_id].detach())
            metrics.append(image_metrics)
        if not base_losses:
            zero_metrics = dict(
                base_qfl=0.0, state_qfl=0.0, candidates=0,
                safe_band_count=0, state_residual_mean=0.0,
                state_residual_std=0.0, state_residual_pos_neg_gap=0.0,
                base_delta_absmax=0.0, base_delta_rms=0.0,
                state_delta_absmax=0.0, state_delta_rms=0.0)
            for class_id in range(self.num_classes):
                zero_metrics[f'target_positive_mass_{class_id}'] = 0.0
            return (base_flat.sum() * 0.0, state_flat.sum() * 0.0,
                    zero_metrics)
        mean_metrics = {
            key: sum(item[key] for item in metrics) / len(metrics)
            for key in metrics[0]
        }
        return (torch.stack(base_losses).mean(),
                torch.stack(state_losses).mean(), mean_metrics)

    def _quality_loss(self, delta, cls_score, bbox_pred, labels,
                      label_weights, anchors, gt_bboxes, gt_labels,
                      hier_logit=None):
        labels_flat = labels.reshape(-1)
        label_weights_flat = label_weights.reshape(-1)
        cls_flat = cls_score.permute(0, 2, 3, 1).reshape(
            -1, self.num_anchors * self.num_classes).reshape(
                -1, self.num_classes)
        delta_flat = delta.permute(0, 2, 3, 1).reshape(
            -1, self.num_anchors * self.num_classes).reshape(
                -1, self.num_classes)
        bbox_flat = bbox_pred.permute(0, 2, 3, 1).reshape(
            -1, self.box_code_size)
        anchors_flat = anchors.reshape(-1, self.box_code_size)
        anchors_per_image = anchors_flat.size(0)
        if anchors_per_image == 0 or labels_flat.numel() % anchors_per_image:
            raise ValueError('SGCB-Q anchor/image layout mismatch')
        if label_weights_flat.shape != labels_flat.shape:
            raise ValueError('SGCB-Q label weights do not match labels')
        batch_size = labels_flat.numel() // anchors_per_image
        hier_flat = None
        if self.use_hierarchy:
            if hier_logit is None:
                raise RuntimeError('BASQ hierarchy logits are missing')
            hier_flat = hier_logit.permute(0, 2, 3, 1).reshape(
                -1, self.num_anchors * self._num_hierarchy_groups).reshape(
                -1, self._num_hierarchy_groups)
            if hier_flat.shape[0] != labels_flat.shape[0]:
                raise ValueError('BASQ hierarchy and label layouts differ')
        quality_losses = []
        hierarchy_losses = []
        metrics = []
        for image_id in range(batch_size):
            start = image_id * anchors_per_image
            end = start + anchors_per_image
            image_labels = labels_flat[start:end]
            image_weights = label_weights_flat[start:end]
            raw_logits = cls_flat[start:end].detach()
            image_delta = delta_flat[start:end]
            if self._quality_candidate_mining == 'deployment':
                selected, selected_rank = select_basq_candidates(
                    image_labels, raw_logits, image_delta,
                    nms_pre=self._quality_nms_pre,
                    boundary_lower_ratio=self._quality_boundary_lower_ratio,
                    boundary_upper_ratio=self._quality_boundary_upper_ratio,
                    tail_classes=self._quality_tail_classes,
                    tail_per_class=self._quality_tail_per_class)
            else:
                selected = select_quality_candidates(
                    image_labels, raw_logits,
                    self._quality_pool_per_class,
                    self._quality_geometry_pool_size)
                selected_rank = None
            if not selected.numel():
                continue
            global_indices = selected + start
            candidates = self.bbox_coder.decode(
                anchors_flat[selected], bbox_flat[global_indices])
            target = metric_quality_targets(
                candidates, gt_bboxes[image_id], gt_labels[image_id],
                self._quality_thresholds, self._quality_temperature,
                self._quality_iou_chunk_size,
                target_mode=self._quality_target_mode)
            joint_full = raw_logits + image_delta
            joint_logits = joint_full[selected]
            qfl = soft_quality_focal_loss(
                joint_logits, target, self._quality_qfl_beta,
                class_weights=self._quality_class_weights)
            ranking = joint_full.sum() * 0.0
            topk = joint_full.sum() * 0.0
            if self._quality_candidate_mining == 'deployment':
                ranking = boundary_ranking_loss(
                    joint_full, raw_logits, image_labels, image_weights,
                    selected, self.num_classes,
                    negatives_per_class=self._quality_rank_negatives_per_class,
                    margin=self._quality_rank_margin)
                topk = topk_membership_loss(
                    joint_full, image_labels, image_weights, selected,
                    selected_rank, self._quality_nms_pre,
                    int(self._quality_nms_pre
                        * self._quality_boundary_lower_ratio),
                    int(math.ceil(self._quality_nms_pre
                                  * self._quality_boundary_upper_ratio)),
                    ring_only=self._quality_topk_ring_only)
            quality_losses.append(
                qfl + self._quality_rank_weight * ranking
                + self._quality_topk_weight * topk)
            hierarchy = hier_flat.sum() * 0.0 if hier_flat is not None else None
            if self.use_hierarchy:
                hierarchy = semantic_hierarchy_focal_loss(
                    hier_flat[start:end], image_labels, image_weights,
                    selected, self._hierarchy_class_to_group,
                    alpha=self._hierarchy_focal_alpha,
                    gamma=self._hierarchy_focal_gamma)
                hierarchy_losses.append(hierarchy)
            metrics.append(dict(
                qfl=float(qfl.detach()),
                rank=float(ranking.detach()),
                topk=float(topk.detach()),
                hierarchy=(float(hierarchy.detach())
                           if hierarchy is not None else 0.0),
                candidates=selected.numel()))
        if not quality_losses:
            zero_metrics = dict(
                qfl=0.0, rank=0.0, topk=0.0, hierarchy=0.0, candidates=0)
            hierarchy_zero = (hier_flat.sum() * 0.0
                              if hier_flat is not None else None)
            return delta.sum() * 0.0, hierarchy_zero, zero_metrics
        mean_metrics = {
            key: sum(item[key] for item in metrics) / len(metrics)
            for key in metrics[0]
        }
        hierarchy_mean = (torch.stack(hierarchy_losses).mean()
                          if hierarchy_losses else None)
        return (torch.stack(quality_losses).mean(), hierarchy_mean,
                mean_metrics)

    def get_bboxes(self, cls_scores, bbox_preds, dir_cls_preds, input_metas,
                   cfg=None, rescale=False):
        if self.use_quality and self.quality_mode != 'qoff':
            if len(self._quality_deltas) != len(cls_scores):
                raise RuntimeError('SGCB-Q side-channel does not match this forward')
            if (self.use_state_quality
                    and len(self._state_quality_deltas) != len(cls_scores)):
                raise RuntimeError('SCQR-E side-channel does not match this forward')
            deltas = []
            for level_index, base_delta in enumerate(self._quality_deltas):
                if not self.use_state_quality or self.quality_mode in (
                        'qonly', 'zero'):
                    delta = base_delta
                    if (self.use_state_quality
                            and self.quality_mode == 'zero'):
                        # StateQualityResidual(zero h/z) is exactly zero.
                        delta = delta + torch.zeros_like(
                            self._state_quality_deltas[level_index])
                elif self.quality_mode == 'real':
                    delta = base_delta + self._state_quality_deltas[level_index]
                else:
                    ctx = self.sgcb_ctx
                    if (ctx is None or ctx.get('h_cur') is None
                            or ctx.get('z_cur') is None):
                        raise ValueError(
                            'SCQR-E shift mode requires current h_cur/z_cur')
                    shifted_ctx = dict(ctx)
                    for key in ('h_cur', 'z_cur'):
                        shifted_ctx[key] = torch.roll(
                            ctx[key].detach(), shifts=(1, 1), dims=(-2, -1))
                    with torch.no_grad():
                        shifted_delta = self.state_quality(
                            shifted_ctx, base_delta.shape[-2:])
                    delta = base_delta + shifted_delta
                deltas.append(delta)
            cls_scores = [
                cls + delta.to(dtype=cls.dtype)
                for cls, delta in zip(cls_scores, deltas)
            ]
        return super().get_bboxes(
            cls_scores, bbox_preds, dir_cls_preds, input_metas,
            cfg=cfg, rescale=rescale)

    def _sgcb_aux_losses(self, bbox_pred, bbox_targets, labels, anchors,
                         aux):
        """Heteroscedastic NLL + gate sparsity on positive anchors.

        The residual target is the *physical* box error
        ``gt_real - decode(anchors, refined_bbox_pred)`` (7 dims); the yaw
        dimension uses the same sin-difference convention as the head's
        ``diff_rad_by_sin`` regression. ``logvar``/``gate`` are per-anchor
        tensors from the forward that produced ``bbox_pred``.
        """
        labels_flat = labels.reshape(-1)
        pos_inds = ((labels_flat >= 0) &
                    (labels_flat < self.num_classes)).nonzero(
                        as_tuple=False).reshape(-1)
        bbox_pred_flat = bbox_pred.permute(0, 2, 3, 1).reshape(
            -1, self.box_code_size)
        bbox_targets_flat = bbox_targets.reshape(-1, self.box_code_size)
        anchors_flat = anchors.reshape(-1, self.box_code_size)
        logvar = aux['logvar']  # (B*N, 7), live, per anchor
        gate = aux['gate']      # (B*N, 1), live, per anchor
        if pos_inds.numel() == 0:
            # Keep the graph alive for DDP without a real NLL term.
            return (self._sgcb_nll_weight * (logvar.sum() * 0.0),
                    self._sgcb_gate_weight * (gate.sum() * 0.0))
        pos_anchors = anchors_flat[pos_inds % anchors_flat.size(0)]
        pred_real = self.bbox_coder.decode(pos_anchors,
                                           bbox_pred_flat[pos_inds])
        with torch.no_grad():
            # Same decoded-target precedent as loss_bbox3d above.
            gt_real = self.bbox_coder.decode(pos_anchors,
                                             bbox_targets_flat[pos_inds])
        res = gt_real[:, :6] - pred_real[:, :6]
        # sin(gt_rot - pred_rot), mirroring add_sin_difference.
        pr, gr = pred_real[:, 6], gt_real[:, 6]
        res_rot = torch.cos(pr) * torch.sin(gr) - torch.sin(pr) * torch.cos(gr)
        res7 = torch.cat([res, res_rot.unsqueeze(-1)], dim=-1)
        logvar_pos = logvar[pos_inds]
        nll = 0.5 * (res7.pow(2) * torch.exp(-logvar_pos) +
                     logvar_pos).sum(dim=-1).mean()
        gate_mean = gate.mean()
        return self._sgcb_nll_weight * nll, self._sgcb_gate_weight * gate_mean
