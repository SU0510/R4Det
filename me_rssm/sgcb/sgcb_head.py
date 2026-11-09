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
                 canvas_ctx_channels=0):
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

        # level_feat + h + z + radar occupancy scalar (+ optional canvas
        # context), per anchor
        in_dim = (in_channels_level + 2 * ctx_channels + 1
                  + self.canvas_ctx_channels)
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
                      offsets_norm, mode_ids, start=0, end=None):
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
        """
        B = level_feat.size(0)
        with torch.no_grad():
            off = offsets_norm[mode_ids[start:end]]        # (c, 9, 2)
            kpt = pos[:, start:end].unsqueeze(-2) \
                + off.unsqueeze(0)                         # (B, c, 9, 2)
            # [y, x] maps (level_feat, radar_occ): grid = (x, y);
            # [x, y] maps (published h/z / canvas_ctx): grid = (y, x).
            gy = torch.stack(
                [2.0 * kpt[..., 0] - 1.0, 2.0 * kpt[..., 1] - 1.0], dim=-1)
            gxy = gy.flip(-1)                              # chunk-sized copy
            gc = gy[..., 0:1, :]                           # (B, c, 1, 2)

            def pool(feat, grid):
                n_kpts = grid.size(-2)
                out = F.grid_sample(
                    feat, grid.reshape(grid.size(0), -1, 1, 2),
                    mode='bilinear', padding_mode='zeros',
                    align_corners=False)                   # (B, C, c*9, 1)
                out = out.reshape(out.size(0), out.size(1), -1, n_kpts)
                return out.mean(dim=-1).permute(0, 2, 1)   # (B, c, C)

            feat_level = pool(level_feat, gy)
            feat_h = pool(h, gxy)
            feat_z = pool(z, gxy)
            occ = F.grid_sample(
                radar_occ, gc, mode='bilinear', padding_mode='zeros',
                align_corners=False).reshape(B, -1, 1)     # (B, c, 1)
            ctx_feats = [feat_level, feat_h, feat_z, occ]
            if self.canvas_ctx_channels > 0:
                if canvas is not None:
                    ctx_feats.append(pool(canvas, gxy))
                else:
                    # Key absent: zero columns -> exactly zero contribution
                    # through the trunk (prereg M5 identity clause).
                    ctx_feats.append(feat_level.new_zeros(
                        feat_level.size(0), feat_level.size(1),
                        self.canvas_ctx_channels))
            x = torch.cat(ctx_feats, dim=-1)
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
    def forward(self, head, level_feat, level_index, bbox_pred):
        """Refine one level's ``bbox_pred`` anchor-by-anchor.

        Args:
            head (SGCBAnchor3DHead): Owning head (anchor generator, bbox
                coder, published context, aux storage).
            level_feat (torch.Tensor): ``(B, C, H, W)`` single-level BEV
                feature (the map the parent convs consumed), ``[y, x]``.
            level_index (int): Feature level index.
            bbox_pred (torch.Tensor): ``(B, num_anchors*7, H, W)`` parent
                regression output in code space.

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
        with torch.no_grad():
            pc = head.anchor_generator.ranges[0]
            u = (decoded[..., 0].detach() - pc[0]) / (pc[3] - pc[0])
            v = (decoded[..., 1].detach() - pc[1]) / (pc[4] - pc[1])
            pos = torch.stack([u, v], dim=-1)              # (B, N, 2) in [0,1]

        # Per-anchor context -> delta/logvar/gate, chunked. Training wraps
        # each chunk in a non-reentrant checkpoint so only the chunk outputs
        # stay alive (the sampling is recomputed in backward).
        deltas, logvars, gates = [], [], []
        chunk = max(1, self.sample_chunk_anchors)
        for start in range(0, n_loc, chunk):
            end = min(start + chunk, n_loc)
            work = partial(self._anchor_chunk, start=start, end=end)
            if self.training and torch.is_grad_enabled():
                d, lv, g = cp.checkpoint(
                    work, level_feat, h, z, radar_occ, canvas, pos,
                    offsets_norm, mode_ids, use_reentrant=False)
            else:
                d, lv, g = work(level_feat, h, z, radar_occ, canvas, pos,
                                offsets_norm, mode_ids)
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
            ``keypoints`` currently only supports
            ``'center_4corners_4mids'``. All other head args are inherited
            unchanged from :class:`Anchor3DHead`.
        canvas_ctx_channels (int): Channels of the optional canvas context
            (``canvas_ctx`` published by CanvasDynamicsRSSMFusion).
            Default 0 keeps the v1 trunk input layout exactly; the trunk
            widens only when this is > 0 (prereg M5: 769 -> 897 with 128).
    """

    def __init__(self, sgcb=None, canvas_ctx_channels=0, *args, **kwargs):
        super().__init__(*args, **kwargs)
        sgcb = dict(sgcb or {})
        if sgcb.get('keypoints', 'center_4corners_4mids') != \
                'center_4corners_4mids':
            raise ValueError(
                "sgcb.keypoints must be 'center_4corners_4mids', got "
                f"{sgcb.get('keypoints')!r}")
        self.use_sgcb = True
        self.sgcb_cfg = sgcb
        self.canvas_ctx_channels = int(canvas_ctx_channels)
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
            canvas_ctx_channels=self.canvas_ctx_channels)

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
    # forward
    # ------------------------------------------------------------------
    def init_weights(self):
        super().init_weights()
        # init_cfg sweeps every Conv2d; the refiner is Linear-based but
        # re-assert the identity-at-init contract explicitly (same pattern
        # as the Truck branches above).
        self.sgcb_refiner.init_weights()

    def forward(self, feats, cls_logit_residual=None):
        self._sgcb_level_counter = 0
        self._sgcb_aux = {}
        return super().forward(feats, cls_logit_residual)

    def forward_single(self, x, cls_logit_residual=None):
        cls_score, bbox_pred, dir_cls_preds = super().forward_single(
            x, cls_logit_residual)
        if self.use_sgcb and bbox_pred is not None:
            level_index = self._sgcb_level_counter
            self._sgcb_level_counter += 1
            pre_refine = bbox_pred
            bbox_pred = self.sgcb_refiner(self, x, level_index, bbox_pred)
            if self._sgcb_debug_identity and not self._sgcb_identity_logged:
                max_abs = float(
                    (bbox_pred.detach() - pre_refine.detach()).abs().max())
                print_log(
                    f'SGCB identity check (level {level_index}, first '
                    f'forward): max |refined - baseline bbox_pred| = '
                    f'{max_abs:.3e}', logger='mmdet')
                self._sgcb_identity_logged = True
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
        losses = super().loss(
            cls_scores, bbox_preds, dir_cls_preds, gt_bboxes, gt_labels,
            input_metas, bev_semantic_mask=bev_semantic_mask,
            gt_bboxes_ignore=gt_bboxes_ignore)
        if self.use_sgcb and losses is not None:
            if self._sgcb_nll_weight > 0 and self._sgcb_level_nll:
                losses['loss_sgcb_nll'] = list(self._sgcb_level_nll)
            if self._sgcb_gate_weight > 0 and self._sgcb_level_gate:
                losses['loss_sgcb_gate'] = torch.stack(
                    self._sgcb_level_gate).mean()
        # Use-once: never let aux tensors pin an old graph.
        self._sgcb_aux = {}
        self._sgcb_level_nll = []
        self._sgcb_level_gate = []
        return losses

    def loss_single(self, cls_score, bbox_pred, dir_cls_preds, labels,
                    label_weights, bbox_targets, bbox_weights, dir_targets,
                    dir_weights, iou_pred, anchors, num_total_samples,
                    **kwargs):
        losses = super().loss_single(
            cls_score, bbox_pred, dir_cls_preds, labels, label_weights,
            bbox_targets, bbox_weights, dir_targets, dir_weights, iou_pred,
            anchors, num_total_samples, **kwargs)
        if self.use_sgcb:
            level_index = self._sgcb_loss_level
            self._sgcb_loss_level += 1
            aux = self._sgcb_aux.get(level_index)
            if aux is not None:
                nll, gate_mean = self._sgcb_aux_losses(
                    bbox_pred, bbox_targets, labels, anchors, aux)
                self._sgcb_level_nll.append(nll)
                self._sgcb_level_gate.append(gate_mean)
        return losses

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
