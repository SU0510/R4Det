"""EID (Echo-Identity Disentanglement) — prereg docs/eid_prereg_20261117_DRAFT.md.

Three components, one module:

  A' IdentityField   parameter-free, per-frame. Reads the existing
                     'velocity_bev' Doppler canvas (ModalityContext) and
                     the in-forward pose-free ego solve, classifies every
                     BEV cell into {static, dynamic, empty} via the
                     static-residual test |v_r + v_ego.u_r| < tau_static,
                     accumulates the static map with an integer-cell ego
                     shift (probe8: integer shift lifts persistence
                     47.6% -> 79.7%), and publishes the 3-channel field
                     [S_t, D_t, C_t] back on the bus under 'eid_field'.

  B  IdentityAuxHead zero-init 1x1 conv z_t -> 3 identity logits,
                     CE against the identity map (weight w_ident). This
                     is a FALSIFICATION experiment for the RSSM carrier:
                     the identity attribute is 99% separable at the
                     input (probe8: background static-residual pollution
                     0.8%), so if z cannot linearly encode it the latent
                     carrier itself is the bottleneck.

  C  ContrastiveClsReadout  zero-init bounded residual on the anchor
                     cls logits:  cls' = cls + s0 * tanh(MLP([E_proj(E),
                     cls.detach()])), targeting both measured bottlenecks:
                     ~30% of high-score FPs sit on Doppler-static support
                     (suppress) and 75.4% of radar-empty GT stay empty
                     across frames (the cls path must learn to switch to
                     camera-led scoring where cov ~ 0).

Discipline inherited (each with the archive section that paid for it):
  * zero-init final layers + first-backward unlock test  (SS213.3 deadlock)
  * bounded residual, single-point injection             (A-4 alpha=1.0)
  * readout-side injection only, never RSSM gates        (SS68.9h-j)
  * detached field state, no cross-frame grad graph      (BPTT0 contract)

This module is stateful per sequence (carried S_t), matching the
MotionAlignedRSSMFusion forward contract (one frame per call).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ['IdentityField', 'IdentityAuxHead', 'ContrastiveClsReadout',
           'EIDChannelNames']

EIDChannelNames = ('eid_field', 'eid_identity_target', 'eid_stats')

# velocity_bev canvas channel indices (me_rssm/radar_motion_chain.py):
# 0 vx 1 vy 2 v_mean 3 |v_mean| 4 v_std 5 snr 6 count
_CH_V_MEAN = 2
_CH_COUNT = 6


class IdentityField(nn.Module):
    """Component A': {static, dynamic, empty} evidence field (no params).

    Args:
        pc_range: point cloud range [x_min, y_min, z_min, x_max, y_max,
            z_max] of the BEV grid the model uses.
        tau_static (float): static-residual threshold in m/s (probe8: 1.0).
        lam (float): static accumulation decay, frozen (0.8 <- 79.7%
            measured persistence).
        burn_frames (int): frames before the field is considered warmed
            up (diagnostics only, does not change the update).
    """

    def __init__(self, pc_range, tau_static=1.0, lam=0.8, burn_frames=3,
                 min_static_cells=50):
        super().__init__()
        self.register_buffer('pc_range_t', torch.as_tensor(
            pc_range, dtype=torch.float32), persistent=False)
        self.tau_static = tau_static
        self.lam = lam
        self.burn_frames = burn_frames
        self.min_static_cells = min_static_cells
        self._static_state = None      # (B, 1, H, W) detached accumulator
        self._occ_state = None         # (B, 1, H, W) accumulated occupancy
        self._frame_count = 0

    # ------------------------------------------------------------------
    def reset(self):
        """Clear the carried state (new sequence / eval boundary)."""
        self._static_state = None
        self._occ_state = None
        self._frame_count = 0

    @torch.no_grad()
    def _ego_velocity(self, canvas, B, H, W, device, dtype):
        """Pose-free closed-form ego solve on static cells (DC-RSSM-2 L1,
        verified 0.1-0.2% accuracy). Falls back to 0 when underdetermined.

        canvas: (B, 7, H, W) on the FEATURE grid (rows=x, cols=y).
        Returns (B, 2) ego velocity in m/s (world x, y), detached.
        """
        x_min, y_min = (self.pc_range_t[0].item(),
                        self.pc_range_t[1].item())
        x_max, y_max = (self.pc_range_t[3].item(),
                        self.pc_range_t[4].item())
        cx = (x_max - x_min) / H
        cy = (y_max - y_min) / W
        xs = x_min + (torch.arange(H, device=device) + 0.5) * cx
        ys = y_min + (torch.arange(W, device=device) + 0.5) * cy
        X = xs[:, None].expand(H, W)
        Y = ys[None, :].expand(H, W)
        r = torch.sqrt(X * X + Y * Y).clamp(min=1e-6)
        ux, uy = X / r, Y / r

        v_mean = canvas[:, _CH_V_MEAN]
        count = canvas[:, _CH_COUNT]
        measured = count > 0

        v_egos = canvas.new_zeros(B, 2)
        for b in range(B):
            m = measured[b]
            if int(m.sum().item()) < self.min_static_cells:
                continue
            # stage-1 trim: use the SLOWEST measured cells (static set)
            v0 = v_mean[b][m]
            q_lo = torch.quantile(v0.abs().float(), 0.3)
            stat = m.clone()
            stat[m] = v_mean[b][m].abs() <= max(q_lo.item(), 1e-6)
            if int(stat.sum().item()) < self.min_static_cells:
                stat = m
            # solve min_v sum (v_r + v.u_r)^2 over static cells:
            # A = [ux uy], b = -v_r  =>  v = -(A^T A)^-1 A^T v_r
            A = torch.stack([ux[stat], uy[stat]], dim=1).float()
            rhs = -v_mean[b][stat].float()
            AtA = A.t() @ A
            Atb = A.t() @ rhs
            try:
                v = torch.linalg.solve(
                    AtA + 1e-3 * torch.eye(2, device=device), Atb)
            except Exception:
                continue
            if torch.isfinite(v).all() and v.abs().max() < 40.0:
                v_egos[b] = v.to(dtype)
        return v_egos

    @torch.no_grad()
    def _shift_state(self, state, v_ego, dt, H, W):
        """Integer-cell ego shift of the carried state (probe8 protocol).

        Static content at prev-ego p appears at p - v_ego*dt in the
        current ego frame. torch.roll implements the integer wrap; the
        wrapped-in edge is negligible for a forward-moving ego (rear
        cells are empty).
        """
        sx = int(round(float(v_ego[0]) * dt / ((self.pc_range_t[3]
                 - self.pc_range_t[0]).item() / H)))
        sy = int(round(float(v_ego[1]) * dt / ((self.pc_range_t[4]
                 - self.pc_range_t[1]).item() / W)))
        if sx == 0 and sy == 0:
            return state
        # world x -> grid rows, world y -> grid cols; content moves by
        # -displacement, i.e. roll by -s along each axis
        return torch.roll(state, shifts=(-sx, -sy), dims=(-2, -1))

    # ------------------------------------------------------------------
    @torch.no_grad()
    def forward(self, canvas, feat, delta_t=0.1):
        """One frame update.

        Args:
            canvas: (B, 7, H, W) Doppler canvas ALREADY on the feature
                grid (rows=x, cols=y) — the caller applies the same
                avg-pool + permute as ``_prepare_doppler_action``.
            feat: (B, C, H, W) current BEV feature (shape/device ref).
            delta_t: frame interval in s (lookup median 0.0945; the
                per-frame lookup table is not wired into the training
                loop, so a frozen median is the pre-registered choice).

        Returns:
            field (B, 3, H, W): [S_t, D_t, C_t] detached;
            identity target (B, 3, H, W) float for CE (one-hot soft);
            stats dict (detached scalars).
        """
        B, _, H, W = feat.shape
        canvas = canvas.to(device=feat.device, dtype=feat.dtype)
        canvas = torch.nan_to_num(canvas, nan=0.0, posinf=0.0, neginf=0.0)

        # ---- state init ------------------------------------------------
        if (self._static_state is None
                or self._static_state.shape != (B, 1, H, W)
                or self._static_state.device != feat.device
                or self._static_state.dtype != feat.dtype):
            self._static_state = feat.new_zeros(B, 1, H, W)
            self._occ_state = feat.new_zeros(B, 1, H, W)
            self._frame_count = 0

        # ---- ego + static-residual per cell -----------------------------
        v_ego = self._ego_velocity(canvas, B, H, W,
                                   feat.device, feat.dtype)
        x_min, y_min = (self.pc_range_t[0].item(),
                        self.pc_range_t[1].item())
        x_max, y_max = (self.pc_range_t[3].item(),
                        self.pc_range_t[4].item())
        cx = (x_max - x_min) / H
        cy = (y_max - y_min) / W
        xs = x_min + (torch.arange(H, device=feat.device) + 0.5) * cx
        ys = y_min + (torch.arange(W, device=feat.device) + 0.5) * cy
        X = xs[:, None].expand(H, W)
        Y = ys[None, :].expand(H, W)
        r = torch.sqrt(X * X + Y * Y).clamp(min=1e-6)

        measured = canvas[:, _CH_COUNT] > 0          # (B, H, W)
        v_res = canvas[:, _CH_V_MEAN] + (
            v_ego[:, 0, None, None] * X / r
            + v_ego[:, 1, None, None] * Y / r)       # (B, H, W)
        is_static = measured & (v_res.abs() < self.tau_static)
        is_dyn = measured & ~is_static

        # ---- accumulate with integer ego shift --------------------------
        stats = {}
        for b in range(B):
            self._static_state[b] = self._shift_state(
                self._static_state[b], v_ego[b], delta_t, H, W)
            self._occ_state[b] = self._shift_state(
                self._occ_state[b], v_ego[b], delta_t, H, W)
        s_prev = self._static_state * self.lam
        self._static_state = s_prev + is_static[:, None].to(feat.dtype)
        occ_now = (self._occ_state * self.lam
                   + measured[:, None].to(feat.dtype))
        self._occ_state = occ_now.clamp(max=8.0)
        self._frame_count += 1

        S_t = self._static_state.clamp(max=8.0) / 8.0          # (B,1,H,W)
        D_t = torch.where(
            is_dyn, v_res.abs().clamp(max=8.0) / 8.0,
            torch.zeros_like(v_res))[:, None]                  # (B,1,H,W)
        C_t = torch.log1p(occ_now.clamp(min=0.0)) / torch.log(
            torch.tensor(2.0, device=feat.device))
        C_t = C_t.clamp(max=1.0)                  # (B, 1, H, W)
        field = torch.cat([S_t, D_t, C_t], dim=1).detach()

        # identity target: one-hot soft [static, dynamic, empty],
        # shape (B, 3, H, W) — the extra [:, None] here made a 5-dim
        # target whose batch dim collided with the class dim under
        # broadcasting at batch>1 (smoke bs2 crash, fixed 2026-11-20).
        tgt = torch.stack([
            is_static.to(feat.dtype),
            is_dyn.to(feat.dtype),
            (~measured).to(feat.dtype)], dim=1).detach()

        stats['eid_static_frac'] = is_static.float().mean()
        stats['eid_dyn_frac'] = is_dyn.float().mean()
        stats['eid_measured_frac'] = measured.float().mean()
        stats['eid_ego_vx'] = v_ego[:, 0].abs().mean()
        stats['eid_ego_vy'] = v_ego[:, 1].abs().mean()
        stats['eid_frames'] = feat.new_tensor(float(self._frame_count))
        return field, tgt, stats

    def time_shuffle(self, field):
        """G2 same-capacity control: permute the batch/time structure.

        Shuffles the S/D channels' spatial phase (roll by a random large
        offset) while keeping C and the marginal distributions intact —
        the identity signal loses its spatial meaning but the readout
        still sees the same channel statistics.
        """
        H, W = field.shape[-2:]
        roll = (int(H * 0.37), int(W * 0.41))     # frozen, not random
        out = field.clone()
        out[:, 0:2] = torch.roll(out[:, 0:2], shifts=roll, dims=(-2, -1))
        return out


class IdentityAuxHead(nn.Module):
    """Component B: zero-init z_t -> 3 identity logits (falsification)."""

    def __init__(self, in_channels, weight=0.1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, 3, 1)
        nn.init.zeros_(self.conv.weight)
        nn.init.zeros_(self.conv.bias)
        self.weight = weight
        self.last_loss = None

    def forward(self, z_t, identity_target, measured_mask=None):
        """Returns the CE loss scalar (or None when target unavailable).

        The CE is restricted to cells the radar actually measured for the
        static/dynamic rows plus all cells for the empty row: the task is
        'which identity does this cell have', which is well defined for
        every cell; unmeasured cells carry the empty label by definition.
        """
        logits = self.conv(z_t)
        tgt = identity_target.detach()
        # soft one-hot CE = -sum_k p_k log softmax(logits)_k
        logp = F.log_softmax(logits, dim=1)
        loss = -(tgt * logp).sum(dim=1).mean()
        if not torch.isfinite(loss):
            return None
        self.last_loss = loss.detach()
        return loss * self.weight


class ContrastiveClsReadout(nn.Module):
    """Component C: bounded, zero-init residual on anchor cls logits.

    cls' = cls + s0 * tanh( W2 ReLU( W1 [E_proj(E), cls.detach()] ) )

    ``cls`` is the head's (B, A*num_classes, H, W) logit map (single
    level). E is the 3-channel identity field on the same grid. W1/W2
    zero-init: at step 0 the residual is exactly zero (bitwise identity
    with the base head).
    """

    def __init__(self, cls_channels, hidden=32, s0=0.1):
        super().__init__()
        self.e_proj = nn.Conv2d(3, 3, 1)           # identity-init
        with torch.no_grad():
            nn.init.zeros_(self.e_proj.weight)
            for c in range(3):
                self.e_proj.weight[c, c, 0, 0] = 1.0
        if self.e_proj.bias is not None:
            nn.init.zeros_(self.e_proj.bias)
        self.w1 = nn.Conv2d(3 + cls_channels, hidden, 1)
        self.w2 = nn.Conv2d(hidden, cls_channels, 1)
        # SS213.3 deadlock discipline: w2 zero-init over a ReLU whose
        # input path starts at zero would leave w2 grad-exactly-zero at
        # step 1 (delayed unlock, not an interlock, but the prereg
        # demands first-backward unlock). Small non-zero w1 (the CBM
        # DEADLOCK_BREAK_STD pattern) makes the residual at init ~1e-3
        # * s0 -- numerically negligible, gradient-alive immediately.
        nn.init.normal_(self.w1.weight, std=1e-3)
        nn.init.zeros_(self.w1.bias)
        nn.init.zeros_(self.w2.weight)
        nn.init.zeros_(self.w2.bias)
        self.s0 = s0

    def forward(self, cls_logits, field):
        if field is None:
            return cls_logits
        if (field.shape[-2:] != cls_logits.shape[-2:]
                or field.shape[0] != cls_logits.shape[0]):
            return cls_logits                  # fail closed, no injection
        e = self.e_proj(field.detach().to(
            device=cls_logits.device, dtype=cls_logits.dtype))
        x = torch.cat([e, cls_logits.detach()], dim=1)
        delta = self.w2(F.relu(self.w1(x)))
        return cls_logits + self.s0 * torch.tanh(delta)
