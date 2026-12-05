"""DVC (Deterministic Veto-Conservative memory) — dense-grid historical
feature memory with contradiction-gated replacement, prereg
docs/dvc_prereg_20261120_DRAFT.md.

Components:
  DVCField     parameter-free state: per-cell last-seen fused BEV feature
               (detached), static-residual radial velocity, age, validity.
               Per frame: pose-free integer-cell ego shift (EID-verified
               protocol), then SGDet3D++-DVC-style conservative
               replacement — a measured cell REPLACES its memory iff the
               current radial velocity contradicts the stored one
               (|v_res_cur - v_hist| > tau_v) or the memory is dead
               (age > max_age) or absent; unmeasured cells are kept
               (age += 1, soft-death). Retention/contradiction statistics
               are reported every frame (SGDet3D++ 96.11% reference).

  DVCReadout   the only learned component (~3.2k params): bounded
               zero-init residual on anchor cls logits,
               cls' = cls + s0 * tanh(w2 relu(w1[F_proj(F_hist), cons,
                                               cls.detach()]))
               — historical-evidence re-admission, direction learned by
               the focal loss. Identity start is exact (w2 zero-init);
               the w1-nonzerosmall / w2-zero init chain gives a
               first-backward-alive unlock (SS213.3 discipline, structure
               verified in test_eid_invariants::test_eid_2).

Discipline inherited: ego integer shift (probe8: 79.7% persistence),
readout-end injection only (six-failure archive), detached memory state
(BPTT0 contract), fail-closed on shape mismatch.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ['DVCField', 'DVCReadout', 'DVCManager']

_CH_V_MEAN = 2
_CH_COUNT = 6


class DVCField(nn.Module):
    """Component A: per-cell deterministic memory (no parameters)."""

    def __init__(self, pc_range, tau_v=1.0, max_age=5,
                 min_static_cells=50):
        super().__init__()
        self.register_buffer('pc_range_t', torch.as_tensor(
            pc_range, dtype=torch.float32), persistent=False)
        self.tau_v = tau_v
        self.max_age = max_age
        self.min_static_cells = min_static_cells
        self._feat = None      # (B, C, H, W) detached
        self._v = None         # (B, 1, H, W)
        self._age = None       # (B, 1, H, W)
        self._valid = None     # (B, 1, H, W)
        self._frame_count = 0

    def reset(self):
        self._feat = self._v = self._age = self._valid = None
        self._frame_count = 0

    @torch.no_grad()
    def _ego_velocity(self, canvas, B, H, W, device, dtype):
        """Pose-free closed-form ego solve (EID-verified, 0.1-0.2%)."""
        x_min, y_min = self.pc_range_t[0].item(), self.pc_range_t[1].item()
        x_max, y_max = self.pc_range_t[3].item(), self.pc_range_t[4].item()
        cx, cy = (x_max - x_min) / H, (y_max - y_min) / W
        xs = x_min + (torch.arange(H, device=device) + 0.5) * cx
        ys = y_min + (torch.arange(W, device=device) + 0.5) * cy
        X = xs[:, None].expand(H, W)
        Y = ys[None, :].expand(H, W)
        r = torch.sqrt(X * X + Y * Y).clamp(min=1e-6)
        ux, uy = X / r, Y / r
        measured = canvas[:, _CH_COUNT] > 0
        v_egos = canvas.new_zeros(B, 2)
        for b in range(B):
            m = measured[b]
            if int(m.sum().item()) < self.min_static_cells:
                continue
            v0 = canvas[b, _CH_V_MEAN][m]
            q_lo = torch.quantile(v0.abs().float(), 0.3)
            stat = m.clone()
            stat[m] = canvas[b, _CH_V_MEAN][m].abs() <= max(q_lo.item(), 1e-6)
            if int(stat.sum().item()) < self.min_static_cells:
                stat = m
            A = torch.stack([ux[stat], uy[stat]], dim=1).float()
            rhs = -canvas[b, _CH_V_MEAN][stat].float()
            AtA = A.t() @ A
            try:
                v = torch.linalg.solve(
                    AtA + 1e-3 * torch.eye(2, device=device), rhs @ A)
            except Exception:
                continue
            if torch.isfinite(v).all() and v.abs().max() < 40.0:
                v_egos[b] = v.to(dtype)
        return v_egos

    @torch.no_grad()
    def _shift(self, state, v_ego, H, W):
        """Integer-cell ego shift (probe8 protocol: content moves
        backward in the ego frame by v_ego*dt)."""
        dt = 0.0945
        sx = int(round(float(v_ego[0]) * dt / (
            (self.pc_range_t[3] - self.pc_range_t[0]).item() / H)))
        sy = int(round(float(v_ego[1]) * dt / (
            (self.pc_range_t[4] - self.pc_range_t[1]).item() / W)))
        if sx == 0 and sy == 0:
            return state
        return torch.roll(state, shifts=(-sx, -sy), dims=(-2, -1))

    @torch.no_grad()
    def forward(self, canvas, feat):
        """One frame update.

        Args:
            canvas: (B, 7, H, W) Doppler canvas on the FEATURE grid
                (rows=x, cols=y), i.e. post avg_pool+permute.
            feat: (B, C, H, W) current fused BEV feature (detached
                internally; the memory never carries gradients).

        Returns:
            mem (B, 4, H, W): [valid, age_norm, |v_res|, contradiction]
                consistency channels for the readout (detached);
            stats dict of detached scalars.
        """
        B, C, H, W = feat.shape
        canvas = canvas.to(device=feat.device, dtype=feat.dtype)
        canvas = torch.nan_to_num(canvas, nan=0.0, posinf=0.0, neginf=0.0)

        if (self._feat is None or self._feat.shape != feat.shape
                or self._feat.device != feat.device
                or self._feat.dtype != feat.dtype):
            self._feat = torch.zeros_like(feat)
            self._v = feat.new_zeros(B, 1, H, W)
            self._age = feat.new_full((B, 1, H, W), float(self.max_age))
            self._valid = feat.new_zeros(B, 1, H, W)
            self._frame_count = 0

        v_ego = self._ego_velocity(canvas, B, H, W,
                                   feat.device, feat.dtype)
        # shift memory into the current ego frame
        for b in range(B):
            self._feat[b] = self._shift(self._feat[b], v_ego[b], H, W)
            self._v[b] = self._shift(self._v[b], v_ego[b], H, W)
            self._age[b] = self._shift(self._age[b], v_ego[b], H, W)
            self._valid[b] = self._shift(self._valid[b], v_ego[b], H, W)

        # static-residual radial velocity of measured cells
        x_min, y_min = self.pc_range_t[0].item(), self.pc_range_t[1].item()
        x_max, y_max = self.pc_range_t[3].item(), self.pc_range_t[4].item()
        cx, cy = (x_max - x_min) / H, (y_max - y_min) / W
        xs = x_min + (torch.arange(H, device=feat.device) + 0.5) * cx
        ys = y_min + (torch.arange(W, device=feat.device) + 0.5) * cy
        X = xs[:, None].expand(H, W)
        Y = ys[None, :].expand(H, W)
        r = torch.sqrt(X * X + Y * Y).clamp(min=1e-6)
        measured = canvas[:, _CH_COUNT] > 0
        v_res = canvas[:, _CH_V_MEAN] + (
            v_ego[:, 0, None, None] * X / r
            + v_ego[:, 1, None, None] * Y / r)          # (B, H, W)

        v_hist = self._v[:, 0]
        contradiction = (measured & (self._valid[:, 0] > 0.5)
                         & ((v_res - v_hist).abs() > self.tau_v))
        # DVC conservative replacement rule (Eq.14 adapted):
        refresh = (measured
                   & ((self._valid[:, 0] < 0.5)
                      | contradiction
                      | (self._age[:, 0] >= self.max_age)))

        m3 = refresh[:, None].to(feat.dtype)
        self._feat = self._feat * (1 - m3) + feat.detach() * m3
        self._v = self._v * (1 - m3) + v_res[:, None] * m3
        self._age = torch.where(
            refresh[:, None], torch.zeros_like(self._age),
            (self._age + 1).clamp(max=self.max_age))
        # soft death derived from age: refresh sets age=0 (valid), any
        # cell reaching max_age without refresh decays to invalid.
        self._valid = (self._age < self.max_age).to(feat.dtype)

        def _c1(t):
            return t[:, None] if t.dim() == 3 else t
        cons = torch.cat([
            _c1(self._valid[:, 0]),
            _c1((self._age / self.max_age).clamp(0, 1)),
            _c1(torch.where(self._valid[:, 0] > 0.5, v_hist.abs(),
                            torch.zeros_like(v_hist)).clamp(max=8.0) / 8.0),
            _c1(contradiction.float()),
        ], dim=1)                                            # (B, 4, H, W)

        n_meas = int(measured.sum().item())
        stats = dict(
            dvc_retention=(float((measured & ~refresh).sum().item())
                           / max(n_meas, 1)),
            dvc_contradiction=float(contradiction.sum().item())
            / max(n_meas, 1),
            dvc_coverage=float(self._valid.mean().item()),
            dvc_frames=feat.new_tensor(float(self._frame_count)),
        )
        self._frame_count += 1
        return cons.detach(), stats


class DVCReadout(nn.Module):
    """Component B: bounded zero-init residual on cls logits."""

    def __init__(self, feat_channels, cls_channels, hidden=32, s0=0.1):
        super().__init__()
        self.f_proj = nn.Conv2d(feat_channels, 16, 1)
        nn.init.normal_(self.f_proj.weight, std=0.01)
        nn.init.zeros_(self.f_proj.bias)
        self.w1 = nn.Conv2d(16 + 4 + cls_channels, hidden, 1)
        nn.init.normal_(self.w1.weight, std=1e-3)
        nn.init.zeros_(self.w1.bias)
        self.w2 = nn.Conv2d(hidden, cls_channels, 1)
        nn.init.zeros_(self.w2.weight)
        nn.init.zeros_(self.w2.bias)
        self.s0 = s0

    def forward(self, cls_logits, f_hist, cons):
        """Bounded residual: historical-evidence re-admission.

        f_hist: (B, feat_channels, H, W) detached memory features;
        cons:   (B, 4, H, W) consistency channels. Both on the SAME
        spatial grid as cls_logits (the manager owns the transpose).
        """
        if f_hist is None or cons is None:
            return cls_logits
        if (f_hist.shape[-2:] != cls_logits.shape[-2:]
                or cons.shape != f_hist.shape[:1] + cons.shape[1:]
                or f_hist.shape[0] != cls_logits.shape[0]):
            return cls_logits                      # fail closed
        x = torch.cat([self.f_proj(f_hist.detach()), cons,
                       cls_logits.detach()], dim=1)
        return cls_logits + self.s0 * torch.tanh(self.w2(F.relu(self.w1(x))))


class DVCManager(nn.Module):
    """Owns field + readout; per-frame contract identical to EIDManager."""

    def __init__(self, pc_range, feat_channels, cls_channels,
                 tau_v=1.0, max_age=5, s0=0.1, enable_readout=True):
        super().__init__()
        self.field = DVCField(pc_range, tau_v=tau_v, max_age=max_age)
        self.enable_readout = enable_readout
        self.readout = (DVCReadout(feat_channels, cls_channels, s0=s0)
                        if enable_readout else None)
        self.last_stats = {}

    def reset(self):
        self.field.reset()
        self.last_stats = {}

    @torch.no_grad()
    def step(self, canvas, feat):
        cons, stats = self.field(canvas, feat)
        self.last_stats = {k: (float(v) if torch.is_tensor(v) else v)
                           for k, v in stats.items()}
        return cons

    def apply_cls_residual(self, cls_logits, f_hist, cons):
        if self.readout is None or f_hist is None or cons is None:
            return cls_logits
        return self.readout(cls_logits, f_hist, cons)
