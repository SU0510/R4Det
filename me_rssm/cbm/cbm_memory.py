"""CandidateBeliefMemory (CBM): candidate-level probabilistic belief memory.

A slot-based cross-frame belief state consumed by the SGCB head as detached
per-anchor context (me_rssm/cbm; prereg draft
docs/cbm_prereg_20261109_DRAFT.md). Each live slot is a "card" for one top-K
decoded candidate: a physical box belief (xyzwlhyaw), a per-frame
displacement velocity, a detached pooled copy of this frame's SGCB context
features at the candidate centre, a 2D position uncertainty, a confidence
scalar and a frame age. Across the frames of one sample the cards run a
Dreamer-style predict -> correct loop:

  1. PREDICT    (every frame, every live slot) ``anchor += vel * dt``;
                ``sigma += 0.1`` (per-frame growth constant).
  2. ASSOCIATE  (every frame) top-K candidates (score > tau, K = 256) are
                greedily matched to live slots, nearest centre first,
                gate 1.5 m; a candidate claims at most one slot and a slot
                claimed by a higher-scored candidate is never re-claimed.
  3. CORRECT    (matched slots) precision-weighted position blend against
                the observation (sigma_obs = 0.3 m fixed), velocity EMA
                0.7/0.3, confidence +0.2, sigma shrink x0.8 (floor 0.15).
                z/wlh/yaw of the belief take the observation directly (the
                frozen uncertainty model covers xy only).
  4. NEWBORN    unmatched candidates scoring above the median incumbent
                confidence fill free slots in score order (P3 single-frame
                layer idea).
  5. SOFT DEATH unmatched slots decay confidence x0.95/frame and are evicted
                at conf < 0.3 or age > 5 (FIFO bookkeeping; this-frame
                newborns are exempt from both).

Every card write is DETACHED (P2): the memory path never carries a gradient
into the encoder / backbone / trunk. The only trainable parameters are two
projection layers whose inputs are detached tensors:

  * emb_proj: pooled SGCB ctx feature (2*C+1) -> emb card column (128).
    Applied LIVE at consumption time on the stored detached feature so it
    stays trainable -- a write-time encoder would be dead weight (its
    output would only ever feed detached buffers, the SS208 dead-gradient
    trap). The slot therefore stores the detached pooled SOURCE feature;
    the 128-d emb is the deterministic projection of it.
  * ctx_proj: card (emb 128 + 5 scalars) -> cbm trunk columns (128).

Both projections are zero-initialised: with a zero card the projected
columns are exactly zero, so the CBM-enabled head is bit-identical to the
SGCB-v1 head at init (zero-init identity precedent: sgcb delta_head).

State lifecycle mirrors the fusion convention (rssm_fusion
sample_valid / reset_for_samples): state is lazily allocated per batch,
reset at sample boundaries by the detector (next to temporal_fusion
.reset_state()), and samples whose history frame is invalid are cleared
instead of observed -- identical semantics to the fusion's state reset.

Slot state is stored as plain tensors (never nn.Parameter, never
register_buffer): it is per-rank transient state rebuilt from data every
sample, so it must neither enter DDP broadcast nor a checkpoint state_dict
(loading an SGCB checkpoint into a CBM head stays key-compatible).
"""

import torch
import torch.nn.functional as F
from torch import nn

# Tiny nonzero init for the ctx_proj emb columns; breaks the emb_proj <->
# ctx_proj mutual zero-init deadlock (see init_weights / T12). The value is
# functionally irrelevant at init (the card emb block is exactly zero, so
# those columns contribute exactly nothing); it only has to be nonzero so
# dL/dW_emb does not vanish on the first backward.
DEADLOCK_BREAK_STD = 1e-3


class CandidateBeliefMemory(nn.Module):
    """Candidate-level belief memory (one card per tracked candidate).

    Args:
        k_slots (int): Slot budget K (256 in the frozen design).
        ctx_channels (int): Channels of each published SGCB state (h and z).
            Must match ``sgcb.ctx_channels``; the pooled card source is
            ``h + z + radar_occ`` = 2*ctx_channels + 1 dims.
        emb_dim (int): Width of the emb card column and of the projected
            trunk columns (128 in the frozen design).
        score_tau (float): Candidate admission threshold on the per-anchor
            max-class sigmoid probability (0.3 frozen).
        match_dist (float): Association gate on the BEV centre distance in
            metres (1.5 frozen).
        sigma_obs (float): Fixed observation std for the precision blend
            (0.3 m frozen); also the newborn sigma.
        sigma_growth (float): Per-frame sigma growth in PREDICT (0.1).
        sigma_floor (float): CORRECT sigma floor (0.15).
        sigma_decay (float): CORRECT sigma shrink factor (0.8).
        vel_ema_old / vel_ema_new (float): Velocity EMA weights (0.7 / 0.3).
        conf_hit (float): CORRECT confidence bump (0.2).
        conf_decay (float): SOFT DEATH per-frame decay on unmatched slots
            (0.95).
        conf_death (float): Eviction confidence threshold (0.3).
        conf_newborn (float): Newborn initial confidence (0.5).
        age_max (int): Eviction age threshold in frames (5).
        age_norm (float): Card age normaliser (5.0; card column = age/5).
        dt (float): PREDICT step in frames (1.0 constant; TJ4D ego motion
            is measured ~0, q90 0.0033 m/frame).
        pc_range (sequence | None): ``[x0, y0, z0, x1, y1, z1]`` BEV range
            used to normalise candidate centres for the ctx pooling grids
            (the head passes ``anchor_generator.ranges[0]``). Required for
            observe/step; pooling falls back to a zero map when None.
    """

    def __init__(self,
                 k_slots=256,
                 ctx_channels=256,
                 emb_dim=128,
                 score_tau=0.3,
                 match_dist=1.5,
                 sigma_obs=0.3,
                 sigma_growth=0.1,
                 sigma_floor=0.15,
                 sigma_decay=0.8,
                 vel_ema_old=0.7,
                 vel_ema_new=0.3,
                 conf_hit=0.2,
                 conf_decay=0.95,
                 conf_death=0.3,
                 conf_newborn=0.5,
                 age_max=5,
                 age_norm=5.0,
                 dt=1.0,
                 pc_range=None):
        super().__init__()
        self.k_slots = int(k_slots)
        self.ctx_channels = int(ctx_channels)
        self.emb_dim = int(emb_dim)
        self.score_tau = float(score_tau)
        self.match_dist = float(match_dist)
        self.sigma_obs = float(sigma_obs)
        self.sigma_growth = float(sigma_growth)
        self.sigma_floor = float(sigma_floor)
        self.sigma_decay = float(sigma_decay)
        self.vel_ema_old = float(vel_ema_old)
        self.vel_ema_new = float(vel_ema_new)
        self.conf_hit = float(conf_hit)
        self.conf_decay = float(conf_decay)
        self.conf_death = float(conf_death)
        self.conf_newborn = float(conf_newborn)
        self.age_max = int(age_max)
        self.age_norm = float(age_norm)
        self.dt = float(dt)
        self.pc_range = None if pc_range is None else list(
            map(float, pc_range))
        # Pooled card source: h + z + radar_occ at the candidate centre.
        self.ctx_feat_dim = 2 * self.ctx_channels + 1
        # Card: emb + [sigma_x, sigma_y, conf, age/age_norm, residual].
        self.card_dim = self.emb_dim + 5

        # The only trainable parameters (inputs always detached; see module
        # docstring). Zero-init = the whole CBM contribution is exactly zero
        # at init -> the enabled head is bit-identical to SGCB-v1.
        self.emb_proj = nn.Linear(self.ctx_feat_dim, self.emb_dim)
        self.ctx_proj = nn.Linear(self.card_dim, self.emb_dim)
        self.init_weights()

        # Slot state (plain tensors, lazily allocated; never Parameters).
        self._slot_anchor = None       # (B, K, 7) xyzwlhyaw belief box
        self._slot_vel = None          # (B, K, 2) per-frame displacement
        self._slot_feat = None         # (B, K, ctx_feat_dim) detached source
        self._slot_sigma = None        # (B, K, 2) position uncertainty
        self._slot_conf = None         # (B, K)
        self._slot_age = None          # (B, K)
        self._slot_res = None          # (B, K) last displacement residual
        self._slot_live = None         # (B, K) bool
        # Per-frame association result for the consumption gather:
        # list over B of (cand_ids, slot_ids) LongTensors (matched pairs).
        self._last_match = None
        # Mechanism statistics of the last observe/step (zero-training
        # probe instrumentation; SGDet3D++-style association statistics).
        self.last_step_stats = None

    # ------------------------------------------------------------------
    # init
    # ------------------------------------------------------------------
    def init_weights(self):
        """Re-assert the zero-init identity contract after any outer pass.

        Deadlock break (2026-11-10): both projections are zero-initialised
        and each is the other's only gradient source on the card-emb block
        (dL/dW_emb ~ W_ctx[:, :emb] = 0, dL/dW_ctx[:, :emb] ~ emb_all = 0),
        so training can never leave the all-zero state. Verified on the
        2026-11-09 run's checkpoints: emb_proj and the 128 ctx_proj emb
        columns were EXACTLY zero at ep2/ep4/ep6 while the 5 scalar columns
        trained (the module was a 5-scalar context in disguise). A tiny
        nonzero init on the ctx_proj emb columns keeps the FUNCTION at init
        identical (the card emb block is exactly zero, so those columns
        contribute nothing) but gives emb_proj a nonzero gradient on the
        first backward; once emb_all is nonzero, the ctx_proj emb columns
        unblock as well. Regression test: T12.
        """
        nn.init.zeros_(self.emb_proj.weight)
        nn.init.zeros_(self.emb_proj.bias)
        nn.init.zeros_(self.ctx_proj.weight)
        nn.init.zeros_(self.ctx_proj.bias)
        with torch.no_grad():
            self.ctx_proj.weight[:, :self.emb_dim].normal_(
                0.0, DEADLOCK_BREAK_STD)

    # ------------------------------------------------------------------
    # state lifecycle (fusion reset_state / reset_for_samples convention)
    # ------------------------------------------------------------------
    def _ensure_state(self, ref):
        """Allocate slot state for ``ref``'s batch/device/dtype if needed."""
        B = ref.size(0)
        if (self._slot_live is not None
                and self._slot_live.size(0) == B
                and self._slot_live.device == ref.device):
            return
        dev, dtype = ref.device, ref.dtype
        self._slot_anchor = torch.zeros(B, self.k_slots, 7, device=dev,
                                        dtype=dtype)
        self._slot_vel = torch.zeros(B, self.k_slots, 2, device=dev,
                                     dtype=dtype)
        self._slot_feat = torch.zeros(B, self.k_slots, self.ctx_feat_dim,
                                      device=dev, dtype=dtype)
        self._slot_sigma = torch.full((B, self.k_slots, 2), self.sigma_obs,
                                      device=dev, dtype=dtype)
        self._slot_conf = torch.zeros(B, self.k_slots, device=dev,
                                      dtype=dtype)
        self._slot_age = torch.zeros(B, self.k_slots, device=dev,
                                     dtype=dtype)
        self._slot_res = torch.zeros(B, self.k_slots, device=dev,
                                     dtype=dtype)
        self._slot_live = torch.zeros(B, self.k_slots, dtype=torch.bool,
                                      device=dev)

    def reset(self):
        """Sample-boundary reset (next to temporal_fusion.reset_state())."""
        self._slot_anchor = None
        self._slot_vel = None
        self._slot_feat = None
        self._slot_sigma = None
        self._slot_conf = None
        self._slot_age = None
        self._slot_res = None
        self._slot_live = None
        self._last_match = None
        self.last_step_stats = None

    def reset_samples(self, mask):
        """Clear the slots of the masked samples (invalid history frames).

        Same semantics as ``reset_for_samples`` on the fusion: the samples
        in ``mask`` lose their whole memory and re-observe as fresh on the
        next frame.
        """
        if self._slot_live is None:
            return
        mask = mask.to(device=self._slot_live.device, dtype=torch.bool)
        if not bool(mask.any()):
            return
        self._slot_live[mask] = False
        self._slot_conf[mask] = 0.0
        self._slot_age[mask] = 0.0
        self._slot_feat[mask] = 0.0
        self._slot_res[mask] = 0.0

    # ------------------------------------------------------------------
    # ctx feature pooling at candidate centres (pure readout, no_grad)
    # ------------------------------------------------------------------
    def pool_ctx(self, ctx, centres_xy):
        """Pool the published SGCB ctx maps at candidate centres.

        Grid conventions copied verbatim from ``SGCBRefiner._anchor_chunk``:
        h/z are ``[C, x, y]`` maps (grid = (norm_y, norm_x)), radar_occ is
        ``[C, y, x]``-aligned with the head input (grid = (norm_x, norm_y)).
        Runs under no_grad and returns a detached tensor.

        Returns:
            torch.Tensor: ``(B, N, ctx_feat_dim)`` detached pooled feature.
        """
        with torch.no_grad():
            B, N = centres_xy.shape[:2]
            outs = []
            if self.pc_range is not None:
                pc = self.pc_range
                u = (centres_xy[..., 0] - pc[0]) / (pc[3] - pc[0])
                v = (centres_xy[..., 1] - pc[1]) / (pc[4] - pc[1])
                grid_yx = torch.stack([v, u], dim=-1)      # h/z: [C, x, y]
                grid_xy = torch.stack([u, v], dim=-1)      # occ: [C, y, x]

                def pool(feat, grid):
                    out = F.grid_sample(
                        feat, grid.reshape(grid.size(0), -1, 1, 2),
                        mode='bilinear', padding_mode='zeros',
                        align_corners=False)               # (B, C, N, 1)
                    return out.reshape(out.size(0), out.size(1), N) \
                        .permute(0, 2, 1)                  # (B, N, C)

                if ctx is not None:
                    if 'h' in ctx:
                        outs.append(pool(ctx['h'].detach(), grid_yx))
                    if 'z' in ctx:
                        outs.append(pool(ctx['z'].detach(), grid_yx))
                    if 'radar_occ' in ctx:
                        outs.append(pool(ctx['radar_occ'].detach(),
                                         grid_xy))
            if not outs:
                # No range / no maps: zero source (card carries only the
                # scalars; emb_proj input stays detached zeros).
                ref = centres_xy
                outs.append(ref.new_zeros(B, N, self.ctx_feat_dim))
            feat = torch.cat(outs, dim=-1)
            if feat.size(-1) > self.ctx_feat_dim:
                # contract: h and z must both carry ctx_channels (the real
                # config has latent_dim == out_channels == 256); a wider
                # published state is a config bug, not something to silently
                # truncate
                raise RuntimeError(
                    f'pooled CBM ctx width {feat.size(-1)} exceeds the '
                    f'configured 2*ctx_channels+1 = {self.ctx_feat_dim}; '
                    'set sgcb.ctx_channels to the published h/z width '
                    '(latent_dim must equal out_channels)')
            if feat.size(-1) < self.ctx_feat_dim:
                feat = torch.cat([feat, feat.new_zeros(
                    B, N, self.ctx_feat_dim - feat.size(-1))], dim=-1)
            return feat.detach()

    # ------------------------------------------------------------------
    # association (greedy nearest neighbour, candidate-centric)
    # ------------------------------------------------------------------
    def _associate(self, cand_xy, slot_xy):
        """Greedy NN matching of candidates (score order) to live slots.

        Each candidate in turn claims its nearest not-yet-claimed live slot
        when the centre distance is within ``match_dist``. Returns
        ``(cand_ids, slot_ids)`` LongTensors of matched pairs.
        """
        n_live = slot_xy.size(0)
        if n_live == 0 or cand_xy.size(0) == 0:
            dev = cand_xy.device
            return (cand_xy.new_zeros(0, dtype=torch.long),
                    cand_xy.new_zeros(0, dtype=torch.long))
        taken = torch.zeros(n_live, dtype=torch.bool, device=cand_xy.device)
        c_ids, s_ids = [], []
        for i in range(cand_xy.size(0)):
            d = (slot_xy - cand_xy[i]).norm(dim=-1)        # (n_live,)
            d = d.masked_fill(taken, float('inf'))
            j = int(d.argmin())
            if float(d[j]) <= self.match_dist:
                taken[j] = True
                c_ids.append(i)
                s_ids.append(j)
        return (torch.tensor(c_ids, dtype=torch.long, device=cand_xy.device),
                torch.tensor(s_ids, dtype=torch.long, device=cand_xy.device))

    # ------------------------------------------------------------------
    # per-sample frame update (predict -> associate -> correct -> newborn
    # -> soft death); all writes detached
    # ------------------------------------------------------------------
    def _update_sample(self, b, boxes, probs, ctx):
        """One frame's memory update for sample ``b``.

        ``boxes`` (N, 7) / ``probs`` (N,) are detached decoded candidates;
        ``ctx`` is the published SGCB ctx dict for pooling card features.
        """
        live = self._slot_live[b]
        n_live = int(live.sum())
        self._last_match[b] = (
            boxes.new_zeros(0, dtype=torch.long),
            boxes.new_zeros(0, dtype=torch.long))

        # ---- 1. PREDICT (every live slot) ------------------------------
        if n_live > 0:
            idx = live.nonzero(as_tuple=False).reshape(-1)
            self._slot_anchor[b, idx, :2] = (
                self._slot_anchor[b, idx, :2]
                + self._slot_vel[b, idx] * self.dt)
            self._slot_sigma[b, idx] = (
                self._slot_sigma[b, idx] + self.sigma_growth)
            self._slot_age[b, idx] = self._slot_age[b, idx] + 1.0

        # ---- 2. candidates: score gate + top-K -------------------------
        # Always score-desc order: the association claims slots in score
        # order and the newborn loop early-exits at the first candidate
        # below the median (index order would break that contract when the
        # candidate set fits inside K).
        cand_mask = probs > self.score_tau
        cand_ids = cand_mask.nonzero(as_tuple=False).reshape(-1)
        if cand_ids.numel() > 0:
            order = probs[cand_ids].argsort(descending=True)
            cand_ids = cand_ids[order][:self.k_slots]
        cand_boxes = boxes[cand_ids]                       # (n_c, 7)
        cand_xy = cand_boxes[:, :2]
        # pool_ctx expects the grid batch to match the ctx maps' batch:
        # slice this sample's maps (the update runs per sample); ctx=None
        # (memory-only usage) falls back to pool_ctx's zero source
        if cand_ids.numel() > 0:
            ctx_b = None if ctx is None else {
                k: v[b:b + 1] for k, v in ctx.items()}
            cand_feat = self.pool_ctx(
                ctx_b, cand_boxes[:, :2].unsqueeze(0))[0]  # (n_c, feat)
        else:
            cand_feat = None

        # ---- 3. ASSOCIATE + CORRECT (matched slots) --------------------
        newly_born = torch.zeros(self.k_slots, dtype=torch.bool,
                                 device=boxes.device)
        if n_live > 0 and cand_ids.numel() > 0:
            live_idx = live.nonzero(as_tuple=False).reshape(-1)
            slot_xy = self._slot_anchor[b, live_idx, :2]
            c_ids, s_local = self._associate(cand_xy, slot_xy)
            if c_ids.numel() > 0:
                s_ids = live_idx[s_local]                  # absolute slot ids
                self._last_match[b] = (cand_ids[c_ids], s_ids)
                obs_xy = cand_xy[c_ids]                    # (m, 2)
                pred_xy = self._slot_anchor[b, s_ids, :2]
                prev_xy = pred_xy - self._slot_vel[b, s_ids] * self.dt
                # Precision-weighted position blend (sigma_obs fixed).
                w_b = 1.0 / (self._slot_sigma[b, s_ids] ** 2)   # (m, 2)
                w_o = 1.0 / (self.sigma_obs ** 2)
                post_xy = (w_b * pred_xy + w_o * obs_xy) / (w_b + w_o)
                self._slot_anchor[b, s_ids, :2] = post_xy
                # z/wlh/yaw: the frozen uncertainty model covers xy only;
                # the remaining dims take the observation directly.
                self._slot_anchor[b, s_ids, 2:] = cand_boxes[c_ids, 2:]
                # Velocity EMA on the raw per-frame displacement.
                self._slot_vel[b, s_ids] = (
                    self.vel_ema_old * self._slot_vel[b, s_ids]
                    + self.vel_ema_new * (obs_xy - prev_xy))
                self._slot_conf[b, s_ids] = torch.clamp(
                    self._slot_conf[b, s_ids] + self.conf_hit, max=1.0)
                self._slot_sigma[b, s_ids] = torch.clamp(
                    self.sigma_decay * self._slot_sigma[b, s_ids],
                    min=self.sigma_floor)
                self._slot_res[b, s_ids] = (obs_xy - pred_xy) \
                    .norm(dim=-1)
                # Detached write of this frame's pooled ctx feature (P2).
                self._slot_feat[b, s_ids] = cand_feat[c_ids]

        # ---- 4. NEWBORN (unmatched candidates above median conf) -------
        matched_mask = torch.zeros(cand_ids.numel(), dtype=torch.bool,
                                   device=boxes.device)
        matched_cand = self._last_match[b][0]
        if matched_cand.numel() > 0:
            matched_mask = (cand_ids.unsqueeze(1) ==
                            matched_cand.unsqueeze(0)).any(dim=1)
        free = (~live).nonzero(as_tuple=False).reshape(-1)
        n_newborn = 0
        if cand_ids.numel() > 0 and free.numel() > 0:
            unmatched_ids = cand_ids[~matched_mask]
            unmatched_boxes = cand_boxes[~matched_mask]
            unmatched_feat = (cand_feat[~matched_mask]
                              if cand_feat is not None else None)
            if n_live > 0:
                # Median over the live slots' confidence as of NOW (after
                # CORRECT); a newborn must beat the median incumbent.
                # torch.quantile (linear interpolation) = the standard
                # median; torch.median alone returns the LOWER middle for
                # even counts, which would weaken the gate.
                median_conf = float(torch.quantile(
                    self._slot_conf[b, live], 0.5))
            else:
                median_conf = -float('inf')     # empty memory: all pass
            # cand_ids are in score-desc order, so the loop can stop at the
            # first candidate below the median.
            for i in range(unmatched_ids.numel()):
                if free.numel() == 0:
                    break
                if float(probs[unmatched_ids[i]]) <= median_conf:
                    break
                j = int(free[0])
                free = free[1:]
                self._slot_anchor[b, j] = unmatched_boxes[i]
                self._slot_vel[b, j] = 0.0
                self._slot_feat[b, j] = unmatched_feat[i]
                self._slot_sigma[b, j] = self.sigma_obs
                self._slot_conf[b, j] = self.conf_newborn
                self._slot_age[b, j] = 0.0
                self._slot_res[b, j] = 0.0
                self._slot_live[b, j] = True
                newly_born[j] = True
                n_newborn += 1

        # ---- 5. SOFT DEATH (unmatched live slots; newborns exempt) -----
        live_now = self._slot_live[b] & ~newly_born
        matched_slots_now = torch.zeros(self.k_slots, dtype=torch.bool,
                                        device=boxes.device)
        if self._last_match[b][1].numel() > 0:
            matched_slots_now[self._last_match[b][1]] = True
        unmatched_live = live_now & ~matched_slots_now
        idx = unmatched_live.nonzero(as_tuple=False).reshape(-1)
        n_evicted = 0
        if idx.numel() > 0:
            self._slot_conf[b, idx] = (
                self._slot_conf[b, idx] * self.conf_decay)
            dead = (self._slot_conf[b, idx] < self.conf_death) | \
                (self._slot_age[b, idx] > self.age_max)
            self._slot_live[b, idx[dead]] = False
            n_evicted = int(dead.sum())

        return dict(
            n_candidates=int(cand_ids.numel()),
            n_matched=int(self._last_match[b][0].numel()),
            n_newborn=n_newborn,
            n_evicted=n_evicted,
            n_slots=int(self._slot_live[b].sum()),
        )

    # ------------------------------------------------------------------
    # frame entry points
    # ------------------------------------------------------------------
    def observe(self, decoded, scores, ctx, sample_valid=None):
        """Burn-in frame: no-grad candidate observation (memory update only).

        Args:
            decoded (torch.Tensor): ``(B, N, 7)`` decoded candidates.
            scores (torch.Tensor): ``(B, N)`` per-anchor max-class sigmoid
                probability.
            ctx (dict): Published SGCB ctx (``h``, ``z``, ``radar_occ``).
            sample_valid (torch.Tensor | None): ``(B,)`` validity; invalid
                samples are cleared instead of observed (mirrors
                ``reset_for_samples``).
        """
        with torch.no_grad():
            decoded = decoded.detach()
            scores = scores.detach()
            self._ensure_state(decoded)
            B = decoded.size(0)
            self._last_match = [None] * B
            stats = []
            if sample_valid is not None:
                valid = sample_valid.to(device=decoded.device,
                                        dtype=torch.bool)
                if bool((~valid).any()):
                    self.reset_samples(~valid)
            else:
                valid = decoded.new_ones(B, dtype=torch.bool)
            for b in range(B):
                if not bool(valid[b]):
                    self._last_match[b] = (
                        decoded.new_zeros(0, dtype=torch.long),
                        decoded.new_zeros(0, dtype=torch.long))
                    continue
                stats.append(self._update_sample(
                    b, decoded[b], scores[b], ctx))
            self.last_step_stats = self._merge_stats(stats)

    def step_and_gather(self, decoded, scores, ctx, sample_valid=None):
        """Scoring frame: full memory update, then per-anchor card gather.

        Returns the SPARSE consumption payload for the SGCB refiner:
        ``(flat_idx, cards)`` where ``flat_idx`` (M,) are ``b * N + a``
        indices of the matched candidate anchors and ``cards`` (M,
        card_dim) are their belief cards. Anchors without a matched slot
        are simply absent (the refiner fills their trunk columns with the
        projection of the zero card, exactly zero at init). The gather is
        restricted to the associated candidate set: matching is defined by
        the ASSOCIATE step, and v1 does not touch cls scores or assignment
        (frozen design).

        emb_proj runs on the whole slot table every call (also when no
        slot is alive) so every CBM parameter participates in every
        training forward (DDP friendliness, T7).
        """
        with torch.no_grad():
            decoded = decoded.detach()
            scores = scores.detach()
            self._ensure_state(decoded)
            B, N = decoded.shape[:2]
            self._last_match = [None] * B
            stats = []
            for b in range(B):
                stats.append(self._update_sample(
                    b, decoded[b], scores[b], ctx))
            self.last_step_stats = self._merge_stats(stats)
        # Consumption (outside no_grad: emb_proj is the trainable emb
        # encoder; its input is the detached stored source feature).
        emb_all = self.emb_proj(self._slot_feat)           # (B, K, emb)
        scal = torch.cat([
            self._slot_sigma,
            self._slot_conf.unsqueeze(-1),
            (self._slot_age / self.age_norm).unsqueeze(-1),
            self._slot_res.unsqueeze(-1),
        ], dim=-1)                                          # (B, K, 5)
        cards_all = torch.cat([emb_all, scal], dim=-1)      # (B, K, card)
        flat_idx, card_rows = [], []
        for b in range(B):
            c_ids, s_ids = self._last_match[b]
            if c_ids.numel() > 0:
                flat_idx.append(c_ids + b * N)
                card_rows.append(cards_all[b, s_ids])
        if flat_idx:
            flat = torch.cat(flat_idx).long()
            cards = torch.cat(card_rows)
        else:
            # empty payload with the right (M, card_dim) shape
            flat = decoded.new_zeros(0, dtype=torch.long)
            cards = cards_all[:0].reshape(0, self.card_dim)
        return flat, cards

    @staticmethod
    def _merge_stats(stats):
        if not stats:
            return None
        keys = stats[0].keys()
        return {k: sum(s[k] for s in stats) for k in keys}

    # ------------------------------------------------------------------
    # consumption projection (called inside the refiner chunks)
    # ------------------------------------------------------------------
    def project_ctx(self, cards):
        """Project card features to the cbm trunk columns (trainable).

        ``cards`` is a detached-or-graph-free input built from buffers;
        the projection layer is the only gradient-carrying stage (its own
        parameters receive gradients, nothing flows back into the memory
        state or the features the card was pooled from).

        DDP participation shim: on iterations with NO matched card the
        chunk rows are zero and only ctx_proj would sit in the loss graph.
        An exactly-zero emb_proj term (finite output times literal 0.0,
        then +0.0 -- exact-identity for every finite tensor) keeps
        emb_proj inside EVERY chunk's forward graph, so
        find_unused_parameters=False stays safe for the CBM additions
        without touching any loss term or changing any value.
        """
        proj = self.ctx_proj(cards)
        proj = proj + 0.0 * self.emb_proj(
            cards.new_zeros(1, self.ctx_feat_dim)).sum()
        return proj
