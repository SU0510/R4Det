"""Class-gradient guard for the fw v2 write package (component B).

Motivation (docs/fw_v2_design_20261210.md section 3 component B):
loss-level class balancing of auxiliary write supervision does NOT
control the damage channel -- evidence section 296 #6 (loss share
anti-correlates with damage: Car largest share yet +2.70; Truck smallest
yet -2.07) and section 1.4b (the h2 E2 neg_class_balance AMPLIFIES
rare-class negative gradients at high lr; that amplified share is what
hits Cyclist, -3.44 mid-run).  The guard therefore operates on MEASURED
per-class gradient shares of the write loss w.r.t. the shared write-graph
parameters and enforces a per-class NO-HARM CAP by multiplying each
class's rows with a weight w_c in [w_min, 1].

Semantics (frozen):
  * it is a CAP, not an equalizer: classes whose measured gradient share
    is within budget keep w_c = 1 (untouched);
  * modes:
      - 'share_cap':    bind when s_c > share_max (share of the TOTAL
                        write gradient);
      - 'amp_cap':      bind when s_c / l_c > amp_kappa (gradient share
                        vs loss share amplification);
      - 'det_ratio_cap': bind when s_c * |g_w|/|g_det| > tau, with the
                        pooled section-287 band standing in for the
                        per-batch det norm (band = (1/17, 1/13));
  * per-class gradient norms are measured on a detached mini-pass through
    the write path (fresh graph, no checkpoint wall, no p.grad pollution,
    BN running stats protected via the clone swap) every
    ``measure_every`` write iterations and EMA-smoothed;
  * the guard REPLACES loss-level neg_class_balance (never both).

The guard starts measuring only after ``warmup_iters`` write iterations
(early shares are noisy and the supply is still forming) and keeps
w_c = 1 until then.
"""

import numpy as np

MODES = ('share_cap', 'amp_cap', 'det_ratio_cap')


class ClassGradientGuard:
    """Per-class no-harm weight vector driven by measured gradient shares."""

    def __init__(self, num_classes=4, mode='share_cap', share_max=0.4,
                 amp_kappa=2.0, tau=0.1,
                 det_band=(1.0 / 17.0, 1.0 / 13.0),
                 w_min=0.05, ema_gamma=0.9, measure_every=1500,
                 warmup_iters=500):
        if mode not in MODES:
            raise ValueError(f'fw guard mode must be one of {MODES}, '
                             f'got {mode!r}')
        if not 0.0 < w_min <= 1.0:
            raise ValueError(f'fw guard w_min must be in (0, 1], got '
                             f'{w_min}')
        if share_max <= 0 or amp_kappa <= 0 or tau <= 0:
            raise ValueError('fw guard thresholds must be positive')
        if not 0.0 <= ema_gamma < 1.0:
            raise ValueError(f'fw guard ema_gamma must be in [0, 1), got '
                             f'{ema_gamma}')
        if int(measure_every) < 1:
            raise ValueError(f'fw guard measure_every must be >= 1, got '
                             f'{measure_every}')
        if int(warmup_iters) < 0:
            raise ValueError(f'fw guard warmup_iters must be >= 0, got '
                             f'{warmup_iters}')
        self.num_classes = int(num_classes)
        self.mode = mode
        self.share_max = float(share_max)
        self.amp_kappa = float(amp_kappa)
        self.tau = float(tau)
        self.det_band = (float(det_band[0]), float(det_band[1]))
        self.w_min = float(w_min)
        self.ema_gamma = float(ema_gamma)
        self.measure_every = int(measure_every)
        self.warmup_iters = int(warmup_iters)
        # state
        self.w = np.ones(self.num_classes, dtype=np.float64)
        self.ema_share = None          # per-class share of |g_w|, EMA'd
        self.ema_loss_share = None     # per-class loss share, EMA'd
        self.iters = 0                 # write iterations observed
        self.n_measures = 0
        self.next_measure_iter = int(warmup_iters)
        self.history = []              # (iter, shares list, w list)

    # ------------------------------------------------------------------
    # observation (called from the fusion at measure steps)
    # ------------------------------------------------------------------

    def observe(self, iter_index, class_grad_norms, class_loss_shares):
        """Feed one measurement; returns the updated weight vector.

        class_grad_norms: list/array of per-class |g_c| over ALL
        num_classes entries (0.0 for classes absent in the batch).
        class_loss_shares: per-class loss contribution, same length;
        entries may be None when the class was absent (treated as 0).
        """
        norms = np.asarray(class_grad_norms, dtype=np.float64)
        if norms.shape != (self.num_classes,):
            raise ValueError(
                f'fw guard observe expects {self.num_classes} per-class '
                f'entries, got shape {norms.shape}')
        shares_raw = np.asarray(
            [0.0 if ls is None else float(ls)
             for ls in class_loss_shares], dtype=np.float64)
        total = float(norms.sum())
        if total <= 0:
            return self.w
        shares = norms / total
        loss_shares = shares_raw / shares_raw.sum() \
            if shares_raw.sum() > 0 else np.zeros_like(shares)
        if self.ema_share is None:
            self.ema_share = shares
            self.ema_loss_share = loss_shares
        else:
            g = self.ema_gamma
            self.ema_share = g * self.ema_share + (1 - g) * shares
            self.ema_loss_share = g * self.ema_loss_share + \
                (1 - g) * loss_shares
        self.n_measures += 1
        self.next_measure_iter = int(iter_index) + self.measure_every
        self._update_w()
        self.history.append((int(iter_index),
                             [float(x) for x in self.ema_share],
                             [float(x) for x in self.w]))
        if len(self.history) > 200:
            self.history.pop(0)
        return self.w

    def _update_w(self):
        """Recompute w from the EMA'd shares (multiplicative, clipped)."""
        s = self.ema_share
        l = self.ema_loss_share
        new_w = np.ones_like(self.w)
        for c in range(self.num_classes):
            if self.mode == 'share_cap':
                budget = self.share_max
                ratio = s[c] / budget if budget > 0 else np.inf
            elif self.mode == 'amp_cap':
                # bind when the gradient share exceeds amp_kappa x the
                # (EMA'd) loss share; a class with ~zero loss share and
                # nonzero gradient share is the pathological case
                budget = self.amp_kappa * max(l[c], 1e-6)
                ratio = s[c] / budget
            else:  # det_ratio_cap
                # r_c = s_c * |g_w|/|g_det|; use the pessimistic (upper)
                # band edge so the cap binds conservatively
                r_c = s[c] * self.det_band[1]
                ratio = r_c / self.tau if self.tau > 0 else np.inf
            if ratio > 1.0:
                new_w[c] = max(1.0 / ratio, self.w_min)
        self.w = new_w

    # ------------------------------------------------------------------
    # consumption (called from the fusion on every write loss)
    # ------------------------------------------------------------------

    def active(self):
        return self.iters >= self.warmup_iters and \
            self.ema_share is not None

    def row_weights(self, class_ids, device=None, dtype=None):
        """Map per-row class ids to the guard weight vector (torch)."""
        import torch
        w = torch.as_tensor(self.w, dtype=torch.float32)
        if device is not None:
            w = w.to(device)
        if dtype is not None:
            w = w.to(dtype)
        ids = torch.as_tensor(class_ids).reshape(-1).long()
        return w[ids.clamp(0, self.num_classes - 1)]

    def should_measure(self, iter_index):
        """Measure when the schedule is due (first at warmup end, then
        every ``measure_every`` iterations after each measurement)."""
        return iter_index >= self.next_measure_iter

    def state_dict(self):
        return dict(w=self.w.tolist(),
                    ema_share=None if self.ema_share is None
                    else self.ema_share.tolist(),
                    ema_loss_share=None if self.ema_loss_share is None
                    else self.ema_loss_share.tolist(),
                    iters=self.iters, n_measures=self.n_measures,
                    history=self.history)

    def load_state_dict(self, sd):
        if not sd:
            return
        self.w = np.asarray(sd.get('w', self.w), dtype=np.float64)
        self.ema_share = None if sd.get('ema_share') is None \
            else np.asarray(sd['ema_share'], dtype=np.float64)
        self.ema_loss_share = None if sd.get('ema_loss_share') is None \
            else np.asarray(sd['ema_loss_share'], dtype=np.float64)
        self.iters = int(sd.get('iters', 0))
        self.n_measures = int(sd.get('n_measures', 0))
        self.history = list(sd.get('history', []))
