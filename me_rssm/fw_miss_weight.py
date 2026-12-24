"""fw v2 component D2: miss-weighted existence rows (docs/
fw_v2_design_20261210.md section 3, probe GO #12).

The night probe (fwv1 ep14 x section-276 deployment dump, 600 batches)
showed the training head is near-blind on hard positives: existence AUC
0.590 on the hardest quarter vs 0.888 on easy ones (logit gap -2.84),
while the state still carries the information (linear probe 0.699).
D2 tilts the existence-write POSITIVE rows toward the hard ones so the
write supervision concentrates where the state is still missing.

Difficulty source (legality: the collapse law bans LABEL-SEMANTIC
targets, not row-level weights -- the design pins the source to the
detector's own prediction): the det head's own ``conv_cls`` read on the
source-frame BEV feature, sampled object-addressed at the GT center
(same grid convention as ``sample_object_states``).  For row i of class
c::

    s_i = max_a sigmoid(conv_cls(feat_tau))[a, c_i]     (detached)
    d_i = 1 - s_i
    w_i = clip((1 - tilt) + tilt * d_i / mean_pos(d), w_lo, w_hi)
    w_i <- w_i * n_pos / sum(w_pos)          (mean-preserving, positives)

Negative and invalid rows keep weight 1: the probe's blind spot is the
hard-POSITIVE pool, and preserving the negative mass keeps the
pos_weight contract of the v1 loss untouched.  All tensors are
detached -- the weights are constants w.r.t. autograd.

The guard's measurement mini-pass applies these weights (they are part
of the loss definition, i.e. the plant) but NOT the guard's own class
weights (the controller must not observe itself).
"""
import torch
import torch.nn.functional as F

__all__ = ['MissWeight']


class MissWeight:
    """Positive-row difficulty tilt for the existence write loss."""

    def __init__(self, enabled=True, tilt=0.5, w_lo=0.5, w_hi=2.0,
                 num_classes=4):
        if not 0.0 <= tilt <= 1.0:
            raise ValueError(f'miss_weight tilt must be in [0, 1], '
                             f'got {tilt}')
        if not 0.0 < w_lo <= 1.0 or not 1.0 <= w_hi:
            raise ValueError(f'miss_weight w_lo/w_hi must satisfy '
                             f'0 < w_lo <= 1 <= w_hi, got {w_lo}/{w_hi}')
        if int(num_classes) < 1:
            raise ValueError('miss_weight num_classes must be >= 1')
        self.enabled = bool(enabled)
        self.tilt = float(tilt)
        self.w_lo = float(w_lo)
        self.w_hi = float(w_hi)
        self.num_classes = int(num_classes)
        # last-call diagnostics (surfaced as stats by the fusion)
        self.last_mean = None
        self.last_min = None
        self.last_max = None
        self.last_fallback = False

    # ------------------------------------------------------------------
    # difficulty readout
    # ------------------------------------------------------------------
    def difficulty(self, head, feat, target):
        """Per-row confidence s_i from the det head's conv_cls on feat.

        Runs under no_grad; any failure returns None (the caller then
        uses uniform weights -- D2 must never break training).
        """
        try:
            conv_cls = head.conv_cls
            if feat.shape[1] != conv_cls.in_channels:
                raise ValueError(
                    f'difficulty head channel mismatch: feat '
                    f'{feat.shape[1]} vs conv_cls {conv_cls.in_channels}')
            n_c = self.num_classes
            with torch.no_grad():
                cls_map = conv_cls(feat)  # (B, A * n_c, H, W)
                a = cls_map.shape[1] // n_c
                if a * n_c != cls_map.shape[1]:
                    raise ValueError(
                        f'conv_cls channels {cls_map.shape[1]} not '
                        f'divisible by num_classes {n_c}')
                probs = torch.sigmoid(cls_map)
                # (B, A, n_c, H, W) -> per-class max over anchor slots
                probs = probs.reshape(
                    cls_map.shape[0], a, n_c, *cls_map.shape[-2:])
                probs = probs.amax(dim=1)  # (B, n_c, H, W)
                centers = target['centers']
                sample_ids = target['sample_ids']
                if centers.numel() == 0:
                    return probs.new_zeros((0,))
                cid = target.get('labels_cls')
                cid = torch.as_tensor(cid).detach().reshape(-1).to(
                    device=probs.device, dtype=torch.long)
                if cid.numel() != centers.shape[0]:
                    raise ValueError(
                        'labels_cls length does not match centers')
                pc = target['point_cloud_range']
                x_min, y_min, _, x_max, y_max, _ = pc
                grid_x = (centers[:, 1] - y_min) / (y_max - y_min) * 2 - 1
                grid_y = (centers[:, 0] - x_min) / (x_max - x_min) * 2 - 1
                grid = torch.stack((grid_x, grid_y), dim=-1).clamp(-1, 1)
                scores = []
                for b in range(probs.shape[0]):
                    idx = torch.nonzero(
                        sample_ids == b, as_tuple=False).flatten()
                    if idx.numel() == 0:
                        continue
                    sample_grid = grid[idx][None, :, None, :]
                    # sample every class channel, then gather each row's
                    # own class: one grid_sample instead of per-class
                    sampled = F.grid_sample(
                        probs[b:b + 1], sample_grid,
                        align_corners=False)[0, :, :, 0]  # (n_c, n_b)
                    rows_cls = cid[idx]
                    scores.append(
                        sampled.gather(0, rows_cls[None, :])[0])
                if not scores:
                    return probs.new_zeros((0,))
                return torch.cat(scores, dim=0)
        except Exception:
            self.last_fallback = True
            return None

    # ------------------------------------------------------------------
    # row weights
    # ------------------------------------------------------------------
    def row_weights(self, scores, labels, valid=None):
        """Per-row element weights (pre-valid-mask aligned, detached).

        Positives get the difficulty tilt (mean 1 over VALID positives
        after clip renormalisation); negatives and -- when ``valid`` is
        given -- invalid rows keep weight 1.  ``scores`` may be None
        (fallback: uniform).
        """
        labels = torch.as_tensor(labels).detach().reshape(-1).float()
        n = labels.numel()
        w = torch.ones(n, device=labels.device)
        pos = labels > 0.5
        if valid is not None:
            valid = torch.as_tensor(valid).detach().reshape(-1).bool()
            pos = pos & valid
        self.last_fallback = False
        if scores is None or n == 0 or int(pos.sum()) == 0:
            self._record(w)
            return w
        scores = torch.as_tensor(scores).detach().reshape(-1).to(
            device=w.device, dtype=w.dtype)
        if scores.numel() != n:
            self.last_fallback = True
            self._record(w)
            return w
        d = (1.0 - scores).clamp(0.0, 1.0)
        d_pos = d[pos]
        mean_d = d_pos.mean()
        if float(mean_d) <= 1e-6:
            # degenerate (head fully confident): uniform is the honest
            # limit of the tilt
            self._record(w)
            return w
        u = torch.ones_like(w)
        u[pos] = d[pos] / mean_d
        w_pos = ((1.0 - self.tilt) + self.tilt * u[pos]).clamp(
            self.w_lo, self.w_hi)
        # mean-preserving renormalisation over the tilted positives
        w_pos = w_pos * (float(pos.sum()) / w_pos.sum().clamp_min(1e-8))
        w[pos] = w_pos
        self._record(w)
        return w

    def _record(self, w):
        if w.numel() == 0:
            # Empty row set (n==0 batch): no weights exist; record the
            # identity stats (all-ones limit) so the log channel stays
            # finite. .min() on an empty tensor raises and killed the run
            # twice (2026-12-10/11, runs doc §306).
            self.last_mean = 1.0
            self.last_min = 1.0
            self.last_max = 1.0
            return
        self.last_mean = float(w.mean())
        self.last_min = float(w.min())
        self.last_max = float(w.max())
