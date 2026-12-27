"""Object-level BEV RSSM state with directional free-nats KL terms.

This module only owns the per-object transition and posterior correction. It
does not own query lifecycle, losses outside the latent KL, or reconstruction.
The caller supplies history through :meth:`predict`; only :meth:`update` sees
the current observation.
"""

import math

import torch

from ..object_query.state import ObjectQueryRSSM


class ObjectBEVRSSM(ObjectQueryRSSM):
    """Gaussian object RSSM for a ``[B, K, ...]`` BEV query bank.

    The transition, posterior network, sampling rule, and public
    ``predict``/``update`` signatures are inherited from
    :class:`~me_rssm.object_query.state.ObjectQueryRSSM`.  This variant changes
    the standard-deviation parameterization and decomposes the latent KL into
    prior-only (``dyn``) and posterior-only (``rep``) directional terms.

    The returned ``kl`` is an unweighted per-query latent loss.  The outer model
    is responsible for applying the common ``kl_weight`` (0.001).

    Args:
        feature_dim: Object feature width and observation channel width.
        hidden_dim: Deterministic recurrent state width.
        latent_dim: Stochastic state width.
        anchor_dim: Caller-supplied anchor encoding width.
        mode: ``'rssm'`` or the matched ``'deterministic'`` control.
        min_std: Lower standard-deviation bound.
        max_std: Upper standard-deviation bound.
        init_std: Initial standard deviation at a zero raw log-std head.
        free_nats: Per-query free-nats floor applied after summing latents.
    """

    def __init__(self, feature_dim=128, hidden_dim=128, latent_dim=32,
                 anchor_dim=8, mode='rssm', min_std=0.1, max_std=1.0,
                 init_std=0.5, free_nats=1.0):
        min_std = float(min_std)
        max_std = float(max_std)
        init_std = float(init_std)
        free_nats = float(free_nats)
        if not 0.0 < min_std < max_std:
            raise ValueError('min_std and max_std must satisfy '
                             '0 < min_std < max_std')
        if not min_std < init_std < max_std:
            raise ValueError('init_std must lie strictly inside '
                             '(min_std, max_std)')
        if not math.isfinite(free_nats) or free_nats < 0.0:
            raise ValueError('free_nats must be finite and non-negative')

        # _init_log_std_heads() is called from the parent constructor, so these
        # attributes must exist before super().__init__().
        self.min_std = min_std
        self.max_std = max_std
        self.init_std = init_std
        self.free_nats = free_nats
        super().__init__(
            feature_dim=feature_dim,
            hidden_dim=hidden_dim,
            latent_dim=latent_dim,
            anchor_dim=anchor_dim,
            mode=mode,
            min_std=min_std,
        )

        self.dyn_weight = 1.0
        self.rep_weight = 0.1

    def _init_log_std_heads(self):
        """Initialize both heads to ``init_std`` at zero pre-activation."""
        fraction = ((self.init_std - self.min_std)
                    / (self.max_std - self.min_std))
        bias = math.log(fraction / (1.0 - fraction))
        for head in (self.prior_log_std, self.posterior_log_std):
            torch.nn.init.zeros_(head.weight)
            torch.nn.init.constant_(head.bias, bias)

    def _constrain_log_std(self, raw):
        """Smoothly map an unconstrained value into ``[min_std, max_std]``."""
        std = self.min_std + (
            self.max_std - self.min_std) * torch.sigmoid(raw)
        return torch.log(std)

    @staticmethod
    def _diagonal_kl_per_dim(mu_q, log_std_q, mu_p, log_std_p):
        """Return per-latent Gaussian KL without reducing the latent axis."""
        var_ratio = torch.exp(2.0 * (log_std_q - log_std_p))
        mean_term = ((mu_q - mu_p).square()
                     * torch.exp(-2.0 * log_std_p))
        kl = 0.5 * (var_ratio + mean_term - 1.0
                    + 2.0 * (log_std_p - log_std_q))
        return kl.clamp_min(0.0)

    def _kl_terms(self, mu_q, log_std_q, mu_p, log_std_p):
        """Build directional per-query KL terms and detached diagnostics.

        ``dyn = KL(sg(q) || p)`` sends gradients only to the prior.
        ``rep = KL(q || sg(p))`` sends gradients only to the posterior.  Both
        are summed over latent dimensions before the per-query free-nats floor.
        """
        raw_per_dim = self._diagonal_kl_per_dim(
            mu_q, log_std_q, mu_p, log_std_p)
        dyn_per_dim = self._diagonal_kl_per_dim(
            mu_q.detach(), log_std_q.detach(), mu_p, log_std_p)
        rep_per_dim = self._diagonal_kl_per_dim(
            mu_q, log_std_q, mu_p.detach(), log_std_p.detach())

        kl_raw = raw_per_dim.sum(dim=-1)
        kl_dyn = dyn_per_dim.sum(dim=-1)
        kl_rep = rep_per_dim.sum(dim=-1)
        kl = (self.dyn_weight
              * torch.clamp(kl_dyn, min=self.free_nats)
              + self.rep_weight
              * torch.clamp(kl_rep, min=self.free_nats))

        if kl_raw.numel():
            free_nats_fraction = (
                kl_raw.detach() < self.free_nats).to(
                    dtype=kl_raw.dtype).mean()
        else:
            free_nats_fraction = kl_raw.new_zeros(())
        return {
            'kl': kl,
            'kl_raw': kl_raw,
            'kl_dyn': kl_dyn,
            'kl_rep': kl_rep,
            'kl_per_dim': raw_per_dim.detach(),
            'free_nats_fraction': free_nats_fraction.detach(),
        }

    def update(self, prior, observation, deterministic=None):
        """Correct a prior with one current observation and directional KL."""
        output = super().update(
            prior, observation, deterministic=deterministic)
        mu_q = output['mu_q']
        log_std_q = output['log_std_q']
        mu_p = output['mu_p']
        log_std_p = output['log_std_p']

        if log_std_q.numel():
            posterior_std_mean = torch.exp(log_std_q).mean().detach()
        else:
            posterior_std_mean = log_std_q.new_zeros(())

        if self.mode == 'deterministic':
            batch, num_queries = mu_q.shape[:2]
            zero_query = mu_q.new_zeros(batch, num_queries)
            output.update({
                'kl': zero_query,
                'kl_raw': zero_query,
                'kl_dyn': zero_query,
                'kl_rep': zero_query,
                'kl_per_dim': mu_q.new_zeros(
                    batch, num_queries, self.latent_dim),
                'free_nats_fraction': mu_q.new_zeros(()),
                'posterior_std_mean': posterior_std_mean,
            })
            return output

        terms = self._kl_terms(mu_q, log_std_q, mu_p, log_std_p)
        output.update(terms)
        output['posterior_std_mean'] = posterior_std_mean
        return output


__all__ = ['ObjectBEVRSSM']
