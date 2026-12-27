"""Stateless object-level RSSM state transitions.

The caller owns query identity, lifecycle, reset/mask/gather, and temporal
scheduling. This module only maps one object state to its next-frame prior and
then corrects that same prior with one current observation.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


class ObjectQueryRSSM(nn.Module):
    """Diagonal-Gaussian RSSM for a ``[B, K, ...]`` object query bank.

    ``predict`` is the only historical transition. It never accepts the current
    observation. ``update`` corrects one shared prior and does not retain any
    recurrent state between calls.

    Args:
        feature_dim: Object feature width and expected observation channel
            width ``C``. Also the width of the returned query features.
        hidden_dim: Deterministic recurrent state width.
        latent_dim: Stochastic state width.
        anchor_dim: Width of the caller-supplied anchor encoding.
        mode: ``'rssm'`` for posterior sampling/KL, or ``'deterministic'`` for
            the matched mean-only control with zero KL.
        min_std: Lower bound of every diagonal standard deviation.
    """

    def __init__(self, feature_dim=128, hidden_dim=128, latent_dim=32,
                 anchor_dim=8, mode='rssm', min_std=0.1):
        super().__init__()
        dims = dict(feature_dim=feature_dim, hidden_dim=hidden_dim,
                    latent_dim=latent_dim, anchor_dim=anchor_dim)
        for name, value in dims.items():
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError('{} must be a positive integer'.format(name))
        if mode not in ('rssm', 'deterministic'):
            raise ValueError("mode must be 'rssm' or 'deterministic'")
        min_std = float(min_std)
        if not 0.0 < min_std < 1.0:
            raise ValueError('min_std must be in (0, 1)')

        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.anchor_dim = anchor_dim
        self.mode = mode
        self.min_std = min_std
        self.min_log_std = math.log(min_std)

        self.transition = nn.GRUCell(latent_dim + anchor_dim, hidden_dim)
        self.prior_mu = nn.Linear(hidden_dim, latent_dim)
        self.prior_log_std = nn.Linear(hidden_dim, latent_dim)
        self.prior_feature = nn.Linear(hidden_dim, feature_dim)

        self.observation_proj = nn.Linear(feature_dim, hidden_dim)
        self.posterior_trunk = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.posterior_mu = nn.Linear(hidden_dim, latent_dim)
        self.posterior_log_std = nn.Linear(hidden_dim, latent_dim)
        self.posterior_feature = nn.Linear(hidden_dim + latent_dim,
                                           feature_dim)

        self._init_log_std_heads()

    def _init_log_std_heads(self):
        for head in (self.prior_log_std, self.posterior_log_std):
            nn.init.constant_(head.bias, self.min_log_std - 4.0)

    def _check_object_tensor(self, value, name, last_dim):
        if not isinstance(value, torch.Tensor):
            raise ValueError('{} must be a torch.Tensor'.format(name))
        if value.dim() != 3:
            raise ValueError('{} must have shape [B, K, {}]'.format(
                name, last_dim))
        if value.shape[-1] != last_dim:
            raise ValueError('{} last dimension must be {}, got {}'.format(
                name, last_dim, value.shape[-1]))
        if not value.is_floating_point():
            raise ValueError('{} must have a floating dtype'.format(name))
        return value.shape[0], value.shape[1]

    @staticmethod
    def _check_same_layout(**tensors):
        items = list(tensors.items())
        first_name, first = items[0]
        for name, value in items[1:]:
            if value.device != first.device:
                raise ValueError('{} and {} must share a device'.format(
                    first_name, name))
            if value.dtype != first.dtype:
                raise ValueError('{} and {} must share a dtype'.format(
                    first_name, name))

    def _constrain_log_std(self, raw):
        # Smoothly lower-bound std at min_std and cap it at 1.
        return torch.clamp(
            self.min_log_std + F.softplus(raw - self.min_log_std), max=0.0)

    def predict(self, h_prev, z_prev, anchor_encoding):
        """Predict the next prior from history only.

        Returns:
            dict with ``h``, ``mu_p``, ``log_std_p``, and ``feature``, all
            shaped ``[B, K, dim]``.
        """
        batch, num_queries = self._check_object_tensor(
            h_prev, 'h_prev', self.hidden_dim)
        z_batch, z_queries = self._check_object_tensor(
            z_prev, 'z_prev', self.latent_dim)
        a_batch, a_queries = self._check_object_tensor(
            anchor_encoding, 'anchor_encoding', self.anchor_dim)
        if (batch, num_queries) != (z_batch, z_queries) or \
                (batch, num_queries) != (a_batch, a_queries):
            raise ValueError('h_prev, z_prev, and anchor_encoding must '
                             'share [B, K]')
        self._check_same_layout(h_prev=h_prev, z_prev=z_prev,
                                anchor_encoding=anchor_encoding)

        gru_input = torch.cat([z_prev, anchor_encoding], dim=-1)
        h_prior = self.transition(
            gru_input.reshape(batch * num_queries,
                              self.latent_dim + self.anchor_dim),
            h_prev.reshape(batch * num_queries, self.hidden_dim),
        ).reshape(batch, num_queries, self.hidden_dim)
        mu_p = self.prior_mu(h_prior)
        log_std_p = self._constrain_log_std(self.prior_log_std(h_prior))
        feature = self.prior_feature(h_prior)
        return {
            'h': h_prior,
            'mu_p': mu_p,
            'log_std_p': log_std_p,
            'feature': feature,
        }

    def update(self, prior, observation, deterministic=None):
        """Correct one prior with the current object observation.

        The observation must be ``[B, K, feature_dim]``. Reusing ``prior`` for
        several decoder layers does not advance time because this method keeps
        no recurrent state and never mutates ``prior``.

        Returns:
            dict with ``h``, ``z``, ``mu_q``, ``log_std_q``, ``mu_p``,
            ``log_std_p``, ``feature``, and per-query ``kl`` shaped ``[B, K]``.
        """
        if not isinstance(prior, dict):
            raise ValueError('prior must be the dict returned by predict')
        required = ('h', 'mu_p', 'log_std_p')
        missing = [key for key in required if key not in prior]
        if missing:
            raise ValueError('prior is missing keys: {}'.format(missing))
        if deterministic is not None and not isinstance(deterministic, bool):
            raise ValueError('deterministic must be bool or None')

        h_prior = prior['h']
        mu_p = prior['mu_p']
        log_std_p = prior['log_std_p']
        batch, num_queries = self._check_object_tensor(
            h_prior, 'prior[h]', self.hidden_dim)
        p_batch, p_queries = self._check_object_tensor(
            mu_p, 'prior[mu_p]', self.latent_dim)
        lp_batch, lp_queries = self._check_object_tensor(
            log_std_p, 'prior[log_std_p]', self.latent_dim)
        if (batch, num_queries) != (p_batch, p_queries) or \
                (batch, num_queries) != (lp_batch, lp_queries):
            raise ValueError('prior tensors must share [B, K]')

        if not isinstance(observation, torch.Tensor):
            raise ValueError('observation must be a torch.Tensor')
        if observation.dim() != 3:
            raise ValueError('observation must have shape [B, K, C]')
        if observation.shape[:2] != (batch, num_queries):
            raise ValueError('observation [B, K] must match prior')
        if observation.shape[-1] != self.feature_dim:
            raise ValueError(
                'observation C must equal feature_dim={}, got {}'.format(
                    self.feature_dim, observation.shape[-1]))
        if not observation.is_floating_point():
            raise ValueError('observation must have a floating dtype')
        self._check_same_layout(
            h_prior=h_prior, mu_p=mu_p, log_std_p=log_std_p,
            observation=observation)

        obs_embedding = self.observation_proj(
            observation.reshape(batch * num_queries, self.feature_dim))
        posterior_input = torch.cat([
            h_prior.reshape(batch * num_queries, self.hidden_dim),
            obs_embedding,
        ], dim=-1)
        posterior_hidden = self.posterior_trunk(posterior_input)
        mu_q = self.posterior_mu(posterior_hidden).reshape(
            batch, num_queries, self.latent_dim)
        log_std_q = self._constrain_log_std(
            self.posterior_log_std(posterior_hidden)).reshape(
                batch, num_queries, self.latent_dim)

        if self.mode == 'deterministic':
            z = mu_q
            kl = h_prior.new_zeros(batch, num_queries)
        else:
            use_mean = (not self.training) if deterministic is None \
                else deterministic
            z = mu_q if use_mean else self._sample(mu_q, log_std_q)
            kl = self._diagonal_kl(mu_q, log_std_q, mu_p, log_std_p)

        feature = self.posterior_feature(torch.cat([h_prior, z], dim=-1))
        return {
            'h': h_prior,
            'z': z,
            'mu_q': mu_q,
            'log_std_q': log_std_q,
            'mu_p': mu_p,
            'log_std_p': log_std_p,
            'feature': feature,
            'kl': kl,
        }

    @staticmethod
    def _sample(mu, log_std):
        return mu + torch.randn_like(log_std) * torch.exp(log_std)

    @staticmethod
    def _diagonal_kl(mu_q, log_std_q, mu_p, log_std_p):
        """KL(N(mu_q, std_q) || N(mu_p, std_p)), summed per query."""
        var_ratio = torch.exp(2.0 * (log_std_q - log_std_p))
        mean_term = (mu_q - mu_p).square() * torch.exp(-2.0 * log_std_p)
        kl_element = 0.5 * (var_ratio + mean_term - 1.0
                            + 2.0 * (log_std_p - log_std_q))
        return kl_element.clamp_min(0.0).sum(dim=-1)


__all__ = ['ObjectQueryRSSM']
