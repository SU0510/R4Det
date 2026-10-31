"""Posterior-delta predictor consumed by the detection readout.

The A-4 oracle probe showed that a small fraction (alpha=0.25) of the
next-frame posterior delta carries useful current-frame detection information,
while replacing the posterior outright is catastrophic.  This module turns
that counterfactual into a deployable mechanism:

    delta_hat_t = g([h_t, mu_p_t])
    z_future_hat_t = z_t + alpha * delta_hat_t
    output = feat + output_proj(z_future_hat_t)
    L_delta = SmoothL1(delta_hat_t, sg(z_{t+1} - z_t))

The predictor is the only new trainable computation.  During no-grad history
burn-in, detached ``(h_t, mu_p_t, z_t)`` states are cached.  On the next
grad-enabled frame, the predictor is recomputed for those cached states and
scored against the detached posterior delta.  This gives each adjacent folded
transition a predictor gradient without retaining the perception backbone
graph.  Buffers are cleared at sequence boundaries and for invalid samples.

The inherited absolute next-frame observation predictor is disabled
(``pred_weight=0``).  Detection keeps the standard ``output_proj(z)`` path;
there is no PPR, JEPA target, future observation reconstruction, or rollout.
The first version deliberately has no explicit flow warp: A-4 supports a
fixed small latent-delta interpolation, while a forward flow field would add a
second untested variable.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from mmcv.cnn import xavier_init
from mmcv.runner import auto_fp16

from mmdet3d.models.builder import FUSION_LAYERS
from mmdet3d.models.fusion_layers.rssm_fusion import (
    BalancedPredictiveRSSMFusion,
)


@FUSION_LAYERS.register_module()
class PosteriorDeltaReadoutRSSMFusion(BalancedPredictiveRSSMFusion):
    """Predict next-posterior deltas and feed the bounded forecast to readout."""

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3,
        latent_dim=None,
        hidden_dim=64,
        action_dim=2,
        kl_scale=1.0,
        free_nats=0.0,
        min_std=0.1,
        init_std=0.2,
        beta_dyn=1.0,
        beta_rep=0.1,
        free_nats_per_cell=1.0,
        pred_weight=0.0,
        delta_weight=1.0,
        delta_alpha=0.25,
        norm_cfg=dict(type='BN', requires_grad=True),
        act_cfg=dict(type='ReLU', inplace=True),
        align_kernel_size=3,
        align_deform_groups=1,
        align_z_state=True,
        init_cfg=None,
    ):
        if float(pred_weight) != 0.0:
            raise ValueError(
                'PosteriorDeltaReadoutRSSMFusion disables the inherited '
                f'absolute predictor; pred_weight must be 0, got {pred_weight!r}')
        for name, value, low in (
                ('delta_weight', delta_weight, 0.0),
                ('delta_alpha', delta_alpha, 0.0)):
            if not math.isfinite(float(value)) or float(value) < low:
                raise ValueError(
                    f'{name} must be finite and >= {low}; got {value!r}')
        if float(delta_alpha) > 1.0:
            raise ValueError(
                f'delta_alpha must be <= 1; got {delta_alpha!r}')

        self.delta_weight = float(delta_weight)
        self.delta_alpha = float(delta_alpha)
        self._delta_prev_h = None
        self._delta_prev_mu_p = None
        self._delta_prev_z = None
        self._delta_prev_valid = None

        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
            action_dim=action_dim,
            kl_scale=kl_scale,
            free_nats=free_nats,
            min_std=min_std,
            init_std=init_std,
            beta_dyn=beta_dyn,
            beta_rep=beta_rep,
            free_nats_per_cell=free_nats_per_cell,
            pred_weight=0.0,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg,
            align_kernel_size=align_kernel_size,
            align_deform_groups=align_deform_groups,
            align_z_state=align_z_state,
            init_cfg=init_cfg,
        )

        delta_in = self.channels + self.latent_dim
        self.posterior_delta_predictor = nn.Sequential(
            nn.Conv2d(delta_in, hidden_dim, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, self.latent_dim, 3, padding=1),
        )
        xavier_init(self.posterior_delta_predictor[0],
                    distribution='uniform')
        # Step zero is bit-identical to the inherited output_proj(z_t) readout.
        nn.init.zeros_(self.posterior_delta_predictor[-1].weight)
        nn.init.zeros_(self.posterior_delta_predictor[-1].bias)

    def _clear_delta_history(self):
        self._delta_prev_h = None
        self._delta_prev_mu_p = None
        self._delta_prev_z = None
        self._delta_prev_valid = None

    def reset_state(self):
        super().reset_state()
        self._clear_delta_history()

    def reset_for_samples(self, mask):
        super().reset_for_samples(mask)
        if self._delta_prev_valid is None:
            return
        mask = mask.to(
            device=self._delta_prev_valid.device, dtype=torch.bool)
        self._delta_prev_valid = self._delta_prev_valid & ~mask
        expanded = mask[:, None, None, None]
        self._delta_prev_h = torch.where(
            expanded, torch.zeros_like(self._delta_prev_h),
            self._delta_prev_h)
        self._delta_prev_mu_p = torch.where(
            expanded, torch.zeros_like(self._delta_prev_mu_p),
            self._delta_prev_mu_p)
        self._delta_prev_z = torch.where(
            expanded, torch.zeros_like(self._delta_prev_z),
            self._delta_prev_z)

    def _delta_predict(self, h_t, mu_p):
        return self.posterior_delta_predictor(
            torch.cat([h_t, mu_p], dim=1))

    def _score_previous_delta(self, feat, z_t, sample_valid):
        """Score ``t-1 -> t`` from cached detached state and current target."""
        paired_valid = sample_valid & self._delta_prev_valid
        valid_f = paired_valid.to(dtype=feat.dtype)
        target = (z_t.detach() - self._delta_prev_z).detach()
        pred = self._delta_predict(self._delta_prev_h, self._delta_prev_mu_p)
        raw = F.smooth_l1_loss(pred, target, reduction='none')
        raw = raw.flatten(1).mean(dim=1)
        per_sample_loss = raw * valid_f
        count = valid_f.sum()
        if float(count) > 0:
            loss = per_sample_loss.sum() / count
            elements = (
                count * self.latent_dim * feat.shape[-2] * feat.shape[-1])
            pred_rms = torch.sqrt(
                (pred.detach().float().square().flatten(1).sum(1)
                 * valid_f).sum() / elements)
            target_rms = torch.sqrt(
                (target.float().square().flatten(1).sum(1)
                 * valid_f).sum() / elements)
        else:
            loss = feat.new_zeros(())
            pred_rms = feat.new_zeros(())
            target_rms = feat.new_zeros(())
        return loss, per_sample_loss, pred_rms, target_rms, count

    @auto_fp16(apply_to=['feat', 'velocity'])
    def forward(self, feat, velocity=None, use_posterior=True,
                deterministic=True, detach_state=True, sample_valid=None):
        output, reconstruction, latent_loss, h_t, z_t, stats = super().forward(
            feat, velocity=velocity, use_posterior=use_posterior,
            deterministic=deterministic, detach_state=detach_state,
            sample_valid=sample_valid)

        B = feat.shape[0]
        if sample_valid is None:
            sample_valid = feat.new_ones(B, dtype=torch.bool)
        else:
            sample_valid = sample_valid.to(
                device=feat.device, dtype=torch.bool)

        if (self._delta_prev_z is not None
                and (self._delta_prev_z.shape[0] != B
                     or self._delta_prev_z.shape[-2:] != feat.shape[-2:])):
            self._clear_delta_history()

        mu_p = self.prior_mu(h_t)
        delta_hat = self._delta_predict(h_t, mu_p)
        z_future_hat = z_t + self.delta_alpha * delta_hat
        delta_output = self.output_proj(z_future_hat) + feat

        delta_loss = feat.new_zeros(())
        delta_loss_per_sample = feat.new_zeros(B)
        delta_pred_rms = delta_hat.detach().float().square().mean(
            dim=(1, 2, 3)).sqrt().mean()
        delta_target_rms = feat.new_zeros(())
        delta_valid_count = feat.new_zeros(())

        if self.training:
            if torch.is_grad_enabled() and self._delta_prev_z is not None:
                (delta_loss, delta_loss_per_sample, record_pred_rms,
                 delta_target_rms, delta_valid_count) = \
                    self._score_previous_delta(feat, z_t, sample_valid)
                if float(delta_valid_count) > 0:
                    delta_pred_rms = record_pred_rms

            self._delta_prev_h = h_t.detach()
            self._delta_prev_mu_p = mu_p.detach()
            self._delta_prev_z = z_t.detach()
            self._delta_prev_valid = sample_valid.clone()
        else:
            self._clear_delta_history()

        stats['stat_delta_pred_loss'] = delta_loss.detach()
        stats['stat_delta_pred_weighted_mean'] = (
            self.delta_weight * delta_loss.detach())
        stats['stat_delta_pred_rms'] = delta_pred_rms.detach()
        stats['stat_delta_target_rms'] = delta_target_rms.detach()
        stats['stat_delta_valid_transitions'] = delta_valid_count.detach()
        stats['stat_delta_readout_z_shift_rms'] = (
            self.delta_alpha * delta_hat.detach().float().square().mean(
                dim=(1, 2, 3)).sqrt().mean())
        stats['stat_delta_readout_feature_delta_rms'] = (
            delta_output.detach() - output.detach()).float().square().mean(
                dim=(1, 2, 3)).sqrt().mean()

        total_latent_loss = latent_loss + self.delta_weight * delta_loss
        if self._last_latent_loss_per_sample is not None:
            self._last_latent_loss_per_sample = (
                self._last_latent_loss_per_sample
                + self.delta_weight * delta_loss_per_sample)

        return (delta_output, reconstruction, total_latent_loss,
                h_t, z_t, stats)
