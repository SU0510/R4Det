"""BalancedPredictive-v1 KL with the PPR prior-mean detection readout.

This arm keeps the BalancedPredictiveRSSMFusion v1 training bundle

    KL(dyn) + 0.1 * KL(rep), per-cell free-bits, and next-frame prediction

and replaces its detection readout with the Predictive Prior Readout (PPR)
formula

    raw_t = Conv3x3(Conv1x1([h_t, mu_p]))
    output = feat + 0.05 * raw_t / RMS(raw_t).

It is deliberately a bundle arm relative to PPR: KL balancing, per-cell
free-bits, and future prediction are switched together because they define the
existing ``BalancedPredictiveRSSMFusion`` v1 recipe.  It must not be described
as a single-variable KL-balancing ablation.

Preregistration: docs/balanced_prior_readout_prereg_20261028.md.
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
class BalancedPredictivePriorReadoutRSSMFusion(
        BalancedPredictiveRSSMFusion):
    """BalancedPredictive v1 bundle plus the PPR prior-mean readout.

    Args:
        residual_scale: Fixed per-sample RMS of the PPR residual.
        rms_eps: Positive RMS floor for the PPR normalisation.
        All other arguments are inherited from BalancedPredictiveRSSMFusion.
    """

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
        pred_weight=1.0,
        residual_scale=0.05,
        rms_eps=1e-6,
        norm_cfg=dict(type='BN', requires_grad=True),
        act_cfg=dict(type='ReLU', inplace=True),
        align_kernel_size=3,
        align_deform_groups=1,
        align_z_state=True,
        init_cfg=None
    ):
        if not math.isfinite(float(residual_scale)) or residual_scale <= 0:
            raise ValueError(
                'residual_scale must be finite and > 0; got '
                f'{residual_scale!r}')
        if not math.isfinite(float(rms_eps)) or rms_eps <= 0:
            raise ValueError(
                f'rms_eps must be finite and > 0; got {rms_eps!r}')

        self.residual_scale = float(residual_scale)
        self.rms_eps = float(rms_eps)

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
            pred_weight=pred_weight,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg,
            align_kernel_size=align_kernel_size,
            align_deform_groups=align_deform_groups,
            align_z_state=align_z_state,
            init_cfg=init_cfg,
        )

        # Replace the parent's z_t readout.  The name ``output_proj`` is kept
        # because the detector and checkpoint policy use it as the readout
        # entry point.
        self.output_proj = nn.Sequential(
            nn.Conv2d(
                out_channels + self.latent_dim,
                out_channels,
                kernel_size=1,
            ),
            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1,
            ),
        )
        self._init_prior_readout_weights()

    def _init_prior_readout_weights(self):
        output_proj = getattr(self, 'output_proj', None)
        if not isinstance(output_proj, nn.Sequential):
            return
        for module in output_proj:
            if isinstance(module, nn.Conv2d):
                xavier_init(module, distribution='uniform')

    def init_weights(self):
        super().init_weights()
        self._init_prior_readout_weights()

    @auto_fp16(apply_to=['feat', 'velocity'])
    def forward(self, feat, velocity=None, use_posterior=True,
                deterministic=True, detach_state=True, sample_valid=None):
        """Process one frame and return the six-value fusion contract."""
        B, C, H, W = feat.shape

        if self.use_action:
            if velocity is None:
                velocity = torch.zeros(
                    B, self.action_dim, device=feat.device)
            velocity_map = velocity[:, :, None, None].expand(
                B, self.action_dim, H, W)
        else:
            velocity_map = None

        # Clear the prediction buffer when a new sequence shape starts.
        if (self.h_state is None
                or tuple(self.h_state.shape) != (B, self.channels, H, W)
                or self.h_state.device != feat.device
                or self.h_state.dtype != feat.dtype):
            self.h_state = torch.zeros(
                B, self.channels, H, W,
                device=feat.device, dtype=feat.dtype)
            self.z_state = torch.zeros(
                B, self.latent_dim, H, W,
                device=feat.device, dtype=feat.dtype)
            self._pred_buffer = None
            self._pred_buffer_valid = None

        if sample_valid is None:
            sample_valid = feat.new_ones(B, dtype=torch.bool)
        else:
            if sample_valid.shape != (B,):
                raise ValueError(
                    'sample_valid must have one entry per batch sample: '
                    f'{tuple(sample_valid.shape)} vs {(B,)}')
            sample_valid = sample_valid.to(
                device=feat.device, dtype=torch.bool)

        h_aligned = self._deform_align(
            self.h_state, feat,
            self.align_h_offset_mask, self.align_h_deform_conv)
        if self.align_z_state:
            z_aligned = self._deform_align(
                self.z_state, feat,
                self.align_z_offset_mask, self.align_z_deform_conv)
        else:
            z_aligned = self.z_state

        if self.use_action:
            transition_input = torch.cat(
                [z_aligned, velocity_map], dim=1)
        else:
            transition_input = z_aligned
        h_t = self.transition(transition_input, h_aligned)

        mu_p = self.prior_mu(h_t)
        logstd_p = self.prior_logstd(h_t)

        e_t = self.encoder(feat)
        posterior_input = torch.cat([h_t, e_t], dim=1)
        mu_q = self.posterior_mu(posterior_input)
        logstd_q = self.posterior_logstd(posterior_input)

        if use_posterior:
            z_t = mu_q if deterministic else self.sample(mu_q, logstd_q)
        else:
            z_t = mu_p if deterministic else self.sample(mu_p, logstd_p)

        kl_loss, stats = self.kl_loss(
            mu_q, logstd_q, mu_p, logstd_p, sample_valid=sample_valid)

        # BalancedPredictive v1 future supervision: predict e_{t+1} from the
        # current prior state, scoring the prediction one frame later.
        pred_loss = feat.new_zeros(())
        pred_loss_per_sample = feat.new_zeros(B)
        if self.training and self.pred_weight > 0:
            e_hat_next = self.next_frame_predictor(
                torch.cat([h_t, mu_p], dim=1))
            if self._pred_buffer is not None:
                paired_valid = sample_valid
                if self._pred_buffer_valid is not None:
                    paired_valid = paired_valid & self._pred_buffer_valid
                pred_raw = F.smooth_l1_loss(
                    self._pred_buffer, e_t.detach(), reduction='none')
                pred_raw = pred_raw.flatten(1).mean(dim=1)
                pred_loss_per_sample = torch.where(
                    paired_valid, pred_raw,
                    torch.zeros_like(pred_raw))
                if sample_valid.any():
                    pred_loss = pred_loss_per_sample[sample_valid].mean()
            self._pred_buffer = e_hat_next
            self._pred_buffer_valid = sample_valid.clone()
        else:
            self._pred_buffer = None
            self._pred_buffer_valid = None

        stats['stat_pred_loss'] = pred_loss.detach()
        stats['stat_kl_scaled_mean'] = kl_loss.detach() * self.kl_scale
        stats['stat_kl_effective_mean'] = kl_loss.detach()
        stats['stat_pred_weighted_mean'] = (
            pred_loss.detach() * self.pred_weight)

        reconstruction = self.decoder(torch.cat([h_t, z_t], dim=1))

        # PPR detection readout: deterministic prior mean only, fixed RMS.
        raw_readout = self.output_proj(torch.cat([h_t, mu_p], dim=1))
        raw_rms = raw_readout.float().square().mean(
            dim=(1, 2, 3), keepdim=True).sqrt()
        denominator = raw_rms.clamp_min(self.rms_eps)
        residual = raw_readout * (
            self.residual_scale / denominator).to(raw_readout.dtype)
        output = feat + residual

        if detach_state:
            self.h_state = h_t.detach()
            self.z_state = z_t.detach()
        else:
            self.h_state = h_t
            self.z_state = z_t

        residual_rms = residual.detach().float().square().mean(
            dim=(1, 2, 3)).sqrt()
        feature_rms = feat.detach().float().square().mean(
            dim=(1, 2, 3)).sqrt()
        ratio = residual_rms / feature_rms.clamp_min(self.rms_eps)
        stats['stat_prior_readout_raw_rms'] = raw_rms.mean().detach()
        stats['stat_prior_readout_residual_rms'] = residual_rms.mean()
        stats['stat_prior_readout_feature_rms'] = feature_rms.mean()
        stats['stat_prior_readout_ratio'] = ratio.mean()
        stats['stat_prior_readout_floor_frac'] = (
            raw_rms <= self.rms_eps).float().mean().detach()

        latent_loss = kl_loss * self.kl_scale
        if self.pred_weight > 0:
            latent_loss = latent_loss + self.pred_weight * pred_loss
        self._last_latent_loss_per_sample = (
            self._last_kl_per_sample * self.kl_scale
            + self.pred_weight * pred_loss_per_sample)

        return output, reconstruction, latent_loss, h_t, z_t, stats
