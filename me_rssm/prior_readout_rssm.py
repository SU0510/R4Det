"""Predictive Prior Readout RSSM (PPR, screen arm 2026-10-27).

The mainline fusion exposes the detection path through

    output = feat + output_proj(z_t),

where ``z_t`` is the posterior mean in deterministic inference.  This keeps
the prior out of the detector's forward path: the posterior sees the current
observation, while the prior is trained mainly by KL.  The historical prior
probes repeatedly found that this is not enough to make the prior predictive.

This arm makes the prior mean a first-class detection input without changing
the recurrent model or adding an auxiliary forecasting loss:

    raw_t = Conv3x3(Conv1x1([h_t, mu_p]))
    r_t   = residual_scale * raw_t / RMS(raw_t)
    output = feat + r_t

``RMS`` is taken over all channel/spatial elements of each sample, so every
sample receives the same residual RMS (``residual_scale``) and the residual
cannot grow by simply increasing the readout weights.  The posterior is still
used exactly as before for KL, reconstruction, and the recurrent ``z_state``.
No observation dropping, JEPA target, or prediction objective is introduced.

The 1x1 projection first reduces the 2C concatenated input to C; the final 3x3
therefore operates at the original width instead of nearly doubling the
readout FLOPs.  Both convolutions are Xavier-initialised.

Preregistration: docs/predictive_prior_readout_prereg_20261027.md.
"""

import math

import torch
import torch.nn as nn

from mmcv.cnn import xavier_init
from mmcv.runner import auto_fp16

from mmdet3d.models.builder import FUSION_LAYERS
from mmdet3d.models.fusion_layers.rssm_fusion import (
    MotionAlignedRSSMFusion,
)


@FUSION_LAYERS.register_module()
class PredictivePriorReadoutRSSMFusion(MotionAlignedRSSMFusion):
    """Motion-aligned RSSM whose detector residual reads ``h_t`` and ``mu_p``.

    Args:
        residual_scale: Fixed RMS of the normalised readout residual.
        rms_eps: Positive RMS floor used to keep the normalisation finite.
        All other arguments are inherited from MotionAlignedRSSMFusion.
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

        # Parent creates the recurrent model and its original latent readout.
        # The latter is replaced below; all recurrent parameters stay intact.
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
            norm_cfg=norm_cfg,
            act_cfg=act_cfg,
            align_kernel_size=align_kernel_size,
            align_deform_groups=align_deform_groups,
            align_z_state=align_z_state,
            init_cfg=init_cfg
        )

        # Name kept as ``output_proj`` so the fusion interface remains the
        # detection residual entry point.  Its input is now [h_t, mu_p].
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
        self.rssm_index2_loss_key = 'loss_rssm_latent'
        self._init_prior_readout_weights()

    def _init_prior_readout_weights(self):
        output_proj = getattr(self, 'output_proj', None)
        if not isinstance(output_proj, nn.Sequential):
            # During the parent constructor's virtual init_weights() call the
            # original latent readout still exists.  The final replacement is
            # initialised explicitly after super().__init__().
            return
        for module in output_proj:
            if isinstance(module, nn.Conv2d):
                xavier_init(module, distribution='uniform')

    def init_weights(self):
        super().init_weights()
        self._init_prior_readout_weights()

    @auto_fp16(apply_to=['feat', 'velocity'])
    def forward(self, feat, velocity=None, use_posterior=True,
                deterministic=True, detach_state=True):
        """Process one frame and return the unchanged six-value contract."""
        B, C, H, W = feat.shape

        if self.use_action:
            if velocity is None:
                velocity = torch.zeros(
                    B, self.action_dim, device=feat.device)
            velocity_map = velocity[:, :, None, None].expand(
                B, self.action_dim, H, W)
        else:
            velocity_map = None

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

        kl, stats = self.kl_loss(mu_q, logstd_q, mu_p, logstd_p)
        reconstruction = self.decoder(torch.cat([h_t, z_t], dim=1))

        # Detection reads the deterministic prior mean, never its sample.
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

        # Logging only: no detach is applied to the forward tensors above.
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

        latent_loss = kl * self.kl_scale
        self._last_latent_loss_per_sample = (
            self._last_kl_per_sample * self.kl_scale)
        return (output, reconstruction, latent_loss, h_t, z_t, stats)
