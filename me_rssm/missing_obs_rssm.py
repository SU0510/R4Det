"""Missing-observation predictive RSSM (screen arm, prereg 2026-10-26).

Preregistration: docs/missing_obs_prereg_20261026.md.

Why this class exists
---------------------
DP-0 (docs/training_runs_full.md section 160) dropped the *latent* on
p=0.25 of (sample, frame) pairs. Its pre-registered mechanism gate failed
at ep8, and the diagnostics located the cause: the fusion output is

    output = feat + output_proj(z)

and ``feat`` -- the current frame's fused BEV -- survives the drop, so
"dropping the observation" only removed the RSSM's residual correction.
The cheapest way to satisfy the task loss on a dropped sample is then to
shrink that correction (kl_raw fell 0.39 -> 0.22, below the free-bits
floor; prior std 0.239 -> 0.194), not to make the prior predictive. The
latent's static component also inflated 4.8x while its frame-to-frame
change stayed put, which raises every predictor's r2 and leaves
persistence nearly unbeatable (section 160.8).

This class moves the pressure to where it can bite: on a dropped sample
the detector no longer receives the current frame's observation as the
residual base. ``missing_base`` selects what stands in for it:

    'prev'   the previous frame's *pre-fusion* BEV feature, detached.
             The base still carries the static scene, so the residual is
             exactly the frame-to-frame change the prior must predict.
    'zeros'  nothing at all (the observation is lost outright; reference
             arm, not run yet).
    'off'    DP-0 behaviour -- the base stays the current feat (A/B).

Everything else is inherited unbranched from ObsDropPredictiveRSSMFusion:
p=0.25, balanced KL (dyn 1.0 / rep 0.1), per-element free bits 0.5,
innovation-target prediction. That keeps the delta against DP-0 a single
structural variable.

The previous base is detached on purpose: for a dropped sample the only
trainable route from the loss to the output is then the prior. Rows
without a usable previous base (first frame of a window, or a sequence
that just reset) fall back to the current feat and are counted in
``stat_blackout_fallback_frac`` -- taking away the only observation a
sample ever had would be an impossible task, not a stronger one.

Logging-only additions (no weights, no loss terms): the innovation
target's RMS and its explained-energy fraction ``stat_innov_r2``, so
``stat_pred_loss`` becomes interpretable instead of a bare smooth_l1
number (DP-0 gap, section 160.9).

Interface contract with R4Det is unchanged: forward returns
(output, reconstruction, latent_loss, h_t, z_t, stats); index 2 is the
combined objective; ``_last_latent_loss_per_sample`` carries the same
objective per sample for the folded-history loss, with dropped samples
contributing zero latent objective.
"""

import torch
import torch.nn.functional as F

from mmcv.runner import auto_fp16

from mmdet3d.models.builder import FUSION_LAYERS
from .drop_pred_rssm import ObsDropPredictiveRSSMFusion


@FUSION_LAYERS.register_module()
class MissingObsPredictiveRSSMFusion(ObsDropPredictiveRSSMFusion):
    """DP-0 with the residual base removed on dropped samples.

    Args:
        missing_base (str): what replaces the current frame's ``feat`` as
            the residual base for dropped samples. ``'prev'`` uses the
            previous frame's detached pre-fusion BEV feature, ``'zeros'``
            removes the base entirely, ``'off'`` reproduces DP-0.
        All other args are inherited from ObsDropPredictiveRSSMFusion.
    """

    def __init__(self, missing_base='prev', *args, **kwargs):
        if missing_base not in ('prev', 'zeros', 'off'):
            raise ValueError(
                "missing_base must be one of 'prev', 'zeros', 'off'; got "
                f'{missing_base!r}')
        self.missing_base = missing_base
        self._prev_base = None
        self._prev_base_valid = None
        super().__init__(*args, **kwargs)

    # ------------------------------------------------------------------ #
    # State / buffer management                                           #
    # ------------------------------------------------------------------ #
    def reset_state(self):
        super().reset_state()
        self._prev_base = None
        self._prev_base_valid = None

    def reset_for_samples(self, mask):
        super().reset_for_samples(mask)
        if self._prev_base_valid is not None:
            mask = mask.to(
                device=self._prev_base_valid.device, dtype=torch.bool)
            self._prev_base_valid = self._prev_base_valid & ~mask
            if not bool(self._prev_base_valid.any()):
                self._prev_base = None

    # ------------------------------------------------------------------ #
    # Forward                                                             #
    # ------------------------------------------------------------------ #
    @auto_fp16(apply_to=['feat', 'velocity'])
    def forward(self, feat, velocity=None, use_posterior=True,
                deterministic=True, detach_state=True, sample_valid=None):
        """Process ONE frame. Same contract as DP-0 / the parent class."""
        B, C, H, W = feat.shape

        if self.use_action:
            if velocity is None:
                velocity = torch.zeros(
                    B, self.action_dim, device=feat.device)
            velocity_map = velocity[:, :, None, None].expand(
                B, self.action_dim, H, W)
        else:
            velocity_map = None

        # ---- state init (clear prediction + base buffers) ----------------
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
            self._pred_prev_e = None
            self._pred_buffer_valid = None
            self._prev_base = None
            self._prev_base_valid = None

        if sample_valid is None:
            sample_valid = feat.new_ones(B, dtype=torch.bool)
        else:
            if sample_valid.shape != (B,):
                raise ValueError(
                    'sample_valid must have one entry per batch sample: '
                    f'{tuple(sample_valid.shape)} vs {(B,)}')
            sample_valid = sample_valid.to(
                device=feat.device, dtype=torch.bool)

        # ---- observation drop decision (training only) -------------------
        if (self.training and self.obs_drop_prob > 0 and use_posterior):
            drop = (
                torch.rand(B, device=feat.device) < self.obs_drop_prob)
            obs_mask = sample_valid & ~drop
        else:
            drop = None
            obs_mask = sample_valid

        # ---- motion-aware alignment --------------------------------------
        h_aligned = self._deform_align(
            self.h_state, feat,
            self.align_h_offset_mask, self.align_h_deform_conv)
        if self.align_z_state:
            z_aligned = self._deform_align(
                self.z_state, feat,
                self.align_z_offset_mask, self.align_z_deform_conv)
        else:
            z_aligned = self.z_state

        # ---- 1. transition -----------------------------------------------
        if self.use_action:
            x = torch.cat([z_aligned, velocity_map], dim=1)
        else:
            x = z_aligned
        h_t = self.transition(x, h_aligned)

        # ---- 2. prior -----------------------------------------------------
        mu_p = self.prior_mu(h_t)
        logstd_p = self.prior_logstd(h_t)

        # ---- 3. encode observation ----------------------------------------
        e_t = self.encoder(feat)

        # ---- 4. posterior --------------------------------------------------
        mu_q = self.posterior_mu(torch.cat([h_t, e_t], dim=1))
        logstd_q = self.posterior_logstd(torch.cat([h_t, e_t], dim=1))

        # ---- 5. innovation prediction (before buffers rotate) -------------
        pred_loss = feat.new_zeros(())
        pred_loss_per_sample = feat.new_zeros(B)
        innov_target_rms = feat.new_zeros(())
        innov_r2 = feat.new_zeros(())
        if self.training and self.pred_weight > 0:
            e_hat_innov = self.next_frame_predictor(
                torch.cat([h_t, mu_p], dim=1))
            if self._pred_buffer is not None:
                target = e_t.detach() - self._pred_prev_e
                paired_valid = sample_valid & self._pred_buffer_valid
                pred_raw = F.smooth_l1_loss(
                    self._pred_buffer, target, reduction='none')
                pred_raw = pred_raw.flatten(1).mean(dim=1)
                pred_loss_per_sample = torch.where(
                    paired_valid, pred_raw,
                    torch.zeros_like(pred_raw))
                if sample_valid.any():
                    pred_loss = pred_loss_per_sample[sample_valid].mean()
                if bool(paired_valid.any()):
                    tgt = target[paired_valid]
                    pred = self._pred_buffer.detach()[paired_valid]
                    tgt_ms = tgt.square().mean()
                    innov_target_rms = tgt_ms.sqrt()
                    if float(tgt_ms) > 0.0:
                        innov_r2 = 1.0 - (pred - tgt).square().mean() / tgt_ms
            self._pred_buffer = e_hat_innov
            self._pred_prev_e = e_t.detach()
            self._pred_buffer_valid = sample_valid.clone()
        else:
            self._pred_buffer = None
            self._pred_prev_e = None
            self._pred_buffer_valid = None

        # ---- 6. select z_t (per-sample posterior/prior mix) ----------------
        if use_posterior:
            z_q = mu_q if deterministic else self.sample(mu_q, logstd_q)
            if drop is not None and bool(drop.any()):
                z_p = mu_p if deterministic else self.sample(mu_p, logstd_p)
                z_t = torch.where(
                    drop[:, None, None, None], z_p, z_q)
            else:
                z_t = z_q
        else:
            z_t = mu_p if deterministic else self.sample(mu_p, logstd_p)

        # ---- 7. balanced KL over the observation-kept population ----------
        kl_loss_scalar, stats = self.kl_loss(
            mu_q, logstd_q, mu_p, logstd_p, sample_valid=obs_mask)

        # ---- 8. reconstruction / output ------------------------------------
        reconstruction = self.decoder(torch.cat([h_t, z_t], dim=1))
        residual = self.output_proj(z_t)
        output = residual + feat

        # Single structural delta against DP-0: on a dropped sample the
        # detector does not get this frame's observation as the base.
        blackout_frac = feat.new_zeros(())
        fallback_frac = feat.new_zeros(())
        if (self.missing_base != 'off' and drop is not None
                and bool(drop.any())):
            if self.missing_base == 'zeros':
                base = torch.zeros_like(feat)
                base_ready = sample_valid
            else:  # 'prev'
                if self._prev_base is None:
                    base = feat
                    base_ready = feat.new_zeros(B, dtype=torch.bool)
                else:
                    prev_ready = self._prev_base_valid.to(
                        device=feat.device, dtype=torch.bool)
                    base = torch.where(
                        prev_ready[:, None, None, None], self._prev_base, feat)
                    base_ready = prev_ready
            blackout = drop & base_ready & sample_valid
            output = torch.where(
                blackout[:, None, None, None], residual + base, output)
            blackout_frac = blackout.float().mean().detach()
            fallback_frac = (
                (drop & ~base_ready).float().mean().detach())

        # ---- 9. store state -------------------------------------------------
        if self.missing_base == 'prev':
            # Detached: for a dropped sample the prior must be the only
            # trainable route to the output.
            self._prev_base = feat.detach()
            self._prev_base_valid = sample_valid.detach().clone()
        if detach_state:
            self.h_state = h_t.detach()
            self.z_state = z_t.detach()
        else:
            self.h_state = h_t
            self.z_state = z_t

        # ---- 10. combined index-2 objective ---------------------------------
        latent_per_sample = (
            self._last_kl_per_sample * self.kl_scale
            + self.pred_weight * pred_loss_per_sample)
        latent_per_sample = torch.where(
            obs_mask, latent_per_sample, torch.zeros_like(latent_per_sample))
        latent_loss = (
            latent_per_sample[sample_valid].mean()
            if bool(sample_valid.any()) else latent_per_sample.sum())
        self._last_latent_loss_per_sample = latent_per_sample

        stats['stat_pred_loss'] = pred_loss.detach()
        stats['stat_obs_drop_frac'] = (
            (~obs_mask).float().mean().detach() if self.training
            else feat.new_zeros(()))
        stats['stat_kl_scaled_mean'] = kl_loss_scalar.detach() * self.kl_scale
        stats['stat_pred_weighted_mean'] = (
            pred_loss.detach() * self.pred_weight)
        stats['stat_blackout_frac'] = blackout_frac
        stats['stat_blackout_fallback_frac'] = fallback_frac
        stats['stat_innov_target_rms'] = innov_target_rms.detach()
        stats['stat_innov_r2'] = innov_r2.detach()
        return (output, reconstruction, latent_loss, h_t, z_t, stats)
