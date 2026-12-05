"""Observation-drop predictive RSSM (screen arm, prereg 2026-10-25).

Preregistration: docs/drop_pred_screen_prereg_20261025.md.

Why this class exists
---------------------
Section 107 of docs/training_runs_full.md established that the mainline
prior is not a predictor: on next-frame latent forecasting it loses to
plain persistence (cal_r2 0.4917 vs 0.5553, win 0.44), and arm P
(auxiliary prediction supervision on the prior) was archived as a loss
(107.8). BalancedPredictiveRSSM v1/v2 (sections 116/135) and MCI-Pred
(section 136) all failed their mechanism gates while the posterior kept
consuming e_t at every frame. Common root cause: nothing in training
ever requires a latent/output *without* the current observation, so the
prior is never load-bearing.

This class makes prediction load-bearing in the cheapest possible way:
during training, each (sample, frame) independently drops the
observation with probability ``obs_drop_prob``. For dropped samples the
posterior is denied e_t, the state/output path runs through the prior,
and every downstream loss (detection on the current frame,
reconstruction) still applies — so bad rollouts are punished by the
task itself. Evaluation never drops; the standard posterior path and
the section-107 probe operate unchanged.

Three changes over MotionAlignedRSSMFusion:
1. Observation dropping (training only, per-sample Bernoulli). Dropped
   samples take z from the prior and are excluded from the KL
   population; their only training signal is the task loss flowing
   through the prior path.
2. KL balancing (Dreamer): L_dyn = KL(sg(q)||p) * beta_dyn teaches the
   prior, L_rep = KL(q||sg(p)) * beta_rep constrains the posterior.
   Per-element free bits at ``free_nats`` (0.5 by default — the
   mainline measured per-element kl_raw ~0.4-0.6, so this floor sits at
   the centre of that distribution instead of clamping 99.5% of
   elements like the mainline's 1.0). No warm-up: the config must keep
   kl_scale = 1.0 and must NOT register KLScaleSchedulerHook (section
   107.9: with L_dyn stop-grad the ramp's rationale is void).
3. Innovation-target next-frame prediction: g(h_t, mu_p) predicts
   e_{t+1} - sg(e_t) under smooth_l1. Regressing the *change* removes
   the ~82% sample-independent common mode (section 104.37.5) that
   makes full-latent regression reward memorising the mean map.

Interface contract with R4Det is unchanged: forward returns
(output, reconstruction, latent_loss, h_t, z_t, stats); index 2 is the
combined objective (balanced KL + innovation prediction);
``_last_latent_loss_per_sample`` carries the same objective per sample
for the folded-history loss, with dropped samples contributing zero
latent objective (they are punished through the task loss instead).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from mmcv.runner import auto_fp16
from mmcv.cnn import ConvModule, xavier_init

from mmdet3d.models.builder import FUSION_LAYERS
from mmdet3d.models.fusion_layers.rssm_fusion import (
    MotionAlignedRSSMFusion,
)


@FUSION_LAYERS.register_module()
class ObsDropPredictiveRSSMFusion(MotionAlignedRSSMFusion):
    """Motion-aligned RSSM with observation dropping, KL balancing and
    innovation-target prediction (see module docstring / prereg).

    Args:
        obs_drop_prob (float): per-(sample, frame) drop probability,
            training only. 0 disables dropping and reduces the class to
            balanced KL + innovation prediction.
        beta_dyn / beta_rep (float): KL balancing weights.
        pred_weight (float): weight of the innovation prediction loss.
        All other args are inherited from MotionAlignedRSSMFusion.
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
        free_nats=0.5,
        min_std=0.1,
        init_std=0.2,
        obs_drop_prob=0.25,
        beta_dyn=1.0,
        beta_rep=0.1,
        pred_weight=1.0,
        align_kernel_size=3,
        align_deform_groups=1,
        align_z_state=True,
        norm_cfg=dict(type='BN', requires_grad=True),
        act_cfg=dict(type='ReLU', inplace=True),
        init_cfg=None
    ):
        self.obs_drop_prob = obs_drop_prob
        self.beta_dyn = beta_dyn
        self.beta_rep = beta_rep
        self.pred_weight = pred_weight
        # Index 2 of forward() is the combined objective
        # ``kl_scale * balanced_KL + pred_weight * innovation``, not a
        # bare KL. The detector logs it through this key truthfully.
        self.rssm_index2_loss_key = 'loss_rssm_latent'
        self._pred_buffer = None
        self._pred_prev_e = None
        self._pred_buffer_valid = None
        # Opt in to the detector's per-sample validity mask so invalid
        # placeholder rows never join the KL population or supervise a
        # prediction pair.
        self.accepts_sample_valid = True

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
            init_cfg=init_cfg,
        )

        # Innovation predictor g(h_t, mu_p) -> e_hat_{t+1} - e_t.
        # Built AFTER super().__init__() to preserve the RNG stream of
        # the inherited modules (same convention as
        # BalancedPredictiveRSSMFusion).
        pred_in = self.channels + self.latent_dim
        self.next_frame_predictor = nn.Sequential(
            ConvModule(
                pred_in, hidden_dim, 3, padding=1,
                norm_cfg=norm_cfg, act_cfg=act_cfg),
            ConvModule(
                hidden_dim, self.latent_dim, 3, padding=1,
                norm_cfg=None, act_cfg=None),
        )
        xavier_init(self.next_frame_predictor[-1], distribution='uniform')

    # ------------------------------------------------------------------ #
    # Balanced KL                                                         #
    # ------------------------------------------------------------------ #
    def kl_loss(self, mu_q, logstd_q, mu_p, logstd_p, sample_valid=None):
        """Balanced KL with per-element free bits over a masked population.

        ``sample_valid`` here is the *observation* mask (True = the
        posterior saw e_t). Dropped samples have no defined KL — they
        are excluded from both the objective and every detached
        diagnostic so the logged numbers describe the population that
        is actually optimized.
        """
        logstd_q = self.min_logstd + F.softplus(logstd_q - self.min_logstd)
        logstd_p = self.min_logstd + F.softplus(logstd_p - self.min_logstd)
        logstd_q = torch.clamp(logstd_q, max=0.0)
        logstd_p = torch.clamp(logstd_p, max=0.0)

        if sample_valid is None:
            sample_valid = mu_q.new_ones(mu_q.shape[0], dtype=torch.bool)
        else:
            if sample_valid.shape != (mu_q.shape[0],):
                raise ValueError(
                    'sample_valid must have one entry per batch sample: '
                    f'{tuple(sample_valid.shape)} vs {(mu_q.shape[0],)}')
            sample_valid = sample_valid.to(
                device=mu_q.device, dtype=torch.bool)

        def masked_mean(value):
            if not bool(sample_valid.any()):
                return value.new_zeros(())
            return value[sample_valid].mean()

        def kl_elementwise(mu_q_, logstd_q_, mu_p_, logstd_p_):
            var_q_ = torch.exp(2.0 * logstd_q_)
            var_p_ = torch.exp(2.0 * logstd_p_)
            return (logstd_p_ - logstd_q_
                    + (var_q_ + (mu_q_ - mu_p_) ** 2) / (2.0 * var_p_)
                    - 0.5)

        fnc = self.free_nats

        # L_dyn = KL(sg(q) || p) — gradient to the prior only.
        kl_dyn = kl_elementwise(
            mu_q.detach(), logstd_q.detach(), mu_p, logstd_p)
        if fnc > 0:
            kl_dyn = torch.clamp(kl_dyn, min=fnc)
        kl_dyn_per_sample = kl_dyn.flatten(1).mean(dim=1)

        # L_rep = KL(q || sg(p)) — gradient to the posterior only.
        kl_rep = kl_elementwise(
            mu_q, logstd_q, mu_p.detach(), logstd_p.detach())
        if fnc > 0:
            kl_rep = torch.clamp(kl_rep, min=fnc)
        kl_rep_per_sample = kl_rep.flatten(1).mean(dim=1)

        kl_per_sample = (
            self.beta_dyn * kl_dyn_per_sample
            + self.beta_rep * kl_rep_per_sample)
        self._last_kl_per_sample = kl_per_sample
        kl_total = masked_mean(kl_per_sample)

        kl_raw = kl_elementwise(mu_q, logstd_q, mu_p, logstd_p)
        std_q = torch.exp(logstd_q)
        std_p = torch.exp(logstd_p)
        stats = dict(
            stat_kl_raw_mean=masked_mean(kl_raw).detach(),
            stat_kl_effective_mean=kl_total.detach(),
            stat_clamped_ratio=(
                masked_mean((kl_raw < fnc).float()).detach()
                if fnc > 0 else torch.zeros((), device=kl_raw.device)),
            stat_mu_diff_sq=masked_mean(
                (mu_q - mu_p).square()).detach(),
            stat_posterior_std=masked_mean(std_q).detach(),
            stat_prior_std=masked_mean(std_p).detach(),
            stat_kl_dyn_mean=masked_mean(kl_dyn_per_sample).detach(),
            stat_kl_rep_mean=masked_mean(kl_rep_per_sample).detach(),
        )
        return kl_total, stats

    # ------------------------------------------------------------------ #
    # State / buffer management                                           #
    # ------------------------------------------------------------------ #
    def reset_state(self):
        super().reset_state()
        self._pred_buffer = None
        self._pred_prev_e = None
        self._pred_buffer_valid = None

    def reset_for_samples(self, mask):
        super().reset_for_samples(mask)
        if self._pred_buffer_valid is not None:
            mask = mask.to(
                device=self._pred_buffer_valid.device, dtype=torch.bool)
            self._pred_buffer_valid = self._pred_buffer_valid & ~mask

    # ------------------------------------------------------------------ #
    # Forward                                                             #
    # ------------------------------------------------------------------ #
    @auto_fp16(apply_to=['feat', 'velocity'])
    def forward(self, feat, velocity=None, use_posterior=True,
                deterministic=True, detach_state=True, sample_valid=None):
        """Process ONE frame. Same contract as the parent class.

        Returns:
            output, reconstruction, latent_loss, h_t, z_t, stats
        """
        B, C, H, W = feat.shape

        if self.use_action:
            if velocity is None:
                velocity = torch.zeros(
                    B, self.action_dim, device=feat.device)
            velocity_map = velocity[:, :, None, None].expand(
                B, self.action_dim, H, W)
        else:
            velocity_map = None

        # ---- state init (clear prediction buffers on new sequence) ------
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
        # Dropped samples: posterior denied e_t, prior path carries the
        # output. Eval never drops (probe / deployment stay on the
        # standard posterior path).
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

        # ---- 4. posterior (computed for the population that keeps it) ----
        mu_q = self.posterior_mu(torch.cat([h_t, e_t], dim=1))
        logstd_q = self.posterior_logstd(torch.cat([h_t, e_t], dim=1))

        # ---- 5. innovation prediction (before buffers rotate) -------------
        pred_loss = feat.new_zeros(())
        pred_loss_per_sample = feat.new_zeros(B)
        if self.training and self.pred_weight > 0:
            e_hat_innov = self.next_frame_predictor(
                torch.cat([h_t, mu_p], dim=1))
            if self._pred_buffer is not None:
                # Target: realized change in encoder space. Both frames'
                # observations exist as tensors regardless of dropping —
                # dropping denies e_t to the *state update*, not to the
                # loss bookkeeping.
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
        output = self.output_proj(z_t)
        output = output + feat

        # ---- 9. store state -------------------------------------------------
        if detach_state:
            self.h_state = h_t.detach()
            self.z_state = z_t.detach()
        else:
            self.h_state = h_t
            self.z_state = z_t

        # ---- 10. combined index-2 objective ---------------------------------
        # Dropped samples contribute zero latent objective: their training
        # signal is the task loss flowing through the prior path. The
        # scalar averages the per-sample tensor over the *dataset-valid*
        # population so placeholder rows stay out of the mean.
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
        return (output, reconstruction, latent_loss, h_t, z_t, stats)
