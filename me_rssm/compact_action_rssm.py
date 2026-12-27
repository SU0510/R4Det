"""WM-2 compact action-conditioned RSSM.

The module is a parallel auxiliary branch. Its detection-facing output is the
unchanged BEV feature; world-model gradients stop at the detached compact
observation encoder. The latent-only mechanism is therefore measured before
any detector consumer is introduced.

Preregistration: docs/wm2_compact_action_rssm_prereg_20261102.md
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.runner import BaseModule, auto_fp16

from mmdet3d.models.builder import FUSION_LAYERS
from mmdet3d.models.fusion_layers.rssm_fusion import ConvGRUCell

from .modality_bus import ModalityContext


_CH_V_MEAN = 2
_CH_SPEED = 3
_CH_V_STD = 4
_CH_SNR = 5
_CH_COUNT = 6


def _robust_ego_velocity(canvas, feature_hw, pc_range, static_q=0.9,
                         min_static_cells=32, det_eps=1e-6):
    """Estimate 2-D ego velocity from the current Doppler canvas.

    This is the DC-RSSM-2 robust solver used only as a measurement. The output
    is detached; no detection gradient reaches the action estimate.
    """
    if canvas is None or canvas.dim() != 4 or canvas.shape[1] != 7:
        raise ValueError('velocity canvas must have shape (B, 7, ny, nx)')
    height, width = int(feature_hw[0]), int(feature_hw[1])
    if canvas.shape[-2:] != (2 * width, 2 * height):
        raise ValueError(
            'velocity canvas geometry mismatch: expected '
            f'{(2 * width, 2 * height)}, got {tuple(canvas.shape[-2:])}')

    velocity = F.avg_pool2d(canvas.float(), 2).permute(0, 1, 3, 2)
    count = velocity[:, _CH_COUNT]
    v_mean = velocity[:, _CH_V_MEAN]
    speed = velocity[:, _CH_SPEED]
    v_std = velocity[:, _CH_V_STD]
    snr = velocity[:, _CH_SNR]
    measured = count > 0

    x_min, y_min, _, x_max, y_max, _ = [float(v) for v in pc_range]
    cell_x = (x_max - x_min) / height
    cell_y = (y_max - y_min) / width
    xs = x_min + (
        torch.arange(height, device=velocity.device, dtype=torch.float32)
        + 0.5) * cell_x
    ys = y_min + (
        torch.arange(width, device=velocity.device, dtype=torch.float32)
        + 0.5) * cell_y
    xx = xs[:, None].expand(height, width)
    yy = ys[None, :].expand(height, width)
    radius = torch.sqrt(xx.square() + yy.square()).clamp_min(1e-6)
    ux, uy = xx / radius, yy / radius

    estimates = []
    solved = []
    for batch_index in range(velocity.shape[0]):
        mask = measured[batch_index]
        zero = velocity.new_zeros(2)
        if int(mask.sum().item()) < min_static_cells:
            estimates.append(zero)
            solved.append(False)
            continue

        tau_std = torch.quantile(v_std[batch_index][mask], static_q)
        tau_speed = torch.quantile(speed[batch_index][mask], static_q)
        selected = (
            mask
            & (v_std[batch_index] <= tau_std)
            & (speed[batch_index] <= tau_speed))
        if int(selected.sum().item()) < min_static_cells:
            estimates.append(zero)
            solved.append(False)
            continue

        u_x, u_y = ux[selected], uy[selected]
        radial = v_mean[batch_index][selected]
        weights = (count[batch_index] * snr[batch_index])[selected]

        seed = torch.arange(
            -25.0, 25.0 + 1e-6, 0.25,
            device=velocity.device, dtype=torch.float32)
        residuals = (radial[:, None] + seed[None, :] * u_x[:, None]).abs()
        vx_seed = float(seed[residuals.median(dim=0).values.argmin()])

        local_vx = torch.arange(
            vx_seed - 0.6, vx_seed + 0.6 + 1e-6, 0.05,
            device=velocity.device, dtype=torch.float32)
        local_vy = torch.arange(
            -3.0, 3.0 + 1e-6, 0.15,
            device=velocity.device, dtype=torch.float32)
        local_residuals = (
            radial[None, None, :]
            + local_vx[:, None, None] * u_x[None, None, :]
            + local_vy[None, :, None] * u_y[None, None, :]).abs()
        medians = local_residuals.median(dim=-1).values
        flat_index = int(medians.argmin().item())
        ix, iy = divmod(flat_index, medians.shape[1])

        residual = (
            radial
            + float(local_vx[ix]) * u_x
            + float(local_vy[iy]) * u_y).abs()
        mad = float(residual.median())
        trim = min(max(3.0 * 1.4826 * mad, 0.2), 1.0)
        keep = residual <= trim
        if int(keep.sum().item()) >= min_static_cells:
            u_x, u_y, radial, weights = (
                u_x[keep], u_y[keep], radial[keep], weights[keep])

        weights = weights / weights.sum().clamp_min(1e-6)
        m_xx = (weights * u_x * u_x).sum()
        m_xy = (weights * u_x * u_y).sum()
        m_yy = (weights * u_y * u_y).sum()
        rhs_x = (weights * radial * u_x).sum()
        rhs_y = (weights * radial * u_y).sum()
        det = m_xx * m_yy - m_xy * m_xy
        if float(det.abs()) < det_eps:
            estimates.append(zero)
            solved.append(False)
            continue
        vx = (-rhs_x * m_yy + m_xy * rhs_y) / det
        vy = (-m_xx * rhs_y + m_xy * rhs_x) / det
        estimates.append(torch.stack([vx, vy]))
        solved.append(True)

    return (
        torch.stack(estimates).detach(),
        torch.tensor(solved, dtype=torch.bool, device=velocity.device),
        measured.float().mean().detach(),
    )


@FUSION_LAYERS.register_module()
class CompactActionConditionedRSSMFusion(BaseModule):
    """Parallel 16x16 world model with lagged ego-action conditioning."""

    accepts_sample_valid = True
    latent_loss_is_primary = True

    def __init__(
        self,
        in_channels=256,
        latent_dim=32,
        hidden_dim=64,
        latent_size=(16, 16),
        action_hidden_dim=16,
        action_scale=5.0,
        pc_range=None,
        static_q=0.9,
        min_static_cells=32,
        free_nats_per_cell=0.5,
        beta_dyn=1.0,
        beta_rep=0.1,
        kl_scale=0.1,
        recon_weight=0.1,
        future_weight=0.2,
        min_std=0.1,
        init_std=0.2,
        norm_cfg=dict(type='BN', requires_grad=True),
        act_cfg=dict(type='ReLU', inplace=True),
        init_cfg=None,
    ):
        super().__init__(init_cfg)
        if pc_range is None:
            raise ValueError('pc_range is required for Doppler action estimation')
        if action_scale <= 0:
            raise ValueError('action_scale must be positive')
        if free_nats_per_cell < 0:
            raise ValueError('free_nats_per_cell must be non-negative')
        for name, value in (
                ('kl_scale', kl_scale),
                ('recon_weight', recon_weight),
                ('future_weight', future_weight)):
            if value < 0:
                raise ValueError('%s must be non-negative' % name)

        self.in_channels = int(in_channels)
        self.latent_dim = int(latent_dim)
        self.hidden_dim = int(hidden_dim)
        self.latent_size = tuple(int(v) for v in latent_size)
        self.action_hidden_dim = int(action_hidden_dim)
        self.action_scale = float(action_scale)
        self.pc_range = [float(v) for v in pc_range]
        self.static_q = float(static_q)
        self.min_static_cells = int(min_static_cells)
        self.free_nats_per_cell = float(free_nats_per_cell)
        self.beta_dyn = float(beta_dyn)
        self.beta_rep = float(beta_rep)
        self.kl_scale = float(kl_scale)
        self.recon_weight = float(recon_weight)
        self.future_weight = float(future_weight)
        self.min_std = float(min_std)
        self.min_logstd = math.log(self.min_std)
        self.init_std = float(init_std)

        self.observation_pool = nn.AdaptiveAvgPool2d(self.latent_size)
        self.observation_encoder = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, latent_dim, 1),
        )
        self.action_encoder = nn.Sequential(
            nn.Conv2d(2, action_hidden_dim, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(action_hidden_dim, action_hidden_dim, 1),
        )
        self.transition = ConvGRUCell(
            input_dim=latent_dim + action_hidden_dim,
            hidden_dim=hidden_dim,
            kernel_size=3,
        )
        self.prior_mu = nn.Conv2d(hidden_dim, latent_dim, 3, padding=1)
        self.prior_logstd = nn.Conv2d(hidden_dim, latent_dim, 3, padding=1)
        self.posterior_mu = nn.Conv2d(
            hidden_dim + latent_dim, latent_dim, 3, padding=1)
        self.posterior_logstd = nn.Conv2d(
            hidden_dim + latent_dim, latent_dim, 3, padding=1)
        self.decoder = nn.Sequential(
            nn.Conv2d(hidden_dim + latent_dim, hidden_dim, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, latent_dim, 3, padding=1),
        )

        self.h_state = None
        self.z_state = None
        self._previous_action = None
        self._pending_prediction = None
        self._pending_valid = None
        self._last_mu_q = None
        self._last_mu_p = None
        self._last_latent_loss_per_sample = None
        self.init_weights()

    def init_weights(self):
        for module in (self.observation_encoder, self.decoder,
                       self.action_encoder):
            for layer in module.modules():
                if isinstance(layer, nn.Conv2d):
                    nn.init.kaiming_normal_(layer.weight, nonlinearity='relu')
                    if layer.bias is not None:
                        nn.init.zeros_(layer.bias)
        for head in (self.prior_mu, self.prior_logstd,
                     self.posterior_mu, self.posterior_logstd):
            nn.init.kaiming_normal_(head.weight, nonlinearity='linear')
            if head.bias is not None:
                nn.init.zeros_(head.bias)
        logstd_bias = math.log(max(self.init_std, 1e-4))
        nn.init.constant_(self.prior_logstd.bias, logstd_bias)
        nn.init.constant_(self.posterior_logstd.bias, logstd_bias)
        # Preserve the historical action encoder RNG order: it is initialized
        # after all observation/prior modules above.
        nn.init.normal_(self.action_encoder[-1].weight, std=0.01)
        nn.init.zeros_(self.action_encoder[-1].bias)

    def reset_state(self):
        self.h_state = None
        self.z_state = None
        self._previous_action = None
        self._pending_prediction = None
        self._pending_valid = None
        self._last_mu_q = None
        self._last_mu_p = None
        self._last_latent_loss_per_sample = None

    def reset_for_samples(self, mask):
        if mask is None or not bool(mask.any()):
            return
        keep = ~mask.to(dtype=torch.bool)
        if self.h_state is not None:
            expanded = keep[:, None, None, None]
            self.h_state = torch.where(
                expanded, self.h_state, torch.zeros_like(self.h_state))
            self.z_state = torch.where(
                expanded, self.z_state, torch.zeros_like(self.z_state))
        if self._previous_action is not None:
            self._previous_action = torch.where(
                keep[:, None], self._previous_action,
                torch.zeros_like(self._previous_action))
        if self._pending_prediction is not None:
            expanded = keep[:, None, None, None]
            self._pending_prediction = torch.where(
                expanded, self._pending_prediction,
                torch.zeros_like(self._pending_prediction))
            self._pending_valid = self._pending_valid & keep

    def _constrained_logstd(self, value):
        return torch.clamp(
            self.min_logstd + F.softplus(value - self.min_logstd), max=0.0)

    def _current_action(self, feat, velocity=None):
        batch = feat.shape[0]
        if velocity is not None:
            action = velocity[:, :2].float()
            solved = action.new_ones(batch, dtype=torch.bool)
            measured = action.new_ones(())
            return action, solved, measured
        canvas = ModalityContext.get('velocity_bev')
        try:
            return _robust_ego_velocity(
                canvas,
                feat.shape[-2:],
                self.pc_range,
                self.static_q,
                self.min_static_cells,
            )
        except (ValueError, RuntimeError):
            return (
                feat.new_zeros(batch, 2),
                feat.new_zeros(batch, dtype=torch.bool),
                feat.new_zeros(()),
            )

    def _action_map(self, action, height, width):
        normalized = torch.clamp(action / self.action_scale, -5.0, 5.0)
        return self.action_encoder(
            normalized[:, :, None, None].expand(
                action.shape[0], 2, height, width))

    def _balanced_kl(self, mu_q, logstd_q, mu_p, logstd_p):
        logstd_q = self._constrained_logstd(logstd_q)
        logstd_p = self._constrained_logstd(logstd_p)
        var_q = torch.exp(2.0 * logstd_q)
        var_p = torch.exp(2.0 * logstd_p)

        def divergence(left_mu, left_logstd, left_var,
                       right_mu, right_logstd, right_var):
            return (
                right_logstd - left_logstd
                + (left_var + (left_mu - right_mu).square())
                / (2.0 * right_var)
                - 0.5)

        q_detached = (mu_q.detach(), logstd_q.detach(), var_q.detach())
        p_detached = (mu_p.detach(), logstd_p.detach(), var_p.detach())
        if self.free_nats_per_cell > 0:
            kl_dyn = divergence(
                q_detached[0], q_detached[1], q_detached[2],
                mu_p, logstd_p, var_p).clamp_min(self.free_nats_per_cell)
            kl_rep = divergence(
                mu_q, logstd_q, var_q,
                p_detached[0], p_detached[1], p_detached[2]).clamp_min(
                    self.free_nats_per_cell)
            clamped = 0.5 * (
                (divergence(
                    q_detached[0], q_detached[1], q_detached[2],
                    mu_p, logstd_p, var_p) < self.free_nats_per_cell).float()
                + (divergence(
                    mu_q, logstd_q, var_q,
                    p_detached[0], p_detached[1], p_detached[2])
                   < self.free_nats_per_cell).float()).mean()
        else:
            kl_dyn = divergence(
                q_detached[0], q_detached[1], q_detached[2],
                mu_p, logstd_p, var_p)
            kl_rep = divergence(
                mu_q, logstd_q, var_q,
                p_detached[0], p_detached[1], p_detached[2])
            clamped = q_detached[0].new_zeros(())

        kl_per_sample = (
            self.beta_dyn * kl_dyn.flatten(1).mean(dim=1)
            + self.beta_rep * kl_rep.flatten(1).mean(dim=1))
        stats = dict(
            stat_wm2_kl=kl_per_sample.detach().mean(),
            stat_wm2_clamped_ratio=clamped.detach(),
            stat_wm2_mu_diff_sq=(mu_q - mu_p).square().mean().detach(),
            stat_wm2_prior_std=torch.exp(logstd_p).mean().detach(),
            stat_wm2_posterior_std=torch.exp(logstd_q).mean().detach(),
        )
        return kl_per_sample, stats

    @auto_fp16(apply_to=['feat', 'velocity'])
    def forward(self, feat, velocity=None, use_posterior=True,
                deterministic=True, detach_state=True, sample_valid=None):
        del use_posterior, deterministic
        batch, _, height, width = feat.shape
        if sample_valid is None:
            sample_valid = feat.new_ones(batch, dtype=torch.bool)
        else:
            sample_valid = sample_valid.to(
                device=feat.device, dtype=torch.bool)

        expected_shape = (batch, self.hidden_dim, *self.latent_size)
        if (self.h_state is None
                or tuple(self.h_state.shape) != expected_shape
                or self.h_state.device != feat.device
                or self.h_state.dtype != feat.dtype):
            self.h_state = feat.new_zeros(expected_shape)
            self.z_state = feat.new_zeros(
                batch, self.latent_dim, *self.latent_size)

        current_action, action_solved, action_measured = self._current_action(
            feat, velocity=velocity)
        if self._previous_action is None:
            previous_action = feat.new_zeros(batch, 2)
        else:
            previous_action = self._previous_action
        previous_action = torch.where(
            sample_valid[:, None], previous_action,
            torch.zeros_like(previous_action))

        previous_z = torch.where(
            sample_valid[:, None, None, None], self.z_state,
            torch.zeros_like(self.z_state))
        previous_h = torch.where(
            sample_valid[:, None, None, None], self.h_state,
            torch.zeros_like(self.h_state))
        action_prev_map = self._action_map(
            previous_action, self.latent_size[0], self.latent_size[1])
        h_t = self.transition(
            torch.cat([F.normalize(previous_z, dim=1), action_prev_map], dim=1),
            previous_h)

        observation_raw = self.observation_encoder(
            self.observation_pool(feat.detach()))
        obs_mean = observation_raw.mean(dim=(1, 2, 3), keepdim=True)
        obs_std = observation_raw.std(
            dim=(1, 2, 3), keepdim=True).clamp_min(1e-4)
        e_t = (observation_raw - obs_mean) / obs_std

        mu_p = self.prior_mu(h_t)
        logstd_p = self.prior_logstd(h_t)
        posterior_input = torch.cat([h_t, e_t], dim=1)
        mu_q = self.posterior_mu(posterior_input)
        logstd_q = self.posterior_logstd(posterior_input)
        z_t = mu_q

        kl_per_sample, kl_stats = self._balanced_kl(
            mu_q, logstd_q, mu_p, logstd_p)

        reconstruction = self.decoder(torch.cat([h_t, z_t], dim=1))
        recon_per_sample = (reconstruction - e_t.detach()).square().flatten(
            1).mean(dim=1)

        future_per_sample = feat.new_zeros(batch)
        future_pred_rms = feat.new_zeros(())
        future_target_rms = feat.new_zeros(())
        future_valid_count = 0
        if (self._pending_prediction is not None
                and self._pending_valid is not None
                and self._pending_prediction.shape == mu_q.shape):
            paired = sample_valid & self._pending_valid
            valid_f = paired.to(dtype=mu_q.dtype)
            target = mu_q.detach()
            raw = F.smooth_l1_loss(
                self._pending_prediction, target, reduction='none').flatten(
                    1).mean(dim=1)
            future_per_sample = raw * valid_f
            future_valid_count = int(paired.sum().item())
            if future_valid_count > 0:
                future_pred_rms = (
                    self._pending_prediction.detach().float().square()
                    * valid_f[:, None, None, None]).sum().sqrt() / math.sqrt(
                        future_valid_count * self.latent_dim
                        * self.latent_size[0] * self.latent_size[1])
                future_target_rms = (
                    target.float().square()
                    * valid_f[:, None, None, None]).sum().sqrt() / math.sqrt(
                        future_valid_count * self.latent_dim
                        * self.latent_size[0] * self.latent_size[1])

        current_action_map = self._action_map(
            current_action, self.latent_size[0], self.latent_size[1])
        h_next_hat = self.transition(
            torch.cat([F.normalize(z_t, dim=1), current_action_map], dim=1),
            h_t)
        future_prediction = self.prior_mu(h_next_hat)
        self._pending_prediction = future_prediction
        self._pending_valid = sample_valid.clone()

        world_per_sample = (
            self.recon_weight * recon_per_sample
            + self.future_weight * future_per_sample
            + self.kl_scale * kl_per_sample)
        self._last_latent_loss_per_sample = world_per_sample
        latent_loss = world_per_sample.mean()

        if detach_state:
            self.h_state = h_t.detach()
            self.z_state = z_t.detach()
        else:
            self.h_state = h_t
            self.z_state = z_t
        self._previous_action = torch.where(
            sample_valid[:, None], current_action.detach(),
            torch.zeros_like(current_action))
        self._last_mu_q = mu_q.detach()
        self._last_mu_p = mu_p.detach()

        stats = dict(kl_stats)
        stats.update({
            'stat_wm2_action_solved': action_solved.float().mean().detach(),
            'stat_wm2_action_measured_frac': action_measured.detach(),
            'stat_wm2_action_speed': current_action.norm(
                dim=-1).mean().detach(),
            'stat_wm2_recon': recon_per_sample.mean().detach(),
            'stat_wm2_future': future_per_sample.mean().detach(),
            'stat_wm2_future_valid_count': feat.new_tensor(
                float(future_valid_count)),
            'stat_wm2_future_pred_rms': future_pred_rms,
            'stat_wm2_future_target_rms': future_target_rms,
            'stat_wm2_obs_rms': e_t.detach().square().mean().sqrt(),
        })
        # The detector-facing path is intentionally bitwise unchanged.
        return feat, None, latent_loss, h_t, z_t, stats

