"""Balance-v1 KL objective with the PPR prior-mean detection readout.

This arm keeps the PPR detection readout

    raw_t = Conv3x3(Conv1x1([h_t, mu_p]))
    output = feat + 0.05 * raw_t / RMS(raw_t),

and changes only the KL objective relative to PPR:

    L_dyn = KL(sg(q) || p), beta_dyn = 1.0
    L_rep = KL(q || sg(p)), beta_rep = 0.1
    per-cell free-bits = 1.0 nat/cell

No next-frame predictor, future target, observation dropping, or JEPA loss is
present.  The KL change is still a two-part bundle (balancing plus per-cell
free-bits) inherited from the frozen BalancedPredictiveRSSMFusion v1 KL
implementation, so it must not be described as a KL-balancing-only ablation.

Preregistration: docs/balanced_prior_readout_prereg_20261028.md.
"""

import math

from mmdet3d.models.builder import FUSION_LAYERS
from mmdet3d.models.fusion_layers.rssm_fusion import (
    BalancedPredictiveRSSMFusion,
)
from me_rssm.prior_readout_rssm import PredictivePriorReadoutRSSMFusion


@FUSION_LAYERS.register_module()
class KLBalancedPriorReadoutRSSMFusion(
        PredictivePriorReadoutRSSMFusion):
    """PPR readout with balanced dyn/rep KL and per-cell free-bits.

    The detector-facing forward path is exactly PPR.  Only ``kl_loss`` is
    replaced by the frozen BalancedPredictive v1 KL implementation; there is no
    future predictor in this class.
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
        residual_scale=0.05,
        rms_eps=1e-6,
        norm_cfg=dict(type='BN', requires_grad=True),
        act_cfg=dict(type='ReLU', inplace=True),
        align_kernel_size=3,
        align_deform_groups=1,
        align_z_state=True,
        init_cfg=None
    ):
        for name, value in (
                ('beta_dyn', beta_dyn),
                ('beta_rep', beta_rep),
                ('free_nats_per_cell', free_nats_per_cell)):
            if not math.isfinite(float(value)) or value < 0:
                raise ValueError(
                    f'{name} must be finite and >= 0; got {value!r}')

        # BalancedPredictiveRSSMFusion.kl_loss reads these attributes.
        self.beta_dyn = float(beta_dyn)
        self.beta_rep = float(beta_rep)
        self.free_nats_per_cell = float(free_nats_per_cell)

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
            residual_scale=residual_scale,
            rms_eps=rms_eps,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg,
            align_kernel_size=align_kernel_size,
            align_deform_groups=align_deform_groups,
            align_z_state=align_z_state,
            init_cfg=init_cfg,
        )

    def kl_loss(self, mu_q, logstd_q, mu_p, logstd_p, sample_valid=None):
        """Run the frozen balance-v1 KL objective on the PPR latent."""
        return BalancedPredictiveRSSMFusion.kl_loss(
            self, mu_q, logstd_q, mu_p, logstd_p,
            sample_valid=sample_valid)
