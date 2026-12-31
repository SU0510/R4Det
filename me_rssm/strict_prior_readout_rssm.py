"""Strict causal prior with the PPR detection readout (WM-1).

The leaky parent computes

    h_t = ConvGRU(align(h_{t-1}, feat_t), align(z_{t-1}, feat_t))
    mu_p = prior(h_t)

so the current observation enters the recurrent transition before the prior is
formed.  WM-0 showed that this observation-conditioned path retains 82.61% of
Overall 3D AP under a current-posterior drop, while the same checkpoint's
h=1/h=2 latent prior still loses to persistence.

This class leaves the posterior, KL objective and PPR readout unchanged but
makes the transition strictly causal:

    h_t = ConvGRU(z_{t-1} [, action_{t-1}])
    mu_p = prior(h_t)
    q_t = posterior(h_t, encoder(feat_t))

The current ``feat_t`` is used only by the posterior and reconstruction.  The
alignment modules are removed after construction so DDP cannot optimise or
count them as unused parameters.

Preregistration: docs/wm1_strict_prior_prereg_20261101.md.
"""

from mmcv.runner import auto_fp16
from mmdet3d.models.builder import FUSION_LAYERS

from .balanced_prior_readout_rssm import KLBalancedPriorReadoutRSSMFusion


@FUSION_LAYERS.register_module()
class StrictPriorReadoutRSSMFusion(KLBalancedPriorReadoutRSSMFusion):
    """KL-balanced PPR with no current-feature path into the prior transition."""

    current_feat_excluded_from_prior = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # The parent's identity-warp implementation is deliberately bypassed.
        # Removing these modules makes the causal boundary explicit in the
        # state dict and avoids find_unused_parameters noise.
        self.align_h_offset_mask = None
        self.align_h_deform_conv = None
        if self.align_z_state:
            self.align_z_offset_mask = None
            self.align_z_deform_conv = None

    def _deform_align(self, state, feat, offset_mask_conv, deform_conv):
        """Return the previous state unchanged; never inspect current feat."""
        return state

    @auto_fp16(apply_to=['feat', 'velocity'])
    def forward(self, feat, velocity=None, use_posterior=True,
                deterministic=True, detach_state=True):
        return super().forward(
            feat, velocity=velocity, use_posterior=use_posterior,
            deterministic=deterministic, detach_state=detach_state)
