import unittest

import torch

from me_rssm.strict_prior_readout_rssm import StrictPriorReadoutRSSMFusion


def _build():
    torch.manual_seed(7)
    return StrictPriorReadoutRSSMFusion(
        in_channels=4,
        out_channels=4,
        kernel_size=3,
        latent_dim=4,
        hidden_dim=4,
        action_dim=0,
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
    )


class StrictPriorReadoutRSSMTest(unittest.TestCase):
    def test_alignment_modules_are_absent(self):
        fusion = _build()
        self.assertIsNone(fusion.align_h_offset_mask)
        self.assertIsNone(fusion.align_h_deform_conv)
        self.assertIsNone(fusion.align_z_offset_mask)
        self.assertIsNone(fusion.align_z_deform_conv)
        self.assertFalse(any('align_' in key for key in fusion.state_dict()))

    def test_helper_never_inspects_current_feat(self):
        fusion = _build()
        state = torch.randn(2, 4, 5, 6)
        feat = torch.full_like(state, float('nan'))
        out = fusion._deform_align(state, feat, None, None)
        self.assertIs(out, state)

    def test_recurrent_prior_and_ppr_output_ignore_current_feat(self):
        fusion = _build().eval()
        feat_a = torch.zeros(2, 4, 5, 6)
        feat_b = torch.randn(2, 4, 5, 6)

        fusion.reset_state()
        out_a = fusion(feat_a, deterministic=True, detach_state=True)
        fusion.reset_state()
        out_b = fusion(feat_b, deterministic=True, detach_state=True)

        self.assertTrue(torch.equal(out_a[3], out_b[3]))  # h_t
        self.assertTrue(torch.allclose(
            out_a[0] - feat_a, out_b[0] - feat_b,
            rtol=1e-5, atol=1e-6))  # PPR prior residual
        self.assertFalse(torch.equal(out_a[1], out_b[1]))  # posterior recon


if __name__ == '__main__':
    unittest.main()
