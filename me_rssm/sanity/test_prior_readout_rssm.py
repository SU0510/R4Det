"""CPU tests for me_rssm/prior_readout_rssm.py.

Companion prereg: docs/predictive_prior_readout_prereg_20261027.md.

Pinned contract:
1. Detection output is exactly feat + alpha * raw / per-sample RMS(raw),
   with raw = output_proj([h_t, mu_p]).
2. The deterministic prior mean is used; posterior perturbations do not leak
   directly into the same-frame detection output.
3. The posterior still participates in KL, reconstruction and z_state.
4. prior_mu and the new readout receive finite, non-zero gradients.
5. Eval follows the same path; reset/reset_for_samples retain RSSM semantics.
6. Invalid residual_scale/rms_eps values are rejected, and the checked-in
   config keeps the mainline KL/free-bits/BPTT recipe.

Run:
  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest \
    me_rssm/sanity/test_prior_readout_rssm.py -q -p no:warnings
"""

import math
import os
import unittest

import torch

from mmcv import Config

from me_rssm.prior_readout_rssm import PredictivePriorReadoutRSSMFusion


_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
_CONFIG = os.path.join(
    _REPO, 'configs/r4det',
    'TJ4D-R4Det_fgfull_N4_2x4_12e_pretrained_v2_head_no2d_igdr_'
    'prior_readout.py')


def _cfg(**overrides):
    cfg = dict(
        in_channels=8, out_channels=8, kernel_size=3, latent_dim=8,
        hidden_dim=4, action_dim=0, kl_scale=1.0, free_nats=0.0,
        min_std=0.1, init_std=0.2, residual_scale=0.05, rms_eps=1e-6,
        align_kernel_size=3, align_deform_groups=1, align_z_state=True,
    )
    cfg.update(overrides)
    return cfg


def _build(**overrides):
    torch.manual_seed(0)
    return PredictivePriorReadoutRSSMFusion(**_cfg(**overrides))


def _sample_rms(x):
    return x.float().square().mean(dim=(1, 2, 3), keepdim=True).sqrt()


class TestReadoutFormula(unittest.TestCase):

    def test_output_matches_rms_normalised_h_prior_readout(self):
        fusion = _build()
        fusion.eval()
        feat = torch.randn(3, 8, 4, 5)
        captured = {}

        def capture_prior(module, inputs, output):
            captured['mu_p'] = output.detach()

        handle = fusion.prior_mu.register_forward_hook(capture_prior)
        try:
            with torch.no_grad():
                out, rec, latent, h_t, z_t, stats = fusion(
                    feat, deterministic=True)
        finally:
            handle.remove()

        raw = fusion.output_proj(
            torch.cat([h_t, captured['mu_p']], dim=1))
        residual = fusion.residual_scale * raw / _sample_rms(raw).clamp_min(
            fusion.rms_eps)
        expected = feat + residual

        self.assertTrue(torch.allclose(out, expected, atol=1e-6, rtol=1e-5))
        self.assertEqual(out.shape, feat.shape)
        self.assertEqual(rec.shape, feat.shape)
        self.assertEqual(z_t.shape, (3, 8, 4, 5))
        self.assertTrue(torch.isfinite(latent))

        residual_rms = _sample_rms(residual).mean()
        self.assertTrue(torch.allclose(
            residual_rms,
            feat.new_tensor(fusion.residual_scale),
            atol=1e-6,
            rtol=0.0))
        self.assertTrue(torch.allclose(
            stats['stat_prior_readout_residual_rms'], residual_rms))
        self.assertTrue(torch.isfinite(
            stats['stat_prior_readout_raw_rms']))
        self.assertGreater(
            float(stats['stat_prior_readout_raw_rms']), 0.0)
        self.assertGreater(
            float(stats['stat_prior_readout_ratio']), 0.0)
        self.assertAlmostEqual(
            float(stats['stat_prior_readout_floor_frac']), 0.0,
            places=6)


class TestStateRoles(unittest.TestCase):

    def test_posterior_perturbation_does_not_change_same_frame_detection(self):
        fusion = _build()
        fusion.eval()
        feat = torch.randn(2, 8, 4, 4)

        with torch.no_grad():
            out0, rec0, latent0, _, z0, _ = fusion(
                feat, deterministic=True)
            fusion.reset_state()

            def shift_posterior(module, inputs, output):
                return output + 3.0

            handle = fusion.posterior_mu.register_forward_hook(
                shift_posterior)
            try:
                out1, rec1, latent1, _, z1, _ = fusion(
                    feat, deterministic=True)
            finally:
                handle.remove()

        self.assertTrue(torch.allclose(out0, out1, atol=1e-6, rtol=1e-5))
        self.assertFalse(torch.allclose(z0, z1))
        self.assertFalse(torch.allclose(rec0, rec1))
        self.assertFalse(torch.allclose(latent0, latent1))

    def test_posterior_is_reconstruction_and_state_source(self):
        fusion = _build()
        fusion.eval()
        feat = torch.randn(2, 8, 4, 4)
        with torch.no_grad():
            out, rec, latent, h_t, z_t, _ = fusion(
                feat, deterministic=True)
        expected_z = fusion.posterior_mu(torch.cat(
            [h_t, fusion.encoder(feat)], dim=1))
        expected_rec = fusion.decoder(torch.cat([h_t, expected_z], dim=1))
        self.assertTrue(torch.allclose(z_t, expected_z, atol=1e-6))
        self.assertTrue(torch.allclose(rec, expected_rec, atol=1e-6))
        self.assertTrue(torch.allclose(fusion.z_state, z_t.detach()))
        self.assertGreaterEqual(float(latent), 0.0)

    def test_prior_mean_path_receives_finite_nonzero_gradient(self):
        fusion = _build()
        fusion.train()
        feat = torch.randn(2, 8, 4, 4)
        out, rec, latent, _, _, _ = fusion(feat, deterministic=True)
        (out.square().mean() + rec.square().mean() + latent).backward()

        for name, parameter in fusion.named_parameters():
            if (name.startswith('prior_mu.')
                    or name.startswith('output_proj.')):
                self.assertIsNotNone(parameter.grad, name)
                self.assertTrue(torch.isfinite(parameter.grad).all(), name)
                self.assertGreater(float(parameter.grad.abs().sum()), 0.0,
                                   name)
        self.assertIsNotNone(fusion.posterior_mu.weight.grad)
        self.assertTrue(torch.isfinite(
            fusion.posterior_mu.weight.grad).all())


class TestLifecycle(unittest.TestCase):

    def test_eval_uses_same_formula_and_deterministic_state(self):
        fusion = _build()
        fusion.train()
        fusion(torch.randn(2, 8, 4, 4), deterministic=True)
        fusion.eval()
        feat = torch.randn(2, 8, 4, 4)
        with torch.no_grad():
            first = fusion(feat, deterministic=True)
            state_z = fusion.z_state.clone()
            second = fusion(feat, deterministic=True)
        for value in first[:3]:
            self.assertTrue(torch.isfinite(value).all())
        self.assertEqual(first[0].shape, feat.shape)
        self.assertTrue(torch.isfinite(state_z).all())
        self.assertTrue(torch.allclose(fusion.z_state, second[4]))

    def test_reset_state_and_reset_for_samples(self):
        fusion = _build()
        fusion.eval()
        with torch.no_grad():
            fusion(torch.randn(2, 8, 4, 4), deterministic=True)
        self.assertIsNotNone(fusion.h_state)
        self.assertIsNotNone(fusion.z_state)

        fusion.reset_state()
        self.assertIsNone(fusion.h_state)
        self.assertIsNone(fusion.z_state)

        with torch.no_grad():
            fusion(torch.randn(4, 8, 4, 4), deterministic=True)
        h_before = fusion.h_state.clone()
        z_before = fusion.z_state.clone()
        mask = torch.tensor([True, False, True, False])
        fusion.reset_for_samples(mask)
        self.assertTrue(torch.equal(
            fusion.h_state[mask], torch.zeros_like(fusion.h_state[mask])))
        self.assertTrue(torch.equal(
            fusion.z_state[mask], torch.zeros_like(fusion.z_state[mask])))
        keep = ~mask
        self.assertTrue(torch.equal(fusion.h_state[keep], h_before[keep]))
        self.assertTrue(torch.equal(fusion.z_state[keep], z_before[keep]))


class TestValidationAndConfig(unittest.TestCase):

    def test_invalid_readout_scalars_are_rejected(self):
        for kwargs in (
                dict(residual_scale=0.0),
                dict(residual_scale=-0.1),
                dict(residual_scale=float('inf')),
                dict(rms_eps=0.0),
                dict(rms_eps=float('nan'))):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    _build(**kwargs)

    def test_checked_in_config_preserves_mainline_recipe(self):
        cfg = Config.fromfile(_CONFIG)
        tf = cfg.model.temporal_fusion
        self.assertEqual(
            tf.type, 'PredictivePriorReadoutRSSMFusion')
        self.assertEqual(tf.free_nats, 1.0)
        self.assertEqual(tf.kl_scale, 1.0)
        self.assertEqual(tf.residual_scale, 0.05)
        self.assertTrue(math.isclose(tf.rms_eps, 1e-6))
        self.assertEqual(cfg.model.rssm_bptt_steps, 1)
        self.assertEqual(cfg.runner.max_epochs, 12)
        self.assertEqual(cfg.checkpoint_config.interval, 1)
        self.assertEqual(cfg.data.workers_per_gpu, 1)
        self.assertEqual(cfg.custom_hooks[0].type,
                         'KLScaleSchedulerHook')
        self.assertEqual(cfg.custom_hooks[0].end_epoch, 5)


if __name__ == '__main__':
    unittest.main()
