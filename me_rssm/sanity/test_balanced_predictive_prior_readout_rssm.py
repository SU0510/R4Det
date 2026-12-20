"""CPU tests for BalancedPredictivePriorReadoutRSSMFusion.

Pinned contract:
1. Detection uses the PPR [h_t, mu_p] fixed-RMS residual formula.
2. KL balancing and per-cell free-bits remain active.
3. The balance-v1 next-frame predictor is active in training.
4. Gradients reach prior_mu, the PPR readout and the future predictor.
5. The checked-in 12e config keeps the frozen balance-v1 bundle.

Run:
  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest \
    me_rssm/sanity/test_balanced_predictive_prior_readout_rssm.py -q -p no:warnings
"""

import math
import os
import unittest

import torch

from mmcv import Config

from me_rssm.balanced_predictive_prior_readout_rssm import (
    BalancedPredictivePriorReadoutRSSMFusion,
)


_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
_CONFIG = os.path.join(
    _REPO, 'configs/r4det',
    'TJ4D-R4Det_fgfull_N4_2x4_12e_pretrained_v2_head_no2d_igdr_'
    'balanced_prior_readout_nextpred.py')


def _cfg(**overrides):
    cfg = dict(
        in_channels=8, out_channels=8, kernel_size=3, latent_dim=8,
        hidden_dim=4, action_dim=0, kl_scale=1.0, free_nats=0.0,
        min_std=0.1, init_std=0.2, beta_dyn=1.0, beta_rep=0.1,
        free_nats_per_cell=1.0, pred_weight=1.0,
        residual_scale=0.05, rms_eps=1e-6, align_kernel_size=3,
        align_deform_groups=1, align_z_state=True,
    )
    cfg.update(overrides)
    return cfg


def _build(**overrides):
    torch.manual_seed(0)
    return BalancedPredictivePriorReadoutRSSMFusion(
        **_cfg(**overrides))


def _sample_rms(x):
    return x.float().square().mean(dim=(1, 2, 3), keepdim=True).sqrt()


class TestBalancedPPR(unittest.TestCase):

    def test_detection_uses_ppr_readout_and_balanced_kl(self):
        fusion = _build()
        fusion.eval()
        feat = torch.randn(3, 8, 4, 5)
        with torch.no_grad():
            out, rec, latent, h_t, z_t, stats = fusion(
                feat, deterministic=True)

        mu_p = fusion.prior_mu(h_t)
        raw = fusion.output_proj(torch.cat([h_t, mu_p], dim=1))
        residual = fusion.residual_scale * raw / _sample_rms(raw).clamp_min(
            fusion.rms_eps)
        expected = feat + residual

        self.assertTrue(torch.allclose(out, expected, atol=1e-6, rtol=1e-5))
        self.assertEqual(rec.shape, feat.shape)
        self.assertEqual(z_t.shape, (3, 8, 4, 5))
        self.assertTrue(torch.isfinite(latent))
        self.assertIn('stat_kl_dyn_mean', stats)
        self.assertIn('stat_kl_rep_mean', stats)
        self.assertTrue(torch.isfinite(stats['stat_kl_dyn_mean']))
        self.assertTrue(torch.isfinite(stats['stat_kl_rep_mean']))
        self.assertAlmostEqual(
            float(stats['stat_prior_readout_residual_rms']), 0.05,
            places=6)

    def test_prediction_loss_and_gradients_after_second_frame(self):
        fusion = _build()
        fusion.train()
        first = torch.randn(2, 8, 4, 4)
        second = torch.randn(2, 8, 4, 4)

        _, _, _, _, _, stats0 = fusion(first, deterministic=True)
        self.assertEqual(float(stats0['stat_pred_loss']), 0.0)

        out, rec, latent, _, _, stats1 = fusion(second, deterministic=True)
        self.assertGreater(float(stats1['stat_pred_loss']), 0.0)
        (out.square().mean() + rec.square().mean() + latent).backward()

        for prefix in ('prior_mu', 'output_proj', 'next_frame_predictor'):
            grads = [
                p.grad for name, p in fusion.named_parameters()
                if name.startswith(prefix) and p.grad is not None]
            self.assertTrue(grads, prefix)
            self.assertGreater(
                sum(float(g.abs().sum()) for g in grads), 0.0, prefix)
            self.assertTrue(all(torch.isfinite(g).all() for g in grads), prefix)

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

    def test_checked_in_config_freezes_balance_v1_bundle(self):
        cfg = Config.fromfile(_CONFIG)
        tf = cfg.model.temporal_fusion
        self.assertEqual(
            tf.type, 'BalancedPredictivePriorReadoutRSSMFusion')
        self.assertEqual(tf.free_nats, 0.0)
        self.assertEqual(tf.free_nats_per_cell, 1.0)
        self.assertEqual(tf.beta_dyn, 1.0)
        self.assertEqual(tf.beta_rep, 0.1)
        self.assertEqual(tf.pred_weight, 1.0)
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
