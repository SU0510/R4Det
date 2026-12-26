"""Focused contracts for the posterior-delta detection readout."""

import os
import unittest

import torch

from mmcv import Config

from mmdet3d.models.fusion_layers.rssm_fusion import (
    BalancedPredictiveRSSMFusion,
)
from me_rssm.posterior_delta_readout_rssm import (
    PosteriorDeltaReadoutRSSMFusion,
)


_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
_CONFIG = os.path.join(
    _REPO, 'configs/r4det',
    'TJ4D-R4Det_fgfull_N4_2x4_12e_pretrained_v2_head_no2d_igdr_'
    'posterior_delta_readout_20261031.py')


def _cfg(**overrides):
    cfg = dict(
        in_channels=8, out_channels=8, kernel_size=3, latent_dim=8,
        hidden_dim=4, action_dim=0, kl_scale=1.0, free_nats=0.0,
        min_std=0.1, init_std=0.2, beta_dyn=1.0, beta_rep=0.1,
        free_nats_per_cell=1.0, align_kernel_size=3,
        align_deform_groups=1, align_z_state=True,
    )
    cfg.update(overrides)
    return cfg


def _build_delta(**overrides):
    torch.manual_seed(0)
    return PosteriorDeltaReadoutRSSMFusion(**_cfg(**overrides))


def _build_parent_control():
    torch.manual_seed(0)
    return BalancedPredictiveRSSMFusion(
        pred_weight=0.0, **_cfg())


class TestPosteriorDeltaReadout(unittest.TestCase):

    def test_zero_init_readout_is_bit_identical_to_parent(self):
        control = _build_parent_control().eval()
        delta = _build_delta().eval()
        feat = torch.randn(2, 8, 4, 5)
        with torch.no_grad():
            expected = control(feat, deterministic=True)
            actual = delta(feat, deterministic=True)
        self.assertTrue(torch.equal(expected[0], actual[0]))
        self.assertEqual(actual[3].shape, feat.shape)
        self.assertEqual(actual[4].shape, feat.shape)

    def test_no_grad_history_still_supervises_predictor(self):
        model = _build_delta().train()
        frames = [torch.randn(2, 8, 4, 4) for _ in range(3)]

        with torch.no_grad():
            first = model(frames[0], deterministic=True)
            second = model(frames[1], deterministic=True)
        self.assertEqual(float(first[5]['stat_delta_pred_loss']), 0.0)
        self.assertEqual(float(second[5]['stat_delta_pred_loss']), 0.0)

        out, rec, latent, _, _, stats = model(
            frames[2], deterministic=True)
        self.assertGreater(float(stats['stat_delta_pred_loss']), 0.0)
        self.assertEqual(
            float(stats['stat_delta_valid_transitions']), 2.0)
        (out.square().mean() + rec.square().mean() + latent).backward()

        final = model.posterior_delta_predictor[-1]
        self.assertIsNotNone(final.weight.grad)
        self.assertIsNotNone(final.bias.grad)
        self.assertGreater(float(final.weight.grad.abs().sum()), 0.0)
        self.assertTrue(torch.isfinite(final.weight.grad).all())

    def test_readout_consumes_bounded_delta_forecast(self):
        model = _build_delta().eval()
        with torch.no_grad():
            model.posterior_delta_predictor[-1].bias.fill_(0.01)
        feat = torch.randn(1, 8, 3, 4)
        with torch.no_grad():
            out, _, _, h_t, z_t, _ = model(feat, deterministic=True)
            mu_p = model.prior_mu(h_t)
            delta = model.posterior_delta_predictor(
                torch.cat([h_t, mu_p], dim=1))
            expected = feat + model.output_proj(
                z_t + model.delta_alpha * delta)
        self.assertTrue(torch.allclose(out, expected, atol=1e-6, rtol=1e-5))

    def test_reset_clears_cross_sequence_prediction_history(self):
        model = _build_delta().train()
        model(torch.randn(1, 8, 3, 4), deterministic=True)
        model.reset_state()
        _, _, _, _, _, stats = model(
            torch.randn(1, 8, 3, 4), deterministic=True)
        self.assertEqual(float(stats['stat_delta_pred_loss']), 0.0)
        self.assertIsNotNone(model._delta_prev_z)
        _, _, _, _, _, second_stats = model(
            torch.randn(1, 8, 3, 4), deterministic=True)
        self.assertGreater(
            float(second_stats['stat_delta_pred_loss']), 0.0)

    def test_constructor_rejects_disabled_or_unbounded_controls(self):
        for kwargs in (
                dict(pred_weight=1.0),
                dict(delta_weight=-0.1),
                dict(delta_alpha=-0.1),
                dict(delta_alpha=1.1),
                dict(delta_weight=float('nan'))):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    _build_delta(**kwargs)

    def test_checked_in_config_freezes_single_variable_recipe(self):
        cfg = Config.fromfile(_CONFIG)
        tf = cfg.model.temporal_fusion
        self.assertEqual(tf.type, 'PosteriorDeltaReadoutRSSMFusion')
        self.assertEqual(tf.pred_weight, 0.0)
        self.assertEqual(tf.delta_weight, 1.0)
        self.assertEqual(tf.delta_alpha, 0.25)
        self.assertEqual(tf.free_nats, 0.0)
        self.assertEqual(tf.free_nats_per_cell, 1.0)
        self.assertEqual(tf.beta_dyn, 1.0)
        self.assertEqual(tf.beta_rep, 0.1)
        self.assertEqual(cfg.model.rssm_bptt_steps, 1)
        self.assertEqual(cfg.runner.max_epochs, 12)
        self.assertEqual(cfg.checkpoint_config.interval, 1)
        self.assertEqual(cfg.data.workers_per_gpu, 1)
        self.assertEqual(cfg.custom_hooks[0].type,
                         'KLScaleSchedulerHook')
        self.assertEqual(cfg.custom_hooks[0].end_epoch, 5)


if __name__ == '__main__':
    unittest.main()
