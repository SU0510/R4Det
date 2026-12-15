"""Unit tests for me_rssm/missing_obs_rssm.py (CPU only).

Preregistration companion: docs/missing_obs_prereg_20261026.md.

Mechanism contract being pinned:
1. On a dropped sample the detector's residual base is the *previous*
   frame's detached BEV, not the current one -- so the current
   observation cannot carry the task.
2. Rows without a usable previous base fall back to the current feat and
   are counted in ``stat_blackout_fallback_frac`` (never silently
   pretend to black out).
3. ``missing_base='off'`` reproduces DP-0 exactly (weights copied, same
   outputs), and ``'zeros'`` removes the base outright.
4. The cached base is detached: no gradient path from frame t+1's output
   back into frame t's observation encoder.
5. Eval never blacks out; resets clear/invalidate the cache.
6. Logging-only innovation stats: target RMS and explained energy are
   consistent with a manual recomputation.

Run:
  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest \
    me_rssm/sanity/test_missing_obs_rssm.py -q -p no:warnings
"""

import unittest

import torch

from me_rssm.drop_pred_rssm import ObsDropPredictiveRSSMFusion
from me_rssm.missing_obs_rssm import MissingObsPredictiveRSSMFusion


def _cfg(**overrides):
    cfg = dict(
        in_channels=8, out_channels=8, kernel_size=3, latent_dim=8,
        hidden_dim=4, action_dim=0, kl_scale=1.0, free_nats=0.5,
        min_std=0.1, init_std=0.2,
        obs_drop_prob=0.0, beta_dyn=1.0, beta_rep=0.1, pred_weight=1.0,
        missing_base='prev',
    )
    cfg.update(overrides)
    return cfg


def _build(**overrides):
    torch.manual_seed(0)
    return MissingObsPredictiveRSSMFusion(**_cfg(**overrides))


class TestBlackoutBase(unittest.TestCase):

    def test_drop_all_first_frame_falls_back(self):
        f = _build(obs_drop_prob=1.0)
        f.train()
        feat = torch.randn(2, 8, 4, 4)
        out, _, _, h_t, z_t, stats = f(feat, deterministic=True)
        mu_p = f.prior_mu(h_t)
        # No previous base yet: the current feat must stay (impossible task
        # otherwise), and the fallback must be reported.
        self.assertTrue(torch.allclose(
            out, f.output_proj(mu_p) + feat, atol=1e-5))
        self.assertAlmostEqual(
            float(stats['stat_blackout_frac']), 0.0, places=6)
        self.assertAlmostEqual(
            float(stats['stat_blackout_fallback_frac']), 1.0, places=6)

    def test_drop_all_second_frame_uses_previous_feat(self):
        f = _build(obs_drop_prob=1.0)
        f.train()
        feat0 = torch.randn(2, 8, 4, 4)
        feat1 = torch.randn(2, 8, 4, 4)
        f(feat0, deterministic=True)
        out, _, _, h_t, z_t, stats = f(feat1, deterministic=True)
        mu_p = f.prior_mu(h_t)
        expected = f.output_proj(mu_p) + feat0
        self.assertTrue(torch.allclose(out, expected, atol=1e-5))
        self.assertFalse(torch.allclose(
            out, f.output_proj(mu_p) + feat1, atol=1e-4))
        self.assertAlmostEqual(
            float(stats['stat_blackout_frac']), 1.0, places=6)
        self.assertAlmostEqual(
            float(stats['stat_blackout_fallback_frac']), 0.0, places=6)

    def test_no_drop_keeps_current_feat(self):
        f = _build(obs_drop_prob=0.0)
        f.train()
        feat0 = torch.randn(2, 8, 4, 4)
        feat1 = torch.randn(2, 8, 4, 4)
        f(feat0, deterministic=True)
        out, _, _, h_t, _, stats = f(feat1, deterministic=True)
        e_t = f.encoder(feat1)
        mu_q = f.posterior_mu(torch.cat([h_t, e_t], dim=1))
        self.assertTrue(torch.allclose(
            out, f.output_proj(mu_q) + feat1, atol=1e-5))
        self.assertAlmostEqual(
            float(stats['stat_blackout_frac']), 0.0, places=6)

    def test_zeros_mode_removes_base(self):
        f = _build(obs_drop_prob=1.0, missing_base='zeros')
        f.train()
        feat0 = torch.randn(2, 8, 4, 4)
        feat1 = torch.randn(2, 8, 4, 4)
        f(feat0, deterministic=True)
        out, _, _, h_t, _, stats = f(feat1, deterministic=True)
        mu_p = f.prior_mu(h_t)
        self.assertTrue(torch.allclose(
            out, f.output_proj(mu_p), atol=1e-5))
        self.assertAlmostEqual(
            float(stats['stat_blackout_frac']), 1.0, places=6)

    def test_off_mode_matches_dp0(self):
        base_kwargs = dict(
            in_channels=8, out_channels=8, kernel_size=3, latent_dim=8,
            hidden_dim=4, action_dim=0, kl_scale=1.0, free_nats=0.5,
            min_std=0.1, init_std=0.2, obs_drop_prob=0.0,
            beta_dyn=1.0, beta_rep=0.1, pred_weight=1.0)
        torch.manual_seed(3)
        parent = ObsDropPredictiveRSSMFusion(**base_kwargs)
        child = MissingObsPredictiveRSSMFusion(
            missing_base='off', **base_kwargs)
        child.load_state_dict(parent.state_dict())
        parent.train()
        child.train()
        torch.manual_seed(11)
        feats = [torch.randn(2, 8, 4, 4) for _ in range(3)]
        for feat in feats:
            p_out = parent(feat, deterministic=True)
            c_out = child(feat, deterministic=True)
            self.assertTrue(torch.equal(p_out[0], c_out[0]))
            self.assertTrue(torch.equal(p_out[2], c_out[2]))
            self.assertTrue(torch.allclose(p_out[4], c_out[4]))

    def test_eval_never_blacks_out(self):
        f = _build(obs_drop_prob=1.0)
        f.eval()
        feat0 = torch.randn(2, 8, 4, 4)
        feat1 = torch.randn(2, 8, 4, 4)
        with torch.no_grad():
            f(feat0, deterministic=True)
            out, _, _, h_t, _, stats = f(feat1, deterministic=True)
            e_t = f.encoder(feat1)
            mu_q = f.posterior_mu(torch.cat([h_t, e_t], dim=1))
        self.assertTrue(torch.allclose(
            out, f.output_proj(mu_q) + feat1, atol=1e-5))
        self.assertAlmostEqual(
            float(stats['stat_blackout_frac']), 0.0, places=6)

    def test_bad_missing_base_rejected(self):
        with self.assertRaises(ValueError):
            _build(missing_base='current')


class TestGradientIsolation(unittest.TestCase):

    def test_cached_base_is_detached(self):
        f = _build(obs_drop_prob=1.0)
        f.train()
        feat0 = torch.randn(2, 8, 4, 4, requires_grad=True)
        feat1 = torch.randn(2, 8, 4, 4, requires_grad=True)
        f(feat0, deterministic=True)
        self.assertIsNotNone(f._prev_base)
        self.assertFalse(f._prev_base.requires_grad)
        out, _, _, _, _, _ = f(feat1, deterministic=True)
        out.sum().backward()
        self.assertIsNone(feat0.grad)

    def test_prior_receives_gradient_on_dropped_frame(self):
        f = _build(obs_drop_prob=1.0)
        f.train()
        f(torch.randn(2, 8, 4, 4), deterministic=True)
        out, _, _, _, _, _ = f(torch.randn(2, 8, 4, 4),
                               deterministic=True)
        out.sum().backward()
        prior_grad = sum(
            float(p.grad.abs().sum()) for name, p in f.named_parameters()
            if name.split('.')[0] in ('prior_mu', 'prior_logstd')
            and p.grad is not None)
        self.assertGreater(prior_grad, 0.0)


class TestCacheLifecycle(unittest.TestCase):

    def test_reset_state_clears_base(self):
        f = _build(obs_drop_prob=0.0)
        f.train()
        f(torch.randn(2, 8, 4, 4), deterministic=True)
        self.assertIsNotNone(f._prev_base)
        f.reset_state()
        self.assertIsNone(f._prev_base)
        self.assertIsNone(f._prev_base_valid)

    def test_reset_for_samples_invalidates_rows(self):
        f = _build(obs_drop_prob=1.0)
        f.train()
        f(torch.randn(4, 8, 4, 4), deterministic=True)
        f.reset_for_samples(torch.tensor([True, False, False, True]))
        self.assertTrue(torch.equal(
            f._prev_base_valid, torch.tensor([False, True, True, False])))
        cached = f._prev_base.clone()
        feat = torch.randn(4, 8, 4, 4)
        out, _, _, h_t, _, stats = f(feat, deterministic=True)
        proj = f.output_proj(f.prior_mu(h_t))
        # Rows 0 and 3 fell back to the current feat, rows 1/2 used the cache.
        self.assertTrue(torch.allclose(
            out[[0, 3]], proj[[0, 3]] + feat[[0, 3]], atol=1e-5))
        self.assertTrue(torch.allclose(
            out[[1, 2]], proj[[1, 2]] + cached[[1, 2]], atol=1e-5))
        self.assertAlmostEqual(
            float(stats['stat_blackout_frac']), 0.5, places=6)
        self.assertAlmostEqual(
            float(stats['stat_blackout_fallback_frac']), 0.5, places=6)


class TestInnovationStats(unittest.TestCase):

    def test_stats_match_manual_recomputation(self):
        f = _build(obs_drop_prob=0.0)
        f.train()
        caps = {'e': [], 'pred': []}
        f.encoder.register_forward_hook(
            lambda m, i, o: caps['e'].append(o.detach()))
        f.next_frame_predictor.register_forward_hook(
            lambda m, i, o: caps['pred'].append(o.detach()))
        f(torch.randn(2, 8, 4, 4), deterministic=True)
        _, _, _, _, _, stats = f(torch.randn(2, 8, 4, 4),
                                 deterministic=True)
        target = caps['e'][1] - caps['e'][0]
        tgt_ms = target.square().mean()
        mse = (caps['pred'][0] - target).square().mean()
        self.assertTrue(torch.allclose(
            stats['stat_innov_target_rms'], tgt_ms.sqrt(), atol=1e-6))
        self.assertTrue(torch.allclose(
            stats['stat_innov_r2'], 1.0 - mse / tgt_ms, atol=1e-6))

    def test_first_frame_stats_are_zero(self):
        f = _build(obs_drop_prob=0.0)
        f.train()
        _, _, _, _, _, stats = f(torch.randn(2, 8, 4, 4),
                                 deterministic=True)
        self.assertAlmostEqual(
            float(stats['stat_innov_target_rms']), 0.0, places=6)
        self.assertAlmostEqual(
            float(stats['stat_innov_r2']), 0.0, places=6)


class TestInterface(unittest.TestCase):

    def test_returns_six_tuple_and_prior_path(self):
        f = _build(obs_drop_prob=0.25)
        f.eval()
        feat = torch.randn(2, 8, 4, 4)
        with torch.no_grad():
            out = f(feat, use_posterior=False, deterministic=True)
        self.assertEqual(len(out), 6)
        self.assertEqual(out[0].shape, feat.shape)
        self.assertEqual(f.rssm_index2_loss_key, 'loss_rssm_latent')

    def test_sample_valid_shape_check(self):
        f = _build(obs_drop_prob=0.0)
        f.train()
        with self.assertRaises(ValueError):
            f(torch.randn(2, 8, 4, 4), sample_valid=torch.ones(3))


if __name__ == '__main__':
    unittest.main()
