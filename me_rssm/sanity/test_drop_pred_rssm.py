"""Unit tests for me_rssm/drop_pred_rssm.py (CPU only).

Preregistration companion: docs/drop_pred_screen_prereg_20261025.md.

These tests pin the mechanism contract of ObsDropPredictiveRSSMFusion:
1. Observation dropping routes dropped samples through the prior and
   blocks any posterior gradient from the task losses.
2. The KL population excludes dropped samples; the index-2 objective
   is zero for them (task loss is their only training signal).
3. The innovation prediction target is e_{t+1} - e_t in encoder space,
   scored against the prediction stashed at frame t.
4. Buffers reset on new sequences / invalidated per sample.
5. Eval never drops.

Run:
  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest \
    me_rssm/sanity/test_drop_pred_rssm.py -q -p no:warnings
"""

import unittest

import torch
import torch.nn.functional as F

from me_rssm.drop_pred_rssm import ObsDropPredictiveRSSMFusion


def _build(**overrides):
    cfg = dict(
        in_channels=8, out_channels=8, kernel_size=3, latent_dim=8,
        hidden_dim=4, action_dim=0, kl_scale=1.0, free_nats=0.5,
        min_std=0.1, init_std=0.2,
        obs_drop_prob=0.0, beta_dyn=1.0, beta_rep=0.1, pred_weight=1.0,
    )
    cfg.update(overrides)
    torch.manual_seed(0)
    return ObsDropPredictiveRSSMFusion(**cfg)


def _param_group_sum(model, prefix):
    total = 0.0
    found = False
    for name, p in model.named_parameters():
        if name.split('.')[0] == prefix and p.grad is not None:
            total += float(p.grad.abs().sum())
            found = True
    return total, found


class TestObservationDrop(unittest.TestCase):

    def test_drop_all_routes_through_prior(self):
        f = _build(obs_drop_prob=1.0)
        f.train()
        feat = torch.randn(2, 8, 4, 4)
        out, rec, latent, h_t, z_t, stats = f(feat, deterministic=True)
        self.assertAlmostEqual(float(latent), 0.0, places=6)
        self.assertAlmostEqual(float(stats['stat_obs_drop_frac']), 1.0,
                               places=6)
        # z == prior mean -> output == output_proj(mu_p) + feat
        mu_p = f.prior_mu(h_t)
        expected = f.output_proj(mu_p) + feat
        self.assertTrue(torch.allclose(out, expected, atol=1e-4))
        self.assertTrue(torch.allclose(z_t, mu_p, atol=1e-5))

    def test_drop_all_blocks_posterior_gradient(self):
        f = _build(obs_drop_prob=1.0)
        f.train()
        feat = torch.randn(2, 8, 4, 4)
        out, rec, latent, h_t, z_t, stats = f(feat, deterministic=True)
        (out.sum() + rec.sum()).backward()
        post_sum, post_found = _param_group_sum(f, 'posterior_mu')
        post_sum2, _ = _param_group_sum(f, 'posterior_logstd')
        self.assertEqual(post_sum + post_sum2, 0.0)
        self.assertTrue(post_found)
        prior_sum, prior_found = _param_group_sum(f, 'prior_mu')
        self.assertGreater(prior_sum, 0.0)
        self.assertTrue(prior_found)

    def test_no_drop_uses_posterior(self):
        f = _build(obs_drop_prob=0.0)
        f.train()
        feat = torch.randn(2, 8, 4, 4)
        out, rec, latent, h_t, z_t, stats = f(feat, deterministic=True)
        self.assertAlmostEqual(float(stats['stat_obs_drop_frac']), 0.0,
                               places=6)
        e_t = f.encoder(feat)
        mu_q = f.posterior_mu(torch.cat([h_t, e_t], dim=1))
        self.assertTrue(torch.allclose(z_t, mu_q, atol=1e-5))
        (out.sum() + rec.sum() + latent).backward()
        post_sum, post_found = _param_group_sum(f, 'posterior_mu')
        self.assertGreater(post_sum, 0.0)
        self.assertTrue(post_found)

    def test_partial_drop_fraction_and_zeroed_latent(self):
        torch.manual_seed(7)
        f = _build(obs_drop_prob=0.5)
        f.train()
        feat = torch.randn(64, 8, 4, 4)
        _, _, latent, _, _, stats = f(feat, deterministic=True)
        frac = float(stats['stat_obs_drop_frac'])
        self.assertGreater(frac, 0.2)
        self.assertLess(frac, 0.8)
        per_sample = f._last_latent_loss_per_sample
        # Zero entries must exist (dropped) and non-zero entries must exist.
        self.assertLess(float(per_sample.abs().min()), 1e-12)
        self.assertGreater(float(per_sample.abs().max()), 0.0)

    def test_eval_never_drops(self):
        f = _build(obs_drop_prob=1.0)
        f.eval()
        feat = torch.randn(4, 8, 4, 4)
        with torch.no_grad():
            out, rec, latent, h_t, z_t, stats = f(feat, deterministic=True)
        self.assertAlmostEqual(float(stats['stat_obs_drop_frac']), 0.0,
                               places=6)
        e_t = f.encoder(feat)
        mu_q = f.posterior_mu(torch.cat([h_t, e_t], dim=1))
        self.assertTrue(torch.allclose(z_t, mu_q, atol=1e-5))


class TestBalancedKL(unittest.TestCase):

    def test_kl_excludes_dropped_population(self):
        f = _build(obs_drop_prob=1.0)
        f.train()
        feat = torch.randn(2, 8, 4, 4)
        _, _, latent, _, _, stats = f(feat, deterministic=True)
        self.assertAlmostEqual(float(latent), 0.0, places=6)

    def test_kl_zero_when_all_valid_matches_manual(self):
        f = _build(obs_drop_prob=0.0, free_nats=0.0, kl_scale=1.0,
                   pred_weight=0.0)
        f.train()
        feat = torch.randn(2, 8, 4, 4)
        out, rec, latent, h_t, z_t, stats = f(feat, deterministic=True)
        # Recompute the balanced KL manually from a second pass over the
        # same modules (pure convs, deterministic given h_t).
        e_t = f.encoder(feat)
        mu_q = f.posterior_mu(torch.cat([h_t, e_t], dim=1))
        ls_q = f.posterior_logstd(torch.cat([h_t, e_t], dim=1))
        mu_p = f.prior_mu(h_t)
        ls_p = f.prior_logstd(h_t)

        def softclamp(ls):
            ls = f.min_logstd + F.softplus(ls - f.min_logstd)
            return torch.clamp(ls, max=0.0)

        ls_q, ls_p = softclamp(ls_q), softclamp(ls_p)
        var_q, var_p = torch.exp(2 * ls_q), torch.exp(2 * ls_p)
        kl = (ls_p - ls_q + (var_q + (mu_q - mu_p) ** 2)
              / (2 * var_p) - 0.5)
        dyn = kl.flatten(1).mean(1)
        rep = kl.flatten(1).mean(1)
        manual = (1.0 * dyn + 0.1 * rep).mean()
        self.assertTrue(torch.allclose(latent, manual, atol=1e-5))


class TestInnovationPrediction(unittest.TestCase):

    def test_first_frame_has_no_pred_second_frame_scores_target(self):
        f = _build(obs_drop_prob=0.0)
        f.train()
        caps = {'e': [], 'pred': []}
        f.encoder.register_forward_hook(
            lambda m, i, o: caps['e'].append(o.detach()))
        f.next_frame_predictor.register_forward_hook(
            lambda m, i, o: caps['pred'].append(o.detach()))
        f0 = torch.randn(2, 8, 4, 4)
        f1 = torch.randn(2, 8, 4, 4)
        _, _, _, _, _, stats0 = f(f0, deterministic=True)
        self.assertAlmostEqual(float(stats0['stat_pred_loss']), 0.0,
                               places=6)
        _, _, _, _, _, stats1 = f(f1, deterministic=True)
        expected = F.smooth_l1_loss(
            caps['pred'][0], caps['e'][1] - caps['e'][0],
            reduction='none').flatten(1).mean(1).mean()
        self.assertTrue(
            torch.allclose(stats1['stat_pred_loss'], expected, atol=1e-5))

    def test_reset_state_clears_buffers(self):
        f = _build(obs_drop_prob=0.0)
        f.train()
        f(torch.randn(2, 8, 4, 4), deterministic=True)
        self.assertIsNotNone(f._pred_buffer)
        f.reset_state()
        self.assertIsNone(f._pred_buffer)
        self.assertIsNone(f._pred_prev_e)
        self.assertIsNone(f._pred_buffer_valid)
        _, _, _, _, _, stats = f(torch.randn(2, 8, 4, 4),
                                 deterministic=True)
        self.assertAlmostEqual(float(stats['stat_pred_loss']), 0.0,
                               places=6)

    def test_reset_for_samples_invalidates_pair(self):
        f = _build(obs_drop_prob=0.0)
        f.train()
        f(torch.randn(4, 8, 4, 4), deterministic=True)
        mask = torch.tensor([False, True, False, True])
        f.reset_for_samples(mask)
        expected = torch.tensor([True, False, True, False])
        self.assertTrue(torch.equal(f._pred_buffer_valid, expected))


class TestInterface(unittest.TestCase):

    def test_returns_six_tuple_and_prior_path(self):
        f = _build(obs_drop_prob=0.25)
        f.eval()
        feat = torch.randn(2, 8, 4, 4)
        with torch.no_grad():
            out = f(feat, use_posterior=False, deterministic=True)
        self.assertEqual(len(out), 6)
        self.assertEqual(out[0].shape, feat.shape)

    def test_sample_valid_shape_check(self):
        f = _build(obs_drop_prob=0.0)
        f.train()
        with self.assertRaises(ValueError):
            f(torch.randn(2, 8, 4, 4), sample_valid=torch.ones(3))


if __name__ == '__main__':
    unittest.main()
