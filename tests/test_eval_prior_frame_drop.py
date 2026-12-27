import unittest

import torch
import torch.nn as nn

from me_rssm.sanity.eval_prior_frame_drop import PriorDropInstaller


class DummyFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = []

    def reset_state(self):
        self.calls.append(('reset', None))

    def forward(self, feat, velocity=None, use_posterior=True,
                deterministic=True, detach_state=True, **kwargs):
        self.calls.append(('forward', use_posterior))
        output = feat + 2.0
        return output, None, None, None, None, {}


class DummyDetector(nn.Module):
    def __init__(self, seq_len=3):
        super().__init__()
        self.seq_len = seq_len
        self.temporal_fusion = DummyFusion()
        self.feat = torch.zeros(1, 1, 1, 1)

    def extract_feat(self, points, img, img_metas, is_valid_mask=None,
                     feat_or_dict=0, **kwargs):
        output = self.temporal_fusion(
            self.feat, use_posterior=True, deterministic=True)
        return dict(output=output[0])


class PriorDropInstallerTest(unittest.TestCase):
    def test_k0_keeps_normal_posterior_path(self):
        model = DummyDetector()
        model.eval()
        PriorDropInstaller(model, 0).install()
        out = model.extract_feat(None, None, None, None, 1)['output']
        self.assertTrue(torch.equal(out, model.feat + 2.0))
        self.assertEqual(model.temporal_fusion.calls, [('forward', True)])

    def test_k1_uses_prior_and_removes_current_feat_bypass(self):
        model = DummyDetector()
        model.eval()
        installer = PriorDropInstaller(model, 1)
        installer.install()

        model.extract_feat(None, None, None, None, 0)
        out = model.extract_feat(None, None, None, None, 1)['output']

        self.assertTrue(torch.equal(out, torch.full_like(out, 2.0)))
        self.assertEqual(
            model.temporal_fusion.calls,
            [('forward', True), ('forward', False)])
        self.assertEqual(installer.stats['current_prior_calls'], 1)
        self.assertEqual(installer.stats['history_prior_calls'], 0)

    def test_k2_prior_drops_last_history_and_current(self):
        model = DummyDetector(seq_len=3)
        model.eval()
        installer = PriorDropInstaller(model, 2)
        installer.install()

        model.extract_feat(None, None, None, None, 0)
        model.extract_feat(None, None, None, None, 0)
        model.extract_feat(None, None, None, None, 1)

        self.assertEqual(
            model.temporal_fusion.calls,
            [('forward', True), ('forward', False), ('forward', False)])
        self.assertEqual(installer.stats['history_prior_calls'], 1)
        self.assertEqual(installer.stats['current_prior_calls'], 1)

    def test_reset_state_resets_history_index(self):
        model = DummyDetector(seq_len=3)
        model.eval()
        installer = PriorDropInstaller(model, 2)
        installer.install()

        model.temporal_fusion.reset_state()
        model.extract_feat(None, None, None, None, 0)
        self.assertTrue(model.temporal_fusion.calls[-1][1])

        model.temporal_fusion.reset_state()
        model.extract_feat(None, None, None, None, 0)
        self.assertTrue(model.temporal_fusion.calls[-1][1])
        self.assertEqual(installer.stats['history_prior_calls'], 0)
        self.assertEqual(installer.stats['sequences_started'], 2)


    def test_strict_prior_metadata_is_truthful(self):
        model = DummyDetector()
        model.temporal_fusion.current_feat_excluded_from_prior = True
        stats = PriorDropInstaller(model, 1).stats
        self.assertIn('strict: current feat is excluded', stats['strictness'])
        self.assertNotIn('still participates', stats['strictness'])


if __name__ == '__main__':
    unittest.main()
