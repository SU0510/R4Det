import unittest
from types import SimpleNamespace

import torch

from me_rssm.sanity.probe_history_necessity import (
    donor_indices,
    transplant_states,
)
from me_rssm.sanity.summarize_wm1_history_probe import temporal_verdict


class HistoryStateTransplantTest(unittest.TestCase):
    def test_donors_are_deterministic_and_never_self(self):
        self.assertEqual(donor_indices(None, 4), [1, 2, 3, 0])
        self.assertEqual(
            donor_indices(torch.tensor([True, False, True, False]), 4),
            [2, 2, 0, 2])
        self.assertEqual(
            donor_indices(torch.tensor([True, False, False, False]), 4),
            [None, 0, 0, 0])

    def test_h_and_z_can_be_transplanted_independently(self):
        h = torch.arange(2 * 3 * 2 * 2, dtype=torch.float32).reshape(
            2, 3, 2, 2)
        z = h + 1000

        class Fusion:
            pass

        for mode in ('transplant_h', 'transplant_z', 'transplant_hz'):
            fusion = Fusion()
            fusion.h_state = h.clone()
            fusion.z_state = z.clone()
            donors = transplant_states(fusion, None, mode)
            self.assertEqual(donors, [1, 0])
            if mode in ('transplant_h', 'transplant_hz'):
                self.assertTrue(torch.equal(fusion.h_state, h[[1, 0]]))
            else:
                self.assertTrue(torch.equal(fusion.h_state, h))
            if mode in ('transplant_z', 'transplant_hz'):
                self.assertTrue(torch.equal(fusion.z_state, z[[1, 0]]))
            else:
                self.assertTrue(torch.equal(fusion.z_state, z))

    def test_null_donor_keeps_recipient_state(self):
        h = torch.arange(2 * 1 * 1 * 1, dtype=torch.float32).reshape(
            2, 1, 1, 1)
        fusion = SimpleNamespace(h_state=h.clone(), z_state=h.clone() + 9)
        donors = transplant_states(
            fusion, torch.tensor([False, True]), 'transplant_hz')
        self.assertEqual(donors, [1, None])
        self.assertTrue(torch.equal(
            fusion.h_state, torch.tensor([1.0, 1.0]).reshape(2, 1, 1, 1)))
        self.assertTrue(torch.equal(
            fusion.z_state, torch.tensor([10.0, 10.0]).reshape(2, 1, 1, 1)))

    def test_batch_one_is_rejected(self):
        with self.assertRaises(ValueError):
            donor_indices(None, 1)


class WM1HistoryVerdictTest(unittest.TestCase):
    @staticmethod
    def report(order=-1.0, state=-1.0, donor_fraction=1.0,
               identity=True, status='full_val_complete'):
        arms = {}
        for arm in ('transplant_h', 'transplant_z', 'transplant_hz'):
            arms[arm] = {'metrics': {'transplant': {
                'attempted_rows': 100,
                'non_self_rows': int(100 * donor_fraction),
            }}}
        return {
            'status': status,
            'checks': {'identity': {'bit_exact': identity}},
            'arms': arms,
            'ap_deltas': {
                'reverse_history': {'--primary--': order},
                'shuffle_history': {'--primary--': 0.0},
                'transplant_h': {'--primary--': state},
                'transplant_z': {'--primary--': 0.0},
                'transplant_hz': {'--primary--': 0.0},
            },
        }

    def test_full_dependence_pass(self):
        result = temporal_verdict(self.report())
        self.assertEqual(result['verdict'], 'TEMPORAL_DEPENDENCE_PASS')
        self.assertTrue(result['checks']['history_beneficial'])

    def test_partial_when_only_order_changes(self):
        result = temporal_verdict(self.report(state=0.0))
        self.assertEqual(
            result['verdict'], 'TEMPORAL_DEPENDENCE_PARTIAL')

    def test_invalid_identity_or_donor_fraction(self):
        self.assertEqual(
            temporal_verdict(self.report(identity=False))['verdict'],
            'INVALID')
        self.assertEqual(
            temporal_verdict(self.report(donor_fraction=0.5))['verdict'],
            'INVALID')

    def test_positive_order_delta_is_dependent_not_beneficial(self):
        result = temporal_verdict(self.report(order=1.0))
        self.assertEqual(result['verdict'], 'TEMPORAL_DEPENDENCE_PASS')
        self.assertFalse(result['checks']['history_beneficial'])


if __name__ == '__main__':
    unittest.main()
