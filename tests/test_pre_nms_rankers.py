import unittest
import torch

from tools.pre_nms_rankers import quality_quota_topk


class QualityQuotaTopKTest(unittest.TestCase):
    def setUp(self):
        self.scores = torch.tensor([
            [.9, .0, .0, .0],
            [.8, .0, .0, .0],
            [.0, .0, .7, .0],
            [.0, .0, .65, .0],
            [.0, .0, .6, .0],
            [.0, .0, .0, .62],
            [.0, .0, .0, .5],
            [.0, .45, .0, .0],
        ], dtype=torch.float32)
        self.quality = torch.tensor([.1, .2, .1, .9, .8, .2, .95, .9])

    def test_quota_is_preserved_and_car_truck_are_reranked(self):
        selected, stats = quality_quota_topk(
            self.scores, self.quality, 5, 'quota_sqrt_car_truck')
        self.assertEqual(stats['quotas'], [2, 0, 2, 1])
        self.assertEqual(set(selected.tolist()), {0, 1, 3, 4, 6})
        self.assertEqual(int((self.scores.argmax(1)[selected] == 2).sum()), 2)
        self.assertEqual(int((self.scores.argmax(1)[selected] == 3).sum()), 1)

    def test_truck_only_mode_leaves_car_score_selection_unchanged(self):
        selected, stats = quality_quota_topk(
            self.scores, self.quality, 5, 'quota_quality_truck')
        self.assertEqual(stats['quotas'], [2, 0, 2, 1])
        self.assertEqual(set(selected.tolist()), {0, 1, 2, 3, 6})

    def test_no_truncation_returns_all_indices(self):
        selected, stats = quality_quota_topk(
            self.scores, self.quality, 8, 'quota_quality_car_truck')
        self.assertEqual(selected.tolist(), list(range(8)))
        self.assertEqual(stats['overlap'], 1.0)


if __name__ == '__main__':
    unittest.main()
