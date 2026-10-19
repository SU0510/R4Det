import unittest
from pathlib import Path
from unittest.mock import patch

from tools.audit_pre_nms_recall import summarize_iou_matrix


class PreNMSRecallTest(unittest.TestCase):
    def test_geometry_and_semantic_coverage_are_separate(self):
        iou = [[0.60, 0.10], [0.20, 0.55], [0.15, 0.45]]
        # The best geometric candidate for GT1 has the wrong argmax class.
        labels = [1, 0, 0]
        scores = [0.9, 0.8, 0.7]
        gt_labels = [0, 1]
        result = summarize_iou_matrix(iou, labels, scores, gt_labels)
        self.assertEqual(result['count'], 2)
        self.assertAlmostEqual(result['gt_rows'][0]['max_iou'], 0.60)
        self.assertAlmostEqual(result['gt_rows'][0]['max_sem_iou'], 0.20)
        self.assertTrue(result['gt_rows'][0]['geometry_strict'])
        self.assertFalse(result['gt_rows'][0]['semantic_strict'])
        self.assertAlmostEqual(result['gt_rows'][1]['max_iou'], 0.55)
        self.assertAlmostEqual(result['gt_rows'][1]['max_sem_iou'], 0.10)

    def test_empty_candidates_and_class_summary(self):
        result = summarize_iou_matrix([], [], [], [0, 2])
        self.assertEqual(result['candidate_count'], 0)
        self.assertEqual(result['gt_rows'][0]['max_iou'], 0.0)
        self.assertEqual(result['gt_rows'][1]['best_pred_label'], -1)
        self.assertEqual(result['class_summary']['Pedestrian']['geometry_strict'], 0.0)
        self.assertEqual(result['class_summary']['Car']['geometry_strict'], 0.0)

    def test_pairwise_chunking_preserves_pair_order(self):
        import sys, types, torch
        from tools.audit_pre_nms_recall import pairwise_bottom_iou3d
        calls = []
        def fake_bev(a, b, **kwargs):
            calls.append(len(a))
            return torch.ones(len(a))
        mmcv = types.ModuleType('mmcv')
        ops = types.ModuleType('mmcv.ops')
        ops.box_iou_rotated = fake_bev
        with patch.dict(sys.modules, {'mmcv': mmcv, 'mmcv.ops': ops}):
            boxes = torch.tensor([[0., 0., 0., 2., 2., 2., 0.]]).repeat(5, 1)
            gt = boxes[:2].clone()
            actual = pairwise_bottom_iou3d(boxes, gt, chunk_size=2)
        self.assertEqual(calls, [4, 4, 2])
        self.assertEqual(tuple(actual.shape), (5, 2))
        self.assertTrue(torch.equal(actual, torch.ones(5, 2)))

    def test_launcher_keeps_receipts_outside_audit_directory(self):
        launcher = (Path(__file__).resolve().parents[1] / 'tools/run_pre_nms_after_idle.sh').read_text()
        self.assertNotIn('mkdir -p "$out"', launcher)
        self.assertNotIn('mkdir -p "$BASE/$stage"', launcher)
        self.assertIn('$BASE/${stage}_launch_receipt.txt', launcher)
        self.assertIn('set -euo pipefail', launcher)
        self.assertIn("r['n_frames']==expected", launcher)


if __name__ == '__main__':
    unittest.main()
