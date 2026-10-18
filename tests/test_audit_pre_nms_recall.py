import unittest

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


if __name__ == '__main__':
    unittest.main()
