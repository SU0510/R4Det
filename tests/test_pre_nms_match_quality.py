import unittest
import numpy as np

from tools.audit_pre_nms_match_quality import match_one_to_one, moderate_flags, quality_arrays
from tools.analyze_pre_nms_failure_modes import _repair_row, align_moderate, moderate_flags as failure_moderate_flags
from tools.analyze_pre_nms_ranking import compute_retention


class MatchQualityAuditTest(unittest.TestCase):
    def annos(self):
        return dict(
            name=np.asarray(['Car', 'DontCare', 'Person_sitting', 'Car', 'Truck']),
            difficulty=np.asarray([0, 0, 0, 0, 0]),
            location=np.asarray([[40., 0., 0.], [10., 0., 0.], [20., 0., 0.],
                                 [60., 0., 0.], [80., 0., 0.]]))

    def test_moderate_flags_keep_alignment_and_exclude_other(self):
        flags = moderate_flags(self.annos())
        np.testing.assert_array_equal(flags, [True, False, True, False])
        failure, _ = failure_moderate_flags(self.annos())
        self.assertEqual(failure[0], True); self.assertEqual(failure[2], True); self.assertEqual(failure[3], True); self.assertEqual(failure[4], False)
        frame = {'gt_rows': [dict(label=2), dict(label=2), dict(label=3)]}
        aligned, details = align_moderate(frame, self.annos())
        self.assertEqual(aligned, [True, True, False])
        self.assertEqual([x['difficulty'] for x in details], [0, 1, 2])

    def test_matching_is_one_to_one_and_classwise(self):
        iou = np.asarray([[.9, .8], [.7, .6], [.4, .3]], dtype=np.float32)
        result = match_one_to_one(iou, [.9, .8, .95], [2, 2, 3], [2, 2], [True, True])
        self.assertEqual(result['tp'], 2)
        self.assertEqual(result['fn'], 0)
        self.assertEqual(result['by_class']['Car']['tp'], 2)
        self.assertEqual(result['by_class']['Car']['fn'], 0)

    def test_threshold_is_strict_and_mixed(self):
        iou = np.asarray([[.8, .1], [.1, .5]], dtype=np.float32)
        result = match_one_to_one(iou, [.9, .9], [0, 2], [0, 2], [True, True])
        # Pedestrian uses .25, Car uses .5 with strict >, so only Pedestrian matches.
        self.assertEqual(result['by_class']['Pedestrian']['tp'], 1)
        self.assertEqual(result['by_class']['Car']['tp'], 0)

    def test_quality_targets_use_best_gt_and_same_class_iou(self):
        iou = np.asarray([[.8, .1], [.2, .6]], dtype=np.float32)
        class_scores = np.asarray([[.9, .1, .05, 0.], [.1, .1, .8, 0.]], dtype=np.float32)
        quality = np.asarray([.7, .3], dtype=np.float32)
        out = quality_arrays(iou, class_scores, quality, [0], [0, 2])
        np.testing.assert_allclose(out['iou_any'], [.8, .6])
        np.testing.assert_allclose(out['iou_same'], [.8, .6])
        np.testing.assert_allclose(out['gt_class_score'], [.9, .8])
        np.testing.assert_array_equal(out['matched'], [True, False])

    def test_truck_repair_separates_dimensions_from_center(self):
        gt = np.asarray([0., 0., 0., 2., 5., 3., 0.], dtype=np.float64)
        pred = np.asarray([1., 0., 0., 2.5, 8., 2., .2], dtype=np.float64)
        row = _repair_row(gt, pred)
        self.assertGreater(row['repair_iou']['gt_xy_dimensions_yaw'], .999)
        self.assertLess(row['repair_iou']['gt_yaw'], .5)
        self.assertAlmostEqual(row['center_xy_error_m'], 1.)


    def test_ranking_retention_uses_quality_and_mixed_thresholds(self):
        report = {'frames': [
            {'valid_moderate_gt': 2, 'pre_candidate_count': 3},
            {'valid_moderate_gt': 1, 'pre_candidate_count': 3},
        ]}
        arrays = {
            'label': np.asarray([0, 2, 2, 3, 2, 3], dtype=np.uint8),
            'score': np.asarray([.8, .7, .6, .5, .4, .3], dtype=np.float32),
            'quality': np.asarray([.1, .9, .8, .5, .8, .2], dtype=np.float32),
            'iou_same': np.asarray([.25, .51, .51, .51, .51, .51], dtype=np.float32),
            'matched': np.asarray([False, True, True, True, False, False]),
        }
        result = compute_retention(report, arrays, ks=(1, 3))
        overall = result['by_scope']['all']
        self.assertEqual(overall['matched'], 3)
        self.assertEqual(overall['iou_pass'], 5)
        self.assertEqual(overall['k1']['score_matched_retained'], 1)
        self.assertEqual(overall['k1']['quality_matched_retained'], 1)
        self.assertEqual(overall['k3']['quality_matched_retained'], 3)
        truck = result['by_scope']['Truck']
        self.assertEqual(truck['k1']['score_matched_retained'], 1)
        self.assertEqual(truck['k1']['quality_matched_retained'], 0)

    def test_empty_gt_frame_is_valid(self):
        out = quality_arrays(np.zeros((2, 0), dtype=np.float32),
                             np.asarray([[.9, .1, 0., 0.], [.1, .8, 0., 0.]], dtype=np.float32),
                             np.asarray([.5, .4], dtype=np.float32), [], [])
        self.assertEqual(len(out['score']), 0)


if __name__ == '__main__':
    unittest.main()
