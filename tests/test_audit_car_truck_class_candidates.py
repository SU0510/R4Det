import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools.audit_car_truck_class_candidates import (
    CAR,
    TRUCK,
    _ap_reference_compare,
    _append_detection,
    _drop_detection,
    _pickle_compare_loaded,
    classify_truck_geometry,
    trace_statistics_with_gt,
)


class CarTruckCandidateAuditTest(unittest.TestCase):
    def test_reason_hierarchy_covers_topk_nms_maxnum_and_class_switch(self):
        raw_argmax = np.asarray([TRUCK])
        scores = np.asarray([.8])
        cases = [
            ((True, True, True, False), 'final_truck_geometry_reachable'),
            ((False, False, False, False), 'argmax_truck_geometry_lost_by_topk'),
            ((True, False, False, False), 'argmax_truck_geometry_lost_by_nms'),
            ((True, True, False, False), 'argmax_truck_geometry_lost_by_max_num'),
        ]
        for (pre, after, final, second), expected in cases:
            reason, _ = classify_truck_geometry(
                raw_argmax, np.asarray([.7]), scores,
                np.asarray([pre]), np.asarray([after]), np.asarray([final]),
                np.asarray([False]))
            self.assertEqual(reason, expected)
        reason, flags = classify_truck_geometry(
            np.asarray([CAR]), np.asarray([.7]), np.asarray([.6]),
            np.asarray([True]), np.asarray([False]), np.asarray([False]),
            np.asarray([True]))
        self.assertEqual(reason, 'car_argmax_truck_second_geometry_reachable')
        self.assertTrue(flags['car_argmax_truck_second_reachable'])

    def test_reason_rejects_nonphysical_shape_alignment(self):
        with self.assertRaises(ValueError):
            classify_truck_geometry([TRUCK], [.7], [.1], [True], [True], [True], [])

    def test_drop_and_append_keep_detection_schema(self):
        anno = {
            'name': np.asarray(['Car', 'Truck'], dtype='<U16'),
            'bbox': np.asarray([[0, 0, 1, 1], [2, 2, 3, 3]], dtype=np.float32),
            'score': np.asarray([.9, .8], dtype=np.float32),
            'sample_idx': np.asarray([4, 4], dtype=np.int64),
        }
        dropped = _drop_detection(anno, 0)
        self.assertEqual(dropped['name'].tolist(), ['Truck'])
        self.assertEqual(dropped['bbox'].shape, (1, 4))
        appended = _append_detection(dropped, anno, 0, 'Truck', .7)
        self.assertEqual(appended['name'].tolist(), ['Truck', 'Truck'])
        np.testing.assert_allclose(appended['score'], [.8, .7])
        np.testing.assert_array_equal(appended['sample_idx'], [4, 4])

    def test_ap_reference_supports_decomposition_topk_hierarchy(self):
        curves = {'Car': {'ap': 52.119863}, 'Truck': {'ap': 32.159174}}
        reference = {'topk_1000': {'metrics': {
            'pts_bbox/KITTI/Car_3D_moderate_strict': 52.1199,
            'pts_bbox/KITTI/Truck_3D_moderate_strict': 32.1592,
        }}}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'summary.json'
            path.write_text(json.dumps(reference))
            result = _ap_reference_compare(curves, path)
        self.assertTrue(result['exact'])
        self.assertEqual(result['reference_scope'], 'topk_1000')

    def test_pickle_compare_rejects_raw_pts_bbox_reference(self):
        kitti = [{'name': np.asarray(['Truck']), 'score': np.asarray([.5])}]
        raw = [{'pts_bbox': {'scores_3d': np.asarray([.5])}}]
        result = _pickle_compare_loaded(kitti, raw)
        self.assertFalse(result['exact'])
        self.assertEqual(result['reason'], 'reference_is_raw_pts_bbox_not_kitti')

    def test_trace_assignments_match_official_greedy_choice(self):
        # The official matcher chooses the unassigned detection with maximum
        # overlap for a GT, then marks the other near detection as duplicate.
        overlaps = np.asarray([[.8], [.7]], dtype=np.float64)
        gt_data = np.asarray([[0, 0, 10, 10, 0]], dtype=np.float64)
        dt_data = np.asarray([
            [0, 0, 9, 9, 0, .9],
            [0, 0, 8, 8, 0, .8],
        ], dtype=np.float64)
        result = trace_statistics_with_gt(
            overlaps, gt_data, dt_data,
            np.asarray([0], dtype=np.int64),
            np.asarray([0, 0], dtype=np.int64),
            np.zeros((0, 4), dtype=np.float64), 2, .5, .1)
        self.assertEqual(result[0], 1)
        self.assertEqual(result[3], 1)
        self.assertEqual(result[7].tolist(), [1, 4])
        self.assertEqual(result[8].tolist(), [0, -1])


if __name__ == '__main__':
    unittest.main()
