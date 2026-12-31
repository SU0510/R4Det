import unittest

import numpy as np

from tools.decompose_official_ap import (
    STATUS_BACKGROUND_FP,
    STATUS_TP,
    _gpu_bev_boxes,
    _gpu_bev_iou32,
    boxes7,
    decompose_transition,
    role_counts,
)


class DecomposeOfficialAPTest(unittest.TestCase):
    def test_boxes7_maps_camera_frame_and_pairwise_yaw_sign(self):
        anno = {
            "location": np.asarray([[1.0, -2.0, 3.0]], dtype=np.float64),
            "dimensions": np.asarray([[2.0, 1.5, 4.0]], dtype=np.float64),
            "rotation_y": np.asarray([0.3], dtype=np.float64),
        }
        np.testing.assert_allclose(
            boxes7(anno, 2), [[1.0, 3.0, 2.0, 2.0, 4.0, 1.5, -0.3]])
        np.testing.assert_allclose(
            boxes7(anno, 1), [[1.0, 3.0, 0.0, 2.0, 4.0, 1.0, -0.3]])

    def test_gpu_bev_boxes_preserve_rotation_y(self):
        anno = {
            "location": np.asarray([[1.0, -2.0, 3.0]], dtype=np.float32),
            "dimensions": np.asarray([[2.0, 1.5, 4.0]], dtype=np.float32),
            "rotation_y": np.asarray([0.3], dtype=np.float32),
        }
        np.testing.assert_allclose(
            _gpu_bev_boxes(anno), [[1.0, 3.0, 0.0, 2.0, 4.0, 1.0, 0.3]])

    def test_gpu_bev_iou32_identity_rotated_pair_and_empty(self):
        box = np.asarray([[0.0, 0.0, 0.0, 4.0, 2.0, 1.0, 0.1]],
                         dtype=np.float32)
        np.testing.assert_allclose(_gpu_bev_iou32(box, box), [[1.0]],
                                   atol=1e-6, rtol=0)

        vertical = np.asarray([[0.0, 0.0, 0.0, 4.0, 2.0, 1.0, 0.0]],
                              dtype=np.float32)
        horizontal = np.asarray([
            [0.0, 0.0, 0.0, 2.0, 4.0, 1.0, np.pi / 2.0]],
            dtype=np.float32)
        np.testing.assert_allclose(
            _gpu_bev_iou32(vertical, horizontal), [[1.0]],
            atol=2e-6, rtol=0)

        empty = np.empty((0, 7), dtype=np.float32)
        self.assertEqual(_gpu_bev_iou32(empty, box).shape, (0, 1))
        self.assertEqual(_gpu_bev_iou32(box, empty).shape, (1, 0))
        self.assertEqual(_gpu_bev_iou32(empty, empty).shape, (0, 0))

    def test_role_counts_indexes_frame_inside_status_series(self):
        statuses = {(2, 1, 0): [
            np.asarray([STATUS_BACKGROUND_FP], dtype=np.int8),
            np.asarray([STATUS_TP], dtype=np.int8),
        ]}
        det_anno = {"name": np.asarray(["Car"])}
        self.assertEqual(
            role_counts(statuses, 2, 1, 0, 0, [0], det_anno),
            {"background_fp": 1})
        self.assertEqual(
            role_counts(statuses, 2, 1, 0, 1, [0], det_anno), {"tp": 1})

    def test_transition_resolves_new_tp_from_per_frame_status_series(self):
        source = {"name": np.asarray([], dtype="<U16")}
        target = {
            "name": np.asarray(["Car"]),
            "bbox": np.asarray([[0.0, 0.0, 10.0, 10.0]],
                               dtype=np.float32),
            "dimensions": np.asarray([[2.0, 1.5, 4.0]], dtype=np.float32),
            "location": np.asarray([[1.0, -2.0, 3.0]], dtype=np.float32),
            "rotation_y": np.asarray([0.3], dtype=np.float32),
            "score": np.asarray([0.8], dtype=np.float32),
        }
        source_status = {(2, 1, 0): [np.asarray([], dtype=np.int8)]}
        target_status = {
            (2, 1, 0): [np.asarray([STATUS_TP], dtype=np.int8)]}
        result = decompose_transition(
            "source", "target", [source], [target],
            source_status, target_status)
        self.assertEqual(result["by_class"]["Car"]["new"], 1)
        self.assertEqual(result["by_class"]["Car"]["new_roles"], {"tp": 1})
        self.assertEqual(
            result["by_class"]["Car"]["new_tp_score_summary"]["n"], 1)


if __name__ == "__main__":
    unittest.main()
