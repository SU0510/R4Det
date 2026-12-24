import torch

from mmdet3d.core.bbox import LiDARInstance3DBoxes
from mmdet3d.models.detectors.R4Det import R4Det


def test_pts_completion_visualization_allows_empty_filtered_gt_boxes(tmp_path):
    figures_path = tmp_path / 'visualization'
    figures_path.mkdir()
    detector = object.__new__(R4Det)
    detector.vis_time_point = 0
    detector.SAVE_INTERVALS = 1
    detector.training = True
    detector.figures_path_point_train = str(figures_path)
    detector.xlim = (-10.0, 10.0)
    detector.ylim = (-10.0, 10.0)

    points = [torch.tensor([[1.0, 2.0, 0.0, 0.0, 0.0]])]
    empty_boxes = [LiDARInstance3DBoxes(torch.empty((0, 7)))]
    empty_labels = [torch.empty((0,), dtype=torch.long)]

    detector.draw_pts_completion(
        [{'filename': '/tmp/sample.bin'}], points, points,
        gt_bboxes_3d=empty_boxes, gt_labels_3d=empty_labels,
        plot_mode='distance', points_type='pointpainting')

    assert (figures_path / '0_sample_pointpainting.png').exists()
