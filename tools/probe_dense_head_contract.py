#!/usr/bin/env python3
"""CPU-only source-head contract probe; no source mutation or AP claims.

Uses the frozen dataset's annotation conversion and nearest-BEV overlap code.
Per-GT grid maxima ignore competition between GT: eligibility, not assignments.
"""
import argparse
import hashlib
import importlib.util
import json
import pickle
from pathlib import Path
import runpy
import sys

import numpy as np

# The training entrypoints enable the legacy Box3DMode branch before importing
# any mmdet3d box structure.  ``box_3d_mode.py`` snapshots the flag at import
# time, so doing this inside main() would silently leave the probe on the new
# branch and produce evidence that does not describe training.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import training_old_version  # noqa: E402
training_old_version.use_old_version()


def camera_boxes_to_lidar(camera_boxes, rect, transform):
    """Convert KITTI camera boxes with the exact training box convention."""
    from mmdet3d.core.bbox import CameraInstance3DBoxes, Box3DMode

    return CameraInstance3DBoxes(camera_boxes).convert_to(
        Box3DMode.LIDAR,
        np.linalg.inv(rect @ transform)).tensor.numpy()


def nearest_axis_iou(anchor_wh, target_wh, offsets=None):
    """Broadcastable axis-aligned IoU of centred or offset BEV rectangles."""
    anchor_wh, target_wh = np.asarray(anchor_wh), np.asarray(target_wh)
    offsets = np.zeros_like(target_wh) if offsets is None else np.abs(offsets)
    intersection_wh = np.maximum(0, np.minimum(
        np.minimum(anchor_wh, target_wh), (anchor_wh + target_wh) / 2 - offsets))
    intersection = np.prod(intersection_wh, axis=-1)
    return intersection / (np.prod(anchor_wh, axis=-1) +
                           np.prod(target_wh, axis=-1) - intersection)


def nearest_bev_wh(wh, yaw):
    wh = np.asarray(wh)
    yaw = np.asarray(yaw)
    wrapped = yaw - np.floor(yaw / np.pi + .5) * np.pi
    return np.where((np.abs(wrapped) > np.pi / 4)[..., None], wh[..., ::-1], wh)


def legacy_quality(prediction, target):
    return np.exp(-np.linalg.norm(prediction[..., :2] - target[..., :2], axis=-1)
                  / np.sqrt(np.square(target[..., 3:5]).sum(axis=-1) + 1e-6))


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(4 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--source', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    source = Path(args.source).resolve()
    sys.path.insert(0, str(source))
    import torch
    from mmdet3d.core.bbox.structures import box_3d_mode
    from mmdet.core import build_prior_generator as build_anchor_generator
    from mmdet3d.core.bbox.iou_calculators import BboxOverlapsNearest3D
    from mmdet3d.core.bbox.coders import DeltaXYZWLHRBBoxCoder
    if not training_old_version.get_old_version():
        raise RuntimeError('probe failed to enable training_old_version')
    if not box_3d_mode.TRAINING_OLD_VERSION:
        raise RuntimeError(
            'box_3d_mode was imported before training_old_version was enabled; '
            'run this probe in a fresh process')
    geometry_spec = importlib.util.spec_from_file_location(
        'head_probe_geometry', Path(__file__).resolve().parent / 'pre_nms_geometry.py')
    geometry = importlib.util.module_from_spec(geometry_spec)
    geometry_spec.loader.exec_module(geometry)
    torch.set_num_threads(2)
    cfg = runpy.run_path(args.config)
    head = cfg['model']['pts_bbox_head']
    train = dict(cfg['data']['train']['dataset'])
    train.update(pipeline=[], test_mode=False)
    with open(train['ann_file'], 'rb') as stream:
        dataset = pickle.load(stream)
    if isinstance(dataset, dict):
        dataset = dataset['infos']
    extent = np.asarray(cfg['point_cloud_range'])
    # extract_feat uses [x,y] internally, then transposes to [y,x] for pts_feats.
    h, w = cfg['bev_w_'], cfg['bev_h_']
    generator = build_anchor_generator(head['anchor_generator'])
    grid = generator.grid_anchors([(h, w)], device='cpu')[0]
    assert tuple(grid.shape[:3]) == (1, h, w)
    ax = grid[0, 0, :, 0, 0, 0].numpy()
    ay = grid[0, :, 0, 0, 0, 1].numpy()
    expected_x = extent[0] + (np.arange(w) + .5) * (extent[3]-extent[0]) / w
    expected_y = extent[1] + (np.arange(h) + .5) * (extent[4]-extent[1]) / h
    boxes, labels = [], []
    for i in range(len(dataset)):
        info = dataset[i]
        ann = info['annos']
        names = ann['name']
        camera_boxes = np.concatenate((ann['location'], ann['dimensions'],
                                       ann['rotation_y'][:, None]), axis=1).astype('float32')
        rect = info['calib']['R0_rect'].astype('float32')
        transform = info['calib']['Tr_velo_to_cam'].astype('float32')
        box = camera_boxes_to_lidar(camera_boxes, rect, transform)
        label = np.asarray([cfg['class_names'].index(name) if name in cfg['class_names'] else -1
                            for name in names])
        keep = ((box[:, :2] >= extent[:2]) & (box[:, :2] <= extent[3:5])).all(1)
        keep &= (label >= 0) & (label < len(cfg['class_names']))
        boxes.append(box[keep]); labels.append(label[keep])
    boxes = np.concatenate(boxes)
    labels = np.concatenate(labels)
    target_wh = nearest_bev_wh(boxes[:, 3:5], boxes[:, 6])
    result = {}
    calc = BboxOverlapsNearest3D()
    for cls, name in enumerate(cfg['class_names']):
        selected = np.flatnonzero(labels == cls)
        gt = boxes[selected]
        wh = target_wh[selected]
        ix = np.abs(gt[:, 0, None]-ax[None]).argmin(1)
        iy = np.abs(gt[:, 1, None]-ay[None]).argmin(1)
        offsets = gt[:, :2] - np.stack((ax[ix], ay[iy]), -1)
        upper, grid_max = np.zeros(len(gt)), np.zeros(len(gt))
        thresholds = []
        for slot, mapped in enumerate(head['anchor_class_mapping']):
            if mapped != cls:
                continue
            minimum = cfg['model']['train_cfg']['pts']['assigner'][slot]['min_pos_iou']
            thresholds.append(minimum)
            for rotation in head['anchor_generator']['rotations']:
                anchor_wh = nearest_bev_wh(np.asarray(head['anchor_generator']['sizes'][slot][:2]), rotation)
                upper = np.maximum(upper, nearest_axis_iou(anchor_wh, wh))
                value = nearest_axis_iou(anchor_wh, wh, offsets)
                grid_max = np.maximum(grid_max, value)
                # Independent check against the exact calculator used by assigner.
                anchors = gt.copy()
                anchors[:, :2] = np.stack((ax[ix], ay[iy]), -1)
                anchors[:, 3:6] = head['anchor_generator']['sizes'][slot]
                anchors[:, 6] = rotation
                checked = calc(torch.from_numpy(anchors[:128]), torch.from_numpy(gt[:128]), is_aligned=True).numpy()
                np.testing.assert_allclose(checked, value[:128], rtol=2e-4, atol=2e-5)
        assert len(set(thresholds)) == 1, 'probe expects common minimum within class'
        threshold = thresholds[0]
        parameterization = {}
        for swapped in (False, True):
            best_value = np.full(len(gt), -1.)
            chosen = np.zeros_like(gt)
            for slot, mapped in enumerate(head['anchor_class_mapping']):
                if mapped != cls:
                    continue
                size = np.asarray(head['anchor_generator']['sizes'][slot]).copy()
                if swapped:
                    size[[0, 1]] = size[[1, 0]]
                for rotation in head['anchor_generator']['rotations']:
                    anchor_wh = nearest_bev_wh(size[:2], rotation)
                    value = nearest_axis_iou(anchor_wh, wh, offsets)
                    better = value > best_value
                    chosen[better, :2] = np.stack((ax[ix], ay[iy]), -1)[better]
                    chosen[better, 2] = head['anchor_generator']['ranges'][slot][2]
                    chosen[better, 3:6] = size
                    chosen[better, 6] = rotation
                    best_value = np.maximum(best_value, value)
            exact, _ = geometry.pairwise_iou64(chosen[:128], gt[:128])
            exact_diagonal = np.diag(exact)
            encoded = DeltaXYZWLHRBBoxCoder.encode(torch.from_numpy(chosen), torch.from_numpy(gt)).numpy()
            decoded = DeltaXYZWLHRBBoxCoder.decode(torch.from_numpy(chosen), torch.from_numpy(encoded)).numpy()
            np.testing.assert_allclose(decoded, gt, atol=2e-5, rtol=1e-5)
            np.testing.assert_allclose(best_value, grid_max, atol=2e-5)
            parameterization['swap_xy_sizes' if swapped else 'source_sizes'] = dict(
                first128_exact_anchor_iou_quantiles=np.quantile(exact_diagonal, [.1,.5,.9]).tolist(),
                absolute_log_xy_quantiles=np.quantile(np.abs(encoded[:,3:5]), [.1,.5,.9], axis=0).tolist(),
                max_abs_log_xy_over_point7=int((np.abs(encoded[:,3:5]).max(1) > .7).sum()),
                abs_sin_yaw_gradient_at_zero_quantiles=np.quantile(np.abs(np.cos(encoded[:,6])), [.1,.5,.9]).tolist(),
                note='best-overlap eligible template, no GT competition; gradient proxy assumes zero yaw residual prediction')
        result[name] = dict(parameterization=parameterization, gt_count=len(gt), min_pos_iou=threshold,
            shape_upper_below_min=int((upper < threshold).sum()),
            grid_max_below_min=int((grid_max < threshold).sum()),
            grid_max_quantiles=np.quantile(grid_max, [0,.1,.25,.5,.75,.9,1]).tolist(),
            dimensions_quantiles=np.quantile(gt[:,3:6], [.1,.5,.9], axis=0).tolist())
    # Equal xy and bottom-z, but two-fold width/length/height error.
    target = np.asarray([[20.,0.,-1.,2.,4.,2.,0.]])
    prediction = target.copy(); prediction[:,3:6] *= 2
    examples = dict(legacy_target=float(legacy_quality(prediction,target)[0]),
                    exact_containment_iou=1/8,
                    assigned_positive_focal_target=1.)
    source_files = ['training_old_version.py',
                    'mmdet3d/core/bbox/structures/box_3d_mode.py',
                    'mmdet3d/models/dense_heads/anchor3d_head.py',
                    'mmdet3d/models/dense_heads/train_mixins.py',
                    'mmdet3d/core/anchor/anchor_3d_generator.py',
                    'mmdet3d/models/detectors/R4Det.py', 'mmdet3d/datasets/TJ4D_dataset.py']
    report = dict(source=str(source), config=args.config, config_sha256=sha256(args.config),
        legacy_box3d=bool(training_old_version.get_old_version()),
        box_convention='training_old_version',
        source_sha256={f:sha256(source/f) for f in source_files},
        annotation_file=train['ann_file'], annotation_sha256=sha256(train['ann_file']),
        train_frames=len(dataset), kept_gt_count=len(boxes),
        geometry_scope='unaugmented train annotations, xy ObjectRangeFilter; no GT competition',
        head_shape_yx=[h,w],
        anchor_xy_endpoints=[[float(ax[0]),float(ax[-1])],[float(ay[0]),float(ay[-1])]],
        expected_xy_endpoints=[[float(expected_x[0]),float(expected_x[-1])],
                               [float(expected_y[0]),float(expected_y[-1])]],
        max_abs_grid_error_xy=[float(np.max(np.abs(ax-expected_x))), float(np.max(np.abs(ay-expected_y)))],
        anchor_assignment_eligibility=result, quality_counterexample=examples,
        nearest_iou_parity='passed for first <=128 GT of each class/slot/rotation',
        limitations=['No AP measurement; no source forward; no gradient training.',
          'Parameterization quantiles include all GT, even ineligible ones; not empirical training-label counts.',
          'Exact anchor-IoU examples use only first <=128 GT per class, not a full-set estimate.',
          'Below-min is guaranteed ineligible only at unaugmented geometry under this class-slot assignment.',
          'Above-min does not imply assignment: GT competition may remove candidates.',
          'No proof that anchor drift or eligibility alone causes observed raw errors.',
          'Training augmentation can change shape eligibility.',
          'Size-swap comparison proves encoding differences, not AP causality; no change to source config.'])
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
