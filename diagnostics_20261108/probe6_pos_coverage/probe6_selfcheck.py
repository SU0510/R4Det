#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Probe 6 self-checks (independent of the aggregation path).

1. `MaxIoUAssigner.assign(anchors, gt, None, labels)` (the exact training call) must
   produce the same `gt_inds` as `assign_wrt_overlaps(iou_calculator(gt, anchors))`
   (the path the probe uses to also harvest per-GT IoU statistics).
2. The class -> anchor-size mapping must be the identity: for GT of class c, the
   highest IoU over the four anchor size slots must come from slot c.
"""
import os
import sys

SNAP = '/data/lurui/source/r4det_laca_sgcb_20261105'
sys.path.insert(0, SNAP)
os.chdir(SNAP)

import numpy as np                                       # noqa: E402
import torch                                             # noqa: E402
from mmcv import Config                                  # noqa: E402
from mmdet.core import build_assigner                    # noqa: E402
from mmdet3d.core import build_prior_generator           # noqa: E402
from mmdet3d.datasets import TJ4DDataset                 # noqa: E402

FRAMES = [7, 100, 555, 1234, 4321]


def main():
    cfg = Config.fromfile(os.path.join(
        SNAP, 'configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb.py'))
    ag = build_prior_generator(cfg.model.pts_bbox_head.anchor_generator)
    a = ag.grid_anchors([(cfg.bev_h_, cfg.bev_w_)], device='cpu')[0]
    anc = [a[..., i, :, :].reshape(-1, 7).contiguous() for i in range(4)]
    asg = [build_assigner(c) for c in cfg.model.train_cfg.pts.assigner]
    names = list(cfg.class_names)
    ds = TJ4DDataset(
        data_root=os.path.join(SNAP, 'data/TJ4D/'),
        ann_file=os.path.join(SNAP, 'data/TJ4D/TJ4D_infos_train.pkl'),
        split='training', modality=dict(use_lidar=True, use_camera=True),
        classes=tuple(names), box_type_3d='LiDAR', filter_empty_gt=True,
        test_mode=True, seq_len=3)

    bad, checked, size_bad, size_checked = 0, 0, 0, 0
    for idx in FRAMES:
        ann = ds.get_ann_info(idx)
        gt = torch.as_tensor(np.asarray(ann['gt_bboxes_3d'].tensor))
        lab = np.asarray(ann['gt_labels_3d'])
        for c in range(4):
            sel = np.where(lab == c)[0]
            if len(sel) == 0:
                continue
            g = gt[sel]
            labels = torch.full((len(sel),), c, dtype=torch.long)
            r1 = asg[c].assign(anc[c], g, None, labels)
            ov = asg[c].iou_calculator(g, anc[c])
            r2 = asg[c].assign_wrt_overlaps(ov, labels)
            checked += 1
            if not bool((r1.gt_inds == r2.gt_inds).all()):
                bad += 1
                print('MISMATCH assign equivalence: frame %d %s' % (idx, names[c]))
            best = [float(asg[cc].iou_calculator(g, anc[cc]).max()) for cc in range(4)]
            size_checked += 1
            if int(np.argmax(best)) != c:
                size_bad += 1
                print('MISMATCH class->size: frame %d %s best=%s %s'
                      % (idx, names[c], names[int(np.argmax(best))],
                         [round(x, 3) for x in best]))
    print('assign() vs assign_wrt_overlaps(): %d/%d identical'
          % (checked - bad, checked))
    print('class -> anchor-size identity: %d/%d correct'
          % (size_checked - size_bad, size_checked))
    print('POSITIVES_ANCHORS', int(anc[0].shape[0]), 'SIZES',
          cfg.model.pts_bbox_head.anchor_generator.sizes)


if __name__ == '__main__':
    main()
