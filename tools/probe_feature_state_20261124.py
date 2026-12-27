#!/usr/bin/env python
"""Dump per-detection current fused feature + RSSM h/z for the feature probe.

Read-only w.r.t. the model/data.  Uses the same 480-frame subsample and the same
v1 LACA+SGCB ep16 checkpoint as probe5.  For each final detection (post-NMS),
stores the current BEV feature at the box centre, the RSSM h_t/z_t at the same
point, radar support count, and the box/score/label.  The analysis joins this
dump with probe5_dump.npz for GT matching and block20 CV.

Run from the source snapshot:
  CUDA_VISIBLE_DEVICES=5 python tools/probe_feature_state_20261124.py \
    --config configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb.py \
    --checkpoint /data/lurui/work_dirs/sgcb_laca_sgcb_12e_gpu4_20261105/epoch_16.pth \
    --out-dir /home/lurui/workspace/R4Det/docs/evidence/feature_state_20261124 \
    --frames 480
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

import mmcv
from mmcv import Config
from mmcv.parallel import MMDataParallel
from mmcv.runner import load_checkpoint

from mmdet.utils import compat_cfg, setup_multi_processes
from mmdet3d.models import build_model
from mmdet3d.datasets import build_dataloader, build_dataset

CLASS_NAMES = ['Pedestrian', 'Cyclist', 'Car', 'Truck']


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--out-dir', required=True)
    p.add_argument('--frames', type=int, default=480)
    p.add_argument('--smoke', type=int, default=0,
                   help='if >0, only this many frames (smoke test)')
    return p.parse_args()


def radar_counts(points, boxes):
    """#radar points inside each box BEV footprint (same as probe5)."""
    m = boxes.shape[0]
    out = np.zeros(m, np.int32)
    if points is None or m == 0:
        return out
    pts = points[:, :3].float()
    for j in range(m):
        b = boxes[j]
        dx = pts[:, 0] - b[0]
        dy = pts[:, 1] - b[1]
        c, s = torch.cos(b[6]), torch.sin(b[6])
        lx = dx * c + dy * s
        ly = -dx * s + dy * c
        msk = ((lx.abs() <= b[3] / 2) & (ly.abs() <= b[4] / 2)
               & ((pts[:, 2] - b[2]).abs() <= b[5] / 2 + 0.3))
        out[j] = int(msk.sum().item())
    return out


def sample_map(feat, boxes, pc_range, order='xy'):
    """Sample (B=1,C,H,W) at box centres.

    order='xy' : H=x, W=y (RSSM h/z)
    order='yx' : H=y, W=x (head input feature, transposed)
    """
    _, C, H, W = feat.shape
    x_min, y_min, _, x_max, y_max, _ = pc_range
    boxes = boxes.to(device=feat.device, dtype=feat.dtype)
    x = boxes[:, 0]
    y = boxes[:, 1]
    if order == 'xy':
        gx = 2.0 * (y - y_min) / (y_max - y_min) - 1.0
        gy = 2.0 * (x - x_min) / (x_max - x_min) - 1.0
    elif order == 'yx':
        gx = 2.0 * (x - x_min) / (x_max - x_min) - 1.0
        gy = 2.0 * (y - y_min) / (y_max - y_min) - 1.0
    else:
        raise ValueError(order)
    grid = torch.stack([gx, gy], dim=-1).view(1, -1, 1, 2)
    out = F.grid_sample(feat[:1], grid, mode='bilinear',
                        padding_mode='border', align_corners=False)
    return out[0, :, :, 0].t().contiguous()  # (N,C)


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    cfg = Config.fromfile(args.config)
    project = os.path.basename(args.config).split('.')[0]
    figures_path = os.path.join(args.out_dir, 'figures_path_' + project)
    os.makedirs(figures_path, exist_ok=True)
    cfg.model.update(meta_info=dict(figures_path=figures_path,
                                   project_name=project))
    cfg = compat_cfg(cfg)
    setup_multi_processes(cfg)
    cfg.model.pretrained = None
    cfg.gpu_ids = [0]
    cfg.data.test.test_mode = True
    dataset = build_dataset(cfg.data.test)

    n_want = min(args.frames, len(dataset))
    if args.smoke:
        n_want = min(args.smoke, n_want)
    idx = np.unique(np.linspace(0, len(dataset) - 1, n_want)
                    .round().astype(np.int64))
    mmcv.print_log('feature dump: %d/%d val frames' % (len(idx), len(dataset)),
                   'mmdet')

    base_loader = build_dataloader(dataset, samples_per_gpu=1,
                                   workers_per_gpu=2, dist=False,
                                   shuffle=False)

    from torch.utils.data import DataLoader, SequentialSampler, Subset
    sub = Subset(dataset, idx.tolist())
    loader = DataLoader(sub, batch_size=1, sampler=SequentialSampler(sub),
                        num_workers=2, pin_memory=False,
                        collate_fn=base_loader.collate_fn)

    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    load_checkpoint(model, args.checkpoint, map_location='cpu')
    model = MMDataParallel(model, device_ids=cfg.gpu_ids)
    model.eval()

    det = model.module
    fusion = getattr(det, 'temporal_fusion', None)
    head = det.pts_bbox_head
    if fusion is None:
        raise RuntimeError('temporal_fusion is None')
    pc_range = tuple(getattr(det, 'point_cloud_range', cfg.model.get('point_cloud_range')))
    mmcv.print_log('point_cloud_range=%s bev_h=%s bev_w=%s' % (
        pc_range, getattr(det, 'bev_h_', None), getattr(det, 'bev_w_', None)),
        'mmdet')

    rec = {}

    def fusion_hook(module, inputs, output):
        rec['h'] = output[3].detach()
        rec['z'] = output[4].detach()

    def head_pre_hook(module, args):
        feats = args[0]
        rec['feat'] = feats[0].detach()

    fusion.register_forward_hook(fusion_hook)
    head.register_forward_pre_hook(head_pre_hook)

    frames = dict(sample_idx=[], boxes=[], scores=[], labels=[],
                  f_cur=[], h=[], z=[], radar=[])
    t0 = time.time()
    with torch.no_grad():
        for bi, data in enumerate(loader):
            rec.pop('h', None); rec.pop('z', None); rec.pop('feat', None)
            results = model(return_loss=False, rescale=True, **data)
            r0 = results[0]['pts_bbox']
            boxes = r0['boxes_3d'].tensor[:, :7].float()
            scores = r0['scores_3d'].float()
            labels = r0['labels_3d'].long()
            feat = rec.get('feat')
            h = rec.get('h')
            z = rec.get('z')
            if feat is None or h is None or z is None:
                raise RuntimeError('hook did not capture feat/h/z at frame %d' % bi)
            if feat.dim() != 4 or h.dim() != 4 or z.dim() != 4:
                raise RuntimeError('unexpected hook shapes feat=%s h=%s z=%s' % (
                    tuple(feat.shape), tuple(h.shape), tuple(z.shape)))
            # sample at the final boxes on the same device
            f_cur = sample_map(feat, boxes, pc_range, order='yx')
            h_s = sample_map(h, boxes, pc_range, order='xy')
            z_s = sample_map(z, boxes, pc_range, order='xy')
            points = data['points'].data[0][0][-1]
            if isinstance(points, (list, tuple)):
                points = points[-1]
            radar = radar_counts(points, boxes.cpu())
            frames['sample_idx'].append(str(data['img_metas'].data[0][0][-1].get('sample_idx', bi)))
            frames['boxes'].append(boxes.cpu().numpy().astype(np.float32))
            frames['scores'].append(scores.cpu().numpy().astype(np.float32))
            frames['labels'].append(labels.cpu().numpy().astype(np.int64))
            frames['f_cur'].append(f_cur.cpu().numpy().astype(np.float16))
            frames['h'].append(h_s.cpu().numpy().astype(np.float16))
            frames['z'].append(z_s.cpu().numpy().astype(np.float16))
            frames['radar'].append(radar)
            if bi % 10 == 0:
                mmcv.print_log('frame %d/%d %.0fs feat=%s h=%s z=%s n=%d' % (
                    bi, len(idx), time.time() - t0, tuple(feat.shape),
                    tuple(h.shape), tuple(z.shape), len(boxes)), 'mmdet')

    out = {}
    for k, v in frames.items():
        if k == 'sample_idx':
            out[k] = np.asarray(v)
        else:
            for i, a in enumerate(v):
                out['%s_f%05d' % (k, i)] = a
    out['meta'] = np.asarray([json.dumps(dict(
        config=args.config, checkpoint=args.checkpoint, frames=len(idx),
        point_cloud_range=pc_range, feat_shape=tuple(feat.shape),
        h_shape=tuple(h.shape), z_shape=tuple(z.shape),
        feature_order='H=x, W=y; grid_sample bilinear align_corners=False',
    ))])
    np.savez_compressed(os.path.join(args.out_dir, 'feature_state_dump.npz'), **out)
    mmcv.print_log('saved %s (%.1f MB)' % (
        os.path.join(args.out_dir, 'feature_state_dump.npz'),
        os.path.getsize(os.path.join(args.out_dir, 'feature_state_dump.npz')) / 1e6),
        'mmdet')


if __name__ == '__main__':
    main()
