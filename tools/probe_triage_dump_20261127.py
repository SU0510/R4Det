#!/usr/bin/env python
"""Existence-triage probe (2026-11-27): GPU forward dump of h_cur/z_cur/f_cur
at GT-position rows, for the A/B existence-target triage.

Pre-registered protocol: docs/evidence/existence_triage_probe_20261127/PROTOCOL.md

Read-only w.r.t. model/data.  Same v1 LACA+SGCB ep16 checkpoint as probe5 and
§236.  Per frame i (val dataloader order, shuffle=False, RSSM state carried
frame-to-frame exactly like normal val) it stores rows:
  cur  : GT of frame i at its own centre (radar-count reference rows)
  prev : GT of frame i-1 at its centre, if image_idx contiguous  (A candidates)
  next : GT of frame i+1 at its centre, if contiguous             (B positives)
  bneg : deterministic empty-location negatives from labels_cache.npz (B negs)
Features: h_cur/z_cur = fusion_out[3]/[4] (current posterior h_t/z_t, the same
keys the §238 existence arm consumes; layout H=x,W=y), f_cur = head input
(layout H=y,W=x); bilinear sampling at row centres (§236 sample_map).  Radar
counts use the probe5 in-box convention (bneg: 1 m radius, reference only).

Usage (from the source snapshot):
  CUDA_VISIBLE_DEVICES=4 PYTHONPATH=/data/lurui/source/r4det_laca_sgcb_20261105 \
    python tools/probe_triage_dump_20261127.py \
    --config configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb.py \
    --checkpoint /data/lurui/work_dirs/sgcb_laca_sgcb_12e_gpu4_20261105/epoch_16.pth \
    --labels /home/lurui/workspace/R4Det/docs/evidence/existence_triage_probe_20261127/labels_cache.npz \
    --out-dir /home/lurui/workspace/R4Det/docs/evidence/existence_triage_probe_20261127 \
    [--smoke 1] [--mode full|blocks1020|frames480]
"""
import argparse
import json
import os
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
ROLE_CUR, ROLE_PREV, ROLE_NEXT, ROLE_BNEG = 0, 1, 2, 3


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--labels', required=True)
    p.add_argument('--out-dir', required=True)
    p.add_argument('--smoke', type=int, default=0)
    p.add_argument('--mode', default='full',
                   choices=['full', 'blocks1020', 'frames480'])
    p.add_argument('--extra-neg', default=None,
                   help='npz with (eframe, exy, ecls): distribution-matched '
                        'B-arm negatives, stored as role=4 rows')
    p.add_argument('--log-every', type=int, default=50)
    return p.parse_args()


def radar_counts(points, boxes, radius=None):
    """#radar points inside each box BEV footprint (probe5 convention).

    radius=None -> in-box test; radius=r -> disc of radius r around box centre
    (used for bneg rows, reference only)."""
    m = boxes.shape[0]
    out = np.zeros(m, np.int32)
    if points is None or m == 0:
        return out
    pts = points[:, :3].float()
    for j in range(m):
        b = boxes[j]
        dx = pts[:, 0] - b[0]
        dy = pts[:, 1] - b[1]
        if radius is not None:
            out[j] = int(((dx ** 2 + dy ** 2) <= radius ** 2).sum().item())
            continue
        c, s = torch.cos(b[6]), torch.sin(b[6])
        lx = dx * c + dy * s
        ly = -dx * s + dy * c
        msk = ((lx.abs() <= b[3] / 2) & (ly.abs() <= b[4] / 2)
               & ((pts[:, 2] - b[2]).abs() <= b[5] / 2 + 0.3))
        out[j] = int(msk.sum().item())
    return out


def sample_map(feat, centers, pc_range, order='xy'):
    """Sample (1,C,H,W) at BEV centres (N,2). order='xy': H=x,W=y (RSSM h/z);
    order='yx': H=y,W=x (head input feature).  Verbatim §236 convention."""
    _, C, H, W = feat.shape
    x_min, y_min, _, x_max, y_max, _ = pc_range
    centers = centers.to(device=feat.device, dtype=feat.dtype)
    x, y = centers[:, 0], centers[:, 1]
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


def pick_frames(mode, n_total):
    if mode == 'full':
        return list(range(n_total))
    if mode == 'blocks1020':
        # 4 contiguous blocks of 510; keep alternating blocks so adjacent
        # frame pairs survive inside each kept block (>=1020 frames).
        keep = []
        for b in (0, 2):
            keep.extend(range(b * 510, min((b + 1) * 510, n_total)))
        return keep
    idx = np.unique(np.linspace(0, n_total - 1, 480).round().astype(np.int64))
    return idx.tolist()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    labels = np.load(args.labels, allow_pickle=False)
    image_idx = labels['image_idx']
    bneg_frame = labels['bneg_frame']
    bneg_xy = labels['bneg_xy']
    bneg_src = labels['bneg_src']
    cont_prev, cont_next = labels['cont_prev'], labels['cont_next']
    if args.extra_neg:
        en = np.load(args.extra_neg, allow_pickle=False)
        en_frame, en_xy, en_cls = en['eframe'], en['exy'], en['ecls']
    else:
        en_frame = np.zeros(0, np.int64)
        en_xy = np.zeros((0, 2), np.float32)
        en_cls = np.zeros(0, np.int64)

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
    assert len(dataset) == len(image_idx), \
        'dataset/labels frame count mismatch: %d vs %d' % (
            len(dataset), len(image_idx))
    idx_list = [int(x['image']['image_idx']) for x in dataset.data_infos]
    assert idx_list == image_idx.tolist(), 'dataset/labels order mismatch'

    frame_ids = pick_frames(args.mode, len(dataset))
    if args.smoke:
        frame_ids = frame_ids[:args.smoke]
    frame_set = set(frame_ids)
    mmcv.print_log('triage dump: %d/%d val frames (mode=%s)' % (
        len(frame_ids), len(dataset), args.mode), 'mmdet')

    base_loader = build_dataloader(dataset, samples_per_gpu=1,
                                   workers_per_gpu=2, dist=False,
                                   shuffle=False)

    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    load_checkpoint(model, args.checkpoint, map_location='cpu')
    model = MMDataParallel(model, device_ids=cfg.gpu_ids)
    model.eval()

    det = model.module
    fusion = getattr(det, 'temporal_fusion', None)
    head = det.pts_bbox_head
    if fusion is None:
        raise RuntimeError('temporal_fusion is None')
    pc_range = tuple(getattr(det, 'point_cloud_range',
                             cfg.model.get('point_cloud_range')))
    mmcv.print_log('point_cloud_range=%s bev_h=%s bev_w=%s' % (
        pc_range, getattr(det, 'bev_h_', None), getattr(det, 'bev_w_', None)),
        'mmdet')

    rec = {}

    def fusion_hook(module, inputs, output):
        # fusion_out[3]/[4] = current posterior h_t/z_t (h_cur/z_cur), the
        # keys consumed by the §238 existence arm (use_current_hz=True).
        rec['h_cur'] = output[3].detach()
        rec['z_cur'] = output[4].detach()

    def head_pre_hook(module, args):
        rec['feat'] = args[0][0].detach()

    fusion.register_forward_hook(fusion_hook)
    head.register_forward_pre_hook(head_pre_hook)

    def gt_boxes(i):
        ann = dataset.get_ann_info(i)
        return (np.asarray(ann['gt_bboxes_3d'].tensor, np.float32),
                np.asarray(ann['gt_labels_3d'], np.int64))

    frames = dict(frame_id=[], role=[], gt_index=[], cls=[], box=[],
                  center=[], radar=[])
    feats_f, feats_h, feats_z = [], [], []

    def add_rows(fid, roles, gt_idx, clss, boxes, centers, radars,
                 f_s, h_s, z_s):
        n = len(roles)
        frames['frame_id'].append(np.full(n, fid, np.int64))
        frames['role'].append(np.asarray(roles, np.int8))
        frames['gt_index'].append(np.asarray(gt_idx, np.int64))
        frames['cls'].append(np.asarray(clss, np.int64))
        frames['box'].append(np.asarray(boxes, np.float32).reshape(n, 7))
        frames['center'].append(np.asarray(centers, np.float32).reshape(n, 2))
        frames['radar'].append(np.asarray(radars, np.int32))
        feats_f.append(f_s)
        feats_h.append(h_s)
        feats_z.append(z_s)

    t0 = time.time()
    with torch.no_grad():
        for bi, data in enumerate(base_loader):
            if bi not in frame_set:
                continue
            rec.pop('h_cur', None)
            rec.pop('z_cur', None)
            rec.pop('feat', None)
            model(return_loss=False, rescale=True, **data)
            feat = rec.get('feat')
            h_cur = rec.get('h_cur')
            z_cur = rec.get('z_cur')
            if feat is None or h_cur is None or z_cur is None:
                raise RuntimeError('hook did not capture feat/h_cur/z_cur '
                                   'at frame %d' % bi)
            points = data['points'].data[0][0][-1]
            if isinstance(points, (list, tuple)):
                points = points[-1]
            gt_b, gt_l = gt_boxes(bi)

            roles, gt_idx, clss, boxes_l, centers_l = [], [], [], [], []
            radars = []
            for j in range(gt_b.shape[0]):
                roles.append(ROLE_CUR)
                gt_idx.append(j)
                clss.append(int(gt_l[j]))
                boxes_l.append(gt_b[j])
                centers_l.append(gt_b[j, :2])
            if bi > 0 and cont_prev[bi]:
                pb, pl = gt_boxes(bi - 1)
                for j in range(pb.shape[0]):
                    roles.append(ROLE_PREV)
                    gt_idx.append(j)
                    clss.append(int(pl[j]))
                    boxes_l.append(pb[j])
                    centers_l.append(pb[j, :2])
            if bi < len(dataset) - 1 and cont_next[bi]:
                nb, nl = gt_boxes(bi + 1)
                for j in range(nb.shape[0]):
                    roles.append(ROLE_NEXT)
                    gt_idx.append(j)
                    clss.append(int(nl[j]))
                    boxes_l.append(nb[j])
                    centers_l.append(nb[j, :2])
            sel = np.where(bneg_frame == bi)[0]
            for k in sel:
                roles.append(ROLE_BNEG)
                gt_idx.append(int(bneg_src[k]))
                clss.append(-1)
                boxes_l.append(np.zeros(7, np.float32))
                centers_l.append(bneg_xy[k])
            sel2 = np.where(en_frame == bi)[0]
            for k in sel2:
                roles.append(4)          # bneg2: distribution-matched neg
                gt_idx.append(-1)
                clss.append(int(en_cls[k]))
                boxes_l.append(np.zeros(7, np.float32))
                centers_l.append(en_xy[k])

            boxes_t = torch.from_numpy(np.asarray(boxes_l, np.float32)) \
                if boxes_l else torch.zeros((0, 7))
            centers_t = torch.from_numpy(np.asarray(centers_l, np.float32)) \
                if centers_l else torch.zeros((0, 2))
            # radar: in-box for box rows, 1 m disc for point-only rows
            radar = np.zeros(len(roles), np.int32)
            boxes_np = np.asarray(boxes_l, np.float32).reshape(len(roles), 7)
            box_m = np.array([r < 3 for r in roles])
            if box_m.any():
                radar[box_m] = radar_counts(
                    points,
                    torch.from_numpy(boxes_np[box_m]))
            if (~box_m).any():
                radar[~box_m] = radar_counts(
                    points, torch.from_numpy(boxes_np[~box_m]), radius=1.0)
            if len(roles):
                f_s = sample_map(feat, centers_t, pc_range, order='yx')
                h_s = sample_map(h_cur, centers_t, pc_range, order='xy')
                z_s = sample_map(z_cur, centers_t, pc_range, order='xy')
            else:
                f_s = torch.zeros((0, feat.shape[1]))
                h_s = torch.zeros((0, h_cur.shape[1]))
                z_s = torch.zeros((0, z_cur.shape[1]))
            add_rows(bi, roles, gt_idx, clss,
                     np.asarray(boxes_l, np.float32).reshape(len(roles), 7)
                     if boxes_l else np.zeros((0, 7), np.float32),
                     np.asarray(centers_l, np.float32).reshape(len(roles), 2)
                     if centers_l else np.zeros((0, 2), np.float32),
                     radar,
                     f_s.cpu().numpy().astype(np.float16),
                     h_s.cpu().numpy().astype(np.float16),
                     z_s.cpu().numpy().astype(np.float16))
            if args.smoke:
                mmcv.print_log(
                    'SMOKE frame %d idx=%d feat=%s h_cur=%s z_cur=%s '
                    'rows=%d roles=%s radar=%s gt=%d' % (
                        bi, int(image_idx[bi]), tuple(feat.shape),
                        tuple(h_cur.shape), tuple(z_cur.shape), len(roles),
                        np.bincount(np.asarray(roles), minlength=4).tolist(),
                        radar.tolist(), gt_b.shape[0]), 'mmdet')
                break
            if (bi + 1) % args.log_every == 0:
                done = bi + 1
                fps = done / (time.time() - t0)
                mmcv.print_log('frame %d/%d %.0fs (%.2f fps) rows=%d' % (
                    done, len(dataset), time.time() - t0, fps,
                    sum(len(r) for r in frames['role'])), 'mmdet')

    if not args.smoke:
        out = dict(frame_ids=np.asarray(frame_ids, np.int64))
        for k, v in frames.items():
            out[k] = np.concatenate(v, 0) if v else np.zeros(0)
        out['feat'] = np.concatenate(feats_f, 0)
        out['h_cur'] = np.concatenate(feats_h, 0)
        out['z_cur'] = np.concatenate(feats_z, 0)
        out['meta'] = np.asarray([json.dumps(dict(
            config=args.config, checkpoint=args.checkpoint, mode=args.mode,
            n_frames=len(frame_ids),
            point_cloud_range=pc_range,
            feat_shape=tuple(feat.shape), h_shape=tuple(h_cur.shape),
            z_shape=tuple(z_cur.shape),
            roles='0=cur,1=prev,2=next,3=bneg',
            feature_order='h/z: H=x,W=y; f_cur: H=y,W=x; bilinear '
                          'align_corners=False border padding',
            class_names=CLASS_NAMES,
        ))])
        path = os.path.join(args.out_dir, 'triage_dump.npz')
        np.savez_compressed(path, **out)
        mmcv.print_log('saved %s (%.1f MB)' % (
            path, os.path.getsize(path) / 1e6), 'mmdet')


if __name__ == '__main__':
    main()
