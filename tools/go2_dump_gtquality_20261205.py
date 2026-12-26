"""GO-2 probe: per-GT achieved max-IoU mini-dump (2026-12-05).

For every val frame, run the frozen checkpoint forward and record ONLY
per-GT scalars (KB/frame, no anchor-level tensors):

  - gt_iou_max: for each current-frame GT, the max rotated BEV IoU against
    the FULL deployment candidate set (SGCB-refined decoded boxes, i.e.
    every anchor of the single-level head BEFORE nms_pre=1000 topK / NMS
    -- the deployment-preceding candidate space; dir-flip is irrelevant
    for BEV footprint IoU since a pi rotation preserves the footprint).
  - gt_box (7,), gt_cls, gt_radar_cnt (radar points inside the GT BEV
    box), image_idx (val info image_idx for cross-frame pairing),
    n_cand, num_gt.

Candidate decode mirrors Anchor3DHead.get_bboxes_single exactly:
anchors,mode_ids = sgcb_refiner._anchor_context(head, (H, W), dev);
flat = refined_bbox_pred.permute(0,2,3,1).reshape(B, n_loc, 7);
decoded = head.bbox_coder.decode(anchors, flat).
anchor class = mode_ids // 2 (mmdet3d 4 cls x 2 rot layout).

Smoke mode (--smoke 8) cross-checks the chunked GPU rotated IoU against
(a) an unchunked single GPU box_iou_rotated call and (b) a CPU
box_iou_rotated reference on a 50k-candidate subsample, frame 0 only.

Usage (from the r4det snapshot root so custom modules import):
  cd /data/lurui/source/r4det_laca_sgcb_20261105
  OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=GPU-a29849fe-add2-351c-878e-b6b103bb091e \
      /home/lurui/envs/miniforge3/envs/r4det/bin/python \
      /home/lurui/workspace/R4Det/tools/go2_dump_gtquality_20261205.py \
      --config <cfg> --checkpoint <pth> --out-dir <dir> [--smoke 8]
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch

SNAPSHOT = '/data/lurui/source/r4det_laca_sgcb_20261105'
sys.path.insert(0, SNAPSHOT)

import mmcv  # noqa: E402
from mmcv.ops import box_iou_rotated  # noqa: E402
from mmdet3d.models import build_detector  # noqa: E402
from mmdet3d.datasets import build_dataset  # noqa: E402
from mmcv.runner import load_checkpoint  # noqa: E402
from mmdet3d.core.bbox.structures.lidar_box3d import (  # noqa: E402
    LiDARInstance3DBoxes)

IOU_CHUNK = 131072


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--out-dir', required=True)
    p.add_argument('--smoke', type=int, default=0)
    p.add_argument('--max-frames', type=int, default=0)
    p.add_argument('--progress-every', type=int, default=100)
    p.add_argument('--seed', type=int, default=0)
    return p.parse_args()


class GtQualityHook:
    """Captures the SGCB refiner OUTPUT (= deployment bbox_pred) and
    computes per-GT achieved max rotated IoU + radar counts per frame."""

    def __init__(self, args, model, dataset):
        self.args = args
        self.model = model
        self.head = model.pts_bbox_head
        self.refiner = self.head.sgcb_refiner
        self.bbox_coder = self.head.bbox_coder
        self.frame_dir = os.path.join(args.out_dir, 'frames')
        os.makedirs(self.frame_dir, exist_ok=True)
        self.frame_idx = 0
        self.t0 = time.time()
        self.stash = {}
        self.dataset = dataset
        self.crosscheck = []
        self.refiner.register_forward_hook(self._refiner_hook)

    # ------------------------------------------------------------------
    def _refiner_hook(self, module, inputs, output):
        head = self.head
        dev = output.device
        B, C, H, W = output.shape
        n_loc = H * W * (C // self.bbox_coder.code_size)
        anchors, mode_ids, _ = self.refiner._anchor_context(
            head, (H, W), dev)
        assert anchors.shape[0] == n_loc, \
            f'anchor ctx {anchors.shape[0]} != n_loc {n_loc}'
        flat = output.permute(0, 2, 3, 1).reshape(B, n_loc,
                                                  self.bbox_coder.code_size)
        decoded = self.bbox_coder.decode(anchors, flat)[0]     # (N, 7)

        gt_boxes = self.stash.get('gt_boxes')
        gt_labels = self.stash.get('gt_labels')
        points = self.stash.get('points')
        M = 0 if gt_boxes is None else len(gt_boxes)
        anchor_cls = (mode_ids // 2).long()

        # ---- per-GT achieved max IoU (chunked, same-class masked) ------
        gt_iou_max = torch.zeros(M, device=dev)
        if M > 0:
            gt_b = gt_boxes.tensor.to(dev)
            gt_bev = LiDARInstance3DBoxes(gt_b).bev          # (M, 5)
            de_bev = LiDARInstance3DBoxes(
                decoded.detach().clone()).bev                # (N, 5)
            cls_eq = anchor_cls.unsqueeze(1) == \
                gt_labels.to(dev).unsqueeze(0)               # (N, M)
            for s in range(0, n_loc, IOU_CHUNK):
                e = min(s + IOU_CHUNK, n_loc)
                iou = box_iou_rotated(de_bev[s:e], gt_bev)   # (c, M)
                iou = iou * cls_eq[s:e].float()
                gt_iou_max = torch.maximum(
                    gt_iou_max, iou.max(dim=0).values)

        # ---- smoke cross-check on frame 0 ------------------------------
        if self.args.smoke and self.frame_idx == 0 and M > 0:
            self._crosscheck(decoded, anchor_cls, gt_boxes, gt_labels,
                             gt_iou_max)

        # ---- radar counts per GT (BEV rotated containment) -------------
        radar_cnt = np.zeros(M, dtype=np.int32)
        if points is not None and M > 0:
            gt_b = gt_boxes.tensor.to(dev)
            pts = points[..., :2].to(dev)
            cx, cy = gt_b[:, 0], gt_b[:, 1]
            w, l, yaw = gt_b[:, 3], gt_b[:, 4], gt_b[:, 6]
            cos, sin = torch.cos(yaw), torch.sin(yaw)
            inside = torch.zeros(pts.shape[0], M, dtype=torch.bool,
                                 device=dev)
            step = 65536
            for s in range(0, pts.shape[0], step):
                p = pts[s:s + step]
                dx = p[:, 0:1] - cx.unsqueeze(0)
                dy = p[:, 1:2] - cy.unsqueeze(0)
                lx = dx * cos + dy * sin
                ly = -dx * sin + dy * cos
                inside[s:s + step] = (lx.abs() <= (w * 0.5)) & \
                                     (ly.abs() <= (l * 0.5))
            radar_cnt = inside.sum(dim=0).cpu().numpy().astype(np.int32)

        image_idx = self.stash.get('image_idx', -1)
        out = dict(
            gt_iou_max=gt_iou_max.float().cpu().numpy().astype(np.float32),
            gt_box=gt_boxes.tensor.cpu().numpy().astype(np.float32)
            if M > 0 else np.zeros((0, 7), np.float32),
            gt_cls=gt_labels.cpu().numpy().astype(np.int16)
            if M > 0 else np.zeros((0,), np.int16),
            gt_radar_cnt=radar_cnt,
        )
        np.savez(os.path.join(self.frame_dir,
                              f'val_{self.frame_idx:05d}.npz'),
                 **out, **dict(
                     image_idx=np.int64(image_idx),
                     num_gt=np.int64(M),
                     n_cand=np.int64(n_loc)))
        self.frame_idx += 1
        if self.frame_idx % 50 == 0:
            el = time.time() - self.t0
            print(f'[dump] frame {self.frame_idx} M={M} n_cand={n_loc} '
                  f'elapsed {el:.0f}s ({el / self.frame_idx:.2f}s/fr)',
                  flush=True)

    # ------------------------------------------------------------------
    def _crosscheck(self, decoded, anchor_cls, gt_boxes, gt_labels,
                    gt_iou_max):
        """Chunked-GPU vs unchunked-GPU vs CPU reference, frame 0."""
        dev = decoded.device
        gt_b = gt_boxes.tensor.to(dev)
        gt_bev = LiDARInstance3DBoxes(gt_b).bev
        de_bev = LiDARInstance3DBoxes(decoded.detach().clone()).bev
        cls_eq = anchor_cls.unsqueeze(1) == gt_labels.to(dev).unsqueeze(0)

        # (a) unchunked single GPU call
        iou_full = box_iou_rotated(de_bev, gt_bev) * cls_eq.float()
        ref_gpu = iou_full.max(dim=0).values
        d_gpu = (gt_iou_max - ref_gpu).abs().max().item()

        # (b) CPU reference on a 50k candidate subsample
        g = torch.Generator(device='cpu').manual_seed(self.args.seed)
        sel = torch.randperm(de_bev.shape[0], generator=g)[:50000]
        iou_cpu = box_iou_rotated(
            de_bev[sel].cpu(), gt_bev.cpu()) * cls_eq[sel].float().cpu()
        ref_cpu = iou_cpu.max(dim=0).values
        # the CPU subsample can only under-estimate the max
        d_cpu = (torch.clamp(gt_iou_max.cpu(), max=ref_cpu) - ref_cpu) \
            .abs().max().item()
        n_below = int((gt_iou_max.cpu() > ref_cpu + 1e-4).sum())
        self.crosscheck.append(dict(
            max_abs_diff_vs_unchunked_gpu=d_gpu,
            max_abs_diff_vs_cpu_subsampled=d_cpu,
            n_gt_exceeding_cpu_subsample_max=n_below,
            iou_hist=np.histogram(gt_iou_max.cpu().numpy(),
                                  bins=[0, .1, .3, .5, .7, .9, 1.01])[0]
            .tolist()))
        print('[crosscheck]', json.dumps(self.crosscheck[-1]),
              flush=True)

    # ------------------------------------------------------------------
    def write_progress(self, force=False):
        if not force and (self.frame_idx % self.args.progress_every or
                          self.frame_idx == 0):
            return
        prog = dict(frames_dumped=self.frame_idx,
                    elapsed_s=time.time() - self.t0)
        with open(os.path.join(self.args.out_dir,
                               'go2_dump_progress.json'), 'w') as f:
            json.dump(prog, f, indent=2)


def unwrap_frames(d):
    if isinstance(d, (list, tuple)) and len(d) == 1 \
            and isinstance(d[0], (list, tuple)):
        return d[0]
    return d


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    import me_rssm.sgcb  # noqa: F401  (custom head registration)
    import mmdet3d.kl_hook  # noqa: F401
    try:
        import me_rssm.nan_guard  # noqa: F401
    except ImportError:
        pass

    cfg = mmcv.Config.fromfile(args.config)
    cfg.model.pretrained = None
    model = build_detector(cfg.model, test_cfg=cfg.get('test_cfg'))
    load_checkpoint(model, args.checkpoint, map_location='cpu')
    model.eval()
    model.cuda()

    dataset = build_dataset(cfg.data.val)
    from mmdet3d.datasets import build_dataloader
    loader = build_dataloader(dataset, samples_per_gpu=1,
                              workers_per_gpu=2, dist=False, shuffle=False)

    hook = GtQualityHook(args, model, dataset)
    n_frames = args.smoke if args.smoke else (
        args.max_frames if args.max_frames else len(dataset))
    done = 0
    for i, batch in enumerate(loader):
        if done >= n_frames:
            break
        data = {k: (v.data[0] if hasattr(v, 'data') else v)
                for k, v in batch.items()}
        pts = unwrap_frames(data['points'])
        img_metas = unwrap_frames(data['img_metas'])
        N = len(img_metas)
        points = [[p.to('cuda') for p in pts]]
        img = data['img']
        if not torch.is_tensor(img):
            img = img.data
        if img.dim() == 4:
            img = img.unsqueeze(1)
        img = img.cuda(non_blocking=True)
        gt3d = unwrap_frames(data.get('gt_bboxes_3d'))
        gtl3d = unwrap_frames(data.get('gt_labels_3d'))
        gt2d = unwrap_frames(data.get('gt_bboxes'))
        gtl2d = unwrap_frames(data.get('gt_labels'))
        cur_boxes = gt3d[N - 1] if isinstance(gt3d, (list, tuple)) else gt3d
        cur_labels = gtl3d[N - 1] if isinstance(gtl3d, (list, tuple)) \
            else gtl3d
        # image_idx of the CURRENT (last) frame from the val infos,
        # keyed by dataset iteration order (shuffle=False)
        try:
            image_idx = int(
                dataset.data_infos[i]['image']['image_idx'])
        except Exception:
            image_idx = -1
        hook.stash = {
            'gt_boxes': cur_boxes,
            'gt_labels': cur_labels,
            'points': pts[N - 1] if isinstance(pts, (list, tuple)) else pts,
            'image_idx': image_idx,
        }
        with torch.no_grad():
            model.simple_test(
                points=points, img_metas=img_metas, img=img,
                gt_bboxes_3d=[gt3d], gt_labels_3d=[gtl3d],
                gt_bboxes=[gt2d] if gt2d is not None else None,
                gt_labels=[gtl2d] if gtl2d is not None else None)
        done += 1
        hook.write_progress()
        if i % 100 == 0:
            print(f'[loop] item {i} done {done}/{n_frames} elapsed '
                  f'{time.time() - hook.t0:.0f}s', flush=True)

    summary = dict(
        checkpoint=args.checkpoint, config=args.config,
        frames_dumped=hook.frame_idx,
        elapsed_s=time.time() - hook.t0, smoke=bool(args.smoke),
        seed=args.seed, crosscheck=hook.crosscheck)
    with open(os.path.join(args.out_dir, 'go2_dump_log.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    hook.write_progress(force=True)
    print('[done]', json.dumps({k: v for k, v in summary.items()
                                if k != 'crosscheck'}, indent=2),
          flush=True)


if __name__ == '__main__':
    main()
