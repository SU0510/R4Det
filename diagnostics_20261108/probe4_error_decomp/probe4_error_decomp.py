#!/usr/bin/env python
"""Probe 4: per-class 7-dim error decomposition with oracle-IoU group split.

Read-only diagnostic (no repo file modified). Runs the SGCB ON deployment
config (v1 mode) with epoch_16 checkpoint over the TJ4D val set, exports the
final detections exactly as AP sees them (SGCB-refined, NMS'd boxes/scores/
labels from simple_test -> pts_bbox) plus current-frame GT, then:

1. Matching (pre-registered): per class, per frame, every GT takes the
   prediction with max 3D IoU (LiDARInstance3DBoxes.overlaps, the repo's
   standard rotated-BEV x height 3D IoU); pair kept if IoU > 0.1.
   Match rate = matched GT / total GT per class.
2. Per-dim residual stats over matched pairs (per class):
   |residual| mean/median/P90 for the 7 dims (cx,cy,cz,w,l,h,yaw), plus
   mean signed residual (bias direction); yaw residual wrapped to [-pi, pi].
3. Oracle-IoU decomposition (core, per class, mean over matched pairs):
   raw            : prediction vs GT as-is;
   oracle_height  : pred {cz,h}      (dims 2,5)     replaced by GT values;
   oracle_bev     : pred {cx,cy,l,w,yaw} (dims 0,1,3,4,6) replaced by GT;
   sanity_all     : all 7 dims replaced -> IoU must be 1.
   Headroom_d = mean_IoU(oracle_d) - mean_IoU(raw), reported per class.

Box dim order (this repo's LiDARInstance3DBoxes):
  (cx, cy, cz, w, l, h, yaw); BEV group = [0,1,3,4,6], height group = [2,5].

Outputs (in --out-dir):
  probe4_preds_gt.npz   raw per-frame predictions + GT (full re-analysis
                        possible without re-running the forward)
  probe4_matched.npz    matched-pair raw arrays
  probe4_error_decomp.json / .md
"""

import argparse
import json
import os
import time

import numpy as np
import torch

import mmcv
from mmcv import Config
from mmcv.parallel import MMDataParallel
from mmcv.runner import load_checkpoint

from mmdet.utils import compat_cfg, setup_multi_processes
from mmdet3d.models import build_model
from mmdet3d.datasets import build_dataloader, build_dataset
from mmdet3d.core.bbox.structures.lidar_box3d import LiDARInstance3DBoxes

CLASS_NAMES = ['Pedestrian', 'Cyclist', 'Car', 'Truck']
DIM_NAMES = ['cx', 'cy', 'cz', 'w', 'l', 'h', 'yaw']
BEV_DIMS = [0, 1, 3, 4, 6]          # {cx, cy, l, w, yaw}
H_DIMS = [2, 5]                     # {cz, h}
IOU_THR = 0.1


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--out-dir', required=True)
    p.add_argument('--max-batches', type=int, default=0,
                   help='0 = full val pass')
    return p.parse_args()


def wrap_yaw(d):
    return (d + np.pi) % (2 * np.pi) - np.pi


class PairStore:
    """Accumulates matched-pair records per class (lists of small arrays)."""

    def __init__(self):
        self.pred7 = []          # (K,7) f32
        self.gt7 = []            # (K,7) f32
        self.iou_raw = []        # (K,) f32
        self.iou_oh = []         # (K,) oracle_height
        self.iou_ob = []         # (K,) oracle_bev
        self.iou_oa = []         # (K,) oracle all-7 (sanity)
        self.frame = []          # (K,) i32
        self.score = []          # (K,) f32 matched pred score
        self.pred_idx = []       # (K,) i32 index into frame pred list
        self.n_gt = 0            # total GT of this class seen
        self.n_pred = 0
        self.pred_use = {}       # (frame, pred_local_idx) -> reuse count

    def add(self, pred7, gt7, iou_raw, iou_oh, iou_ob, iou_oa, frame,
            score, pred_idx):
        k = pred7.shape[0]
        if k == 0:
            return
        self.pred7.append(pred7)
        self.gt7.append(gt7)
        self.iou_raw.append(iou_raw)
        self.iou_oh.append(iou_oh)
        self.iou_ob.append(iou_ob)
        self.iou_oa.append(iou_oa)
        self.frame.append(np.full(k, frame, np.int32))
        self.score.append(score)
        self.pred_idx.append(pred_idx)

    def arrays(self):
        return dict(
            pred7=np.concatenate(self.pred7, 0) if self.pred7
            else np.zeros((0, 7), np.float32),
            gt7=np.concatenate(self.gt7, 0) if self.gt7
            else np.zeros((0, 7), np.float32),
            iou_raw=np.concatenate(self.iou_raw, 0) if self.iou_raw
            else np.zeros(0, np.float32),
            iou_oh=np.concatenate(self.iou_oh, 0) if self.iou_oh
            else np.zeros(0, np.float32),
            iou_ob=np.concatenate(self.iou_ob, 0) if self.iou_ob
            else np.zeros(0, np.float32),
            iou_oa=np.concatenate(self.iou_oa, 0) if self.iou_oa
            else np.zeros(0, np.float32),
            frame=np.concatenate(self.frame, 0) if self.frame
            else np.zeros(0, np.int32),
            score=np.concatenate(self.score, 0) if self.score
            else np.zeros(0, np.float32),
            pred_idx=np.concatenate(self.pred_idx, 0) if self.pred_idx
            else np.zeros(0, np.int32),
        )


def diag_iou(pred_t, gt_t):
    """Aligned 3D IoU between K preds and K GTs (diagonal of KxK)."""
    if pred_t.shape[0] == 0:
        return pred_t.new_zeros(0)
    pb = LiDARInstance3DBoxes(pred_t)
    gb = LiDARInstance3DBoxes(gt_t)
    return LiDARInstance3DBoxes.overlaps(pb, gb).diagonal()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    cfg = Config.fromfile(args.config)
    project = os.path.basename(args.config).split('.')[0]
    figures_path = os.path.join(args.out_dir, 'figures_path_' + project)
    os.makedirs(figures_path, exist_ok=True)
    cfg.model.update(meta_info=dict(figures_path=figures_path,
                                    project_name=project))

    # ---- exact tools/test_vod.py build path (TJ4D eval tools are already
    # copied into mmdet3d/ in this snapshot; probe1_eval_on_arm.log line
    # 'USING EVAL TOOLS OF TJ4D DATASET' documents the marker for the same
    # config+checkpoint arm) ----
    cfg = compat_cfg(cfg)
    setup_multi_processes(cfg)
    cfg.model.pretrained = None
    cfg.gpu_ids = [0]
    cfg.data.test.test_mode = True
    dataset = build_dataset(cfg.data.test)
    loader = build_dataloader(dataset, samples_per_gpu=1, workers_per_gpu=2,
                              dist=False, shuffle=False)
    cfg.model.train_cfg = None
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    load_checkpoint(model, args.checkpoint, map_location='cpu')
    model = MMDataParallel(model, device_ids=cfg.gpu_ids)
    model.eval()
    # eval hygiene parity with tools/test_vod.py --detect-anomaly off
    torch.autograd.set_detect_anomaly(False)

    stores = [PairStore() for _ in CLASS_NAMES]
    # full per-frame export for offline re-analysis
    frame_preds7, frame_scores, frame_labels = [], [], []
    frame_gt7, frame_gt_labels, frame_ids = [], [], []

    t0 = time.time()
    n_frames = 0
    for bi, data in enumerate(loader):
        if args.max_batches and bi >= args.max_batches:
            break
        with torch.no_grad():
            results = model(return_loss=False, rescale=True, **data)

        gt_boxes_all = data['gt_bboxes_3d'].data[0]
        gt_labels_all = data['gt_labels_3d'].data[0]
        gt_boxes = gt_boxes_all[0][-1]        # B=1; current frame = last of seq
        gt_labels = gt_labels_all[0][-1]
        metas = data['img_metas'].data[0]
        m_b = metas[-1] if isinstance(metas[-1], dict) else metas[-1][-1]
        sample_idx = str(m_b.get('sample_idx', n_frames)) \
            if isinstance(m_b, dict) else str(n_frames)

        r0 = results[0]['pts_bbox']
        pred_boxes = r0['boxes_3d']           # LiDARInstance3DBoxes, GPU
        pred_t = pred_boxes.tensor[:, :7].float()
        pred_lab = r0['labels_3d'].to(pred_t.device)
        pred_sc = r0['scores_3d'].to(pred_t.device)
        gt_t = gt_boxes.tensor[:, :7].to(pred_t.device).float()
        gt_lab = gt_labels.to(pred_t.device)

        frame_preds7.append(pred_t.cpu().numpy().astype(np.float32))
        frame_scores.append(pred_sc.cpu().numpy().astype(np.float32))
        frame_labels.append(pred_lab.cpu().numpy().astype(np.int64))
        frame_gt7.append(gt_t.cpu().numpy().astype(np.float32))
        frame_gt_labels.append(gt_lab.cpu().numpy().astype(np.int64))
        frame_ids.append(sample_idx)

        for c, cname in enumerate(CLASS_NAMES):
            st = stores[c]
            st.n_gt += int((gt_lab == c).sum().item())
            st.n_pred += int((pred_lab == c).sum().item())
            pm = (pred_lab == c).nonzero(as_tuple=False).squeeze(-1)
            gm = (gt_lab == c).nonzero(as_tuple=False).squeeze(-1)
            if pm.numel() == 0 or gm.numel() == 0:
                continue
            P = pred_t[pm]
            G = gt_t[gm]
            iou_mat = LiDARInstance3DBoxes.overlaps(
                LiDARInstance3DBoxes(P), LiDARInstance3DBoxes(G))  # (N, M)
            best_iou, best_pred = iou_mat.max(dim=0)   # per-GT argmax
            sel = best_iou > IOU_THR
            if not sel.any():
                continue
            sel_j = sel.nonzero(as_tuple=False).squeeze(-1)
            sel_i = best_pred[sel_j]
            # duplicate-pred diagnostic (how often one pred serves >1 GT)
            for i in sel_i.tolist():
                key = (bi, i)
                st.pred_use[key] = st.pred_use.get(key, 0) + 1
            Pm = P[sel_i]
            Gm = G[sel_j]
            oh = Pm.clone(); oh[:, H_DIMS] = Gm[:, H_DIMS]
            ob = Pm.clone(); ob[:, BEV_DIMS] = Gm[:, BEV_DIMS]
            st.add(
                pred7=Pm.cpu().numpy().astype(np.float32),
                gt7=Gm.cpu().numpy().astype(np.float32),
                iou_raw=best_iou[sel_j].cpu().numpy().astype(np.float32),
                iou_oh=diag_iou(oh, Gm).cpu().numpy().astype(np.float32),
                iou_ob=diag_iou(ob, Gm).cpu().numpy().astype(np.float32),
                iou_oa=diag_iou(Gm.clone(), Gm).cpu()
                .numpy().astype(np.float32),
                frame=bi,
                score=pred_sc[pm[sel_i]].cpu().numpy().astype(np.float32),
                pred_idx=pm[sel_i].cpu().numpy().astype(np.int32),
            )
        n_frames += 1
        if bi % 50 == 0:
            mmcv.print_log(
                f'probe4 batch {bi}, frames {n_frames}, '
                f'elapsed {time.time() - t0:.0f}s', 'mmdet')

    elapsed = time.time() - t0
    mmcv.print_log(f'probe4 forward done: {n_frames} frames, {elapsed:.0f}s',
                   'mmdet')

    # ---- save raw per-frame export ----
    np.savez_compressed(
        os.path.join(args.out_dir, 'probe4_preds_gt.npz'),
        sample_idx=np.array(frame_ids),
        **{f'pred7_f{i:05d}': a for i, a in enumerate(frame_preds7)},
        **{f'scores_f{i:05d}': a for i, a in enumerate(frame_scores)},
        **{f'labels_f{i:05d}': a for i, a in enumerate(frame_labels)},
        **{f'gt7_f{i:05d}': a for i, a in enumerate(frame_gt7)},
        **{f'gtlab_f{i:05d}': a for i, a in enumerate(frame_gt_labels)},
    )

    # ---- aggregate per class ----
    report = dict(
        checkpoint=args.checkpoint,
        config=args.config,
        frames=n_frames,
        elapsed_sec=round(elapsed, 1),
        iou_thr=IOU_THR,
        bev_dims=BEV_DIMS,
        h_dims=H_DIMS,
        dim_names=DIM_NAMES,
        iou_def='LiDARInstance3DBoxes.overlaps (rotated BEV x height, '
                'mmdet3d BaseInstance3DBoxes.overlaps), LiDAR coords',
        matching='per-GT argmax pred, IoU>0.1 (pre-registered)',
        classes={},
    )
    matched_export = {}
    for c, cname in enumerate(CLASS_NAMES):
        st = stores[c]
        arr = st.arrays()
        matched_export[cname] = arr
        k = arr['iou_raw'].shape[0]
        cls_out = dict(
            n_gt_total=st.n_gt,
            n_pred_total=st.n_pred,
            n_matched=int(k),
            match_rate=(k / st.n_gt) if st.n_gt else None,
            n_pred_reused=int(sum(1 for v in st.pred_use.values() if v > 1)),
        )
        if k:
            res = arr['pred7'] - arr['gt7']
            res[:, 6] = wrap_yaw(res[:, 6])
            abs_res = np.abs(res)
            per_dim = {}
            for d, dn in enumerate(DIM_NAMES):
                per_dim[dn] = dict(
                    abs_mean=float(abs_res[:, d].mean()),
                    abs_median=float(np.median(abs_res[:, d])),
                    abs_p90=float(np.percentile(abs_res[:, d], 90)),
                    bias_mean=float(res[:, d].mean()),
                )
            raw = float(arr['iou_raw'].mean())
            ohv = float(arr['iou_oh'].mean())
            obv = float(arr['iou_ob'].mean())
            oav = float(arr['iou_oa'].mean())
            cls_out['residuals'] = per_dim
            cls_out['iou'] = dict(
                raw_mean=raw,
                oracle_height_mean=ohv,
                oracle_bev_mean=obv,
                sanity_all_mean=oav,
                headroom_height=ohv - raw,
                headroom_bev=obv - raw,
            )
            hr_b, hr_h = cls_out['iou']['headroom_bev'], \
                cls_out['iou']['headroom_height']
            cls_out['iou']['headroom_ratio_bev_over_height'] = (
                (hr_b / hr_h) if hr_h > 1e-9 else None)
        report['classes'][cname] = cls_out

    with open(os.path.join(args.out_dir, 'probe4_error_decomp.json'),
              'w') as fp:
        json.dump(report, fp, indent=2)
    np.savez_compressed(
        os.path.join(args.out_dir, 'probe4_matched.npz'),
        **{f'{cn}_{k}': v for cn, d in matched_export.items()
           for k, v in d.items()},
    )
    mmcv.print_log(
        'probe4 done: '
        f'{os.path.join(args.out_dir, "probe4_error_decomp.json")}', 'mmdet')


if __name__ == '__main__':
    main()
