#!/usr/bin/env python3
"""Deployable-mask conversion probe for BEV background suppression (2026-12-17).

Question: §315 showed GT-box-oracle zeroing of background BEV cells raises
trunk ep13 val AP 46.8579 -> 49.5580 (+2.70), but GT boxes are unavailable
at inference.  How much of that oracle gain survives with genuinely
deployable foreground masks?

Modes:
  none    : identity (clean reference; same single-card bs2 pipeline)
  gtzero  : GT boxes dilated +margin (oracle reference, same as §315)
  radar   : raw current-frame radar-return occupancy projected to the BEV
            anchor grid and dilated by --radar-margin (no GT, no model pass)
  predbox : predicted 3D boxes from a CLEAN pass (--pred-source clean
            *_res.pkl), filtered at --score-thr and dilated by --pred-margin;
            two-pass deployable policy.  Frames with zero kept boxes keep the
            clean feature (no masking) and are counted.

Perturbation = zero out cells whose mask is background, intercepting
pts_bbox_head.forward input exactly as §315.
Hard caliber: training_old_version old-version guard before mmdet3d import,
single GPU-<UUID> CUDA_VISIBLE_DEVICES, OMP_NUM_THREADS=4, bs2, official
CUDA eval via dataset.evaluate.
"""
import os
os.environ['OMP_NUM_THREADS'] = '4'
import argparse
import contextlib
import io
import json
import pickle
import time

import numpy as np

import training_old_version  # noqa: E402
training_old_version.use_old_version()
assert training_old_version.get_old_version() is True

REPO = '/home/lurui/workspace/R4Det'
DEF_CONFIG = (REPO + '/configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_'
              'laca_sgcb_decodedkp_fw_n3pkg.py')
DEF_CKPT = ('/data/lurui/work_dirs/trunk_laca_sgcb_dkp_fwn3pkg_18e_seed0_20261209/'
            'epoch_13.pth')
ANN = {
    'train': REPO + '/data/TJ4D/TJ4D_infos_train.pkl',
    'val': REPO + '/data/TJ4D/TJ4D_infos_val.pkl',
}
N_EXPECT = {'train': 5706, 'val': 2040}
K = 'pts_bbox/KITTI/'


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', required=True, choices=('train', 'val'))
    ap.add_argument('--mode', required=True,
                    choices=('none', 'gtzero', 'radar', 'predbox'))
    ap.add_argument('--config', default=DEF_CONFIG)
    ap.add_argument('--ckpt', default=DEF_CKPT)
    ap.add_argument('--out-prefix', required=True)
    ap.add_argument('--max-frames', type=int, default=0)
    ap.add_argument('--frame-start', type=int, default=0)
    ap.add_argument('--frame-end', type=int, default=0)
    ap.add_argument('--no-eval', action='store_true')
    ap.add_argument('--margin', type=float, default=1.0,
                    help='default foreground dilation for GT boxes (m)')
    ap.add_argument('--radar-margin', type=float, default=None,
                    help='radar occupancy dilation radius (m); default=--margin')
    ap.add_argument('--pred-margin', type=float, default=None,
                    help='predicted-box dilation (m); default=--margin')
    ap.add_argument('--score-thr', type=float, default=0.1,
                    help='predbox mask score threshold')
    ap.add_argument('--pred-source', default='',
                    help='clean *_res.pkl for mode=predbox')
    return ap.parse_args()


class DeployPerturber:
    """Wraps pts_bbox_head.forward; zeros background BEV cells."""

    def __init__(self, mode, dataset, xs, ys):
        self.mode = mode
        self.dataset = dataset
        self.xs = xs
        self.ys = ys
        self.hw = (len(ys), len(xs))
        self.dx = float(xs[1] - xs[0])
        self.dy = float(ys[1] - ys[0])
        self.batch_bg = None
        self.fidx = 0
        self.keep_fracs = []
        self.no_box_frames = 0

    # ---- coordinate mapping from head anchors -----------------------------
    @staticmethod
    def grid_from_head(head, model):
        import torch
        H, W = int(model.bev_w_), int(model.bev_h_)
        anchors = head.anchor_generator.grid_anchors([(H, W)], device='cpu')[0]
        dim = anchors.shape[-1]
        a = anchors.reshape(H, W, -1, dim)
        cx = a[:, :, 0, 0].numpy().astype(np.float64)
        cy = a[:, :, 0, 1].numpy().astype(np.float64)
        assert np.allclose(cx[0], cx[-1]), 'x varies along H — convention flipped'
        assert np.allclose(cy[:, 0], cy[:, -1]), 'y varies along W — convention flipped'
        xs, ys = cx[0], cy[:, 0]
        assert np.all(np.diff(xs) > 0) and np.all(np.diff(ys) > 0)
        return xs, ys

    # ---- box-corner -> BEV mask (heading-aligned rectangle + margin) ------
    def mask_from_corners(self, corners, yaw, margin):
        H, W = self.hw
        fg = np.zeros((H, W), dtype=bool)
        X, Y = np.meshgrid(self.xs, self.ys)
        for j in range(corners.shape[0]):
            px, py = corners[j, :, 0], corners[j, :, 1]
            bx, by = float(px.mean()), float(py.mean())
            c, s = float(np.cos(yaw[j])), float(np.sin(yaw[j]))
            du = (px - bx) * c + (py - by) * s
            dv = -(px - bx) * s + (py - by) * c
            hu = float(np.max(np.abs(du))) + margin
            hv = float(np.max(np.abs(dv))) + margin
            fg |= (np.abs(X - bx) <= hu) & (np.abs(Y - by) <= hv)
        return fg

    # ---- GT oracle mask ----------------------------------------------------
    def build_gt_mask(self, idx):
        H, W = self.hw
        ann = self.dataset.get_ann_info(idx)
        GL = np.asarray(ann['gt_labels_3d']).astype(np.int64)
        keep = (GL >= 0) & (GL < 4)
        if not keep.any():
            return np.zeros((H, W), dtype=bool), 0
        G = ann['gt_bboxes_3d']
        corners = G.corners[keep].numpy()
        yaw = G.tensor[keep, 6].numpy().astype(np.float64)
        fg = self.mask_from_corners(corners, yaw, self.margin)
        return fg, int(keep.sum())

    # ---- deployable radar-occupancy mask ----------------------------------
    def build_radar_mask(self, pts):
        from scipy.ndimage import binary_dilation
        H, W = self.hw
        fg = np.zeros((H, W), dtype=bool)
        if pts is not None and len(pts) > 0:
            p = pts.detach().cpu().numpy() if hasattr(pts, 'detach') else np.asarray(pts)
            m = ((p[:, 0] >= self.xs[0]) & (p[:, 0] <= self.xs[-1])
                 & (p[:, 1] >= self.ys[0]) & (p[:, 1] <= self.ys[-1]))
            if m.any():
                i = np.rint((p[m, 0] - self.xs[0]) / self.dx).astype(np.int64)
                j = np.rint((p[m, 1] - self.ys[0]) / self.dy).astype(np.int64)
                i = np.clip(i, 0, W - 1)
                j = np.clip(j, 0, H - 1)
                fg[j, i] = True
        if self.radar_margin > 0 and fg.any():
            r_y = int(np.ceil(self.radar_margin / self.dy))
            r_x = int(np.ceil(self.radar_margin / self.dx))
            yy, xx = np.mgrid[-r_y:r_y + 1, -r_x:r_x + 1]
            struct = ((yy * self.dy) ** 2 + (xx * self.dx) ** 2) <= (self.radar_margin + 1e-9) ** 2
            if int(struct.sum()) > 1:
                fg = binary_dilation(fg, structure=struct)
        return fg

    # ---- deployable predicted-box mask from clean results -----------------
    def build_pred_mask(self, res):
        from mmdet3d.core.bbox.structures import LiDARInstance3DBoxes
        H, W = self.hw
        if isinstance(res, dict) and 'pts_bbox' in res:
            res = res['pts_bbox']
        boxes = res.get('boxes_3d')
        if boxes is None or (hasattr(boxes, '__len__') and len(boxes) == 0):
            return np.zeros((H, W), dtype=bool), 0
        if not hasattr(boxes, 'corners'):
            boxes = LiDARInstance3DBoxes(boxes.detach().cpu())
        corners = boxes.corners
        tensor = boxes.tensor
        if hasattr(corners, 'detach'):
            corners = corners.detach().cpu().numpy()
        if hasattr(tensor, 'detach'):
            tensor = tensor.detach().cpu().numpy()
        scores = res.get('scores_3d')
        labels = res.get('labels_3d')
        if hasattr(scores, 'detach'):
            scores = scores.detach().cpu().numpy()
        if hasattr(labels, 'detach'):
            labels = labels.detach().cpu().numpy()
        scores = np.asarray(scores).reshape(-1)
        labels = np.asarray(labels).reshape(-1).astype(np.int64)
        keep = (scores >= self.score_thr) & (labels >= 0) & (labels < 4)
        n_keep = int(keep.sum())
        if n_keep == 0:
            return np.zeros((H, W), dtype=bool), 0
        yaw = tensor[keep, 6].astype(np.float64)
        return self.mask_from_corners(corners[keep], yaw, self.pred_margin), n_keep

    # ---- head-input wrapper -----------------------------------------------
    def wrap_head(self, head, model):
        import torch
        orig_forward = head.forward

        def hooked(feats, *args, **kwargs):
            t = feats[0]
            assert t.shape[2:] == self.hw, ('head-input shape changed', tuple(t.shape), self.hw)
            assert len(self.batch_bg) == t.shape[0], (len(self.batch_bg), t.shape[0])
            out = t.clone()
            for s in range(t.shape[0]):
                bg = self.batch_bg[s]
                out[s] = t[s].masked_fill(bg.unsqueeze(0), 0.0)
                self.fidx += 1
            return orig_forward([out], *args, **kwargs)

        head.forward = hooked
        return orig_forward


def main():
    ns = parse_args()
    t0 = time.monotonic()
    cvd = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    assert cvd.startswith('GPU-') and ',' not in cvd, \
        'needs CUDA_VISIBLE_DEVICES=<one GPU UUID> (official IoU kernel)'

    import random
    import torch
    SEED = 0
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    from mmcv import Config
    from mmcv.runner import load_checkpoint
    from mmcv.parallel import MMDataParallel
    from mmdet.datasets import replace_ImageToTensor
    from mmdet3d.datasets import build_dataloader, build_dataset
    from mmdet3d.models import build_model

    cfg = Config.fromfile(ns.config)
    project = os.path.basename(ns.config).split('.')[0]
    figures = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           'figures_' + ns.out_prefix)
    cfg.model.update(meta_info=dict(figures_path=figures, project_name=project))
    cfg.model.train_cfg = None
    cfg.model.pretrained = None
    cfg.data.test.test_mode = True
    cfg.data.test.ann_file = ANN[ns.split]
    cfg.data.test.pipeline = replace_ImageToTensor(cfg.data.test.pipeline)

    dataset = build_dataset(cfg.data.test)
    assert len(dataset) == N_EXPECT[ns.split], (len(dataset), N_EXPECT[ns.split])
    lo, hi = ns.frame_start, (ns.frame_end if ns.frame_end else len(dataset))
    assert 0 <= lo < hi <= len(dataset), (lo, hi, len(dataset))
    n_frames = hi - lo
    if ns.max_frames:
        n_frames = min(n_frames, ns.max_frames)
        hi = lo + n_frames
    if lo > 0 or hi < len(dataset):
        from torch.utils.data import Subset
        loader_src = Subset(dataset, range(lo, hi))
    else:
        loader_src = dataset
    loader = build_dataloader(loader_src, samples_per_gpu=2, workers_per_gpu=4,
                              dist=False, shuffle=False)

    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    load_checkpoint(model, ns.ckpt, map_location='cpu')
    model.CLASSES = dataset.CLASSES
    head = model.pts_bbox_head

    xs, ys = DeployPerturber.grid_from_head(head, model)
    pert = None
    if ns.mode != 'none':
        pert = DeployPerturber(ns.mode, dataset, xs, ys)
        pert.margin = ns.margin
        pert.radar_margin = ns.margin if ns.radar_margin is None else ns.radar_margin
        pert.pred_margin = ns.margin if ns.pred_margin is None else ns.pred_margin
        pert.score_thr = ns.score_thr
        if ns.mode != 'predbox':
            pert.wrap_head(head, model)
    pred_src = None
    if ns.mode == 'predbox':
        assert ns.pred_source and os.path.exists(ns.pred_source), ns.pred_source
        with open(ns.pred_source, 'rb') as fh:
            pred_src = pickle.load(fh)
        assert len(pred_src) >= hi, (len(pred_src), hi)
        pert.wrap_head(head, model)
    print('[mapping] head-input (H, W) =', (len(ys), len(xs)),
          'x-grid', (round(float(xs[0]), 2), round(float(xs[-1]), 2)),
          'y-grid', (round(float(ys[0]), 2), round(float(ys[-1]), 2)),
          'mode', ns.mode,
          'params', dict(margin=ns.margin, radar_margin=ns.radar_margin,
                         pred_margin=ns.pred_margin, score_thr=ns.score_thr),
          flush=True)

    model = MMDataParallel(model, device_ids=[0])
    model.eval()

    results = []
    n_done = 0
    for data in loader:
        if n_done >= n_frames:
            break
        B = len(data['img_metas'].data[0])
        bgs = []
        if pert is not None:
            pts_batch = None
            if ns.mode == 'radar':
                pdc = data['points']
                pts_batch = pdc.data[0] if hasattr(pdc, 'data') else pdc
            for s in range(B):
                idx = lo + n_done + s
                if ns.mode == 'gtzero':
                    # exact §315 oracle semantics: frames with no GT boxes
                    # have an all-background mask (entire BEV zeroed).
                    fg, n_box = pert.build_gt_mask(idx)
                    keep_frac = float(fg.mean())
                    if n_box == 0:
                        pert.no_box_frames += 1
                    bg_np = ~fg
                elif ns.mode == 'radar':
                    seq = pts_batch[s]
                    pts_cur = seq[-1] if isinstance(seq, (list, tuple)) else seq
                    fg = pert.build_radar_mask(pts_cur)
                    if not fg.any():
                        # deployable policy: no radar returns -> leave clean
                        pert.no_box_frames += 1
                        bg_np = np.zeros_like(fg)
                        keep_frac = 1.0
                    else:
                        bg_np = ~fg
                        keep_frac = float(fg.mean())
                elif ns.mode == 'predbox':
                    fg, n_box = pert.build_pred_mask(pred_src[idx])
                    if n_box == 0:
                        # deployable policy: no predicted box above score
                        # threshold -> leave clean feature untouched
                        pert.no_box_frames += 1
                        bg_np = np.zeros_like(fg)
                        keep_frac = 1.0
                    else:
                        bg_np = ~fg
                        keep_frac = float(fg.mean())
                pert.keep_fracs.append(keep_frac)
                bgs.append(torch.from_numpy(bg_np).to('cuda', non_blocking=True))
            pert.batch_bg = bgs
        with torch.no_grad():
            result = model(return_loss=False, rescale=True, **data)
        results.extend(result)
        n_done += B
        if n_done % 200 < B or n_done == n_frames:
            el = time.monotonic() - t0
            print(f'[infer] {n_done}/{n_frames} frames '
                  f'({el:.0f}s, {n_done / max(el, 1e-9):.2f} f/s)', flush=True)
    results = results[:n_frames]

    # ---- save results + official eval --------------------------------------
    here = os.path.dirname(os.path.abspath(__file__))
    res_path = os.path.join(here, ns.out_prefix + '_res.pkl')
    with open(res_path, 'wb') as fh:
        pickle.dump(results, fh)
    print(f'[pkl] wrote {res_path} ({len(results)} frames)', flush=True)

    eval_kwargs = cfg.get('evaluation', {}).copy()
    for key in ('interval', 'tmpdir', 'start', 'gpu_collect', 'save_best', 'rule'):
        eval_kwargs.pop(key, None)
    eval_kwargs['metric'] = 'bbox'
    if ns.no_eval:
        metrics = {k: None for k in ('Overall_3D_moderate',)}
        ap_dict = {}
    else:
        full_infos = dataset.data_infos
        if len(results) != len(full_infos):
            assert len(results) < len(full_infos), (len(results), len(full_infos))
            dataset.data_infos = full_infos[:len(results)]
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            ap_dict = dataset.evaluate(results, **eval_kwargs)
        dataset.data_infos = full_infos
        with open(os.path.join(here, 'eval_stdout_' + ns.out_prefix + '.txt'), 'w') as fh:
            fh.write(buf.getvalue())
    metrics = {k: ap_dict.get(K + k, ap_dict.get(k)) for k in
               ('Overall_3D_moderate', 'Pedestrian_3D_moderate_strict',
                'Pedestrian_3D_moderate_loose', 'Cyclist_3D_moderate_strict',
                'Cyclist_3D_moderate_loose', 'Car_3D_moderate_strict',
                'Car_3D_moderate_loose', 'Truck_3D_moderate_strict',
                'Truck_3D_moderate_loose')}
    print('[metrics]', json.dumps(metrics), flush=True)
    assert ns.no_eval or metrics['Overall_3D_moderate'] is not None, \
        ('eval produced no Overall_3D_moderate', list(ap_dict.keys())[:10])

    kf = np.array(pert.keep_fracs) if (pert is not None and pert.keep_fracs) else None
    meta = dict(
        prefix=ns.out_prefix, split=ns.split, mode=ns.mode,
        margin_m=ns.margin,
        radar_margin_m=(pert.radar_margin if pert is not None else None),
        pred_margin_m=(pert.pred_margin if pert is not None else None),
        score_thr=ns.score_thr,
        pred_source=ns.pred_source or None,
        frames=len(results), frame_start=lo, frame_end=hi,
        ckpt=ns.ckpt, config=ns.config, ann_file=ANN[ns.split],
        cuda_visible_devices=cvd,
        elapsed_s=round(time.monotonic() - t0, 1),
        head_input_hw=[len(ys), len(xs)],
        grid_x=(float(xs[0]), float(xs[-1]), float(xs[1] - xs[0])),
        grid_y=(float(ys[0]), float(ys[-1]), float(ys[1] - ys[0])),
        mask_keep_frac=(dict(mean=round(float(kf.mean()), 5), min=round(float(kf.min()), 5),
                             max=round(float(kf.max()), 5), p95=round(float(np.percentile(kf, 95)), 5))
                        if kf is not None else None),
        mask_fallback_no_box_frames=(pert.no_box_frames if pert is not None else None),
        metrics=metrics,
        metrics_all={k: ap_dict.get(k) for k in ap_dict if 'moderate' in k},
    )
    meta_path = os.path.join(here, ns.out_prefix + '_meta.json')
    with open(meta_path, 'w') as fh:
        json.dump(meta, fh, indent=2)
    print('[done]', meta_path, f'{time.monotonic() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
