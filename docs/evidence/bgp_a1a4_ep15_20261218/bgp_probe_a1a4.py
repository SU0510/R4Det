#!/usr/bin/env python3
"""BEV background-perturbation probe (2026-12-12).

Question (hypothesis test): is the train(77.11)/val(46.82) AP gap of trunk ep13
carried by background-context memorization in the fused BEV feature?

Method: intercept the tensor fed to pts_bbox_head (the temporal-fusion / LACA
refined BEV feature, head-input caliber) with a forward wrapper.  For every
frame, rasterize the GT boxes onto the BEV grid (+1.0 m dilation) as
foreground; perturb the background cells:
  zero   -> set background cells to 0
  swap   -> replace background cells with the same-position cells of another
            frame's clean feature from the same split (rolling pool, seed 0)
  fgzero -> control: zero the FOREGROUND cells instead (channel sanity check)
Then run the official KITTI evaluator on the perturbed detections.

Hard caliber (same as eval_raw.py / test_vod.py):
  * training_old_version.use_old_version() BEFORE importing mmdet3d
  * CUDA_VISIBLE_DEVICES = one GPU- UUID (official CUDA rotated-IoU kernel)
  * OMP_NUM_THREADS=4
Coordinate mapping is NOT assumed: cell centers are read back from the head's
own anchor generator (grid_anchors) at the captured feature-map size.
"""
import os
os.environ['OMP_NUM_THREADS'] = '4'   # must precede numpy/torch imports
import argparse
import contextlib
import io
import json
import pickle
import time

import numpy as np

import training_old_version  # noqa: E402  (PYTHONPATH = workspace repo root)
training_old_version.use_old_version()
assert training_old_version.get_old_version() is True

# A1+A4 ep10 adaptation (2026-12-17): config/ckpt/ann are CLI args instead of
# the trunk-ep13 constants; mode 'none' = identity run for the same-pipeline
# clean baseline (single-card bs2 official CUDA eval, same as §315).
REPO = '/data/lurui/source/r4det_a1a4_20261215'
CONFIG = None   # set from --config in main()
CKPT = None     # set from --ckpt in main()
ANN = {
    'train': '/data/TJ4D/TJ4D_infos_train.pkl',
    'val': '/data/TJ4D/TJ4D_infos_val.pkl',
}
N_EXPECT = {'train': 5706, 'val': 2040}
PER_CLASS_KEYS = ('Pedestrian_3D_moderate_loose', 'Cyclist_3D_moderate_loose',
                  'Car_3D_moderate_strict', 'Truck_3D_moderate_strict')
K = 'pts_bbox/KITTI/'


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--split', required=True, choices=('train', 'val'))
    ap.add_argument('--mode', required=True,
                    choices=('none', 'zero', 'swap', 'fgzero'))
    ap.add_argument('--out-prefix', required=True,
                    help='artifacts are <prefix>_res.pkl / _metrics.json / _meta.json')
    ap.add_argument('--max-frames', type=int, default=0, help='0 = all frames')
    ap.add_argument('--frame-start', type=int, default=0,
                    help='absolute dataset index to start from (tail-shard mode)')
    ap.add_argument('--frame-end', type=int, default=0,
                    help='absolute exclusive end index; 0 = dataset end')
    ap.add_argument('--no-eval', action='store_true',
                    help='shard runs: skip dataset.evaluate (misaligned infos)')
    ap.add_argument('--margin', type=float, default=1.0,
                    help='GT-box dilation (m) defining foreground')
    ap.add_argument('--pool-size', type=int, default=64)
    ap.add_argument('--min-gap', type=int, default=8,
                    help='min dataset-frame distance of a swap source')
    return ap.parse_args()


class BackgroundPerturber:
    """Wraps pts_bbox_head.forward; perturbs head-input BEV cells."""

    def __init__(self, mode, margin, pool_size, min_gap, dataset):
        self.mode = mode
        self.margin = margin
        self.pool_size = pool_size
        self.min_gap = min_gap
        self.dataset = dataset
        self.rs = np.random.RandomState(0)
        self.pool = []            # [(frame_idx, np.float32 [C,H,W])]
        self.fidx = 0
        self.batch_bg = None      # list of cuda bool [H, W] (True = background)
        self.xs = self.ys = None  # cell-center coords (m), from anchor grid
        self.hw = None
        self.fg_frac = []
        self.swap_gaps = []
        self.swap_fallback = 0
        self.swap_skipped = 0

    # ---- coordinate mapping from the head's own anchors -------------------
    def build_mapping(self, head, H, W):
        import torch
        anchors = head.anchor_generator.grid_anchors([(H, W)], device='cpu')[0]
        dim = anchors.shape[-1]
        a = anchors.reshape(H, W, -1, dim)          # [H, W, n_anchor, 7(+custom)]
        cx = a[:, :, 0, 0].numpy().astype(np.float64)   # [H, W] x of anchor 0
        cy = a[:, :, 0, 1].numpy().astype(np.float64)
        # convention check: featmap dim2 (H) indexes y, dim3 (W) indexes x
        assert np.allclose(cx[0], cx[-1]), 'x varies along H — convention flipped?'
        assert np.allclose(cy[:, 0], cy[:, -1]), 'y varies along W — convention flipped?'
        xs, ys = cx[0], cy[:, 0]
        assert np.all(np.diff(xs) > 0) and np.all(np.diff(ys) > 0)
        self.xs, self.ys = xs, ys
        self.hw = (H, W)

    # ---- per-frame foreground mask ----------------------------------------
    def build_bg(self, idx, device, record=True):
        import torch
        H, W = self.hw
        ann = self.dataset.get_ann_info(idx)
        GL = np.asarray(ann['gt_labels_3d']).astype(np.int64)
        keep = (GL >= 0) & (GL < 4)
        fg = np.zeros((H, W), dtype=bool)
        n_boxes = 0
        if keep.any():
            G = ann['gt_bboxes_3d']
            corners = G.corners[keep].numpy()      # [n, 8, 3] lidar frame
            yaw = G.tensor[keep, 6].numpy().astype(np.float64)
            n_boxes = int(keep.sum())
            X, Y = np.meshgrid(self.xs, self.ys)   # X, Y: [H, W] cell centers
            for j in range(n_boxes):
                px, py = corners[j, :, 0], corners[j, :, 1]
                bx, by = float(px.mean()), float(py.mean())
                c, s = float(np.cos(yaw[j])), float(np.sin(yaw[j]))
                du = (px - bx) * c + (py - by) * s      # extent along heading
                dv = -(px - bx) * s + (py - by) * c     # extent across heading
                hu = float(np.max(np.abs(du))) + self.margin
                hv = float(np.max(np.abs(dv))) + self.margin
                fg |= (np.abs(X - bx) <= hu) & (np.abs(Y - by) <= hv)
        if record:
            self.fg_frac.append(float(fg.mean()))
        bg = torch.from_numpy(~fg).to(device, non_blocking=True)
        return bg, n_boxes, fg

    # ---- swap source selection --------------------------------------------
    def pick_src(self):
        import torch
        elig = [(i, a) for i, a in self.pool if self.fidx - i >= self.min_gap]
        if not elig:
            if self.pool:
                # early frames: fall back to the OLDEST available frame
                # (maximizes distance instead of taking a near-duplicate)
                elig = self.pool[:1]
                self.swap_fallback += 1
            else:
                self.swap_skipped += 1
                return None
        i, arr = elig[self.rs.randint(len(elig))]
        self.swap_gaps.append(self.fidx - i)
        return torch.from_numpy(arr).to('cuda', non_blocking=True)

    # ---- head-input wrapper -----------------------------------------------
    def init_mapping(self, head, model):
        """Head-input (H, W) from model attrs; verified on first forward."""
        H, W = int(model.bev_w_), int(model.bev_h_)
        self.build_mapping(head, H, W)

    def wrap_head(self, head, model):
        import torch
        orig_forward = head.forward

        def hooked(feats, *args, **kwargs):
            t = feats[0]
            if self.hw is None:
                B, C, H, W = t.shape
                assert (H, W) == (model.bev_w_, model.bev_h_), \
                    ('unexpected head-input shape', t.shape, model.bev_w_, model.bev_h_)
                self.build_mapping(head, H, W)
            else:
                assert t.shape[2:] == self.hw, \
                    ('head-input shape changed', tuple(t.shape), self.hw)
            B = t.shape[0]
            # clone once; only row s of the clone is ever modified, the
            # original tensor (possibly referenced elsewhere) stays untouched
            out = t.clone() if self.mode in ('zero', 'swap', 'fgzero') else t
            for s in range(B):
                bg = self.batch_bg[s]
                if self.mode == 'swap':
                    # pool capture happens BEFORE the pick: the source must
                    # always be a previously-seen clean frame, never the
                    # already-perturbed output (fix of the 2026-12-12 deadlock
                    # where pool stayed empty and every frame was skipped)
                    self.pool.append((self.fidx, t[s].detach().cpu().numpy()))
                    if len(self.pool) > self.pool_size:
                        self.pool.pop(0)
                    src = self.pick_src()
                    if src is not None:
                        out[s] = torch.where(bg.unsqueeze(0), src, t[s])
                elif self.mode == 'zero':
                    out[s] = t[s].masked_fill(bg.unsqueeze(0), 0.0)
                elif self.mode == 'fgzero':
                    out[s] = t[s].masked_fill((~bg).unsqueeze(0), 0.0)
                self.fidx += 1
            return orig_forward([out], *args, **kwargs)

        head.forward = hooked
        return orig_forward


def main():
    ns = parse_args()
    global CONFIG, CKPT
    CONFIG, CKPT = ns.config, ns.ckpt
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

    cfg = Config.fromfile(CONFIG)
    project = os.path.basename(CONFIG).split('.')[0]
    figures = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           'figures_bgp_' + ns.out_prefix)
    cfg.model.update(meta_info=dict(figures_path=figures, project_name=project))
    cfg.model.train_cfg = None
    cfg.model.pretrained = None
    cfg.data.test.test_mode = True
    cfg.data.test.ann_file = ANN[ns.split]
    # parity with test_vod.py runs at samples_per_gpu=2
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
        loader_src = Subset(dataset, range(lo, hi))   # tail shard; absolute idx = lo + i
    else:
        loader_src = dataset
    loader = build_dataloader(loader_src, samples_per_gpu=2, workers_per_gpu=4,
                              dist=False, shuffle=False)

    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    load_checkpoint(model, CKPT, map_location='cpu')
    model.CLASSES = dataset.CLASSES
    head = model.pts_bbox_head

    pert = BackgroundPerturber(ns.mode, ns.margin, ns.pool_size, ns.min_gap,
                               dataset)
    if ns.mode != 'none':
        pert.wrap_head(head, model)
    pert.init_mapping(head, model)
    print('[mapping] head-input (H, W) =', pert.hw,
          'x-grid', (round(float(pert.xs[0]), 2), round(float(pert.xs[-1]), 2)),
          'y-grid', (round(float(pert.ys[0]), 2), round(float(pert.ys[-1]), 2)),
          flush=True)

    model = MMDataParallel(model, device_ids=[0])
    model.eval()

    results = []
    n_done = 0
    n_gt_frames = 0
    n_boxes_seen = 0
    val_idx = None
    for data in loader:
        if n_done >= n_frames:
            break
        im = data['img_metas']
        if im.__class__.__name__ == 'DataContainer':
            metas = im.data[0]
        else:
            metas = im[0].data[0]
        B = len(metas)
        bgs = []
        for s in range(B):
            idx = lo + n_done + s   # absolute dataset index
            bg, n_box, fg = pert.build_bg(idx, 'cuda')
            bgs.append(bg)
            n_boxes_seen += n_box
            n_gt_frames += int(n_box > 0)
        pert.batch_bg = bgs
        with torch.no_grad():
            result = model(return_loss=False, rescale=True, **data)
        results.extend(result)
        n_done += B
        if n_done % 200 < B or n_done == n_frames:
            el = time.monotonic() - t0
            print(f'[infer] {n_done}/{n_frames} frames '
                  f'({el:.0f}s, {n_done / max(el, 1e-9):.2f} f/s)', flush=True)
        if pert.hw is not None and val_idx is None:
            # unit-level coordinate-mapping validation on 3 random frames
            val_idx = [int(i) for i in pert.rs.choice(len(dataset), 3, replace=False)]
    results = results[:n_frames]
    # unit-level mapping validation (after mapping is built)
    mapping_val = []
    if val_idx:
        cell_area = float((pert.xs[1] - pert.xs[0]) * (pert.ys[1] - pert.ys[0]))
        for idx in val_idx:
            bg, n_box, fg = pert.build_bg(idx, 'cpu', record=False)
            ann = dataset.get_ann_info(idx)
            GL = np.asarray(ann['gt_labels_3d']).astype(np.int64)
            keep = (GL >= 0) & (GL < 4)
            rows = []
            if keep.any():
                G = ann['gt_bboxes_3d']
                corners = G.corners[keep].numpy()
                yaw = G.tensor[keep, 6].numpy().astype(np.float64)
                for j in range(len(corners)):
                    px, py = corners[j, :, 0], corners[j, :, 1]
                    bx, by = float(px.mean()), float(py.mean())
                    c, s = float(np.cos(yaw[j])), float(np.sin(yaw[j]))
                    hu = float(np.max(np.abs((px - bx) * c + (py - by) * s)))
                    hv = float(np.max(np.abs(-(px - bx) * s + (py - by) * c)))
                    exp_cells = (2 * hu + 2 * ns.margin) * (2 * hv + 2 * ns.margin) / cell_area
                    in_grid = bool(pert.xs[0] <= bx <= pert.xs[-1]
                                   and pert.ys[0] <= by <= pert.ys[-1])
                    rows.append(dict(
                        center=[round(bx, 2), round(by, 2)], yaw=round(float(yaw[j]), 3),
                        half_extents=[round(hu, 2), round(hv, 2)],
                        center_in_grid=in_grid,
                        fg_cells=int(fg.sum()), expected_cells_from_box_area=round(exp_cells, 1)))
            mapping_val.append(dict(frame=idx, n_gt_boxes=n_box, boxes=rows,
                                    fg_frac=round(float(fg.mean()), 5)))
        print('[mapping-validation]', json.dumps(mapping_val), flush=True)

    # ---- save results + official eval --------------------------------------
    res_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            ns.out_prefix + '_res.pkl')
    with open(res_path, 'wb') as fh:
        pickle.dump(results, fh)
    print(f'[pkl] wrote {res_path} ({len(results)} frames)', flush=True)

    eval_kwargs = cfg.get('evaluation', {}).copy()
    for key in ('interval', 'tmpdir', 'start', 'gpu_collect', 'save_best', 'rule'):
        eval_kwargs.pop(key, None)
    eval_kwargs['metric'] = 'bbox'
    if ns.no_eval:
        metrics = {k: None for k in ('Overall_3D_moderate',)}
        print('[metrics] skipped (--no-eval shard run)', flush=True)
        ap_dict = {}
    else:
        full_infos = dataset.data_infos
        if len(results) != len(full_infos):
            assert len(results) < len(full_infos), (len(results), len(full_infos))
            dataset.data_infos = full_infos[:len(results)]   # smoke: eval on the slice
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            ap_dict = dataset.evaluate(results, **eval_kwargs)
        dataset.data_infos = full_infos
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               'eval_stdout_' + ns.out_prefix + '.txt'), 'w') as fh:
            fh.write(buf.getvalue())
    metrics = {k: ap_dict.get(K + k, ap_dict.get(k)) for k in
               ('Overall_3D_moderate', 'Pedestrian_3D_moderate_strict',
                'Pedestrian_3D_moderate_loose', 'Cyclist_3D_moderate_strict',
                'Cyclist_3D_moderate_loose', 'Car_3D_moderate_strict',
                'Car_3D_moderate_loose', 'Truck_3D_moderate_strict',
                'Truck_3D_moderate_loose')}
    print('[metrics]', json.dumps(metrics), flush=True)
    print('[ap-keys-sample]', list(ap_dict.keys())[:2],
          'n_keys', len(ap_dict), flush=True)
    assert ns.no_eval or metrics['Overall_3D_moderate'] is not None, \
        ('eval produced no Overall_3D_moderate', list(ap_dict.keys())[:10])

    fg = np.array(pert.fg_frac) if pert.fg_frac else np.zeros(1)
    meta = dict(
        prefix=ns.out_prefix, split=ns.split, mode=ns.mode,
        margin_m=ns.margin, frames=len(results),
        frame_start=lo, frame_end=hi,
        frame_index_note='results[i] corresponds to absolute dataset index frame_start+i' if lo else 'full run, results[i] = dataset index i',
        ckpt=CKPT,
        config=CONFIG, ann_file=ANN[ns.split],
        probe_script=os.path.abspath(__file__),
        cuda_visible_devices=cvd, omp_num_threads=os.environ['OMP_NUM_THREADS'],
        elapsed_s=round(time.monotonic() - t0, 1),
        head_input_hw=list(pert.hw) if pert.hw else None,
        grid_x=(float(pert.xs[0]), float(pert.xs[-1]), float(pert.xs[1] - pert.xs[0])) if pert.xs is not None else None,
        grid_y=(float(pert.ys[0]), float(pert.ys[-1]), float(pert.ys[1] - pert.ys[0])) if pert.ys is not None else None,
        fg_frac=dict(mean=round(float(fg.mean()), 5), min=round(float(fg.min()), 5),
                     max=round(float(fg.max()), 5), p95=round(float(np.percentile(fg, 95)), 5)),
        n_frames_with_gt=n_gt_frames, n_gt_boxes_total=n_boxes_seen,
        swap=dict(pool_size=ns.pool_size, min_gap=ns.min_gap,
                  mean_gap=round(float(np.mean(pert.swap_gaps)), 1) if pert.swap_gaps else None,
                  min_gap_used=int(np.min(pert.swap_gaps)) if pert.swap_gaps else None,
                  fallback_recent=int(pert.swap_fallback), skipped=int(pert.swap_skipped)) if ns.mode == 'swap' else None,
        mapping_validation=mapping_val,
        metrics=metrics,
        metrics_all={k: ap_dict.get(k) for k in ap_dict
                     if 'moderate' in k})
    meta_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             ns.out_prefix + '_meta.json')
    with open(meta_path, 'w') as fh:
        json.dump(meta, fh, indent=2)
    print('[done]', meta_path, f'{time.monotonic() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
