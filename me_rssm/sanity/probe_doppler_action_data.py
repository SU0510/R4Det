"""Probe whether velocity_bev carries usable frame-to-frame motion evidence.

This is deliberately checkpoint-free: it runs the real TJ4D val pipeline and
the parameter-free producer chain

    points -> RadarPillarFeatureNetMotion -> PointPillarsScatterMotion

then measures five things needed before a Doppler-action training gate:

  1. coverage: how many feature-grid cells carry a radar return;
  2. dynamics: how often v_std is nonzero at several thresholds;
  3. ego confound: fit v_r ~= a*x/r + b*y/r + c on raw points outside
     every GT box, then transfer that fit to the Doppler canvas.  A second
     fit on the unweighted 2x2-pooled grid is retained only as a negative
     control: zero-filled subcells dilute it and it is not the motion source;
  4. object alignment: whether GT boxes, and tracked GT displacement, line up
     with the raw-point-ego-corrected residual;
  5. ego-confounded displacement: report the same correlation after removing
     each frame pair's median GT-box displacement (a parameter-free estimate
     of the ego-induced common component).

Actual velocity_bev channel layout (not the proposal draft):

    0 vx pseudo velocity, 1 vy pseudo velocity, 2 signed v_mean,
    3 |v_mean|, 4 within-pillar v_std, 5 mean SNR, 6 normalized count.
No RCS or z channel is present.

No AP, checkpoint, loss, or training is involved. Output is JSON plus a short
stdout summary.

Example:
  CUDA_VISIBLE_DEVICES=6 python me_rssm/sanity/probe_doppler_action_data.py \
    --config me_rssm/configs/TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head_no2d_igdr_dcrssm1.py \
    --num-samples 40 \
    --output docs/evidence/doppler_action_data_probe_20261028.json
"""

import argparse
import json
import math
import os
import sys

import numpy as np
import torch

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from mmcv import Config  # noqa: E402
from mmcv.ops import Voxelization  # noqa: E402
from mmcv.utils import build_from_cfg  # noqa: E402
from mmdet3d.core.bbox import box_np_ops  # noqa: E402
from mmdet3d.datasets import build_dataset  # noqa: E402
from mmdet3d.models.builder import VOXEL_ENCODERS  # noqa: E402

import me_rssm  # noqa: E402,F401
from me_rssm.radar_motion_chain import (  # noqa: E402
    PointPillarsScatterMotion, RadarPillarFeatureNetMotion)
from tools import bev_region_utils as bru  # noqa: E402

CH = {
    'vx': 0, 'vy': 1, 'v_mean': 2, 'abs_v_mean': 3,
    'v_std': 4, 'snr': 5, 'count': 6,
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--num-samples', type=int, default=40)
    p.add_argument('--output', required=True)
    p.add_argument('--seed', type=int, default=0)
    return p.parse_args()


def build_operators(cfg):
    voxel_layer = Voxelization(**cfg.model.pts_voxel_layer)
    pfn_cfg = {k: v for k, v in cfg.model.pts_voxel_encoder.items()
               if k != 'type'}
    pfn_cfg['type'] = 'RadarPillarFeatureNetMotion'
    pfn = build_from_cfg(pfn_cfg, VOXEL_ENCODERS)
    scatter = PointPillarsScatterMotion(**{
        k: v for k, v in cfg.model.pts_middle_encoder.items() if k != 'type'})
    return voxel_layer, pfn, scatter


def motion_canvas(voxel_layer, pfn, scatter, points):
    points = torch.as_tensor(points).float()
    if points.numel() == 0:
        return None, 0
    voxels, coors, num_points = voxel_layer(points)
    coors = torch.nn.functional.pad(coors, (1, 0), value=0)
    with torch.no_grad():
        _, motion = pfn(voxels, num_points, coors)
        if motion.dim() == 1:
            motion = motion.unsqueeze(0)
        canvas = scatter._scatter_motion_batch(motion, coors, batch_size=1)
    return canvas[0], int((num_points > 0).sum().item())


def feature_grid(canvas):
    """Raw (7, 2W_y, 2H_x) canvas -> (7, H_x, W_y) numpy."""
    vel = torch.nn.functional.avg_pool2d(canvas.float()[None], 2)
    vel = vel.permute(0, 1, 3, 2)[0]
    return vel.cpu().numpy()


def robust_ego_fit(grid, pc_range, max_fit_cells=8000, seed=0):
    """Fit the stationary radial-flow surface and return residual/R^2."""
    height, width = grid.shape[-2:]
    xs, ys, _, _ = bru.cell_centers((height, width), pc_range)
    xx = xs[:, None]
    yy = ys[None, :]
    rr = np.sqrt(xx ** 2 + yy ** 2).clip(min=1e-6)
    design = np.stack([
        np.broadcast_to(xx / rr, (height, width)),
        np.broadcast_to(yy / rr, (height, width)),
        np.ones((height, width)),
    ], axis=-1)
    measured = grid[CH['count']] > 0
    n_measured = int(measured.sum())
    residual = np.full((height, width), np.nan, dtype=np.float32)
    if n_measured < 50:
        return residual, float('nan'), float('nan'), n_measured

    idx = np.flatnonzero(measured)
    if idx.size > max_fit_cells:
        rng = np.random.default_rng(seed)
        idx = rng.choice(idx, size=max_fit_cells, replace=False)
    a = design.reshape(-1, 3)[idx]
    b = grid[CH['v_mean']].reshape(-1)[idx].astype(np.float64)
    coef = np.linalg.lstsq(a, b, rcond=None)[0]
    for _ in range(3):
        resid = a @ coef - b
        med = float(np.median(resid))
        mad = float(np.median(np.abs(resid - med)))
        keep = np.abs(resid - med) <= max(0.2, 2.5 * 1.4826 * mad)
        if keep.sum() < 50:
            break
        coef = np.linalg.lstsq(a[keep], b[keep], rcond=None)[0]

    all_design = design.reshape(-1, 3)
    all_v = grid[CH['v_mean']].reshape(-1).astype(np.float64)
    all_resid = all_v - all_design @ coef
    var = float(np.var(all_v[measured.reshape(-1)]))
    r2 = (1.0 - float(np.var(
        all_resid[measured.reshape(-1)])) / var) if var > 0 else float('nan')
    flat_resid = residual.reshape(-1)
    flat_resid[measured.reshape(-1)] = all_resid[measured.reshape(-1)]
    residual = flat_resid.reshape(height, width)
    ego_speed = float(np.linalg.norm(coef[:2]))
    return residual, r2, ego_speed, n_measured


def raw_ego_fit(points, boxes, trim_sigma=3.0):
    """Fit the stationary range-rate field on raw points outside GT boxes.

    The pooled-grid fit above is intentionally reported as a negative control:
    avg-pooling four 0.16 m subcells, including empty ones, attenuates the
    motion signal before the RSSM inventory consumes it.  This raw-point fit
    is the historical, physically meaningful ego estimate used to audit the
    velocity channel itself.
    """
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[0] < 30:
        return None
    valid = np.isfinite(points[:, :3]).all(axis=1)
    valid &= np.isfinite(points[:, 3])
    if not valid.any():
        return None

    fit_source = 'all_points_fallback'
    selected = valid.copy()
    boxes = np.asarray(boxes, dtype=np.float64) if boxes is not None else None
    if boxes is not None and boxes.size:
        try:
            inside = box_np_ops.points_in_rbbox(
                points[valid, :3].astype(np.float32),
                boxes.reshape(-1, 7).astype(np.float32))
            background = ~inside.any(axis=1)
            candidate = np.zeros_like(valid, dtype=bool)
            candidate[valid] = background
            if int(candidate.sum()) >= 30:
                selected = candidate
                fit_source = 'background_outside_gt_boxes'
        except (AssertionError, ValueError, TypeError):
            # Geometry failures are a fallback, never a reason to silently
            # turn a bad frame into a positive data-quality sample.
            selected = valid

    fit_points = points[selected]
    theta = np.arctan2(fit_points[:, 1], fit_points[:, 0])
    design = np.stack(
        [np.cos(theta), np.sin(theta), np.ones(len(fit_points))], axis=1)
    values = fit_points[:, 3]
    coef = np.linalg.lstsq(design, values, rcond=None)[0]
    resid = values - design @ coef
    keep = np.abs(resid) <= trim_sigma * (resid.std() + 1e-9)
    n_inlier = int(keep.sum())
    if n_inlier >= 30:
        coef = np.linalg.lstsq(design[keep], values[keep], rcond=None)[0]
        resid = values - design @ coef
    total = values - values.mean()
    denom = float(np.sum(total ** 2))
    r2 = 1.0 - float(np.sum(resid ** 2)) / denom if denom > 1e-12 else float('nan')
    return {
        'a': float(coef[0]),
        'b': float(coef[1]),
        'c': float(coef[2]),
        'ego_speed': float(np.linalg.norm(coef[:2])),
        'r2': float(r2),
        'n_fit_points': int(len(fit_points)),
        'n_inlier': n_inlier,
        'fit_source': fit_source,
    }


def _measured_block_mean(values, occupied):
    """2x2 mean over occupied subcells only, then map (y,x)->(x,y)."""
    values = np.asarray(values, dtype=np.float32)
    occupied = np.asarray(occupied, dtype=bool)
    ny, nx = values.shape
    if ny % 2 or nx % 2:
        raise ValueError('raw Doppler canvas dimensions must be even')
    v = values.reshape(ny // 2, 2, nx // 2, 2).transpose(
        0, 2, 1, 3).reshape(ny // 2, nx // 2, 4)
    m = occupied.reshape(ny // 2, 2, nx // 2, 2).transpose(
        0, 2, 1, 3).reshape(ny // 2, nx // 2, 4)
    count = m.sum(axis=-1)
    out = (v * m).sum(axis=-1) / np.maximum(count, 1)
    out[count == 0] = 0.0
    return out.transpose(1, 0), (count > 0).transpose(1, 0)


def raw_ego_residual_grid(canvas, ego, pc_range):
    """Transfer a raw-point ego fit onto the feature-grid geometry."""
    raw = canvas.detach().cpu().float().numpy()
    ny, nx = raw.shape[-2:]
    xs, ys, _, _ = bru.cell_centers((nx, ny), pc_range)
    xx = xs[:, None]
    yy = ys[None, :]
    rr = np.sqrt(xx ** 2 + yy ** 2).clip(min=1e-6)
    predicted = (
        ego['a'] * xx / rr + ego['b'] * yy / rr + ego['c']).T
    residual = raw[CH['v_mean']] - predicted
    return _measured_block_mean(residual, raw[CH['count']] > 0)


def _frame_gt(sample, frame_idx):
    boxes = bru.unwrap(sample.get('gt_bboxes_3d'))
    labels = bru.unwrap(sample.get('gt_labels_3d'))
    if boxes is None or len(boxes) == 0:
        return None, None
    entry = boxes[frame_idx]
    tensor = getattr(entry, 'tensor', None)
    if tensor is None:
        return None, None
    boxes_np = (tensor.detach().cpu().double().numpy()
                if torch.is_tensor(tensor) else np.asarray(tensor, dtype=np.float64))
    if labels is None:
        return boxes_np, None
    lab = labels[frame_idx]
    lab = lab.detach().cpu().numpy() if torch.is_tensor(lab) else lab
    return boxes_np, np.asarray(lab).reshape(-1)


def match_tracks(prev_boxes, prev_labels, boxes, labels,
                 max_dist=5.0, max_size_ratio=0.35):
    """Greedy same-class nearest match; returns current/previous indices."""
    if (prev_boxes is None or boxes is None or prev_labels is None
            or labels is None or len(prev_boxes) == 0 or len(boxes) == 0):
        return []
    pairs = []
    for ci, (box, label) in enumerate(zip(boxes, labels)):
        for pi, (pbox, plabel) in enumerate(zip(prev_boxes, prev_labels)):
            if int(label) != int(plabel):
                continue
            dist = float(np.linalg.norm(box[:2] - pbox[:2]))
            if dist > max_dist:
                continue
            size_ok = True
            for k in (3, 4):
                denom = max(float(pbox[k]), 1e-3)
                if abs(float(box[k]) - float(pbox[k])) / denom > max_size_ratio:
                    size_ok = False
                    break
            if size_ok:
                pairs.append((dist, ci, pi))
    pairs.sort()
    used_c, used_p, out = set(), set(), []
    for _, ci, pi in pairs:
        if ci in used_c or pi in used_p:
            continue
        used_c.add(ci)
        used_p.add(pi)
        out.append((ci, pi))
    return out


def box_residual(box, residual, measured, pc_range):
    mask, _ = bru.rasterize_boxes(
        np.asarray(box)[None], residual.shape, pc_range, margin_cells=0.0)
    valid = mask & measured & np.isfinite(residual)
    if int(valid.sum()) < 2:
        return None, int(valid.sum())
    return float(np.mean(residual[valid])), int(valid.sum())


def corr(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 3 or len(y) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float('nan')
    return float(np.corrcoef(x, y)[0, 1])


def quantiles(values):
    if len(values) == 0:
        return None
    x = np.asarray(values, dtype=np.float64)
    return {
        'q50': float(np.quantile(x, 0.50)),
        'q90': float(np.quantile(x, 0.90)),
        'q99': float(np.quantile(x, 0.99)),
        'max': float(np.max(x)),
        'mean': float(np.mean(x)),
    }


def main():
    args = parse_args()
    np.random.seed(args.seed)
    cfg = Config.fromfile(args.config)
    cfg.data.val.pop('samples_per_gpu', None)
    cfg.data.val.pop('workers_per_gpu', None)
    dataset = build_dataset(cfg.data.val)
    voxel_layer, pfn, scatter = build_operators(cfg)
    pc_range = [float(v) for v in voxel_layer.point_cloud_range]

    n = min(args.num_samples, len(dataset))
    indices = sorted(set(np.linspace(0, len(dataset) - 1, n, dtype=int).tolist()))

    channel_samples = {k: [] for k in CH}
    measured_fracs, vstd_rates = [], []
    ego_r2s, ego_speeds = [], []
    raw_ego_r2s, raw_ego_speeds, raw_ego_sources = [], [], []
    raw_ego_fit_frames = 0
    frame_count = 0
    empty_frames = 0
    raw_canvas_shape = None
    grid_shape = None

    region_totals = {
        'fg': {'cells': 0, 'measured': 0, 'dyn02': 0, 'abs_res_sum': 0.0,
               'res_n': 0},
        'bg': {'cells': 0, 'measured': 0, 'dyn02': 0, 'abs_res_sum': 0.0,
               'res_n': 0},
    }
    class_totals = {name: {'cells': 0, 'measured': 0, 'dyn02': 0}
                    for name in bru.CLASS_NAMES}
    tracked = []

    for si, index in enumerate(indices):
        sample = dataset[index]
        points_list = bru.unwrap(sample.get('points'))
        if not isinstance(points_list, (list, tuple)):
            points_list = [points_list]
        prev_boxes, prev_labels = None, None
        for t, points in enumerate(points_list):
            canvas, n_pillars = motion_canvas(
                voxel_layer, pfn, scatter, points)
            frame_count += 1
            boxes, labels = _frame_gt(sample, t)
            if canvas is None:
                empty_frames += 1
                prev_boxes, prev_labels = boxes, labels
                continue
            raw_canvas_shape = tuple(canvas.shape)
            grid = feature_grid(canvas)
            grid_shape = tuple(grid.shape[-2:])
            count = grid[CH['count']]
            measured = count > 0
            measured_n = int(measured.sum())
            if measured_n == 0:
                empty_frames += 1
                prev_boxes, prev_labels = boxes, labels
                continue
            measured_fracs.append(measured_n / measured.size)
            for key, ci in CH.items():
                vals = grid[ci][measured]
                if vals.size > 4096:
                    vals = vals[:4096]
                channel_samples[key].extend(vals.tolist())
            vstd = grid[CH['v_std']]
            vstd_rates.append({
                'gt0': float((vstd[measured] > 1e-6).mean()),
                'gt01': float((vstd[measured] > 0.1).mean()),
                'gt02': float((vstd[measured] > 0.2).mean()),
                'gt05': float((vstd[measured] > 0.5).mean()),
            })

            pooled_residual, ego_r2, ego_speed, _ = robust_ego_fit(
                grid, pc_range, seed=args.seed + index + t)
            ego_r2s.append(ego_r2)
            ego_speeds.append(ego_speed)

            # The action path currently consumes the avg-pooled canvas.
            # Measure both it and the physically meaningful raw-point-derived
            # ego correction; the latter is the object-motion audit.
            raw_ego = raw_ego_fit(points, boxes)
            if raw_ego is not None:
                raw_residual, raw_measured = raw_ego_residual_grid(
                    canvas, raw_ego, pc_range)
                raw_ego_fit_frames += 1
                raw_ego_r2s.append(raw_ego['r2'])
                raw_ego_speeds.append(raw_ego['ego_speed'])
                raw_ego_sources.append(raw_ego['fit_source'])
                residual = raw_residual
                measured_for_residual = raw_measured
            else:
                residual = pooled_residual
                measured_for_residual = measured

            masks = bru.fg_masks(boxes, labels, grid_shape, pc_range)
            fg = masks['fg']
            for region_name, mask in (
                    ('fg', fg), ('bg', ~fg)):
                cells = int(mask.sum())
                meas = int((mask & measured).sum())
                dyn = int((mask & measured & (vstd > 0.2)).sum())
                region_totals[region_name]['cells'] += cells
                region_totals[region_name]['measured'] += meas
                region_totals[region_name]['dyn02'] += dyn
                valid_res = mask & measured_for_residual & np.isfinite(residual)
                rn = int(valid_res.sum())
                if rn:
                    region_totals[region_name]['abs_res_sum'] += float(
                        np.abs(residual[valid_res]).sum())
                    region_totals[region_name]['res_n'] += rn

            for name in bru.CLASS_NAMES:
                mask = masks.get('fg:' + name)
                if mask is None:
                    continue
                class_totals[name]['cells'] += int(mask.sum())
                class_totals[name]['measured'] += int((mask & measured).sum())
                class_totals[name]['dyn02'] += int(
                    (mask & measured & (vstd > 0.2)).sum())

            if t > 0:
                pairs = match_tracks(
                    prev_boxes, prev_labels, boxes, labels)
                frame_rows = []
                for ci, pi in pairs:
                    box, pbox = boxes[ci], prev_boxes[pi]
                    disp = box[:2] - pbox[:2]
                    dist = float(np.linalg.norm(disp))
                    if dist <= 0.05:
                        continue
                    resid_mean, n_cells = box_residual(
                        box, residual, measured_for_residual, pc_range)
                    if resid_mean is None:
                        continue
                    grid_resid_mean, _ = box_residual(
                        box, pooled_residual, measured, pc_range)
                    if grid_resid_mean is None:
                        grid_resid_mean = float('nan')
                    rho = float(np.linalg.norm(box[:2]))
                    if rho < 1e-6:
                        continue
                    disp_rad = float(np.dot(disp, box[:2] / rho))
                    frame_rows.append({
                        'class': int(labels[ci]),
                        'class_name': bru.CLASS_NAMES[int(labels[ci])],
                        'disp_x': float(disp[0]),
                        'disp_y': float(disp[1]),
                        'disp_norm': dist,
                        'disp_radial': disp_rad,
                        'resid_mean': resid_mean,
                        'gridfit_resid_mean': grid_resid_mean,
                        'n_cells': n_cells,
                        'box_xy': [float(box[0]), float(box[1])],
                    })
                if frame_rows:
                    # Median displacement over matched GT tracks is a
                    # parameter-free proxy for the ego-induced common shift;
                    # it is not a pose and remains explicitly named a proxy.
                    median_disp = np.median(
                        [[r['disp_x'], r['disp_y']] for r in frame_rows],
                        axis=0)
                    for row in frame_rows:
                        rel_disp = np.array([
                            row['disp_x'], row['disp_y']]) - median_disp
                        box_xy = np.asarray(row['box_xy'], dtype=np.float64)
                        rho = float(np.linalg.norm(box_xy))
                        row.update({
                            'frame_median_disp': median_disp.tolist(),
                            'disp_rel_norm': float(np.linalg.norm(rel_disp)),
                            'disp_rel_radial': float(np.dot(
                                rel_disp, box_xy / max(rho, 1e-6))),
                        })
                        tracked.append(row)
            prev_boxes, prev_labels = boxes, labels
        if (si + 1) % 5 == 0:
            print(f'[{si + 1}/{len(indices)}] samples, '
                  f'{frame_count} frames, {len(tracked)} moving tracks')

    vstd_summary = {}
    for key in ('gt0', 'gt01', 'gt02', 'gt05'):
        vals = [r[key] for r in vstd_rates]
        vstd_summary[key] = (
            float(np.mean(vals)) if vals else float('nan'))

    def region_summary(name):
        d = region_totals[name]
        return {
            'cells': d['cells'],
            'measured_frac_of_region': (
                d['measured'] / d['cells'] if d['cells'] else float('nan')),
            'dyn02_frac_of_measured': (
                d['dyn02'] / d['measured'] if d['measured'] else float('nan')),
            'mean_abs_residual': (
                d['abs_res_sum'] / d['res_n'] if d['res_n'] else float('nan')),
        }

    def finite_quantile(values, qs):
        values = np.asarray(values, dtype=np.float64)
        values = values[np.isfinite(values)]
        return ([float(v) for v in np.quantile(values, qs)]
                if len(values) else None)

    def summary_rows(rows):
        return {
            'n': len(rows),
            'corr_disp_radial_vs_residual': corr(
                [r['disp_radial'] for r in rows],
                [r['resid_mean'] for r in rows]),
            'corr_abs_disp_vs_abs_residual': corr(
                [r['disp_norm'] for r in rows],
                [abs(r['resid_mean']) for r in rows]),
            'sign_agreement': (
                float(np.mean([
                    np.sign(r['disp_radial']) == np.sign(r['resid_mean'])
                    for r in rows if abs(r['disp_radial']) > 1e-6]))
                if rows else float('nan')),
            'corr_disp_radial_vs_gridfit_residual': corr(
                [r['disp_radial'] for r in rows],
                [r['gridfit_resid_mean'] for r in rows]),
            'corr_abs_disp_vs_abs_gridfit_residual': corr(
                [r['disp_norm'] for r in rows],
                [abs(r['gridfit_resid_mean']) for r in rows]),
            'corr_disp_rel_radial_vs_residual': corr(
                [r['disp_rel_radial'] for r in rows],
                [r['resid_mean'] for r in rows]),
            'corr_abs_disp_rel_vs_abs_residual': corr(
                [r['disp_rel_norm'] for r in rows],
                [abs(r['resid_mean']) for r in rows]),
            'sign_agreement_rel': (
                float(np.mean([
                    np.sign(r['disp_rel_radial']) == np.sign(r['resid_mean'])
                    for r in rows if abs(r['disp_rel_radial']) > 1e-6]))
                if rows else float('nan')),
        }

    by_class = {}
    for cls, name in enumerate(bru.CLASS_NAMES):
        by_class[name] = summary_rows([
            r for r in tracked if r['class'] == cls])

    result = {
        'config': args.config,
        'num_samples_requested': args.num_samples,
        'num_samples_processed': len(indices),
        'sample_indices': indices,
        'frames': frame_count,
        'empty_frames': empty_frames,
        'raw_canvas_shape': raw_canvas_shape,
        'feature_grid_shape': grid_shape,
        'measured_cell_frac': {
            'mean': float(np.mean(measured_fracs)) if measured_fracs else None,
            'q10': float(np.quantile(measured_fracs, 0.1)) if measured_fracs else None,
            'q50': float(np.quantile(measured_fracs, 0.5)) if measured_fracs else None,
            'q90': float(np.quantile(measured_fracs, 0.9)) if measured_fracs else None,
        },
        'channel_quantiles_on_measured_cells': {
            k: quantiles(v) for k, v in channel_samples.items()},
        'v_std_positive_frac_on_measured': vstd_summary,
        'ego_flow_fit': {
            'role': 'negative_control_unweighted_avg_pooled_grid',
            'note': ('This fit runs on the exact 2x2 avg-pooled, zero-filled '
                     'canvas the action path receives; empty subcells dilute '
                     'v_mean, so this is not the ego estimate used below.'),
            'r2_q25_q50_q75': finite_quantile(
                ego_r2s, [0.25, 0.50, 0.75]),
            'solved_speed_mps_q25_q50_q75': finite_quantile(
                ego_speeds, [0.25, 0.50, 0.75]),
        },
        'raw_point_ego_fit': {
            'role': 'ego_estimate_for_residual_audit',
            'fit_population': ('raw frame points outside every GT box; '
                               'one 3-sigma trim; all-point fallback'),
            'n_frames': raw_ego_fit_frames,
            'fit_sources': {
                source: raw_ego_sources.count(source)
                for source in sorted(set(raw_ego_sources))},
            'r2_q25_q50_q75': finite_quantile(
                raw_ego_r2s, [0.25, 0.50, 0.75]),
            'solved_speed_mps_q25_q50_q75': finite_quantile(
                raw_ego_speeds, [0.25, 0.50, 0.75]),
        },
        'regions': {
            'fg': region_summary('fg'),
            'bg': region_summary('bg'),
        },
        'class_regions': class_totals,
        'tracked_moving_boxes': {
            'definition': ('same-class greedy tracks with |delta xy|>0.05; '
                           'residual is raw-point-ego-corrected Doppler'),
            **summary_rows(tracked),
            'ego_shift_proxy': ('per-frame median displacement over matched '
                                'GT tracks; relative fields subtract it'),
            'by_class': by_class,
        },
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
    print('[json]', args.output)


if __name__ == '__main__':
    main()
