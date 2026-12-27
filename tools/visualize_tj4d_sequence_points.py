#!/usr/bin/env python3
"""Visualize one TJ4D training window: camera frames + projected LiDAR.

The script rebuilds one *training* sample through the real pipeline of a
config (so the images/points are exactly what the network sees, including
resize/crop/flip/BDA augmentation) and renders, for every frame of the
sequence window:

    col 1  original camera image on disk
    col 2  augmented camera image with that frame's LiDAR projected on it
    col 3  smoothed density of the projected points

Projection uses ``img_aug_matrix @ lidar2img`` semantics: ``lidar2img`` maps
LiDAR -> original image pixels and ``img_aug_matrix`` is the 2-D affine
(resize/crop/flip/rotate) applied afterwards.  Only the resized picture area
is drawn; the black PIL-crop padding and points falling into it are dropped
and counted in the printed summary.

Example
-------
python tools/visualize_tj4d_sequence_points.py \
    --config configs/r4det/TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0_regression_pre_rssm_matched24e_gpu4_20261103.py \
    --index 5200 --seed 123 --out /tmp/tj4d_5200.png
"""
import argparse
import json
import math
import os
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def parse_args():
    parser = argparse.ArgumentParser(
        description='Project TJ4D training LiDAR onto the augmented camera frames.')
    parser.add_argument('--config', required=True,
                        help='mmdet3d config whose data.train pipeline is replayed')
    parser.add_argument('--index', type=int, default=5200,
                        help='dataset index of the *current* frame (default: 5200)')
    parser.add_argument('--seed', type=int, default=123,
                        help='seed set before dataset[index], controls the augmentation')
    parser.add_argument('--out', default=None,
                        help='output png (default: ./tj4d_sequence_<index>.png)')
    parser.add_argument('--save-npz', default=None,
                        help='optional path to dump images/points/matrices for reuse')
    parser.add_argument('--dpi', type=int, default=160)
    return parser.parse_args()


def as_array(value):
    """DataContainer / Tensor / ndarray -> ndarray."""
    if hasattr(value, 'data'):
        value = value.data
    if hasattr(value, 'numpy'):
        value = value.numpy()
    return np.asarray(value)


def per_frame(value, n_frames):
    """Return a list of n_frames items from stacked or per-frame containers."""
    if hasattr(value, 'data'):
        value = value.data
    if hasattr(value, 'numpy'):
        value = value.numpy()
    if isinstance(value, (list, tuple)):
        return [as_array(v) for v in value]
    # Tensor / ndarray stacked along a new leading frame dim.
    if np.ndim(value) >= 1 and len(value) == n_frames:
        return [as_array(v) for v in value]
    return [as_array(value)] * n_frames


def decode_image(img_chw, norm_cfg):
    """Normalized CHW tensor -> uint8 HWC RGB for display."""
    mean = np.asarray(norm_cfg.get('mean', [0., 0., 0.]), dtype=np.float32)
    std = np.asarray(norm_cfg.get('std', [1., 1., 1.]), dtype=np.float32)
    to_rgb = bool(norm_cfg.get('to_rgb', False))
    arr = img_chw.transpose(1, 2, 0).astype(np.float32) * std + mean
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    if not to_rgb:
        arr = arr[..., ::-1]
    return arr


def load_original(path):
    import cv2
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        return None
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def project_points(points, lidar2img, img_aug):
    xyz = points[:, :3].astype(np.float64)
    hom = np.concatenate([xyz, np.ones((len(xyz), 1))], axis=1)
    cam = hom @ np.asarray(lidar2img, dtype=np.float64).T
    depth = cam[:, 2]
    with np.errstate(divide='ignore', invalid='ignore'):
        u0 = cam[:, 0] / depth
        v0 = cam[:, 1] / depth
    aug = np.asarray(img_aug, dtype=np.float64)
    u = aug[0, 0] * u0 + aug[0, 1] * v0 + aug[0, 3]
    v = aug[1, 0] * u0 + aug[1, 1] * v0 + aug[1, 3]
    return u, v, depth


def content_quad(img_aug, ori_hw):
    """Image rectangle after resize/crop/flip/rotate, in canvas pixels.

    ``img_aug`` maps *original* pixel coordinates to the augmented canvas, so
    the quad is the transformed original image rectangle (parts of it fall
    outside the canvas and are clipped later).
    """
    aug = np.asarray(img_aug, dtype=np.float64)
    ori_h, ori_w = ori_hw[:2]
    corners = np.array([[0, 0], [ori_w, 0], [ori_w, ori_h], [0, ori_h]],
                       dtype=np.float64)
    return corners @ aug[:2, :2].T + aug[:2, 3]


def inside_quad(xy, quad):
    """Convex-quad point test (works for either winding order)."""
    inside = np.ones(len(xy), dtype=bool)
    signs = []
    for i in range(4):
        a = quad[i]
        b = quad[(i + 1) % 4]
        cross = (b[0] - a[0]) * (xy[:, 1] - a[1]) - (b[1] - a[1]) * (xy[:, 0] - a[0])
        signs.append(cross)
    signs = np.stack(signs, axis=0)
    inside &= np.all(signs >= 0, axis=0) | np.all(signs <= 0, axis=0)
    return inside


def collect_frames(data):
    metas = data['img_metas'].data if hasattr(data['img_metas'], 'data') else data['img_metas']
    if not isinstance(metas, (list, tuple)):
        metas = [metas]
    n = len(metas)
    imgs = per_frame(data['img'], n)
    pts = per_frame(data['points'], n)
    return n, metas, imgs, pts


def main():
    args = parse_args()
    cwd = Path.cwd()
    cfg_path = Path(args.config).expanduser()
    if not cfg_path.is_absolute():
        cfg_path = (cwd / cfg_path).resolve()
    out_path = Path(args.out).expanduser() if args.out else cwd / ('tj4d_sequence_%d.png' % args.index)
    if not out_path.is_absolute():
        out_path = (cwd / out_path).resolve()
    npz_path = None
    if args.save_npz:
        npz_path = Path(args.save_npz).expanduser()
        if not npz_path.is_absolute():
            npz_path = (cwd / npz_path).resolve()
    os.chdir(ROOT)

    from mmcv import Config
    from mmdet3d.datasets import build_dataset

    cfg = Config.fromfile(str(cfg_path))
    train = build_dataset(cfg.data.train)
    dataset = train.dataset if hasattr(train, 'dataset') else train

    # The dataset draws its own augmentation seed inside __getitem__; seeding
    # here makes that draw (and therefore the whole sample) reproducible.
    random.seed(args.seed)
    np.random.seed(args.seed)
    aug_seed = random.Random(args.seed).randint(0, 2 ** 32 - 1)
    data = dataset[args.index]
    if data is None:
        raise SystemExit('dataset[%d] returned None' % args.index)

    n, metas, imgs, pts = collect_frames(data)
    print('config      :', str(cfg_path))
    print('dataset idx :', args.index, ' frames:', n, ' augmentation seed:', aug_seed)

    frames = []
    for i, meta in enumerate(metas):
        valid = meta.get('is_prev_frame_valid', True)
        points = pts[i]
        u, v, depth = project_points(points, meta['lidar2img'], meta.get('img_aug_matrix', np.eye(4)))
        ori_shape = meta.get('ori_shape', imgs[i].shape[-2:])
        quad = content_quad(meta.get('img_aug_matrix', np.eye(4)), ori_shape)
        h, w = imgs[i].shape[-2:]
        quad[:, 0] = np.clip(quad[:, 0], 0, w)
        quad[:, 1] = np.clip(quad[:, 1], 0, h)
        x0 = max(0, int(math.floor(quad[:, 0].min())))
        x1 = min(w, int(math.ceil(quad[:, 0].max())))
        y0 = max(0, int(math.floor(quad[:, 1].min())))
        y1 = min(h, int(math.ceil(quad[:, 1].max())))
        x1 = max(x1, x0 + 1)
        y1 = max(y1, y0 + 1)
        finite = np.isfinite(u) & np.isfinite(v) & np.isfinite(depth)
        in_fov = finite & (depth > 0.5) & inside_quad(
            np.stack([np.nan_to_num(u), np.nan_to_num(v)], axis=1), quad)
        frames.append(dict(meta=meta, img=imgs[i], points=points, u=u, v=v, depth=depth,
                           valid=valid, quad=quad, crop=(x0, y0, x1, y1), in_fov=in_fov))
        uu, vv, zz = u[in_fov], v[in_fov], depth[in_fov]
        print('  frame %d sample_idx=%s valid=%s points=%d in_fov=%d '
              'depth_med=%.1f m' % (
                  i, meta.get('sample_idx'), valid, len(points), int(in_fov.sum()),
                  float(np.median(zz)) if len(zz) else float('nan')))

    render(args, frames, aug_seed, out_path)

    meta_path = out_path.with_suffix('.json')
    summary = dict(config=str(cfg_path), dataset_index=args.index, augmentation_seed=aug_seed,
                   frames=[dict(sample_idx=int(f['meta'].get('sample_idx', -1)),
                                valid=bool(f['valid']),
                                points=int(len(f['points'])),
                                in_fov=int(f['in_fov'].sum()),
                                depth_median_m=float(np.median(f['depth'][f['in_fov']]))
                                if f['in_fov'].any() else None,
                                img_aug_matrix=np.asarray(f['meta'].get(
                                    'img_aug_matrix', np.eye(4))).round(6).tolist())
                           for f in frames])
    meta_path.write_text(json.dumps(summary, indent=2))
    print('saved       :', out_path)
    print('metadata    :', meta_path)

    if npz_path is not None:
        payload = {}
        for i, f in enumerate(frames):
            payload['img%d' % i] = f['img']
            payload['pts%d' % i] = f['points']
            payload['lidar2img%d' % i] = np.asarray(f['meta']['lidar2img'])
            payload['img_aug_matrix%d' % i] = np.asarray(f['meta'].get(
                'img_aug_matrix', np.eye(4)))
        np.savez_compressed(str(npz_path), **payload)
        print('npz         :', npz_path)


def render(args, frames, aug_seed, out_path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scipy.ndimage import gaussian_filter

    n = len(frames)
    fig = plt.figure(figsize=(16.6, 4.3 * n), dpi=args.dpi)
    gs = fig.add_gridspec(n, 3, hspace=0.24, wspace=0.06,
                          left=0.03, right=0.905, top=0.90, bottom=0.085)

    labels = ['t (current)' if i == n - 1 else 't-%d' % (n - 1 - i) for i in range(n)]

    sc = imd = None
    for r, frame in enumerate(frames):
        meta = frame['meta']
        norm = meta.get('img_norm_cfg', {})
        rgb = decode_image(frame['img'], norm)
        x0, y0, x1, y1 = frame['crop']
        crop = rgb[y0:y1, x0:x1]
        uu = frame['u'][frame['in_fov']] - x0
        vv = frame['v'][frame['in_fov']] - y0
        zz = frame['depth'][frame['in_fov']]
        h, w = crop.shape[:2]

        ax0 = fig.add_subplot(gs[r, 0])
        orig = load_original(meta.get('filename', ''))
        if orig is not None:
            ax0.imshow(orig)
            ax0.set_title('%s   sample_idx=%s   original %dx%d' % (
                labels[r], meta.get('sample_idx'), orig.shape[1], orig.shape[0]),
                fontsize=11, pad=7, loc='left')
        else:
            ax0.text(0.5, 0.5, 'original image not found', ha='center', va='center')
            ax0.set_title('%s   sample_idx=%s' % (labels[r], meta.get('sample_idx')),
                          fontsize=11, pad=7, loc='left')
        ax0.set_xticks([]); ax0.set_yticks([])

        ax1 = fig.add_subplot(gs[r, 1])
        ax1.imshow(crop, extent=(0, w, h, 0))
        sc = ax1.scatter(uu, vv, c=zz, cmap='turbo', vmin=5, vmax=70,
                         s=16, linewidths=0.25, edgecolors='white', alpha=0.85, zorder=3)
        ax1.set_xlim(0, w); ax1.set_ylim(h, 0)
        ax1.set_xticks([]); ax1.set_yticks([])
        ax1.set_title('augmented input + projected LiDAR', fontsize=11, pad=7, loc='left')
        if len(uu) == 0:
            ax1.text(0.5, 0.5, 'empty / invalid frame', transform=ax1.transAxes,
                     ha='center', va='center', fontsize=11, color='white',
                     bbox=dict(boxstyle='round,pad=0.3', fc=(0, 0, 0, 0.6), ec='none'))
        ax1.text(0.015, 0.985, 'in-FOV %d/%d   median depth %.1f m' % (
            frame['in_fov'].sum(), len(frame['points']),
            float(np.median(zz)) if len(zz) else float('nan')),
            transform=ax1.transAxes, ha='left', va='top', fontsize=8.4, color='white',
            bbox=dict(boxstyle='round,pad=0.26', fc=(0, 0, 0, 0.55), ec='none'), zorder=5)

        ax2 = fig.add_subplot(gs[r, 2])
        gray = (0.30 * crop[..., 0] + 0.59 * crop[..., 1] + 0.11 * crop[..., 2]) / 255.0
        ax2.imshow(np.dstack([gray, gray, gray]), extent=(0, w, h, 0),
                   alpha=0.55, vmin=0, vmax=1)
        bins = 4
        hist, _, _ = np.histogram2d(vv, uu, bins=[np.arange(0, h + bins, bins),
                                                  np.arange(0, w + bins, bins)])
        dens = gaussian_filter(hist, sigma=1.8)
        dens = np.log1p(dens)
        if dens.max() > 0:
            dens /= dens.max()
        imd = ax2.imshow(dens, extent=(0, w, h, 0), cmap='magma',
                         alpha=np.clip(dens ** 0.75 * 1.1, 0, 0.92),
                         interpolation='bilinear', zorder=2, vmin=0, vmax=1)
        if dens.max() > 0:
            ax2.contour(np.linspace(0, w, dens.shape[1]), np.linspace(0, h, dens.shape[0]),
                        dens, levels=[0.30, 0.55, 0.80],
                        colors=['#8CFF00', '#FFE600', '#FF3B30'],
                        linewidths=0.9, alpha=0.95, zorder=3)
        ax2.set_xlim(0, w); ax2.set_ylim(h, 0)
        ax2.set_xticks([]); ax2.set_yticks([])
        ax2.set_title('projected-point density (log, smoothed)', fontsize=11, pad=7, loc='left')

        for ax in (ax0, ax1, ax2):
            for spine in ax.spines.values():
                spine.set_color('#666666')
                spine.set_linewidth(1.0)

    cax = fig.add_axes([0.918, 0.32, 0.014, 0.44])
    cb = fig.colorbar(sc, cax=cax)
    cb.set_label('point depth along camera z (m)', fontsize=10)
    cax2 = fig.add_axes([0.660, 0.055, 0.240, 0.010])
    cb2 = fig.colorbar(imd, cax=cax2, orientation='horizontal')
    cb2.set_label('normalized log density (0 = empty, 1 = peak)', fontsize=9)

    suptitle = 'TJ4D training window idx=%d  |  sample_idx %s  |  original vs augmented camera with projected LiDAR'
    fig.suptitle(suptitle % (args.index,
                             ' -> '.join(str(f['meta'].get('sample_idx')) for f in frames)),
                 fontsize=13.4, y=0.965)
    fig.text(0.012, 0.016,
             'Column 1: original camera frame on disk. Column 2: the actual augmented training image '
             '(resize/crop/flip/rotate from the config pipeline) with that frame\'s LiDAR projected through '
             'the augmented intrinsics. Column 3: smoothed density of the same points. Black PIL-crop '
             'padding is omitted; points outside the resized picture are dropped. augmentation seed=%d.'
             % aug_seed,
             fontsize=8.3, color='#444444')

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches='tight', facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    main()
