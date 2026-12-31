"""C4 P0 probe: fixed-pillar radar voxelization information loss (2026-12-05).

Question answered (P0 feasibility gate for the learned-radar-sampling arm):
relative to the raw radar point distribution, how much information does the
fixed 0.16 m pillarization (official parity config: RadarPillarFeatureNet +
VoxelGenerator max_num_points=10, max_voxels=16000/40000, pc_range
[0,-39.68,-4,69.12,39.68,2], PFN max-pooling aggregation) discard?

Readings, each with its hypothesis (results in the output json):
  R1 occupancy + caps: radar echoes are sparse, so most pillars are empty;
     hypothesis: max_num_points=10 cap drops ~0 points and max_voxels never
     binds, i.e. the loss is NOT truncation but spatial aliasing.
  R2 pooling variance loss: pillars with >=2 points have intra-pillar
     feature spread; hypothesis: at 0.16 m a pillar holds 1-2 echoes so
     pooling loses little; the intra/(intra+inter) variance fraction
     quantifies the ceiling of what fine-grained sampling could recover.
  R3 sub-pillar structure near GT: fractional in-pillar offsets of echoes
     inside GT BEV boxes; hypothesis: if offsets are uniform and NOT
     enriched at the box edges, sub-pillar learned sampling has no shape
     information to exploit; edge concentration would support C4.
  R4 GT coverage: fraction of GTs with >=1 in-box echo, per class and range
     bin; hypothesis: the dominant loss is GTs with ZERO echoes (recall
     ceiling), which learned sampling cannot fix either.

Pure CPU, numpy + mmdet3d box structures (no model, no forward).
Usage:
  OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 python -I \
    tools/c4_p0_pillar_probe_20261205.py --out docs/evidence/c4_p0_probe_20261205/c4_p0_stats.json
"""
import argparse
import json
import os
import pickle
import sys
import time

for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_v, '2')

import numpy as np  # noqa: E402

T0 = time.time()


def log(msg):
    print(f'[{time.time() - T0:7.1f}s] {msg}', flush=True)


PC_RANGE = [0.0, -39.68, -4.0, 69.12, 39.68, 2.0]
VOXEL = 0.16
NX = int(round((PC_RANGE[3] - PC_RANGE[0]) / VOXEL))   # 432
NY = int(round((PC_RANGE[4] - PC_RANGE[1]) / VOXEL))  # 496
MAX_POINTS = 10
MAX_VOXELS_TRAIN = 16000
CLASSES = ('Pedestrian', 'Cyclist', 'Car', 'Truck')


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--ann-file', default='/data/TJ4D/TJ4D_infos_train.pkl')
    p.add_argument('--data-root', default='/data/TJ4D/')
    p.add_argument('--num-frames', type=int, default=300)
    p.add_argument('--out', required=True)
    return p.parse_args()


def load_gt_boxes(info):
    """Replicates TJ4DDataset.get_annotations GT conversion (camera -> lidar).

    Uses the snapshot's mmdet3d core (read-only import; the workspace main-
    repo copy lacks the Camera->LiDAR convert_to branch). No model code is
    imported, nothing cuda-related is touched.
    """
    from mmdet3d.core.bbox.structures.box_3d_mode import Box3DMode
    from mmdet3d.core.bbox.structures.cam_box3d import (
        CameraInstance3DBoxes)
    rect = info['calib']['R0_rect'].astype(np.float32)
    Trv2c = info['calib']['Tr_velo_to_cam'].astype(np.float32)
    annos = info['annos']
    sel = annos['name'] != 'DontCare'
    loc = np.asarray(annos['location'])[sel]
    dims = np.asarray(annos['dimensions'])[sel]
    rots = np.asarray(annos['rotation_y'])[sel]
    names = np.asarray(annos['name'])[sel]
    if len(loc) == 0:
        return (np.zeros((0, 7), np.float32), np.array([], np.int64),
                np.array([], np.float32))
    gt_cam = np.concatenate([loc, dims, rots[..., np.newaxis]],
                            axis=1).astype(np.float32)
    cam_boxes = CameraInstance3DBoxes(
        gt_cam, box_dim=7, origin=(0.5, 0.5, 0.5))
    # dataset passes Box3DMode.LIDAR (scalar), not the class
    lidar_boxes = cam_boxes.convert_to(
        Box3DMode.LIDAR, np.linalg.inv(rect @ Trv2c))
    labels = np.array([CLASSES.index(n) if n in CLASSES else -1
                       for n in names], np.int64)
    return lidar_boxes.tensor.numpy().astype(np.float32), labels, \
        names.astype(object)


def points_in_rotated_boxes(pts_xy, boxes):
    """pts_xy (N,2); boxes (M,7) mmdet3d lidar (x,y,z,w,l,h,yaw).
    returns (N,M) bool: point strictly inside BEV rotated box."""
    if len(pts_xy) == 0 or len(boxes) == 0:
        return np.zeros((len(pts_xy), len(boxes)), bool)
    c = boxes[:, :2][None, :, :]                  # (1,M,2)
    yaw = boxes[:, 6][None, :]
    half = boxes[:, 3:5][None, :, :] * 0.5        # (1,M,2) w/2, l/2
    d = pts_xy[:, None, :] - c                    # (N,M,2)
    cos, sin = np.cos(-yaw), np.sin(-yaw)
    # rotate point into box frame: p' = R(-yaw) @ d
    px = d[..., 0] * cos[..., 0] - d[..., 1] * sin[..., 0]
    py = d[..., 0] * sin[..., 0] + d[..., 1] * cos[..., 0]
    return (np.abs(px) < half[..., 0]) & (np.abs(py) < half[..., 1])


def main():
    args = parse_args()
    # read-only snapshot path FIRST so mmdet3d.core matches the training
    # code (Camera->LiDAR box conversion); workspace copy lacks the branch.
    # PYTHONDONTWRITEBYTECODE=1 required (asserted below).
    assert os.environ.get('PYTHONDONTWRITEBYTECODE') == '1'
    sys.path.insert(0, '/data/lurui/source/r4det_laca_sgcb_20261105')
    infos = pickle.load(open(args.ann_file, 'rb'))
    log(f'infos: {len(infos)}')
    stride = max(1, len(infos) // args.num_frames)
    idxs = list(range(0, len(infos), stride))[:args.num_frames]

    # accumulators
    pts_per_frame = []
    occupied_per_frame = []
    cap_dropped_total = 0
    pts_total = 0
    # per-pillar point counts (global, for count dist)
    pillar_counts_all = []
    # feature pools for R2
    intra_var = {k: [] for k in ('z', 'vr', 'snr')}
    inter_means = {k: [] for k in ('z', 'vr', 'snr')}
    # R3: fractional offsets of in-GT points
    frac_xy_gt = []
    dist_to_edge = []          # distance (m) of in-GT point to box BEV edge
    rim_frac_ref = []          # area fraction of a 0.08 m rim of the box
    # R4: per-GT echo counts
    gt_rows = []               # (cls, range_x, n_inbox, w, l)
    # R4b: nearest echo distance to GT centre for zero-echo GTs
    near_dist_zero_gt = []
    # R5: near/far profile
    rng_edges = np.arange(0, 70.01, 5.0)
    pts_per_bin = np.zeros(len(rng_edges) - 1, np.int64)
    pillars_per_bin = np.zeros(len(rng_edges) - 1, np.int64)

    for fi, idx in enumerate(idxs):
        info = infos[idx]
        bin_path = os.path.join(args.data_root,
                                info['point_cloud']['velodyne_path'])
        raw = np.fromfile(bin_path, dtype=np.float32).reshape(-1, 8)
        pts = raw[:, [0, 1, 2, 3, 5]]          # x,y,z,vr,snr
        inr = ((pts[:, 0] >= PC_RANGE[0]) & (pts[:, 0] < PC_RANGE[3]) &
               (pts[:, 1] >= PC_RANGE[1]) & (pts[:, 1] < PC_RANGE[4]) &
               (pts[:, 2] >= PC_RANGE[2]) & (pts[:, 2] < PC_RANGE[5]))
        pts = pts[inr]
        pts_per_frame.append(len(pts))
        pts_total += len(pts)

        ix = np.floor((pts[:, 0] - PC_RANGE[0]) / VOXEL).astype(np.int64)
        iy = np.floor((pts[:, 1] - PC_RANGE[1]) / VOXEL).astype(np.int64)
        pillar = iy * NX + ix
        uniq, counts = np.unique(pillar, return_counts=True)
        occupied_per_frame.append(len(uniq))
        pillar_counts_all.append(counts)
        # R5: density vs range (bin by point x; pillars by pillar-centre x)
        pb = np.clip(np.digitize(pts[:, 0], rng_edges) - 1, 0,
                     len(pts_per_bin) - 1)
        pts_per_bin += np.bincount(pb, minlength=len(pts_per_bin))
        pc_x = (uniq % NX + 0.5) * VOXEL + PC_RANGE[0]
        pb2 = np.clip(np.digitize(pc_x, rng_edges) - 1, 0,
                      len(pillars_per_bin) - 1)
        pillars_per_bin += np.bincount(pb2, minlength=len(pillars_per_bin))
        # cap loss: points beyond MAX_POINTS per pillar are dropped by VoxelGenerator
        cap_dropped_total += int(np.maximum(counts - MAX_POINTS, 0).sum())

        # R2 pools (this frame's pillars with >=2 points)
        for p in uniq:
            m = pillar == p
            sub = pts[m]
            if len(sub) >= 2:
                for ch, key in ((2, 'z'), (3, 'vr'), (4, 'snr')):
                    v = sub[:, ch]
                    if v.std() > 0:
                        intra_var[key].append(v.var())
                        inter_means[key].append(v.mean())
        if fi % 25 == 0:
            log(f'frame {fi + 1}/{len(idxs)} idx {idx} pts={len(pts)} '
                f'pillars={len(uniq)}')

        # GT side
        boxes, labels, names = load_gt_boxes(info)
        if len(boxes) == 0:
            continue
        inbox = points_in_rotated_boxes(pts[:, :2], boxes)  # (N, M)
        n_inbox = inbox.sum(axis=0)
        rng_x = boxes[:, 0]
        for m in range(len(boxes)):
            gt_rows.append((int(labels[m]), float(rng_x[m]), int(n_inbox[m]),
                            float(boxes[m, 3]), float(boxes[m, 4])))
        # R3: fractional offsets for in-box points
        sel_gt = inbox.any(axis=1)
        if sel_gt.any():
            sub = pts[sel_gt]
            fx = ((sub[:, 0] - PC_RANGE[0]) / VOXEL) % 1.0
            fy = ((sub[:, 1] - PC_RANGE[1]) / VOXEL) % 1.0
            frac_xy_gt.append(np.stack([fx, fy], 1))
            # distance to the BEV edge of the assigned (nearest-centre) GT
            gi = inbox[sel_gt].astype(float)
            gi = gi / np.maximum(gi.sum(1, keepdims=True), 1)
            # approximate: distance to box boundary along box frame,
            # assigned by the in-box one-hot (gi normalised, exact)
            c = boxes[:, :2]
            yaw = boxes[:, 6]
            d = sub[:, None, :2] - c[None]              # (Np, M, 2)
            cs, sn = np.cos(yaw)[None], np.sin(yaw)[None]
            px = d[..., 0] * cs + d[..., 1] * sn        # R(-yaw) row 1
            py = -d[..., 0] * sn + d[..., 1] * cs       # R(-yaw) row 2
            half = boxes[:, 3:5] * 0.5                  # (M, 2)
            de = np.stack([half[None, :, 0] - np.abs(px),
                           half[None, :, 1] - np.abs(py)], -1).min(-1)
            dist_to_edge.append((gi * de).sum(1))
            # uniform-expected rim fraction for the same boxes
            w_, l_ = boxes[:, 3], boxes[:, 4]
            rim = 1.0 - (np.maximum(w_ - 0.16, 0) *
                         np.maximum(l_ - 0.16, 0)) / (w_ * l_)
            rim_frac_ref.append((gi * rim[None]).sum(1))
        # nearest-echo distance for zero-echo GTs
        zg = n_inbox == 0
        if zg.any() and len(pts):
            d2 = ((pts[:, :2][:, None, :] - boxes[None, :, :2]) ** 2).sum(-1)
            dmin = np.sqrt(d2.min(axis=0))
            near_dist_zero_gt.extend(dmin[zg].tolist())

    # ---------------- aggregates ------------------------------------------
    counts = np.concatenate(pillar_counts_all)
    frac = np.concatenate(frac_xy_gt) if frac_xy_gt else np.zeros((0, 2))
    d_edge = np.concatenate(dist_to_edge) if dist_to_edge else np.zeros(0)
    gt_rows = np.array(gt_rows, dtype=object) if gt_rows else \
        np.zeros((0, 5), dtype=object)

    def pct(a, q):
        return float(np.percentile(a, q)) if len(a) else None

    # uniformity test for fractional offsets: variance of (fx-0.5, fy-0.5)
    # uniform on [0,1) has var 1/12 = 0.0833 per axis
    frac_report = {}
    if len(frac):
        fx, fy = frac[:, 0], frac[:, 1]
        frac_report = {
            'n_points': int(len(frac)),
            'mean_fx': float(fx.mean()), 'mean_fy': float(fy.mean()),
            'var_fx': float(fx.var()), 'var_fy': float(fy.var()),
            'uniform_ref_var': 1.0 / 12.0,
            'hist_fx': np.histogram(fx, bins=10, range=(0, 1))[0].tolist(),
            'hist_fy': np.histogram(fy, bins=10, range=(0, 1))[0].tolist(),
        }
    edge_report = {}
    if len(d_edge):
        rim_ref = np.concatenate(rim_frac_ref)
        edge_report = {
            'n_points': int(len(d_edge)),
            'mean_dist_to_edge_m': float(d_edge.mean()),
            'pct25': pct(d_edge, 25), 'pct50': pct(d_edge, 50),
            'pct75': pct(d_edge, 75),
            'frac_within_0p08_of_edge': float((d_edge < 0.08).mean()),
            'uniform_expected_rim_frac_0p08': float(rim_ref.mean()),
            'edge_enrichment_ratio':
                float((d_edge < 0.08).mean() / max(rim_ref.mean(), 1e-9)),
            'note': 'edge_enrichment_ratio > 1 means echoes concentrate at '
                    'the box rim relative to a uniform in-box distribution',
        }

    # per-GT coverage
    cov = {}
    if len(gt_rows):
        gr = np.array([[r[0], r[1], r[2], r[3], r[4]] for r in gt_rows],
                      dtype=np.float64)
        cov = {
            'n_gt': int(len(gr)),
            'frac_gt_with_echo': float((gr[:, 2] > 0).mean()),
            'mean_echo_per_gt_with_echo':
                float(gr[gr[:, 2] > 0, 2].mean()),
            'by_class': {
                CLASSES[int(c)]: {
                    'n_gt': int((gr[:, 0] == c).sum()),
                    'frac_with_echo':
                        float((gr[gr[:, 0] == c, 2] > 0).mean()),
                    'median_echo_when_present':
                        (float(np.median(gr[(gr[:, 0] == c) &
                                            (gr[:, 2] > 0), 2]))
                         if ((gr[:, 0] == c) & (gr[:, 2] > 0)).any()
                         else None),
                } for c in range(4) if (gr[:, 0] == c).any()
            },
            'by_range': {},
        }
        bins = [(0, 15), (15, 30), (30, 45), (45, 69.12)]
        for lo, hi in bins:
            m = (gr[:, 1] >= lo) & (gr[:, 1] < hi)
            if m.any():
                cov['by_range'][f'{lo}-{hi}'] = {
                    'n_gt': int(m.sum()),
                    'frac_with_echo': float((gr[m, 2] > 0).mean()),
                    'mean_echo_per_gt': float(gr[m, 2].mean()),
                }
    zdist = np.array(near_dist_zero_gt)
    zero_report = {
        'n_zero_echo_gt': int(len(zdist)),
        'median_nearest_echo_dist_m': pct(zdist, 50),
        'pct25': pct(zdist, 25), 'pct75': pct(zdist, 75),
        'frac_within_1m': float((zdist < 1.0).mean()) if len(zdist) else None,
        'frac_within_2m': float((zdist < 2.0).mean()) if len(zdist) else None,
    }

    out = {
        'meta': {
            'ann_file': args.ann_file,
            'frames_used': len(idxs),
            'stride': stride,
            'pc_range': PC_RANGE,
            'voxel_size': VOXEL,
            'grid_nx_ny': [NX, NY],
            'max_num_points': MAX_POINTS,
            'max_voxels_train': MAX_VOXELS_TRAIN,
            'note_channels': 'bin 8-dim; used cols [0,1,2,3,5] = x,y,z,vr,snr '
                             '(matches LoadPointsFromFile use_dim and '
                             'radar_local_region raw[:,2]=z,[:,3]=vr,[:,4]=snr)',
        },
        'R1_occupancy': {
            'pts_per_frame': {
                'mean': float(np.mean(pts_per_frame)),
                'pct50': pct(pts_per_frame, 50),
                'pct95': pct(pts_per_frame, 95),
            },
            'occupied_pillars_per_frame': {
                'mean': float(np.mean(occupied_per_frame)),
                'pct95': pct(occupied_per_frame, 95),
                'grid_total': NX * NY,
                'empty_frac': float(1 - np.mean(occupied_per_frame) /
                                    (NX * NY)),
                'vs_max_voxels_train_frac':
                    float(np.mean(occupied_per_frame) / MAX_VOXELS_TRAIN),
            },
            'points_per_occupied_pillar': {
                'mean': float(counts.mean()),
                'pct50': pct(counts, 50),
                'pct95': pct(counts, 95),
                'pct99': pct(counts, 99),
                'max': int(counts.max()),
                'frac_pillars_at_cap': float((counts >= MAX_POINTS).mean()),
            },
            'points_dropped_by_cap_frac':
                float(cap_dropped_total / max(pts_total, 1)),
        },
        'R2_pooling': {},
        'R3_subpillar': {'fractional_offset': frac_report,
                         'edge_distance': edge_report},
        'R4_gt_coverage': cov,
        'R4b_zero_echo_gt': zero_report,
        'R5_point_range_profile': {},
    }
    for key in ('z', 'vr', 'snr'):
        iv = np.array(intra_var[key])
        im = np.array(inter_means[key])
        if len(iv) == 0:
            continue
        inter_var = float(im.var())
        intra_mean = float(iv.mean())
        out['R2_pooling'][key] = {
            'n_pillars_ge2pts': int(len(iv)),
            'intra_pillar_var_mean': intra_mean,
            'inter_pillar_var_of_means': inter_var,
            'intra_frac': float(intra_mean / (intra_mean + inter_var))
            if (intra_mean + inter_var) > 0 else None,
        }
    # R5: point density vs range (near/far mismatch), 5 m bins on x
    out['R5_point_range_profile'] = {
        'bin_edges_x_m': rng_edges.tolist(),
        'points_total_per_bin': pts_per_bin.tolist(),
        'occupied_pillar_frames_per_bin': pillars_per_bin.tolist(),
        'points_per_occupied_pillar_by_bin': [
            round(float(p / max(o, 1)), 3)
            for p, o in zip(pts_per_bin, pillars_per_bin)],
        'note': 'pillar frames = sum over frames of occupied pillars in bin; '
                'points/pillar uses that sum',
    }

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(out, f, indent=2)
    log(f'written {args.out}')


if __name__ == '__main__':
    main()
