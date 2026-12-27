#!/usr/bin/env python
"""Existence-triage probe (2026-11-27): CPU label construction from val infos.

Pre-registered protocol: docs/evidence/existence_triage_probe_20261127/PROTOCOL.md

Pure-CPU, read-only w.r.t. data/model.  Cross-frame same-class greedy matching
(BEV centre distance <= 2.0 m, one-to-one) on the full val set (2040 frames):

  * A rows (persistence-existence): for frame i contiguous with i-1, every GT
    of frame i-1 becomes a candidate; label 1 = matched at frame i, 0 = gone.
    (radar=0 subsetting happens later in the readout script, using the radar
    counts stored by the dump script.)
  * B rows (anticipation): for frame i contiguous with i+1, every GT of frame
    i+1 with a matched frame-i GT and lidar-frame displacement > 1.0 m is a
    moving positive.
  * bneg rows: one deterministic empty-location negative per moving positive
    (seed 20261127): radius = positive radius + U(-1.5, 1.5), angle offset
    +-(pi/4 .. 3pi/4), rejected if within 3.0 m of any GT centre of frame i
    or i+1, <=20 tries.

Outputs labels_cache.npz consumed by probe_triage_dump_20261127.py (bneg
centres) and the readout script (labels).  Run from the source snapshot:

  PYTHONPATH=/data/lurui/source/r4det_laca_sgcb_20261105 python \
    tools/probe_triage_labels_20261127.py \
    --config configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb.py \
    --out /home/lurui/workspace/R4Det/docs/evidence/existence_triage_probe_20261127/labels_cache.npz
"""
import argparse
import os

import numpy as np
import torch

# This script is CPU-only; the local-attention op asserts cuda at import time.
# The prebuilt .so loads fine without a GPU, so stub the check for import.
if not torch.cuda.is_available():
    torch.cuda.is_available = lambda: True

from mmcv import Config
from mmdet3d.datasets import build_dataset

PC_RANGE = (0.0, -39.68, -4.0, 69.12, 39.68, 2.0)
MATCH_DIST = 2.0      # greedy same-class matching threshold (m)
MOVE_DIST = 1.0       # moving-target threshold (m)
BNEG_SEED = 20261127
BNEG_R_VAR = 1.5
BNEG_ANG_LO = np.pi / 4
BNEG_ANG_HI = 3 * np.pi / 4
BNEG_REJECT = 3.0     # min distance to any GT centre (m)
BNEG_TRIES = 20


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--out', required=True)
    return p.parse_args()


def greedy_match(boxes_a, lab_a, boxes_b, lab_b, thr=MATCH_DIST):
    """One-to-one same-class greedy matching by BEV centre distance.

    Returns match_a (index into b or -1, per a-row) and disp_a (distance or
    nan)."""
    n_a = boxes_a.shape[0]
    match_a = np.full(n_a, -1, np.int64)
    disp_a = np.full(n_a, np.nan, np.float32)
    if n_a == 0 or boxes_b.shape[0] == 0:
        return match_a, disp_a
    cand = []
    for la in np.unique(lab_a):
        ia = np.where(lab_a == la)[0]
        ib = np.where(lab_b == la)[0]
        if ia.size == 0 or ib.size == 0:
            continue
        d = np.linalg.norm(
            boxes_a[ia][:, None, :2] - boxes_b[ib][None, :, :2], axis=-1)
        for x, y in zip(*np.where(d <= thr)):
            cand.append((float(d[x, y]), int(ia[x]), int(ib[y])))
    cand.sort()
    used_a, used_b = set(), set()
    for d, x, y in cand:
        if x in used_a or y in used_b:
            continue
        used_a.add(x)
        used_b.add(y)
        match_a[x] = y
        disp_a[x] = d
    return match_a, disp_a


def sample_bneg(rng, pos_xy, gt_i_xy, gt_j_xy):
    """One deterministic empty-location negative near pos_xy's radius."""
    r = float(np.hypot(pos_xy[0], pos_xy[1]))
    theta = float(np.arctan2(pos_xy[1], pos_xy[0]))
    x_min, y_min, _, x_max, y_max, _ = PC_RANGE
    all_xy = np.concatenate([gt_i_xy, gt_j_xy], 0) \
        if gt_i_xy.size and gt_j_xy.size else (
            gt_i_xy if gt_i_xy.size else gt_j_xy)
    for _ in range(BNEG_TRIES):
        r_n = r + rng.uniform(-BNEG_R_VAR, BNEG_R_VAR)
        th_n = theta + np.sign(rng.uniform(-1, 1)) * \
            rng.uniform(BNEG_ANG_LO, BNEG_ANG_HI)
        x = np.clip(r_n * np.cos(th_n), x_min, x_max)
        y = np.clip(r_n * np.sin(th_n), y_min, y_max)
        if all_xy.size:
            dmin = np.linalg.norm(all_xy - np.array([x, y]), axis=1).min()
            if dmin < BNEG_REJECT:
                continue
        return np.array([x, y], np.float32)
    return None


def main():
    args = parse_args()
    cfg = Config.fromfile(args.config)
    dataset = build_dataset(cfg.data.test)
    infos = dataset.data_infos
    n = len(infos)
    print('val infos: %d frames' % n)

    idxs = np.array([int(info['image']['image_idx']) for info in infos])
    gts = []
    for i in range(n):
        ann = dataset.get_ann_info(i)
        gts.append((np.asarray(ann['gt_bboxes_3d'].tensor, np.float32),
                    np.asarray(ann['gt_labels_3d'], np.int64)))
    n_gt = int(sum(b.shape[0] for b, _ in gts))
    print('total GT: %d (avg %.2f/frame)' % (n_gt, n_gt / n))

    cont_prev = np.zeros(n, bool)   # frame i contiguous with i-1
    cont_next = np.zeros(n, bool)   # frame i contiguous with i+1
    cont_prev[1:] = np.diff(idxs) == 1
    cont_next[:-1] = np.diff(idxs) == 1
    print('contiguous pairs: prev %d, next %d' % (cont_prev.sum(),
                                                  cont_next.sum()))

    # ---- A rows: candidates = GT of frame i-1 evaluated at frame i ----------
    a_frame, a_gtidx, a_match, a_disp = [], [], [], []
    for i in range(n):
        if not cont_prev[i]:
            continue
        boxes_p, lab_p = gts[i - 1]
        boxes_c, lab_c = gts[i]
        m, d = greedy_match(boxes_p, lab_p, boxes_c, lab_c)
        for j in range(boxes_p.shape[0]):
            a_frame.append(i)
            a_gtidx.append(j)
            a_match.append(int(m[j] >= 0))
            a_disp.append(float(d[j]) if np.isfinite(d[j]) else -1.0)
    a_frame = np.array(a_frame, np.int64)
    a_gtidx = np.array(a_gtidx, np.int64)
    a_match = np.array(a_match, np.int64)
    a_disp = np.array(a_disp, np.float32)
    print('A candidates: %d, persistent %d (%.3f)' % (
        len(a_frame), a_match.sum(),
        a_match.mean() if len(a_match) else float('nan')))

    # ---- B rows: moving positives = GT of frame i+1 matched, disp > 1 m -----
    b_frame, b_gtidx, b_moving, b_disp = [], [], [], []
    bneg_frame, bneg_xy, bneg_src = [], [], []
    rng = np.random.default_rng(BNEG_SEED)
    n_bneg_fail = 0
    for i in range(n):
        if not cont_next[i]:
            continue
        boxes_c, lab_c = gts[i]
        boxes_n, lab_n = gts[i + 1]
        m_c, d_c = greedy_match(boxes_c, lab_c, boxes_n, lab_n)
        # invert to per-next-row view: match_n[j] = index into c or -1
        m_n = np.full(boxes_n.shape[0], -1, np.int64)
        d_n = np.full(boxes_n.shape[0], np.nan, np.float32)
        for k, j in enumerate(m_c):
            if j >= 0:
                m_n[j] = k
                d_n[j] = d_c[k]
        for j in range(boxes_n.shape[0]):
            b_frame.append(i)
            b_gtidx.append(j)
            moving = int(m_n[j] >= 0 and d_n[j] > MOVE_DIST)
            b_moving.append(moving)
            b_disp.append(float(d_n[j]) if np.isfinite(d_n[j]) else -1.0)
            if moving:
                pos = boxes_n[j, :2]
                neg = sample_bneg(rng, pos, boxes_c[:, :2], boxes_n[:, :2])
                if neg is None:
                    n_bneg_fail += 1
                    continue
                bneg_frame.append(i)
                bneg_xy.append(neg)
                bneg_src.append(j)
    b_frame = np.array(b_frame, np.int64)
    b_gtidx = np.array(b_gtidx, np.int64)
    b_moving = np.array(b_moving, np.int64)
    b_disp = np.array(b_disp, np.float32)
    bneg_frame = np.array(bneg_frame, np.int64)
    bneg_xy = np.array(bneg_xy, np.float32).reshape(-1, 2)
    bneg_src = np.array(bneg_src, np.int64)
    print('B next candidates: %d, moving positives %d; bneg sampled %d '
          '(failed %d)' % (len(b_frame), b_moving.sum(), len(bneg_frame),
                           n_bneg_fail))

    # ---- persist everything -------------------------------------------------
    out = dict(
        image_idx=idxs.astype(np.int64),
        cont_prev=cont_prev, cont_next=cont_next,
        # per-frame GT (ragged -> flattened + offsets)
        gt_box=[np.concatenate([b for b, _ in gts], 0)
                if n_gt else np.zeros((0, 7), np.float32)],
        gt_lab=np.concatenate([l for _, l in gts] if n_gt else
                              np.zeros(0, np.int64)),
        gt_off=np.cumsum([0] + [b.shape[0] for b, _ in gts]).astype(np.int64),
        # A rows
        a_frame=a_frame, a_gtidx=a_gtidx, a_match=a_match, a_disp=a_disp,
        # B rows
        b_frame=b_frame, b_gtidx=b_gtidx, b_moving=b_moving, b_disp=b_disp,
        # bneg rows
        bneg_frame=bneg_frame, bneg_xy=bneg_xy, bneg_src=bneg_src,
    )
    out['gt_box'] = out['gt_box'][0]
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez_compressed(args.out, **out)
    print('saved %s (%.2f MB)' % (
        args.out, os.path.getsize(args.out) / 1e6))

    # quick radar-free persistence priors for the protocol sanity check
    for cls, name in enumerate(['Ped', 'Cyc', 'Car', 'Truck']):
        sel = np.array([gts[f - 1][1][j] == cls
                        for f, j in zip(a_frame, a_gtidx)], bool) \
            if len(a_frame) else np.zeros(0, bool)
        if sel.sum():
            print('  A persistence prior %s: %.3f (n=%d)' % (
                name, a_match[sel].mean(), sel.sum()))


if __name__ == '__main__':
    main()
