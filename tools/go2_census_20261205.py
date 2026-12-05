"""GO-2 probe step 2: cross-frame pairing + label census (CPU, 2026-12-05).

Pairs adjacent val frames (image_idx diff == 1, the dataset sampling step;
2029 expected pairs out of 2040 frames, 11 scene boundaries excluded),
matches t-1 GTs to t GTs with the future_write rules (same-class, BEV
centre distance <= 2 m, deterministic greedy one-to-one, ties by
source/target index; me_rssm/future_write.py), and assigns the GO-2 label:

  label = achieved max-IoU of the matched t-frame GT (vs the deployment
  pre-topK/NMS candidate set, from go2_dump_gtquality) >= class strict
  threshold (Ped/Cyc 0.5, Car/Truck 0.7).

Census per class: n pairs, positive rate, ambiguity band |IoU-tau|<0.1
share (gate < 40%), shortcut correlations of the label with range and
displacement (gate |r| < 0.1), positive/negative counts (class-balance
feasibility; sparse negatives exposed per the n3 lesson).

Outputs docs/evidence/go2_probe_20261205/census_<tag>.json and
labels_<tag>.npz (pair indices for the learnability step).
"""
import argparse
import json
import os

import numpy as np

CLASS_NAMES = ['Pedestrian', 'Cyclist', 'Car', 'Truck']
CLASS_TAU = [0.5, 0.5, 0.7, 0.7]
MATCH_DIST = 2.0
AMBIG_BAND = 0.1


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--dump', required=True, help='go2_gtquality dump dir')
    p.add_argument('--tag', required=True, help='model tag e.g. fwv1_ep14')
    p.add_argument('--out-dir', required=True)
    p.add_argument('--allow-short', action='store_true',
                   help='skip the 2029-pair assertion (smoke tests only)')
    return p.parse_args()


def pearson(x, y):
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    if len(x) < 3 or x.std() < 1e-12 or y.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def spearman(x, y):
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)

    def rank(a):
        order = np.argsort(a, kind='mergesort')
        r = np.empty(len(a))
        sa = a[order]
        i = 0
        r[order] = np.arange(len(a), dtype=np.float64)
        while i < len(a):
            j = i
            while j + 1 < len(a) and sa[j + 1] == sa[i]:
                j += 1
            if j > i:
                r[order[i:j + 1]] = (i + j) / 2.0
            i = j + 1
        return r

    return pearson(rank(x), rank(y))


def greedy_match(src, dst, src_cls, dst_cls, match_dist=MATCH_DIST):
    """future_write rules: same-class, centre dist <= match_dist, greedy
    one-to-one nearest-first, ties by (src_idx, dst_idx)."""
    if len(src) == 0 or len(dst) == 0:
        return []
    d = np.sqrt(((src[:, None, :2] - dst[None, :, :2]) ** 2).sum(-1))
    cand = np.nonzero((d <= match_dist) &
                      (src_cls[:, None] == dst_cls[None, :]))
    pairs = sorted(zip(cand[0].tolist(), cand[1].tolist()),
                   key=lambda p: (float(d[p[0], p[1]]), p[0], p[1]))
    used_s, used_d, matched = set(), set(), []
    for i, j in pairs:
        if i in used_s or j in used_d:
            continue
        used_s.add(i)
        used_d.add(j)
        matched.append((i, j, float(d[i, j])))
    return matched


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    fdir = os.path.join(args.dump, 'frames')
    frames = sorted(f for f in os.listdir(fdir) if f.endswith('.npz'))
    n_frames = len(frames)
    image_idx = np.empty(n_frames, np.int64)
    per_frame = []
    for k, fn in enumerate(frames):
        z = np.load(os.path.join(fdir, fn))
        image_idx[k] = int(z['image_idx'])
        per_frame.append(dict(
            gt_box=z['gt_box'].astype(np.float64),
            gt_cls=z['gt_cls'].astype(np.int64),
            iou=z['gt_iou_max'].astype(np.float64),
            radar=z['gt_radar_cnt'].astype(np.int64)))

    # ---- adjacent-frame pairs (sampling step 1 in image_idx) ----------
    pair_frames = []
    for k in range(1, n_frames):
        if image_idx[k] - image_idx[k - 1] == 1:
            pair_frames.append((k - 1, k))
    if args.allow_short:
        print(f'[warn] short run: {len(pair_frames)} pairs (assert '
              f'skipped)')
    else:
        assert len(pair_frames) == 2029, \
            f'expected 2029 diff-1 pairs, got {len(pair_frames)}'

    # ---- match + label -------------------------------------------------
    rows = dict(src_frame=[], src_gt=[], dst_frame=[], dst_gt=[],
                cls=[], iou_t=[], dist=[], radar_s=[], radar_t=[],
                range_s=[], disp=[])
    n_unmatched_gt = 0
    n_total_gt = 0
    for (a, b) in pair_frames:
        sa, sb = per_frame[a], per_frame[b]
        n_total_gt += len(sa['gt_cls'])
        matched = greedy_match(sa['gt_box'], sb['gt_box'],
                               sa['gt_cls'], sb['gt_cls'])
        matched_src = {i for i, _, _ in matched}
        n_unmatched_gt += len(sa['gt_cls']) - len(matched_src)
        for i, j, dd in matched:
            c = int(sa['gt_cls'][i])
            rows['src_frame'].append(a)
            rows['src_gt'].append(i)
            rows['dst_frame'].append(b)
            rows['dst_gt'].append(j)
            rows['cls'].append(c)
            rows['iou_t'].append(float(sb['iou'][j]))
            rows['dist'].append(dd)
            rows['radar_s'].append(int(sa['radar'][i]))
            rows['radar_t'].append(int(sb['radar'][j]))
            rows['range_s'].append(float(np.linalg.norm(
                sa['gt_box'][i, :2])))
            rows['disp'].append(float(np.linalg.norm(
                sb['gt_box'][j, :2] - sa['gt_box'][i, :2])))

    cls = np.array(rows['cls'], np.int64)
    iou_t = np.array(rows['iou_t'], np.float64)
    label = np.array([iou_t[k] >= CLASS_TAU[c]
                      for k, c in enumerate(cls)], np.float64)
    range_s = np.array(rows['range_s'])
    disp = np.array(rows['disp'])

    # ---- census ---------------------------------------------------------
    census = dict(tag=args.tag, dump=args.dump, n_frames=n_frames,
                  n_pairs=len(pair_frames), n_total_src_gt=n_total_gt,
                  n_unmatched_src_gt=n_unmatched_gt,
                  match_rate=1.0 - n_unmatched_gt / max(1, n_total_gt),
                  n_edges=len(cls), thresholds=CLASS_TAU,
                  class_names=CLASS_NAMES, per_class={})
    for c, name in enumerate(CLASS_NAMES):
        m = cls == c
        n = int(m.sum())
        if n == 0:
            census['per_class'][name] = dict(n=0)
            continue
        iou_c, lab_c = iou_t[m], label[m]
        tau = CLASS_TAU[c]
        amb = float((np.abs(iou_c - tau) < AMBIG_BAND).mean())
        pr = pearson(range_s[m], lab_c)
        pr_d = pearson(disp[m], lab_c)
        census['per_class'][name] = dict(
            n=n, n_pos=int(lab_c.sum()), n_neg=int((lab_c == 0).sum()),
            pos_rate=float(lab_c.mean()),
            iou_mean=float(iou_c.mean()),
            iou_median=float(np.median(iou_c)),
            tau=tau,
            ambig_band_frac=amb,
            r_label_range=pr, spearman_label_range=spearman(range_s[m],
                                                            lab_c),
            r_label_disp=pr_d, spearman_label_disp=spearman(disp[m],
                                                            lab_c),
            gate_ambig=bool(amb < 0.40),
            gate_shortcut=bool(abs(pr) < 0.1 and abs(pr_d) < 0.1),
        )
    # overall shortcut correlations
    census['overall'] = dict(
        pos_rate=float(label.mean()),
        r_label_range=pearson(range_s, label),
        r_label_disp=pearson(disp, label),
        spearman_label_range=spearman(range_s, label),
        spearman_label_disp=spearman(disp, label),
    )
    census['gates'] = dict(
        ambig_band_lt_40pct=all(
            v.get('gate_ambig', True)
            for v in census['per_class'].values()),
        shortcut_lt_0p1=all(
            v.get('gate_shortcut', True)
            for v in census['per_class'].values()),
    )

    # ---- save label cache for the learnability step --------------------
    np.savez(os.path.join(args.out_dir, f'labels_{args.tag}.npz'),
             src_frame=np.array(rows['src_frame'], np.int64),
             src_gt=np.array(rows['src_gt'], np.int64),
             dst_frame=np.array(rows['dst_frame'], np.int64),
             dst_gt=np.array(rows['dst_gt'], np.int64),
             cls=cls, iou_t=iou_t, label=label,
             range_s=range_s, disp=disp,
             radar_s=np.array(rows['radar_s'], np.int64),
             radar_t=np.array(rows['radar_t'], np.int64))
    with open(os.path.join(args.out_dir, f'census_{args.tag}.json'),
              'w') as f:
        json.dump(census, f, indent=2)
    print(json.dumps(census, indent=2))


if __name__ == '__main__':
    main()
