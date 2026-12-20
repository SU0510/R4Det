#!/usr/bin/env python
"""Existence-triage probe (2026-11-27): distribution-matched B-arm negatives.

Sensitivity check (non-gating; the pre-registered B gate uses the original
bneg rows).  The pre-registered bneg sampling produced structurally empty
locations that geometry alone nearly separates (geom AUC 0.99), saturating
the arm.  Here each moving positive (frame pair t->t+1, class c, location p)
is paired with a DONOR moving positive from a different frame pair t'->t'+1
(same class): the donor's future location p' is used as a negative candidate
with features sampled from frame t.  Positives and negatives are then drawn
from the identical (moving-GT future location) distribution, so only temporal
evidence can separate them.  Rejection: p' must be >= 3.0 m from every GT
centre of frames t and t+1 (else it would not be empty); <=20 donor tries.

Output: bneg2_locations.npz with (eframe, exy, ecls) consumed by
probe_triage_dump_20261127.py --extra-neg (role=4 rows).
"""
import argparse
import os

import numpy as np

SEED = 20261128
MATCH_DIST = 2.0   # unused here (donors come pre-matched), kept for clarity
MOVE_DIST = 1.0
REJECT = 3.0
TRIES = 20


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--labels', required=True)
    p.add_argument('--out', required=True)
    return p.parse_args()


def main():
    args = parse_args()
    labels = np.load(args.labels)
    b_frame = labels['b_frame']      # feature-frame index of the pair
    b_gtidx = labels['b_gtidx']      # GT index into frame b_frame+1
    b_moving = labels['b_moving']
    gt_box = labels['gt_box'].reshape(-1, 7)
    gt_lab = labels['gt_lab']
    gt_off = labels['gt_off']

    # donor pool: (feature_frame, gt_index_into_next, xy, cls)
    donors = []
    for k in np.where(b_moving == 1)[0]:
        f = int(b_frame[k])
        j = int(b_gtidx[k])
        off = gt_off[f + 1]
        donors.append((f, j, gt_box[off + j, :2].copy(),
                       int(gt_lab[off + j])))
    donors_by_cls = {}
    for d in donors:
        donors_by_cls.setdefault(d[3], []).append(d)
    print('donor pool: %d moving positives (%s)' % (
        len(donors), {c: len(v) for c, v in sorted(donors_by_cls.items())}))

    rng = np.random.default_rng(SEED)
    eframe, exy, ecls = [], [], []
    n_fail = 0
    for f, j, p, c in donors:
        pool = donors_by_cls[c]
        ok = False
        for _ in range(TRIES):
            d = pool[rng.integers(len(pool))]
            f2 = d[0]
            if f2 == f:
                continue
            q = d[2]
            # reject if q is not empty at the feature frame pair (f, f+1)
            bad = False
            for fi in (f, f + 1):
                lo, hi = gt_off[fi], gt_off[fi + 1]
                if hi > lo and np.linalg.norm(
                        gt_box[lo:hi, :2] - q, axis=1).min() < REJECT:
                    bad = True
                    break
            if bad:
                continue
            eframe.append(f)
            exy.append(q)
            ecls.append(c)
            ok = True
            break
        if not ok:
            n_fail += 1
    eframe = np.asarray(eframe, np.int64)
    exy = np.asarray(exy, np.float32).reshape(-1, 2)
    ecls = np.asarray(ecls, np.int64)
    print('bneg2 rows: %d (donor-search failures %d)' % (len(eframe), n_fail))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez_compressed(args.out, eframe=eframe, exy=exy, ecls=ecls)
    print('saved %s' % args.out)


if __name__ == '__main__':
    main()
