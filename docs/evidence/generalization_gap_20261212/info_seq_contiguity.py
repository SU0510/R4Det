#!/usr/bin/env python3
"""Frame-index contiguity of the TJ4D train/val infos (read-only, CPU only).

Background for the generalization-gap reading (training_runs_full.md §313): how
many contiguous sequences each split holds.  image_idx deltas of 1 between
consecutive entries mean the frames are adjacent; every larger delta starts a
new sequence.  No mmdet3d import, no AP evaluation -- nothing here depends on
the training_old_version switch.

usage: python -I info_seq_contiguity.py <infos_train.pkl> <infos_val.pkl>
"""
import collections
import pickle
import sys

import numpy as np


def summarize(path):
    with open(path, 'rb') as fh:
        d = pickle.load(fh)
    infos = d['infos'] if isinstance(d, dict) and 'infos' in d else d
    n = len(infos)
    idx = np.array([int(i['image']['image_idx']) for i in infos], dtype=np.int64)
    d1 = np.diff(idx)
    n_contig = int((d1 == 1).sum())
    runs, run = [], 1
    for x in d1.tolist():
        if x == 1:
            run += 1
        else:
            runs.append(run)
            run = 1
    runs.append(run)
    hist = collections.Counter(runs)
    print(f'==== {path}')
    print(f'  n_infos={n}  distinct image_idx={len(set(idx.tolist()))}  '
          f'image_idx range={int(idx.min())}..{int(idx.max())}')
    print(f'  adjacent-entry delta==1: {n_contig}/{n - 1} = {100.0 * n_contig / (n - 1):.2f}%')
    print(f'  sequences (runs of consecutive idx): {len(runs)}   longest={max(runs)} frames   '
          f'run-length histogram (len: count): {sorted(hist.items())}')
    gaps = d1[d1 > 1]
    print(f'  gaps between sequences: n={len(gaps)}  min={int(gaps.min())}  median={int(np.median(gaps))}  '
          f'max={int(gaps.max())}  (negative deltas: {int((d1 < 1).sum())})')
    return n, len(runs), n_contig


if __name__ == '__main__':
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    for p in sys.argv[1:]:
        summarize(p)
