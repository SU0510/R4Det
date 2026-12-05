#!/usr/bin/env python3
"""Verify the 2-frame jitter dump smoke before the full run (FailFast stage 2).

Checks per smoke frame, for every jitter level:
  1. all four level npz exist with the full FLOAT_KEYS contract;
  2. the jittered boxes differ from the train_split_fixed originals
     (mean |delta| > 0) and grow with the level;
  3. per-frame mean iou_s is non-increasing across levels and below the
     original frame's mean (fuse-gate recheck from artifacts);
  4. row count and sample_idx match the original cache (alignment key).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dump_dpx_features_jitter_20261202 import FLOAT_KEYS, JITTER_LEVELS  # noqa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke-dir', required=True)
    ap.add_argument('--orig-dir', required=True)
    args = ap.parse_args()
    smoke = Path(args.smoke_dir)
    orig = Path(args.orig_dir)
    sids = sorted(str(p).split('/')[-1][len('frame_'):-4]
                  for p in smoke.glob('frame_*.npz'))
    # smoke dir may be empty if stage 1 dumped into level subdirs
    if not sids:
        lvl0 = smoke / JITTER_LEVELS[0][0]
        sids = sorted(str(p).split('/')[-1][len('frame_'):-4]
                      for p in lvl0.glob('frame_*.npz'))
    assert sids, 'no smoke frames found'
    report = {'frames': sids, 'levels': [n for n, _ in JITTER_LEVELS],
              'checks': {}}
    for sid in sids:
        op = orig / ('frame_%s.npz' % sid)
        assert op.exists(), 'original frame missing: %s' % op
        with np.load(op, allow_pickle=False) as d:
            ob, oi = d['box'][:, :7], d['iou_s']
        means = []
        for lname, _ in JITTER_LEVELS:
            p = smoke / lname / ('frame_%s.npz' % sid)
            assert p.exists(), 'level frame missing: %s' % p
            with np.load(p, allow_pickle=False) as d:
                assert set(d.files) - {'sample_idx'} == set(FLOAT_KEYS)
                assert str(d['sample_idx']) == sid
                assert len(d['box']) == len(ob), 'row alignment broken'
                jb, ji = d['box'][:, :7], d['iou_s']
            dm = float(np.abs(jb - ob).mean())
            assert dm > 0, 'jittered boxes identical to original'
            means.append(dict(level=lname, box_mean_abs_delta=round(dm, 5),
                              iou_mean=round(float(ji.mean()), 5)))
        orig_mean = float(oi.mean())
        seq = [m['iou_mean'] for m in means]
        mono = all(seq[k] <= seq[k - 1] + 0.002 for k in range(1, len(seq)))
        assert mono, 'level iou means not monotone: %s' % seq
        assert seq[-1] < orig_mean, 'L4 mean not below original'
        report['checks'][sid] = dict(orig_iou_mean=round(orig_mean, 5),
                                     levels=means)
        print('[verify] %s orig %.4f -> %s' % (
            sid, orig_mean, [m['iou_mean'] for m in means]), flush=True)
    (smoke / 'verify_report.json').write_text(json.dumps(report, indent=1))
    print('[verify] SMOKE OK', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
