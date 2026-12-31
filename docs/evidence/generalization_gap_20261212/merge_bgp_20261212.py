#!/usr/bin/env python3
"""Merge shard result pkls by absolute frame index and evaluate ONCE.

usage: python merge_bgp_20261212.py --config <cfg> --ann <train infos> \
    --part pkl:start:end [--part ...] --out-prefix bgp_train2b_merged

Each part's results[i] corresponds to absolute dataset index start+i.  The
merged list is asserted to be contiguous and to cover exactly the full split
before a single official CUDA-kernel evaluate.
"""
import os
os.environ['OMP_NUM_THREADS'] = '4'
import argparse
import contextlib
import io
import json
import pickle

import training_old_version  # noqa: E402
training_old_version.use_old_version()
assert training_old_version.get_old_version() is True

K = 'pts_bbox/KITTI/'
KEYS = ('Overall_3D_moderate', 'Pedestrian_3D_moderate_strict',
        'Pedestrian_3D_moderate_loose', 'Cyclist_3D_moderate_strict',
        'Cyclist_3D_moderate_loose', 'Car_3D_moderate_strict',
        'Car_3D_moderate_loose', 'Truck_3D_moderate_strict',
        'Truck_3D_moderate_loose')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--ann', required=True)
    ap.add_argument('--part', action='append', required=True,
                    help='pkl:start:end (end exclusive)')
    ap.add_argument('--n-total', type=int, required=True)
    ap.add_argument('--out-prefix', required=True)
    ns = ap.parse_args()
    cvd = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    assert cvd.startswith('GPU-') and ',' not in cvd

    parts = []
    for spec in ns.part:
        pkl, s, e = spec.rsplit(':', 2)
        parts.append((pkl, int(s), int(e)))
    parts.sort(key=lambda t: t[1])
    # contiguity + coverage
    assert parts[0][1] == 0, ('first part must start at 0', parts[0])
    for (p1, s1, e1), (p2, s2, e2) in zip(parts, parts[1:]):
        assert e1 == s2, ('gap/overlap between parts', p1, p2, e1, s2)
    assert parts[-1][2] == ns.n_total, ('last part must end at n_total', parts[-1])

    merged = []
    for pkl, s, e in parts:
        with open(pkl, 'rb') as fh:
            seg = pickle.load(fh)
        assert isinstance(seg, list), (pkl, type(seg))
        if len(seg) == e - s:
            pass                      # shard file exactly covering its spec
        elif len(seg) == ns.n_total:
            seg = seg[s:e]            # full-run file: slice by absolute index
        else:
            # shard file that ran past its cut, or a full-run file
            meta_path = pkl.replace('_res.pkl', '_meta.json')
            if os.path.exists(meta_path):
                with open(meta_path) as fh:
                    meta = json.load(fh)
                fs, fe = meta.get('frame_start'), meta.get('frame_end')
                assert fs == s and fe is not None and fe >= e, \
                    ('shard span mismatch', pkl, fs, fe, s, e)
                assert len(seg) == fe - fs, (pkl, len(seg), fs, fe)
                seg = seg[:e - s]     # ignore frames beyond the cut
            else:
                raise AssertionError(('shard length mismatch', pkl, len(seg), e - s, ns.n_total))
        for i, r in enumerate(seg):
            assert isinstance(r, dict) and 'pts_bbox' in r, (pkl, i, type(r))
        merged.extend(seg)
        print(f'[merge] {pkl} [{s},{e}) -> {len(seg)} frames', flush=True)
    assert len(merged) == ns.n_total, (len(merged), ns.n_total)

    out_dir = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(out_dir, ns.out_prefix + '_res.pkl'), 'wb') as fh:
        pickle.dump(merged, fh)
    print(f'[pkl] wrote merged {len(merged)} frames', flush=True)

    from mmcv import Config
    from mmdet3d.datasets import build_dataset
    cfg = Config.fromfile(ns.config)
    cfg.data.test.test_mode = True
    cfg.data.test.ann_file = ns.ann
    dataset = build_dataset(cfg.data.test)
    assert len(dataset) == ns.n_total, (len(dataset), ns.n_total)
    eval_kwargs = {'metric': 'bbox'}
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ap_dict = dataset.evaluate(merged, **eval_kwargs)
    with open(os.path.join(out_dir, 'eval_stdout_' + ns.out_prefix + '.txt'), 'w') as fh:
        fh.write(buf.getvalue())
    metrics = {k: ap_dict.get(K + k, ap_dict.get(k)) for k in KEYS}
    print('[metrics]', json.dumps(metrics), flush=True)
    assert metrics['Overall_3D_moderate'] is not None
    meta = dict(prefix=ns.out_prefix, parts=ns.part, n_total=ns.n_total,
                merge_rule='contiguous concat by absolute frame index, single official CUDA-kernel evaluate',
                metrics=metrics)
    with open(os.path.join(out_dir, ns.out_prefix + '_meta.json'), 'w') as fh:
        json.dump(meta, fh, indent=2)
    print('[done]', flush=True)


if __name__ == '__main__':
    main()
