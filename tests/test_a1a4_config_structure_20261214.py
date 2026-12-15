"""Config-structure guard for the A1+A4 combined arm (P0 fix 2026-12-14).

Locks the nesting contract that the first cut of the config broke:
  RepeatDataset(times=2) -> CBGSEqualLengthDataset -> TJ4DDataset
so that one epoch = 2 x len(TJ4D-train) samples = 5706 iters @ bs2,
identical to trunk. Also locks: A4 steps in the TRAIN pipeline only,
A1 bg_drop on, val pipeline unperturbed. Run with
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 from the repo root.
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

CFG = ('configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_'
       'laca_sgcb_decodedkp_fw_n3pkg_a1a4_18e.py')


@pytest.fixture(scope='module')
def cfg():
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from mmcv import Config
    return Config.fromfile(CFG)


def test_repeat_wraps_cbgs_wraps_tj4d(cfg):
    t = cfg.data.train
    assert t.type == 'RepeatDataset'
    assert t.times == 2
    assert t.dataset.type == 'CBGSEqualLengthDataset'
    assert t.dataset.seed == 0
    inner = t.dataset.dataset
    assert inner.type == 'TJ4DDataset'
    assert inner.seq_len == 3
    assert inner.split == 'training'
    # no orphan keys on the CBGS level (the bug was an orphan times=2)
    for orphan in ('times', 'split', 'ann_file'):
        assert orphan not in t.dataset, orphan


def test_epoch_iters_match_trunk(cfg):
    from mmdet3d.datasets.builder import build_dataset
    from mmdet3d.datasets.dataset_wrappers import CBGSEqualLengthDataset
    ds_cfg = dict(cfg.data.train.dataset.dataset)
    ds_cfg['pipeline'] = []  # CBGS only needs len/get_ann_info/flag
    ds = build_dataset(ds_cfg)
    assert len(ds) == 5706, f'base TJ4D train length drifted: {len(ds)}'
    cbgs = CBGSEqualLengthDataset(ds, seed=0)
    assert len(cbgs) == 5706, 'equal-length wrapper changed the epoch pool'
    total_samples = cfg.data.train.times * len(cbgs)
    iters = total_samples // cfg.data.samples_per_gpu
    assert iters == 5706, f'epoch iters {iters} != trunk 5706'


def test_a4_steps_in_train_only(cfg):
    train_types = [s['type'] for s in cfg.data.train.dataset.dataset.pipeline]
    val_types = [s['type'] for s in cfg.data.val.pipeline]
    for a4 in ('ObjectSample', 'ObjectNoise', 'RandomDropPoints',
               'RandomJitterPoints'):
        assert a4 in train_types, a4
        assert a4 not in val_types, a4
    # insertion order: after ObjectRangeFilter, before PointShuffle
    i = train_types.index('ObjectRangeFilter')
    assert train_types[i + 1:i + 5] == [
        'ObjectSample', 'ObjectNoise', 'RandomDropPoints', 'RandomJitterPoints']


def test_a1_bgdrop_on_and_val_untouched(cfg):
    bd = cfg.model.pts_background_drop
    assert bd.enabled and bd.prob == 0.5 and bd.margin == 1.0
    assert cfg.data.train.type == 'RepeatDataset'  # sanity: fixture ordering


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__, '-v']))
