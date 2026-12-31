"""Unit tests for CBGSEqualLengthDataset (aug prereg R2, 2026-12-14).

Key invariant (prereg R1 §103 / R2): resampling must be length-preserving —
each epoch keeps the original iteration count; rare-class frames are
oversampled at the cost of dropping Car-only frames. Run with
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1.
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mmdet3d.datasets.dataset_wrappers import CBGSEqualLengthDataset  # noqa: E402


class FakeDataset(object):
    CLASSES = ['Car', 'Pedestrian', 'Cyclist', 'Truck']

    def __init__(self, scene_classes):
        # scene_classes[i]: class names present in scene i
        self.scene_classes = scene_classes
        self.flag = np.zeros(len(scene_classes), dtype=np.uint8)

    def __len__(self):
        return len(self.scene_classes)

    def get_ann_info(self, idx):
        names = self.scene_classes[idx]
        if isinstance(names, str):
            names = [names]
        return {'gt_names': list(names)}


def build_wrapper(scene_classes, seed=0):
    ds = FakeDataset(scene_classes)
    return CBGSEqualLengthDataset(ds, seed=seed)


def test_length_preserved():
    # 100 Car-only scenes, 10 Truck scenes, 5 with both
    scenes = (['Car'] * 100 + ['Truck'] * 10 + ['Car', 'Truck'] * 5)
    w = build_wrapper(scenes)
    assert len(w) == len(scenes)


def test_rare_class_oversampled():
    scenes = (['Car'] * 1000 + ['Truck'] * 20)
    w = build_wrapper(scenes)
    idx = w.sample_indices
    truck_scenes = {i for i, s in enumerate(scenes) if 'Truck' in s}
    n_truck = sum(1 for i in idx if i in truck_scenes)
    n_car = len(idx) - n_truck
    # The CBGS pool is ~50/50 (255+255); equal-length subsampling/padding
    # preserves roughly that mix, so Truck frames go from raw 20/1020 (~2%)
    # to ~half the epoch.
    assert n_truck / n_car > 0.6, (n_truck, n_car)
    assert n_truck / len(idx) > 0.3, n_truck / len(idx)


def test_deterministic_given_seed():
    scenes = (['Car'] * 100 + ['Truck'] * 10 + ['Car', 'Truck'] * 5)
    a = build_wrapper(scenes, seed=0)
    b = build_wrapper(scenes, seed=0)
    c = build_wrapper(scenes, seed=1)
    assert a.sample_indices == b.sample_indices
    assert a.sample_indices != c.sample_indices


def test_all_original_scenes_represented_when_pool_covers():
    # with only mild imbalance, no scene class should vanish entirely
    scenes = (['Car'] * 60 + ['Pedestrian'] * 30 + ['Cyclist'] * 20 +
              ['Truck'] * 15)
    w = build_wrapper(scenes)
    chosen = set(w.sample_indices)
    for name, n in [('Pedestrian', 30), ('Cyclist', 20), ('Truck', 15)]:
        pool = {i for i, s in enumerate(scenes) if name in s}
        assert pool & chosen, name


def test_empty_dataset_falls_back_to_identity():
    w = build_wrapper([[]] * 10)
    assert len(w) == 10
    # order is irrelevant (the sampler shuffles); coverage must be exact
    assert sorted(w.sample_indices) == list(range(10))


def test_flag_remapped():
    scenes = ['Car'] * 100 + ['Truck'] * 10
    ds = FakeDataset(scenes)
    ds.flag[:] = np.arange(len(scenes)) % 2
    w = CBGSEqualLengthDataset(ds, seed=0)
    assert len(w.flag) == len(w)


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__, '-v']))
