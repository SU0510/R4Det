import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.analyze_ped_candidate_rerank import select_arm  # noqa: E402
from tools.collect_ped_candidate_rerank import FEATURE_NAMES, candidate_features  # noqa: E402


def test_candidate_features_are_finite_and_complete():
    boxes = np.asarray([
        [10., 1., -1.2, .6, .8, 1.7, .1],
        [20., -3., -1.4, .7, .9, 1.6, 1.2],
        [5., 0., -1.3, 0., .8, 1.7, 0.],
    ], dtype=np.float32)
    scores = np.asarray([
        [.7, .1, .05, .01],
        [.2, .3, .45, .01],
        [.0, .0, .0, .0],
    ], dtype=np.float32)
    levels = np.asarray([0, 0, 0], dtype=np.int64)
    features = candidate_features(scores, boxes, levels)
    assert features.shape == (3, len(FEATURE_NAMES))
    assert np.isfinite(features).all()
    assert features[2, FEATURE_NAMES.index('finite_geometry')] == 0


def test_select_arm_preserves_baseline_nonped_identity():
    n = 5
    scores = np.asarray([
        [.05, .1, .8, .05],
        [.9, .01, .05, .04],
        [.02, .01, .05, .9],
        [.6, .1, .2, .1],
        [.7, .1, .1, .1],
    ], dtype=np.float32)
    labels = scores.argmax(axis=1)
    frame = dict(
        boxes=np.zeros((n, 7), dtype=np.float32),
        scores=scores,
        labels=labels,
        baseline=np.asarray([1, 1, 1, 0, 0], dtype=bool),
        ped_quota=1,
        features=np.arange(n * 2, dtype=np.float32).reshape(n, 2),
        iou_mod_max=np.asarray([0., 0., 0., .8, .3], dtype=np.float32),
    )
    def predictor(features):
        return features[:, 0]

    strict = select_arm(frame, 'ridge_rerank', predictor=predictor,
                        expanded=False)
    expanded = select_arm(frame, 'ridge_rerank', predictor=predictor,
                          expanded=True)
    keep = frame['baseline'] & (labels != 0)
    assert np.all(strict[keep])
    assert np.all(expanded[keep])
    assert int(strict.sum()) == int(frame['baseline'].sum())
    assert int(expanded.sum()) == int(frame['baseline'].sum())
