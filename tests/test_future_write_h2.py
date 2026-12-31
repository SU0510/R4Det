"""Unit tests for the fwv1-h2 horizon bilateral future-write package.

Scope (prereg docs/fw_h2_prereg_20261206.md section 4 item 1): E2 target
construction (t-2 candidates, 2-frame-interval 2 m matching, denoise,
per-class counters), same-target bilateral edge layout with weights
w1:w2 = 2:1, per-class negative balancing invariant, missing-class zero
contribution, joint normalization and stat dtype.

Run:  python -m pytest tests/test_future_write_h2.py -q
  or: python tests/test_future_write_h2.py
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from me_rssm.future_write import (  # noqa: E402
    build_future_write_target,
    build_same_target_future_write_edges,
    build_consecutive_future_write_edges,
    combine_future_write_edges,
    future_write_loss,
)

PCR = (0.0, -40.0, -3.0, 70.4, 40.0, 0.0)


class _BoxWrapper:
    def __init__(self, tensor):
        self.tensor = tensor


def _box_list(xy):
    xy = torch.as_tensor(xy, dtype=torch.float32)
    if xy.numel() == 0:
        return _BoxWrapper(torch.zeros((0, 7)))
    n = xy.shape[0]
    boxes = torch.zeros((n, 7))
    boxes[:, :2] = xy
    boxes[:, 2] = -1.0
    boxes[:, 3:6] = 2.0
    return _BoxWrapper(boxes)


def _frames(boxes_per_frame, labels_per_frame, valid=None, n_samples=1):
    """Replicate one frame layout across n_samples batch slots."""
    frames_boxes = [[b for _ in range(n_samples)] for b in boxes_per_frame]
    frames_labels = [[l for _ in range(n_samples)] for l in labels_per_frame]
    if valid is None:
        valid = [torch.tensor([True] * n_samples)] * len(boxes_per_frame)
    frames_points = [[None] * n_samples for _ in boxes_per_frame]
    return frames_boxes, frames_labels, valid, frames_points


def test_same_target_edge_layout_and_weights():
    """N=3: e1 = t-1->t (w=2) and e2 = t-2->t (w=1), SAME target frame;
    N=2: single e1; other N rejected; consecutive layout untouched."""
    frames_boxes = [
        [_box_list([(10, 0), (20, 0)])],           # t-2
        [_box_list([(10.5, 0), (20, 0)])],         # t-1
        [_box_list([(11, 0)])],                    # t
    ]
    frames_labels = [
        [torch.tensor([2, 2])],
        [torch.tensor([2, 2])],
        [torch.tensor([2])],
    ]
    frames_valid = [torch.tensor([True])] * 3
    frames_points = [[None]] * 3

    edges = build_same_target_future_write_edges(
        frames_boxes, frames_labels, frames_valid, frames_points,
        PCR, torch.device('cpu'), radar_zero_only=False,
        e1_weight=2.0, e2_weight=1.0)
    assert [e['name'] for e in edges] == ['e1', 'e2']
    assert [e['weight'] for e in edges] == [2.0, 1.0]
    # BOTH edges share target frame t (index 2); sources differ.
    assert [(e['source_index'], e['target_index']) for e in edges] == \
        [(1, 2), (0, 2)]
    e1_t, e2_t = edges[0]['target'], edges[1]['target']
    # E1 (t-1 -> t): (10.5,0) persists (d=0.5), (20,0) unmatched.
    assert e1_t['labels'].tolist() == [1.0, 0.0]
    # E2 (t-2 -> t): (10,0) persists (d=1.0 <= 2m, 2-frame interval),
    # (20,0) unmatched -> negative.
    assert e2_t['labels'].tolist() == [1.0, 0.0]
    # E2 must NOT have matched against the t-1 frame: (20,0) has no
    # partner at t; if the builder wrongly used t-1 as E2's target,
    # (20,0) would match (20,0) at t-1 and read positive.
    for edge in edges:
        assert edge['target']['edge_name'] == edge['name']
        for key in ('num_candidates', 'num_radar_zero', 'num_neg_raw',
                    'num_neg_filtered'):
            assert torch.is_floating_point(edge['target'][key])
            assert torch.isfinite(edge['target'][key])

    # N=2 -> single e1 (no h=2 source exists)
    edges2 = build_same_target_future_write_edges(
        frames_boxes[1:], frames_labels[1:], frames_valid[1:],
        frames_points[1:], PCR, torch.device('cpu'), radar_zero_only=False)
    assert len(edges2) == 1 and edges2[0]['name'] == 'e1'
    assert edges2[0]['weight'] == 2.0
    assert edges2[0]['source_index'] == 0 and edges2[0]['target_index'] == 1

    # invalid N
    try:
        build_same_target_future_write_edges(
            frames_boxes + frames_boxes[:1],
            frames_labels + frames_labels[:1],
            frames_valid + frames_valid[:1],
            frames_points + frames_points[:1],
            PCR, torch.device('cpu'))
    except ValueError as e:
        assert 'N=4' in str(e)
    else:
        raise AssertionError('expected ValueError for N=4')

    # non-positive weights rejected
    try:
        build_same_target_future_write_edges(
            frames_boxes, frames_labels, frames_valid, frames_points,
            PCR, torch.device('cpu'), e1_weight=0.0)
    except ValueError:
        pass
    else:
        raise AssertionError('expected ValueError for e1_weight=0')

    # the n3v3 consecutive builder is unchanged by the h2 work
    cons = build_consecutive_future_write_edges(
        frames_boxes, frames_labels, frames_valid, frames_points,
        PCR, torch.device('cpu'), radar_zero_only=False)
    assert [e['name'] for e in cons] == ['old', 'recent']
    assert [(e['source_index'], e['target_index']) for e in cons] == \
        [(0, 1), (1, 2)]


def test_e2_two_frame_interval_against_target_frame_only():
    """E2 matching must use frame t GT only: a t-2 object whose only
    in-gate partner exists at t-1 but NOT at t reads NEGATIVE."""
    frames_boxes = [
        [_box_list([(10, 0)])],                    # t-2: object A
        [_box_list([(11.5, 0)])],                  # t-1: A moved 1.5 m
        [_box_list([(15, 0)])],                    # t: A gone (15-10=5m)
    ]
    frames_labels = [
        [torch.tensor([2])], [torch.tensor([2])], [torch.tensor([2])],
    ]
    frames_valid = [torch.tensor([True])] * 3
    frames_points = [[None]] * 3
    edges = build_same_target_future_write_edges(
        frames_boxes, frames_labels, frames_valid, frames_points,
        PCR, torch.device('cpu'), radar_zero_only=False)
    e1_t, e2_t = edges[0]['target'], edges[1]['target']
    # E1: t-1 (11.5,0) vs t (15,0): 3.5 m > 2 m -> negative
    assert e1_t['labels'].tolist() == [0.0]
    # E2: t-2 (10,0) vs t (15,0): 5 m -> negative; matching the
    # intermediate t-1 frame (1.5 m) would wrongly read positive.
    assert e2_t['labels'].tolist() == [0.0]


def test_e2_denoise_and_per_class_neg_counts():
    """E2 carries the v2a denoise; kept-negative per-class counts land in
    the target dict as float tensors keyed by class id."""
    # t-2 sources: (10,0) class 2 matched->pos; (12,0) class 2 unmatched
    # clean neg; (14,0) class 3 unmatched truncated 0.9 -> dropped;
    # (1.5,0) class 0 unmatched near boundary -> dropped; (30,0) class 0
    # unmatched clean neg.
    src = [(10, 0), (12, 0), (14, 0), (1.5, 0), (30, 0)]
    src_labels = torch.tensor([2, 2, 3, 0, 0])
    occluded = np.array([0, 0, 0, 0, 0])
    truncated = np.array([0.0, 0.0, 0.9, 0.0, 0.0])
    target = build_future_write_target(
        _box_list(src), src_labels,
        _box_list([(10.5, 0)]), torch.tensor([2]),
        None, PCR, radar_zero_only=False,
        prev_occluded=occluded, prev_truncated=truncated,
        neg_filter=True, boundary_margin=3.0)
    assert target['labels'].tolist() == [1.0, 0.0, 0.0]
    assert float(target['num_neg_raw']) == 4.0
    assert float(target['num_neg_filtered']) == 2.0
    counts = target['neg_cls_counts']
    assert set(counts.keys()) == {0, 2}
    assert torch.is_floating_point(counts[0]) and \
        torch.is_floating_point(counts[2])
    assert float(counts[0]) == 1.0 and float(counts[2]) == 1.0
    assert target['labels_cls'].tolist() == [2, 2, 0]

    # without denoise the two dropped negatives survive
    base = build_future_write_target(
        _box_list(src), src_labels,
        _box_list([(10.5, 0)]), torch.tensor([2]),
        None, PCR, radar_zero_only=False)
    assert float(base['num_neg_raw']) == 4.0
    assert float(base['num_neg_filtered']) == 0.0
    assert set(base['neg_cls_counts'].keys()) == {0, 2, 3}
    assert float(base['neg_cls_counts'][2]) == 1.0
    assert float(base['neg_cls_counts'][0]) == 2.0
    assert float(base['neg_cls_counts'][3]) == 1.0


def test_e2_neg_class_balance_invariant():
    """Per-class negative balancing: every negative class contributes an
    EQUAL share of the negative mass; total negative mass unchanged; K
    logged; positives untouched; dtype float."""
    # 4 Car (class 2) negatives, 1 Ped (class 0) negative, 1 positive.
    logits = torch.tensor([0.3, 0.1, -0.2, 0.4, -0.5, 0.9])
    labels = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    class_ids = torch.tensor([2, 2, 2, 2, 0, 2])
    valid = torch.ones(6, dtype=torch.bool)

    loss_bal, stats_bal = future_write_loss(
        logits, labels, valid, loss_weight=0.1,
        class_ids=class_ids, neg_class_balance=True)
    loss_raw, stats_raw = future_write_loss(
        logits, labels, valid, loss_weight=0.1)

    raw = torch.nn.functional.binary_cross_entropy_with_logits(
        logits, labels, pos_weight=torch.tensor(5.0), reduction='none')
    n_neg, n_pos = 5.0, 1.0
    pos_w = n_neg / n_pos
    assert abs(float(stats_bal['pos_weight']) - pos_w) < 1e-6
    # K = 2 negative classes; Car weight 5/(2*4)=0.625, Ped weight 5/2=2.5
    u = torch.tensor([0.625, 0.625, 0.625, 0.625, 2.5, 1.0])
    expected = 0.1 * (raw * u).mean()
    assert torch.allclose(loss_bal, expected, atol=1e-7)
    assert abs(float(stats_bal['neg_bal_classes']) - 2.0) < 1e-6
    # WEIGHT-mass invariant: per-class weight sums are equal (each class
    # carries 1/K of the negative weight mass; Car 4*0.625 = Ped 1*2.5
    # = 2.5) and the total weight mass equals the raw negative count.
    car_weight = float(u[:4].sum())
    ped_weight = float(u[4:5].sum())
    assert abs(car_weight - ped_weight) < 1e-6
    assert abs(car_weight - n_neg / 2.0) < 1e-6
    assert abs(float(u[:5].sum()) - n_neg) < 1e-6
    # balancing changes the loss (Car dominance reduced)
    assert not torch.allclose(loss_bal, loss_raw)
    # all stats stay finite floats
    for value in stats_bal.values():
        assert torch.is_floating_point(value)
        assert torch.isfinite(value)

    # single negative class: weights collapse to 1 -> identical to raw
    class_ids_one = torch.tensor([0, 0, 0, 0, 0, 2])
    loss_one, _ = future_write_loss(
        logits, labels, valid, loss_weight=0.1,
        class_ids=class_ids_one, neg_class_balance=True)
    assert torch.allclose(loss_one, loss_raw, atol=1e-7)
    assert abs(float(stats_raw['neg_bal_classes']) - 0.0) < 1e-6

    # balance requested without class_ids must raise
    try:
        future_write_loss(logits, labels, valid, loss_weight=0.1,
                          neg_class_balance=True)
    except ValueError:
        pass
    else:
        raise AssertionError('expected ValueError without class_ids')


def test_joint_normalization_two_to_one():
    """w1:w2 = 2:1 normalized over AVAILABLE edges; a single available
    edge takes the FULL (renormalized) weight; none -> None."""
    l1 = torch.tensor(1.0, requires_grad=False)
    l2 = torch.tensor(3.0)
    both = combine_future_write_edges([l1, l2], [2.0, 1.0], [True, True])
    assert torch.allclose(both, (2.0 * l1 + 1.0 * l2) / 3.0)
    only1 = combine_future_write_edges([l1, l2], [2.0, 1.0], [True, False])
    assert torch.allclose(only1, l1)
    only2 = combine_future_write_edges([l1, l2], [2.0, 1.0], [False, True])
    assert torch.allclose(only2, l2)
    none = combine_future_write_edges([l1, l2], [2.0, 1.0], [False, False])
    assert none is None


def test_missing_class_batch_contributes_zero():
    """Single-polarity or empty E2/E1 batches contribute exactly zero with
    available=0; stats stay finite floats."""
    logits = torch.tensor([0.2, -0.1])
    labels = torch.tensor([1.0, 1.0])   # positives only
    class_ids = torch.tensor([2, 2])
    valid = torch.ones(2, dtype=torch.bool)
    loss, stats = future_write_loss(
        logits, labels, valid, loss_weight=0.1,
        class_ids=class_ids, neg_class_balance=True)
    assert float(loss) == 0.0
    assert float(stats['available']) == 0.0
    assert float(stats['pos']) == 2.0 and float(stats['neg']) == 0.0
    for value in stats.values():
        assert torch.is_floating_point(value)
        assert torch.isfinite(value)

    # empty edge (no rows at all)
    loss_e, stats_e = future_write_loss(
        torch.zeros((0,)), torch.zeros((0,)),
        torch.zeros((0,), dtype=torch.bool), loss_weight=0.1,
        class_ids=torch.zeros((0,), dtype=torch.long),
        neg_class_balance=True)
    assert float(loss_e) == 0.0
    assert float(stats_e['available']) == 0.0

    # clip boundary: invalid t-2 sample kills E2 rows only, E1 unaffected
    frames_boxes = [
        [_box_list([(10, 0)]), _box_list([(10, 0)])],
        [_box_list([(10.5, 0)]), _box_list([(10.5, 0)])],
        [_box_list([(11, 0)]), _box_list([(11, 0)])],
    ]
    frames_labels = [
        [torch.tensor([2]), torch.tensor([2])],
        [torch.tensor([2]), torch.tensor([2])],
        [torch.tensor([2]), torch.tensor([2])],
    ]
    frames_valid = [
        torch.tensor([False, True]), torch.tensor([True, True]),
        torch.tensor([True, True])]
    frames_points = [[None, None]] * 3
    edges = build_same_target_future_write_edges(
        frames_boxes, frames_labels, frames_valid, frames_points,
        PCR, torch.device('cpu'), radar_zero_only=False)
    e1_t, e2_t = edges[0]['target'], edges[1]['target']
    # sample 0 lost its t-2 frame: E2 keeps only sample 1's row
    assert e2_t['sample_ids'].tolist() == [1]
    assert e2_t['labels'].tolist() == [1.0]
    assert float(e2_t['num_candidates']) == 1.0
    # E1 (source t-1, valid for both samples) keeps both rows
    assert e1_t['sample_ids'].tolist() == [0, 1]


def test_e2_stats_dtype_and_counters():
    """Batch-level E2 target: every counter is a finite float tensor and
    per-class counts aggregate across samples."""
    frames_boxes = [
        [_box_list([(10, 0), (30, 0)]), _box_list([(10, 0), (30, 0)])],
        [_box_list([(10.5, 0), (30.5, 0)])] * 1 + [_box_list([(10.5, 0)])],
        [_box_list([(11, 0)]), _box_list([(11, 0)])],
    ]
    # class layout: Car (2) matched at t, Ped (0) unmatched at (30,0)
    frames_labels = [
        [torch.tensor([2, 0]), torch.tensor([2, 0])],
        [torch.tensor([2, 0]), torch.tensor([2])],
        [torch.tensor([2]), torch.tensor([2])],
    ]
    frames_valid = [torch.tensor([True, True])] * 3
    frames_points = [[None, None]] * 3
    edges = build_same_target_future_write_edges(
        frames_boxes, frames_labels, frames_valid, frames_points,
        PCR, torch.device('cpu'), radar_zero_only=False)
    e2 = edges[1]['target']
    # E2 sources come from frame t-2, where BOTH samples carry the Ped at
    # (30,0): each sample contributes (10,0) matched pos + (30,0) Ped
    # unmatched neg (class 0); the t-1 layout is irrelevant for E2.
    assert e2['labels'].tolist() == [1.0, 0.0, 1.0, 0.0]
    assert e2['labels_cls'].tolist() == [2, 0, 2, 0]
    counts = e2['neg_cls_counts']
    assert float(counts[0]) == 2.0
    assert 2 not in counts or float(counts.get(2, 0.0)) == 0.0
    for key in ('num_candidates', 'num_radar_zero', 'num_neg_raw',
                'num_neg_filtered'):
        assert torch.is_floating_point(e2[key])
        assert torch.isfinite(e2[key])


def main():
    for name, fn in sorted(globals().items()):
        if name.startswith('test_') and callable(fn):
            fn()
            print(f'{name} PASS', flush=True)
    print('ALL H2 UNIT TESTS PASSED')


if __name__ == '__main__':
    main()
