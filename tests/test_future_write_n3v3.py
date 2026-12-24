"""Unit tests for the n3-v3-fix future-write package (2026-12-04).

Scope (prereg docs/n3v3_prereg_20261204.md section 4 item 1): matching,
negative denoise, bilateral target construction, loss, stat-key dtype, and
the missing-class zero-contribution rule.

Run:  python -m pytest tests/test_future_write_n3v3.py -q
  or: python tests/test_future_write_n3v3.py
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from me_rssm.future_write import (  # noqa: E402
    FutureWriteHead,
    build_batch_future_write_target,
    build_consecutive_future_write_edges,
    build_future_write_target,
    combine_future_write_edges,
    future_write_loss,
    sample_object_states,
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


def test_matching_greedy_one_to_one_same_class():
    """v1 existence semantics: 2 m gate, same-class, greedy nearest first,
    one-to-one; unmatched and label==-1 sources excluded."""
    # (10,0) matches (10.5,0) d=0.5 before (11,0) d=1.0 -> one-to-one leaves
    # (11,0) for (11.5,0) d=0.5.
    src = [(10, 0), (11.5, 0), (65, 45)]   # last: out of range -> dropped
    dst = [(11, 0), (10.5, 0), (11.5, 0)]
    target = build_future_write_target(
        _box_list(src), torch.tensor([2, 2, 2]),
        _box_list(dst), torch.tensor([2, 2, 2]),
        None, PCR, radar_zero_only=False)
    assert target['labels'].tolist() == [1.0, 1.0]
    assert target['centers'].tolist() == [[10.0, 0.0], [11.5, 0.0]]

    # class gate: a source never matches a different-class target
    target_cls = build_future_write_target(
        _box_list([(10, 0)]), torch.tensor([1]),
        _box_list([(10.1, 0)]), torch.tensor([2]),
        None, PCR, radar_zero_only=False)
    assert target_cls['labels'].tolist() == [0.0]

    # 2m gate: 2.5 m apart -> negative
    target_far = build_future_write_target(
        _box_list([(10, 0)]), torch.tensor([2]),
        _box_list([(12.5, 0)]), torch.tensor([2]),
        None, PCR, radar_zero_only=False)
    assert target_far['labels'].tolist() == [0.0]

    # label == -1 sources are never candidates
    target_ign = build_future_write_target(
        _box_list([(10, 0), (10.2, 0)]), torch.tensor([-1, 2]),
        _box_list([(10.1, 0)]), torch.tensor([2]),
        None, PCR, radar_zero_only=False)
    assert target_ign['labels'].tolist() == [1.0]
    assert torch.allclose(
        target_ign['centers'], torch.tensor([[10.2, 0.0]]), atol=1e-5)


def test_neg_filter_drops_noisy_negatives_and_counts():
    """v2a denoise: occluded>=2 / truncated>=0.8 / near-edge<=3m negatives
    dropped; positives never dropped; neg_raw = kept_neg + filtered."""
    # (12,0) matched -> positive; (10,0) unmatched clean -> kept;
    # (14,0) unmatched truncated 0.9 -> dropped; (1.5,0) near x-min -> dropped;
    # (30,0) unmatched clean -> kept.
    src = [(10, 0), (12, 0), (14, 0), (1.5, 0), (30, 0)]
    occluded = np.array([0, 2, 0, 0, 0])
    truncated = np.array([0.0, 0.0, 0.9, 0.0, 0.0])
    base = build_future_write_target(
        _box_list(src), torch.tensor([2, 2, 2, 2, 2]),
        _box_list([(11.5, 0)]), torch.tensor([2]),
        None, PCR, radar_zero_only=False)
    filt = build_future_write_target(
        _box_list(src), torch.tensor([2, 2, 2, 2, 2]),
        _box_list([(11.5, 0)]), torch.tensor([2]),
        None, PCR, radar_zero_only=False,
        prev_occluded=occluded, prev_truncated=truncated,
        neg_filter=True, boundary_margin=3.0)
    assert base['labels'].numel() == 5 and float(base['labels'].sum()) == 1.0
    assert float(base['num_neg_raw']) == 4.0
    assert float(base['num_neg_filtered']) == 0.0
    assert filt['labels'].numel() == 3 and float(filt['labels'].sum()) == 1.0
    assert float(filt['num_neg_raw']) == 4.0
    assert float(filt['num_neg_filtered']) == 2.0
    assert filt['centers'].tolist() == [[10.0, 0.0], [12.0, 0.0], [30.0, 0.0]]
    # invariant: neg_raw == kept_neg + filtered
    kept_neg = float((filt['labels'] <= 0.5).sum())
    assert float(filt['num_neg_raw']) == kept_neg + \
        float(filt['num_neg_filtered'])

    # denoise ON without metadata must raise
    try:
        build_future_write_target(
            _box_list([(10, 0)]), torch.tensor([2]),
            _box_list([(11, 0)]), torch.tensor([2]),
            None, PCR, radar_zero_only=False, neg_filter=True)
    except RuntimeError as e:
        assert 'neg_filter' in str(e)
    else:
        raise AssertionError('expected RuntimeError without KITTI flags')


def test_bilateral_edge_construction_independent_targets():
    """N=3 reopens old (w=1) + recent (w=2) edges with independent targets;
    N=2 keeps the single recent edge; other N rejected."""
    frames_boxes = [
        [_box_list([(10, 0), (20, 0)]), _box_list([(10, 0), (20, 0)])],
        [_box_list([(10.5, 0), (20, 0)]), _box_list([(10.5, 0), (20, 0)])],
        [_box_list([(11, 0)]), _box_list([(11, 0)])],
    ]
    frames_labels = [
        [torch.tensor([2, 2]), torch.tensor([2, 2])],
        [torch.tensor([2, 2]), torch.tensor([2, 2])],
        [torch.tensor([2]), torch.tensor([2])],
    ]
    frames_valid = [torch.tensor([True, True])] * 3
    frames_points = [[None, None]] * 3

    edges = build_consecutive_future_write_edges(
        frames_boxes, frames_labels, frames_valid, frames_points,
        PCR, torch.device('cpu'), radar_zero_only=False)
    assert [e['name'] for e in edges] == ['old', 'recent']
    assert [e['weight'] for e in edges] == [1.0, 2.0]
    old_t, rec_t = edges[0]['target'], edges[1]['target']
    # old edge: both t-2 GT persist into t-1 -> 2 positives per sample x2
    assert old_t['labels'].tolist() == [1.0, 1.0, 1.0, 1.0]
    # recent edge: (20,0) has no partner at t -> negative, per sample x2
    assert rec_t['labels'].tolist() == [1.0, 0.0, 1.0, 0.0]
    # independence: the old edge never sees frame t GT (target_index 1)
    assert edges[0]['target_index'] == 1 and edges[1]['target_index'] == 2
    for edge in edges:
        for key in ('num_candidates', 'num_radar_zero', 'num_neg_raw',
                    'num_neg_filtered'):
            assert torch.is_floating_point(edge['target'][key])
            assert torch.isfinite(edge['target'][key])

    # N=2 -> single recent edge, weight 1
    edges2 = build_consecutive_future_write_edges(
        frames_boxes[1:], frames_labels[1:], frames_valid[1:],
        frames_points[1:], PCR, torch.device('cpu'), radar_zero_only=False)
    assert len(edges2) == 1 and edges2[0]['name'] == 'recent'
    assert edges2[0]['weight'] == 1.0

    # invalid N
    try:
        build_consecutive_future_write_edges(
            frames_boxes + frames_boxes[:1], frames_labels + frames_labels[:1],
            frames_valid + frames_valid[:1], frames_points + frames_points[:1],
            PCR, torch.device('cpu'))
    except ValueError as e:
        assert 'N=4' in str(e)
    else:
        raise AssertionError('expected ValueError for N=4')

    # pair validity: invalid source frame sample yields no candidates and
    # zero stats that stay finite floats
    edges_v = build_consecutive_future_write_edges(
        frames_boxes, frames_labels,
        [torch.tensor([False, True]), torch.tensor([True, True]),
         torch.tensor([True, True])],
        frames_points, PCR, torch.device('cpu'), radar_zero_only=False)
    old_t = edges_v[0]['target']
    assert old_t['labels'].tolist() == [1.0, 1.0]  # only sample 1 contributes
    assert float(old_t['num_candidates']) == 2.0


def test_loss_values_pos_weight_and_stats_float():
    logits = torch.tensor([0.2, -0.3, 1.0])
    labels = torch.tensor([1.0, 0.0, 1.0])
    valid = torch.ones(3, dtype=torch.bool)
    loss, stats = future_write_loss(logits, labels, valid, loss_weight=0.1)
    pos_w = 1.0 / 2.0  # n_neg / n_pos = 1/2
    raw = torch.nn.functional.binary_cross_entropy_with_logits(
        logits, labels, pos_weight=torch.tensor(pos_w), reduction='none')
    expected = 0.1 * raw.mean()
    assert torch.allclose(loss, expected)
    assert float(stats['pos']) == 2.0 and float(stats['neg']) == 1.0
    assert abs(float(stats['pos_weight']) - 0.5) < 1e-6
    assert float(stats['valid']) == 3.0
    assert float(stats['available']) == 1.0
    for value in stats.values():
        assert torch.is_floating_point(value)
        assert torch.isfinite(value)

    # pos_weight clamp at 10 (v1 rule)
    _, stats10 = future_write_loss(
        torch.tensor([0.1] * 12), torch.tensor([1.0] + [0.0] * 11),
        torch.ones(12, dtype=torch.bool))
    assert abs(float(stats10['pos_weight']) - 10.0) < 1e-6
    # and at 0.1 lower clamp
    _, stats01 = future_write_loss(
        torch.tensor([0.1] * 200), torch.tensor([0.0] + [1.0] * 199),
        torch.ones(200, dtype=torch.bool))
    assert abs(float(stats01['pos_weight']) - 0.1) < 1e-6

    # empty input: zero loss, float stats
    loss0, stats0 = future_write_loss(
        torch.zeros(0), torch.zeros(0), torch.zeros(0, dtype=torch.bool))
    assert float(loss0) == 0.0
    for value in stats0.values():
        assert torch.is_floating_point(value)


def test_missing_class_batch_contributes_zero():
    """v1 rule: an edge without both classes contributes exactly zero but
    keeps float stats; combine skips it and renormalizes weights."""
    logits = torch.tensor([0.2, -0.3])
    loss_pos_only, stats = future_write_loss(
        logits, torch.tensor([1.0, 1.0]), torch.ones(2, dtype=torch.bool))
    assert float(loss_pos_only) == 0.0
    assert float(stats['available']) == 0.0
    for value in stats.values():
        assert torch.is_floating_point(value) and torch.isfinite(value)

    l_old = torch.tensor(0.3, requires_grad=True)
    l_rec = torch.tensor(0.9, requires_grad=True)
    combined = combine_future_write_edges(
        [l_old, l_rec], [1.0, 2.0], [False, True])
    assert torch.allclose(combined, l_rec)  # full weight to the only edge
    combined2 = combine_future_write_edges([l_old, l_rec], [1.0, 2.0],
                                           [True, True])
    assert torch.allclose(combined2, (l_old * 1.0 + l_rec * 2.0) / 3.0)
    assert combine_future_write_edges(
        [l_old, l_rec], [1.0, 2.0], [False, False]) is None


def test_batch_builder_stats_float_and_sample_ids():
    src = [_box_list([(10, 0), (12, 0)]),
           _box_list([(30, 0), (33.5, 0)])]
    src_l = [torch.tensor([2, 2]), torch.tensor([2, 2])]
    dst = [_box_list([(11, 0)]),
           _box_list([(31, 0), (34.5, 0)])]
    dst_l = [torch.tensor([2]), torch.tensor([2, 2])]
    occluded = [np.array([0, 2]), np.array([0, 0], dtype=np.int64)]
    truncated = [np.array([0.0, 0.0]),
                 np.array([0.0, 0.0], dtype=np.float32)]
    out = build_batch_future_write_target(
        src, src_l, dst, dst_l, [None, None], torch.tensor([True, True]),
        PCR, device=torch.device('cpu'), radar_zero_only=False,
        prev_occluded=occluded, prev_truncated=truncated,
        neg_filter=True, boundary_margin=3.0)
    # sample0: 1 pos + 1 dropped neg; sample1: 2 pos
    assert out['labels'].tolist() == [1.0, 1.0, 1.0]
    assert out['sample_ids'].tolist() == [0, 1, 1]
    assert float(out['num_neg_raw']) == 1.0
    assert float(out['num_neg_filtered']) == 1.0
    for key in ('num_candidates', 'num_radar_zero', 'num_neg_raw',
                'num_neg_filtered'):
        assert torch.is_floating_point(out[key])
        assert torch.isfinite(out[key])

    # all-invalid batch: empty rows, float stats
    out_empty = build_batch_future_write_target(
        src, src_l, dst, dst_l, [None, None],
        torch.tensor([False, False]), PCR,
        device=torch.device('cpu'), radar_zero_only=False)
    assert out_empty['labels'].numel() == 0
    for key in ('num_candidates', 'num_radar_zero', 'num_neg_raw',
                'num_neg_filtered'):
        assert torch.is_floating_point(out_empty[key])
        assert torch.isfinite(out_empty[key])


def test_head_no_disp_branch_and_state_sampling():
    """n3-v3 head: existence only -- no disp_out attribute, v1 trunk layout;
    grid_sample state sampling keeps row/valid alignment."""
    head = FutureWriteHead(16, hidden_dim=8)
    assert not hasattr(head, 'disp_out')
    assert not hasattr(head, 'forward_with_disp')
    names = [name for name, _ in head.named_parameters()]
    assert names == ['net.0.weight', 'net.0.bias', 'net.1.weight',
                     'net.1.bias', 'net.3.weight', 'net.3.bias']
    rows = torch.randn(5, 16)
    assert tuple(head(rows).shape) == (5,)

    h = torch.randn(2, 4, 8, 8, requires_grad=True)
    z = torch.randn(2, 4, 8, 8, requires_grad=True)
    target = dict(
        centers=torch.tensor([[35.2, 0.0], [35.2, 0.0], [999.0, 999.0]]),
        sample_ids=torch.tensor([0, 1, 1]),
        valid=torch.ones(3, dtype=torch.bool),
        point_cloud_range=PCR)
    state_rows, valid = sample_object_states(h, z, target, PCR)
    assert tuple(state_rows.shape) == (3, 8)
    assert bool(valid.all())
    state_rows.sum().backward()
    assert h.grad is not None and torch.isfinite(h.grad).all()


if __name__ == '__main__':
    fns = [v for k, v in sorted(globals().items())
           if k.startswith('test_') and callable(v)]
    for fn in fns:
        fn()
        print(f'PASS {fn.__name__}')
    print(f'{len(fns)} tests passed')
