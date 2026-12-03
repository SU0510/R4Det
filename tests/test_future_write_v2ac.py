"""Unit tests for the v2a (negative denoise) + v2c (displacement regression)
future-write extensions on the v1 persist base.

Run:  python -m pytest tests/test_future_write_v2ac.py -q
  or: python tests/test_future_write_v2ac.py
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from me_rssm.future_write import (  # noqa: E402
    FutureWriteHead,
    build_batch_future_write_target,
    build_future_write_target,
    future_disp_loss,
    future_write_loss,
)

PCR = (0.0, -40.0, -3.0, 70.4, 40.0, 0.0)


def _lidar_boxes(xy):
    """Minimal LiDARInstance3DBoxes-compatible stand-in (tensor + .tensor)."""
    xy = torch.as_tensor(xy, dtype=torch.float32)
    if xy.numel() == 0:
        return torch.zeros((0, 7))
    n = xy.shape[0]
    boxes = torch.zeros((n, 7))
    boxes[:, :2] = xy
    boxes[:, 2] = -1.0
    boxes[:, 3] = 2.0
    boxes[:, 4] = 2.0
    boxes[:, 5] = 2.0
    return boxes


class _BoxWrapper:
    def __init__(self, tensor):
        self.tensor = tensor


def _box_list(xy):
    t = _lidar_boxes(xy)
    return _BoxWrapper(t)


def test_v2a_drops_noisy_negatives_only():
    """Negatives with occluded>=2 / truncated>=0.8 / near-boundary are dropped;
    positives are never dropped by the rule."""
    # source objects: greedy nearest match to dst (11.5,0) is (12,0) (d=0.5)
    # -> positive; (10,0) unmatched, clean -> kept negative;
    # (14,0) unmatched, truncated 0.9 -> dropped;
    # (30,0) unmatched, clean -> kept negative;
    # (1.5,0) unmatched, clean but near x-min boundary -> dropped.
    src = [(10, 0), (12, 0), (14, 0), (30, 0), (1.5, 0)]
    dst = [(11.5, 0)]
    occluded = np.array([0, 2, 0, 0, 0])
    truncated = np.array([0.0, 0.0, 0.9, 0.0, 0.0])

    base = build_future_write_target(
        _box_list(src), torch.tensor([2, 2, 2, 2, 2]),
        _box_list(dst), torch.tensor([2]),
        None, PCR, radar_zero_only=False)
    filtered = build_future_write_target(
        _box_list(src), torch.tensor([2, 2, 2, 2, 2]),
        _box_list(dst), torch.tensor([2]),
        None, PCR, radar_zero_only=False,
        prev_occluded=occluded, prev_truncated=truncated,
        neg_filter=True, boundary_margin=3.0)

    # base: 1 positive (matched) + 4 negatives = 5 candidates
    assert base['labels'].numel() == 5
    assert float(base['labels'].sum()) == 1.0
    assert float(base['num_neg_filtered']) == 0.0

    # filtered: positive kept, 2 noisy negatives dropped, 2 clean kept
    assert filtered['labels'].numel() == 3
    assert float(filtered['labels'].sum()) == 1.0
    assert float(filtered['num_neg_filtered']) == 2.0
    kept_centers = filtered['centers'].tolist()
    assert [12.0, 0.0] in kept_centers   # positive survives
    assert [10.0, 0.0] in kept_centers   # clean negative survives
    assert [30.0, 0.0] in kept_centers   # clean negative survives
    # centres remain aligned with labels/radar_counts/valid
    assert filtered['radar_counts'].numel() == 3
    assert filtered['valid'].numel() == 3
    assert bool(filtered['valid'].all())


def test_v2a_requires_metadata_when_enabled():
    with torch.no_grad():
        try:
            build_future_write_target(
                _box_list([(10, 0)]), torch.tensor([2]),
                _box_list([(11, 0)]), torch.tensor([2]),
                None, PCR, radar_zero_only=False, neg_filter=True)
        except RuntimeError as e:
            assert 'neg_filter' in str(e)
        else:
            raise AssertionError('expected RuntimeError without metadata')


def test_v2c_disp_targets_median_removed_and_gate():
    """disp target = disp - per-sample median disp (torch.median convention,
    same as the repo's flow removal); <2 matched pairs in a sample => no
    displacement loss for that sample."""
    # three matched pairs with displacements (2,0), (0,2), (1,0):
    # per-component lower-median flow = (1, 0)
    src = [(10, 0), (0, 10), (20, 0)]
    dst = [(12, 0), (0, 12), (21, 0)]
    target = build_future_write_target(
        _box_list(src), torch.tensor([2, 2, 2]),
        _box_list(dst), torch.tensor([2, 2, 2]),
        None, PCR, radar_zero_only=False)
    assert int(target['disp_valid'].sum()) == 3
    expected = torch.tensor([[1.0, 0.0], [-1.0, 2.0], [0.0, 0.0]])
    assert torch.allclose(target['disp_targets'], expected, atol=1e-6)
    # labels are exactly the matched pairs
    assert torch.equal(target['labels'], torch.ones(3))

    # two matched pairs: torch.median keeps the per-component lower median,
    # flow of {(2,0),(0,2)} = (0,0) -> targets equal the raw displacements
    target2 = build_future_write_target(
        _box_list([(10, 0), (0, 10)]), torch.tensor([2, 2]),
        _box_list([(12, 0), (0, 12)]), torch.tensor([2, 2]),
        None, PCR, radar_zero_only=False)
    assert int(target2['disp_valid'].sum()) == 2
    assert torch.allclose(
        target2['disp_targets'],
        torch.tensor([[2.0, 0.0], [0.0, 2.0]]), atol=1e-6)

    # single matched pair: displacement loss must be gated off
    target1 = build_future_write_target(
        _box_list([(10, 0)]), torch.tensor([2]),
        _box_list([(12, 0)]), torch.tensor([2]),
        None, PCR, radar_zero_only=False)
    assert int(target1['disp_valid'].sum()) == 0
    assert torch.equal(
        target1['disp_targets'], torch.zeros((1, 2)))


def test_v2c_disp_loss_values_and_stats():
    disp_pred = torch.tensor([[1.0, 0.0], [5.0, 5.0], [0.0, 0.0]])
    disp_targets = torch.tensor([[0.0, 0.0], [0.0, 0.0], [9.0, 9.0]])
    disp_valid = torch.tensor([True, True, False])
    loss, stats = future_disp_loss(
        disp_pred, disp_targets, disp_valid, loss_weight=0.1)
    expected = 0.1 * torch.nn.functional.smooth_l1_loss(
        disp_pred[[0, 1]], disp_targets[[0, 1]], reduction='mean')
    assert torch.allclose(loss, expected)
    assert float(stats['stat_future_write_disp']) == float(loss.detach())
    assert float(stats['stat_future_write_disp_count']) == 2.0

    # empty gate -> exactly-zero loss and float stats (fused-parse safe)
    loss0, stats0 = future_disp_loss(
        disp_pred, disp_targets, torch.zeros(3, dtype=torch.bool),
        loss_weight=0.1)
    assert float(loss0) == 0.0
    assert loss0.dtype == torch.float32
    assert float(stats0['stat_future_write_disp_count']) == 0.0


def test_head_with_disp_trunk_parity_and_shapes():
    torch.manual_seed(0)
    head_plain = FutureWriteHead(16, hidden_dim=8)
    head_disp = FutureWriteHead(16, hidden_dim=8, with_disp=True)
    # v1 trunk init must be bit-identical (same seed, same consumption order)
    for (k1, p1), (k2, p2) in zip(head_plain.state_dict().items(),
                                  head_disp.state_dict().items()):
        assert k1 == k2
        if k1.startswith('net.'):
            assert torch.equal(p1, p2), k1
    assert head_plain.disp_out is None
    assert tuple(head_disp.disp_out.weight.shape) == (2, 8)

    rows = torch.randn(5, 16)
    logits = head_plain(rows)
    logits2, disp = head_disp.forward_with_disp(rows)
    # forward_with_disp must reproduce the trunk bit-exactly
    assert torch.allclose(logits, head_disp(rows))
    assert torch.allclose(logits2, head_disp(rows))
    assert tuple(disp.shape) == (5, 2)


def test_batch_builder_aggregates_and_float_stats():
    # sample 0: (10,0) matched to (11,0) positive kept; (12,0) unmatched
    # negative with occluded=2 -> dropped. Sample 1: two matched pairs
    # (both clean) -> disp targets valid (>= 2 pairs).
    src = [_box_list([(10, 0), (12, 0)]),
           _box_list([(30, 0), (33.5, 0)])]
    src_l = [torch.tensor([2, 2]), torch.tensor([2, 2])]
    dst = [_box_list([(11, 0)]),
           _box_list([(31, 0), (34.5, 0)])]
    dst_l = [torch.tensor([2]), torch.tensor([2, 2])]
    sample_valid = torch.tensor([True, True])
    occluded = [np.array([0, 2]), np.array([0, 0], dtype=np.int64)]
    truncated = [np.array([0.0, 0.0]), np.array([0.0, 0.0], dtype=np.float32)]

    out = build_batch_future_write_target(
        src, src_l, dst, dst_l, [None, None], sample_valid, PCR,
        device=torch.device('cpu'), radar_zero_only=False,
        prev_occluded=occluded, prev_truncated=truncated,
        neg_filter=True, boundary_margin=3.0)
    assert out['labels'].numel() == 3          # 1 pos + 0 neg, + 2 pos
    assert float(out['labels'].sum()) == 3.0
    assert float(out['num_neg_filtered']) == 1.0
    assert isinstance(out['num_neg_filtered'], torch.Tensor)
    assert out['num_neg_filtered'].dtype == torch.float32
    assert int(out['disp_valid'].sum()) == 2   # only sample 1 has >= 2 pairs
    assert out['sample_ids'].tolist() == [0, 1, 1]

    # all-invalid batch: every stat stays a finite float tensor
    out_empty = build_batch_future_write_target(
        src, src_l, dst, dst_l, [None, None],
        torch.tensor([False, False]), PCR,
        device=torch.device('cpu'), radar_zero_only=False)
    for key in ('num_candidates', 'num_radar_zero', 'num_neg_filtered'):
        assert out_empty[key].dtype == torch.float32
        assert torch.isfinite(out_empty[key])


def test_legacy_call_unchanged():
    """No new kwargs -> the v1 dict contract (keys and values) holds."""
    target = build_future_write_target(
        _box_list([(10, 0), (50, 0)]), torch.tensor([2, 2]),
        _box_list([(10.5, 0)]), torch.tensor([2]),
        None, PCR, radar_zero_only=False)
    for key in ('centers', 'labels', 'radar_counts', 'valid',
                'point_cloud_range', 'num_candidates', 'num_radar_zero'):
        assert key in target
    # v1 semantics: unmatched source (50,0) is a negative; radar_zero_only
    # off => radar_counts == -1 markers, num_radar_zero == -1
    assert target['labels'].tolist() == [1.0, 0.0]
    assert (target['radar_counts'] == -1).all()
    assert float(target['num_radar_zero']) == -1.0
    # disp fields exist and are consistent (1 pair < 2 -> invalid)
    assert int(target['disp_valid'].sum()) == 0


def test_loss_single_class_zero_and_stats_float():
    logits = torch.tensor([0.2, -0.3])
    labels = torch.tensor([1.0, 1.0])
    valid = torch.ones(2, dtype=torch.bool)
    loss, stats = future_write_loss(logits, labels, valid, loss_weight=0.1)
    assert float(loss) == 0.0
    for value in stats.values():
        assert torch.is_floating_point(value)


if __name__ == '__main__':
    fns = [v for k, v in sorted(globals().items())
           if k.startswith('test_') and callable(v)]
    for fn in fns:
        fn()
        print(f'PASS {fn.__name__}')
    print(f'{len(fns)} tests passed')
