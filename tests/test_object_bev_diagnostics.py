"""CPU contracts for the read-only ObjectBEV ep12 diagnostic proxies."""

import importlib.util
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    'object_bev_ep12_diagnostics',
    ROOT / 'me_rssm/sanity/diagnose_object_bev_rssm_ep12.py')
DIAG = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(DIAG)


def _box(x, y, label=0):
    return np.array([x, y, 1.0, 2.0, 1.5, 1.6, 0.0], dtype=np.float32)


def test_rotated_iou_and_query_gt_proxy_match():
    query = DIAG._anchors_bev(np.array([
        [0.0, 0.0, 0.0, np.log(2.0), np.log(4.5), np.log(1.7), 0.0, 1.0],
        [20.0, 0.0, 0.0, np.log(2.0), np.log(4.5), np.log(1.7), 0.0, 1.0],
    ], dtype=np.float32))
    assert abs(DIAG.bev_iou(query[0], query[0]) - 1.0) < 1e-6
    matches = DIAG.match_queries_to_gt(
        query, np.array([0, 1]), np.stack([_box(0, 0), _box(20, 0)]),
        np.array([0, 1]))
    assert matches.tolist() == [0, 1]


def test_geometry_track_proxy_preserves_only_adjacent_motion():
    boxes = [
        np.stack([_box(0, 0), _box(10, 0)]),
        np.stack([_box(0.5, 0), _box(10.5, 0)]),
        np.stack([_box(1.0, 0), _box(11.0, 0)]),
    ]
    labels = [np.array([0, 1]), np.array([0, 1]), np.array([0, 1])]
    tracks = DIAG.track_geometry_proxy(boxes, labels)
    assert tracks[0][0] == tracks[1][0] == tracks[2][0]
    assert tracks[0][1] == tracks[1][1] == tracks[2][1]
    assert tracks[0][0] != tracks[0][1]


def test_history_shuffle_changes_only_content_of_valid_slots():
    state = {
        'anchor': torch.arange(6, dtype=torch.float32).reshape(1, 3, 2),
        'feature': torch.tensor([[[1.], [2.], [3.]]]),
        'h': torch.tensor([[[1.], [2.], [3.]]]),
        'z': torch.tensor([[[1.], [2.], [3.]]]),
        'confidence': torch.tensor([[0.1, 0.2, 0.3]]),
        'slot_id': torch.tensor([[4, 5, 6]]),
        'valid': torch.tensor([[False, True, True]]),
        'next_id': torch.tensor([7]),
    }
    shuffled = DIAG.shuffle_history_state(state, [0], 1, seed=9)
    assert torch.equal(shuffled['anchor'], state['anchor'])
    assert torch.equal(shuffled['slot_id'], state['slot_id'])
    assert torch.equal(shuffled['valid'], state['valid'])
    assert shuffled['h'][0, 0].item() == state['h'][0, 0].item()
    assert sorted(shuffled['h'][0, 1:, 0].tolist()) == [2.0, 3.0]


def test_batch_sequence_strips_only_loader_singleton():
    frames = [{'sample_idx': 0}] * 3
    assert DIAG._batch_sequence([[frames]], 1, 3) == [frames]
    assert DIAG._batch_sequence([[frames, frames]], 2, 3) == [frames, frames]


def test_query_slot_ids_follow_compacted_history_not_query_position():
    class Model:
        num_queries = 4
        num_memory = 2
        init_anchors = torch.zeros(4, 2)
    state = {
        'valid': torch.tensor([[False, True, False, True]]),
        'slot_id': torch.tensor([[9, 11, 12, 13]]),
        'next_id': torch.tensor([20]),
    }
    slots = DIAG._query_slot_ids(Model(), state, 1)[0]
    assert slots.tolist() == [11, 13, 20, 21]


def test_missed_gt_history_proxy_uses_previous_frame_not_current_id():
    anchor = np.array(
        [0.0, 0.0, 0.0, np.log(2.0), np.log(4.5), np.log(1.7), 0.0, 1.0],
        dtype=np.float32)
    sequence = []
    for center in (0.0, 0.5, 1.0):
        sequence.append({
            'frame_valid': True,
            'anchors': anchor[None, :],
            'classes': np.array([0], dtype=np.int64),
            'confidence': np.array([0.9], dtype=np.float32),
            'query_valid': np.array([True]),
            'query_slot_ids': np.array([0], dtype=np.int64),
            'selected_query_indices': np.array([0], dtype=np.int64),
            'gt_boxes': np.array([_box(center, 0.0)]),
            'gt_labels': np.array([0], dtype=np.int64),
        })
    outputs = [{'pts_bbox': {
        'boxes_3d': torch.empty((0, 7)),
        'scores_3d': torch.empty(0),
        'labels_3d': torch.empty(0, dtype=torch.long),
    }}]
    result = DIAG.analyze_query_records([sequence], outputs)
    missed = result['missed_gt_coverage']['overall']
    assert missed['gt'] == 1
    assert missed['missed'] == 1
    assert missed['covered_any'] == 1
    assert missed['entered_history'] == 1
    assert missed['retained'] == 1
    assert missed['evicted'] == 0


def test_box_change_counter_accounts_for_removed_and_added():
    def result(boxes):
        return {'pts_bbox': {
            'boxes_3d': boxes,
            'labels_3d': torch.zeros(len(boxes), dtype=torch.long),
        }}
    reference = [result(torch.from_numpy(np.stack([_box(0, 0)])))]
    changed = [result(torch.from_numpy(np.stack([_box(0.2, 0), _box(10, 0)])))]
    stats = DIAG.compare_box_outputs(reference, changed)
    pedestrian = stats['Pedestrian']
    assert pedestrian['normal'] == 1
    assert pedestrian['counterfactual'] == 2
    assert pedestrian['matched'] == 1
    assert pedestrian['added'] == 1
    assert pedestrian['removed'] == 0
