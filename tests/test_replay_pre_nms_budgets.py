"""Pure regression tests: no model/GPU/dataset import required."""
import ast
import copy
from pathlib import Path
import unittest


def replay_type():
    path = Path(__file__).resolve().parents[1] / 'tools/replay_pre_nms_budgets.py'
    node = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.ClassDef) and n.name == 'ReplayHead')
    scope = {'copy': copy}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), scope)
    return scope['ReplayHead']


class ReplayTest(unittest.TestCase):
    def test_same_objects_only_budget_changes_baseline_restored(self):
        class Head:
            test_cfg = dict(nms_pre=1000, max_num=300, nms_thr=.5, score_thr=0.)
            def __init__(self): self.seen = []
            def get_bboxes_single(self, cls, bbox, direction, anchors, meta, cfg, rescale, iou_scores=None):
                active = self.test_cfg if cfg is None else cfg
                self.seen.append((cls, bbox, direction, anchors, copy.deepcopy(active)))
                return ([active['nms_pre']], [.7], [2])
        head = Head(); original = head.get_bboxes_single
        objects = [object() for _ in range(4)]
        with replay_type()(head, repr, lambda x: copy.deepcopy(x)) as replay:
            result = head.get_bboxes_single(*objects, {'sample_idx': 7})
            self.assertEqual(result, ([1000], [.7], [2]))
            self.assertEqual(replay.record['sample_idx'], '7')
            self.assertEqual(set(replay.record['outputs']), {300, 500, 1000})
            self.assertEqual(replay.calls, 1)
            self.assertEqual(replay.parity_checks, 1)
            self.assertEqual([r[4]['nms_pre'] for r in head.seen], [1000, 300, 500, 1000])
            for row in head.seen:
                self.assertTrue(all(a is b for a, b in zip(objects, row[:4])))
                self.assertEqual({k: v for k, v in row[4].items() if k != 'nms_pre'},
                                 {k: v for k, v in head.test_cfg.items() if k != 'nms_pre'})
        self.assertEqual(head.get_bboxes_single, original)
        self.assertEqual(head.test_cfg['nms_pre'], 1000)

    def test_original_method_restored_on_error(self):
        class Head:
            test_cfg = dict(nms_pre=500, max_num=300)
            def get_bboxes_single(self, *args, **kwargs): return None
        head = Head(); original = head.get_bboxes_single
        with self.assertRaises(AssertionError):
            with replay_type()(head, repr, lambda x: x):
                head.get_bboxes_single(None, None, None, None, {'sample_idx': 0})
        self.assertEqual(head.get_bboxes_single, original)


if __name__ == '__main__': unittest.main()
