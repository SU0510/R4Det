import unittest

from me_rssm.sanity.summarize_wm0_frame_drop import (
    OVERALL, OVERALL_2D, OVERALL_BEV, _finite_count, _value, verdict,
)


class SummarizeWm0Test(unittest.TestCase):
    def test_value_resolves_prefixed_metric(self):
        payload = {'pts_bbox/' + OVERALL: 12.5}
        self.assertEqual(_value(payload, OVERALL), 12.5)

    def test_finite_count_excludes_booleans(self):
        finite, total = _finite_count(dict(a=1.0, b=True, c=float('nan')))
        self.assertEqual((finite, total), (1, 2))

    def test_verdict_strong(self):
        baseline = {OVERALL: 40.0, OVERALL_BEV: 45.0, OVERALL_2D: 47.0}
        drop = {OVERALL: 31.0, OVERALL_BEV: 44.1, OVERALL_2D: 46.1}
        self.assertEqual(verdict(baseline, drop)['verdict'],
                         'PRIOR_USE_STRONG')

    def test_verdict_partial_and_closed(self):
        baseline = {OVERALL: 40.0, OVERALL_BEV: 45.0, OVERALL_2D: 47.0}
        partial = {OVERALL: 25.0, OVERALL_BEV: 42.0, OVERALL_2D: 44.0}
        closed = {OVERALL: 19.9, OVERALL_BEV: 40.0, OVERALL_2D: 42.0}
        self.assertEqual(verdict(baseline, partial)['verdict'],
                         'PRIOR_USE_PARTIAL')
        self.assertEqual(verdict(baseline, closed)['verdict'],
                         'PRIOR_USE_CLOSED')


if __name__ == '__main__':
    unittest.main()
