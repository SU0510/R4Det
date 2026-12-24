from me_rssm.sanity.probe_compact_action_necessity import _verdict


def _metrics(gap, win, ratio):
    return dict(
        specific_r2_gap=gap,
        element_win_rate=win,
        raw_rmse_ratio=ratio,
    )


def test_action_necessary_requires_both_controls():
    actual = _metrics(0.25, 0.75, 0.60)
    zero = _metrics(0.20, 0.72, 0.65)
    shuffled = _metrics(0.20, 0.72, 0.65)
    assert _verdict(actual, zero, shuffled) == 'ACTION_NECESSARY'


def test_action_weak_when_only_one_control_improves():
    actual = _metrics(0.25, 0.75, 0.60)
    zero = _metrics(0.20, 0.72, 0.65)
    shuffled = _metrics(0.25, 0.75, 0.60)
    assert _verdict(actual, zero, shuffled) == 'ACTION_WEAK'


def test_action_not_necessary_without_margin():
    actual = _metrics(0.25, 0.75, 0.60)
    zero = _metrics(0.24, 0.74, 0.61)
    shuffled = _metrics(0.24, 0.74, 0.61)
    assert _verdict(actual, zero, shuffled) == 'ACTION_NOT_NECESSARY'
