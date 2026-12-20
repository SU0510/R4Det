from me_rssm.sanity.probe_compact_world_prediction import decide_verdict


def test_compact_world_verdict_bands():
    assert decide_verdict(0.03, 0.56, 1.5) == 'PASS'
    assert decide_verdict(0.00, 0.52, 1.05) == 'PARTIAL'
    assert decide_verdict(0.00, 0.45, 1.05) == 'FAIL'
    assert decide_verdict(0.03, 0.49, 0.90) == 'FAIL'

