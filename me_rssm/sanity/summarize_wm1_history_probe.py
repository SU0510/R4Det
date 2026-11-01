#!/usr/bin/env python3
"""Apply the preregistered WM-1 M1-H / state-transplant gate to a report."""

import argparse
import json
from pathlib import Path

ORDER_ARMS = ('reverse_history', 'shuffle_history')
STATE_ARMS = ('transplant_h', 'transplant_z', 'transplant_hz')
PRIMARY_DELTA = '--primary--'
AP_MARGIN = 0.5
MIN_NON_SELF_FRACTION = 0.99


def _effect(report, arm, key=PRIMARY_DELTA):
    return report.get('ap_deltas', {}).get(arm, {}).get(key)


def temporal_verdict(report):
    identity = report.get('checks', {}).get('identity', {})
    h0_identity = identity.get('bit_exact') is True
    h0_complete = report.get('status') == 'full_val_complete'

    donor_attempted = 0
    donor_non_self = 0
    for arm in STATE_ARMS:
        transplant = (report.get('arms', {}).get(arm, {})
                      .get('metrics', {}).get('transplant', {}))
        donor_attempted += int(transplant.get('attempted_rows', 0))
        donor_non_self += int(transplant.get('non_self_rows', 0))
    donor_fraction = (None if donor_attempted == 0
                      else donor_non_self / donor_attempted)
    h0_donors = (donor_fraction is not None
                 and donor_fraction >= MIN_NON_SELF_FRACTION)

    order_effects = {arm: _effect(report, arm) for arm in ORDER_ARMS}
    state_effects = {arm: _effect(report, arm) for arm in STATE_ARMS}
    order_hits = [abs(v) >= AP_MARGIN for v in order_effects.values()
                  if isinstance(v, (int, float))]
    state_hits = [abs(v) >= AP_MARGIN for v in state_effects.values()
                  if isinstance(v, (int, float))]
    h1_order = bool(order_hits) and any(order_hits)
    h2_state = bool(state_hits) and any(state_hits)
    negative_order = any(isinstance(v, (int, float)) and v <= -AP_MARGIN
                         for v in order_effects.values())

    if not (h0_complete and h0_identity and h0_donors):
        dependence = 'INVALID'
    elif h1_order and h2_state:
        dependence = 'TEMPORAL_DEPENDENCE_PASS'
    elif h1_order or h2_state:
        dependence = 'TEMPORAL_DEPENDENCE_PARTIAL'
    else:
        dependence = 'TEMPORAL_DEPENDENCE_FAIL'

    return {
        'verdict': dependence,
        'thresholds': {
            'primary_abs_ap_delta': AP_MARGIN,
            'min_non_self_donor_fraction': MIN_NON_SELF_FRACTION,
        },
        'checks': {
            'full_val_complete': h0_complete,
            'identity_bit_exact': h0_identity,
            'donor_fraction_pass': h0_donors,
            'order_dependent': h1_order,
            'state_dependent': h2_state,
            'history_beneficial': negative_order,
        },
        'donor_fraction_non_self': donor_fraction,
        'donor_rows_attempted': donor_attempted,
        'donor_rows_non_self': donor_non_self,
        'order_ap_deltas_overall_3d': order_effects,
        'state_ap_deltas_overall_3d': state_effects,
        'bev_ap_deltas': {
            arm: _effect(report, arm,
                         'pts_bbox/KITTI/Overall_BEV_moderate')
            for arm in ORDER_ARMS + STATE_ARMS
        },
        'note': (
            'AP magnitude is the preregistered dependence gate. head/feature '
            'L2 is diagnostic only because historical §104.37 showed that '
            'L2 magnitude can be anti-correlated with AP direction. A positive '
            'order delta is dependent, not evidence of history benefit.'),
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', required=True)
    parser.add_argument('--out', required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    with open(args.report) as handle:
        report = json.load(handle)
    result = temporal_verdict(report)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w') as handle:
        json.dump(result, handle, indent=2, sort_keys=True)
        handle.write('\n')
    print('[M1-H]', result['verdict'], result['checks'])
    print('[json]', out)
    raise SystemExit(0 if result['verdict'] != 'INVALID' else 3)


if __name__ == '__main__':
    main()
