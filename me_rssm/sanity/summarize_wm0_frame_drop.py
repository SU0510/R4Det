#!/usr/bin/env python3
"""Summarize WM-0 k=0/1/2 AP retention and hook provenance."""

import argparse
import json
import math
from pathlib import Path

OVERALL = 'pts_bbox/KITTI/Overall_3D_moderate'
OVERALL_BEV = 'pts_bbox/KITTI/Overall_BEV_moderate'
OVERALL_2D = 'pts_bbox/KITTI/Overall_2D_moderate'


def _value(payload, key):
    if key in payload:
        return float(payload[key])
    suffix = key.split('/', 1)[-1]
    hits = [float(v) for k, v in payload.items()
            if k.endswith('/' + suffix) or k.endswith('/' + key)]
    if len(hits) != 1:
        raise KeyError('could not resolve %s uniquely in AP payload' % key)
    return hits[0]


def _finite_count(payload):
    values = [v for v in payload.values()
              if isinstance(v, (int, float)) and not isinstance(v, bool)]
    return sum(math.isfinite(float(v)) for v in values), len(values)


def _load_report(path):
    if path is None:
        return None
    with open(path) as handle:
        return json.load(handle)


def verdict(k0, drop):
    ratio = drop[OVERALL] / k0[OVERALL]
    bev_delta = drop[OVERALL_BEV] - k0[OVERALL_BEV]
    two_d_delta = drop[OVERALL_2D] - k0[OVERALL_2D]
    if ratio >= 0.75 and bev_delta >= -1.0 and two_d_delta >= -1.0:
        label = 'PRIOR_USE_STRONG'
    elif ratio >= 0.50:
        label = 'PRIOR_USE_PARTIAL'
    else:
        label = 'PRIOR_USE_CLOSED'
    return dict(
        verdict=label,
        overall_3d_retention=ratio,
        overall_bev_delta=bev_delta,
        overall_2d_delta=two_d_delta,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--k0', required=True)
    parser.add_argument('--k1', required=True)
    parser.add_argument('--k2', required=True)
    parser.add_argument('--report0')
    parser.add_argument('--report1')
    parser.add_argument('--report2')
    parser.add_argument('--latent-probe')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()

    paths = dict(k0=args.k0, k1=args.k1, k2=args.k2)
    payloads = {}
    for name, path in paths.items():
        with open(path) as handle:
            payloads[name] = json.load(handle)

    summary = {}
    for name, payload in payloads.items():
        finite, total = _finite_count(payload)
        summary[name] = dict(
            ap=payload,
            overall=dict(
                overall_3d_moderate=_value(payload, OVERALL),
                overall_bev_moderate=_value(payload, OVERALL_BEV),
                overall_2d_moderate=_value(payload, OVERALL_2D),
            ),
            finite_metric_count=finite,
            metric_count=total,
            report=_load_report(getattr(args, 'report' + name[1:])),
        )

    baseline = summary['k0']['ap']
    for name in ('k1', 'k2'):
        drop = summary[name]['ap']
        summary[name]['retention'] = verdict(baseline, drop)

    output = dict(
        experiment='WM-0 prior-use frame-drop summary',
        source_paths={name: str(Path(path).resolve())
                      for name, path in paths.items()},
        summary=summary,
        primary=summary['k1']['retention'],
    )
    if args.latent_probe:
        with open(args.latent_probe) as handle:
            latent = json.load(handle)
        output['latent_probe'] = dict(
            path=str(Path(args.latent_probe).resolve()),
            verdict_same_frame=latent.get('verdict_same_frame'),
            verdict_next_frame=latent.get('verdict_next_frame'),
            verdict_two_step=latent.get('verdict_two_step'),
        )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w') as handle:
        json.dump(output, handle, indent=2, sort_keys=True)
    print(json.dumps(output['primary'], indent=2, sort_keys=True))
    print('[json] %s' % out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
