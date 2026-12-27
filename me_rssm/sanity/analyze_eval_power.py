#!/usr/bin/env python3
"""How much can our protocol actually resolve?  (CPU only, no new val.)

The complaint this answers: "changing the network feels like rolling dice and
there is no honest yardstick for whether a module beat the baseline -- is the
ep12-16 window mean even useful?"

Three facts decide that, and all three are measurable from the val curves we
already have:

1. **Noise floor.**  The three same-recipe baselines differ ONLY by seed, so the
   spread of any estimator across them is pure run-to-run noise.  A module claim
   below that spread is unprovable no matter how the mean is computed.
2. **Effective sample size.**  Consecutive epochs of one run are highly
   correlated (slow weights, same val frames), so a k-epoch window is NOT k
   independent samples; n_eff = k / (1 + 2*sum(rho_lag)) is what the window mean
   is really worth.
3. **Window sensitivity.**  If moving the same-width window by a few epochs moves
   the arm-vs-baseline delta more than the delta itself, the estimator is
   measuring the training phase, not the method.

Read-only: parses ``*.log.json`` val records via gpmsf_unified_caliber.val_rows.
"""
import argparse
import json
import math
import sys
from pathlib import Path
from statistics import mean, stdev

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gpmsf_unified_caliber import val_rows, PK  # noqa: E402

Z_A, Z_B = 1.959964, 0.841621          # two-sided 0.05, power 0.80
N_PER_GROUP_FACTOR = 2 * (Z_A + Z_B) ** 2   # 15.698 for the two-sample t form


def series(run_dir, metric):
    rows = val_rows(run_dir)
    key = PK + metric
    return {e: rows[e][key] for e in sorted(rows) if key in rows[e]}


def window_mean(series_d, win):
    vals = [series_d[e] for e in win if e in series_d]
    return (mean(vals) if vals else None), len(vals)


def autocorr(vals, max_lag):
    n = len(vals)
    mu = mean(vals)
    var = sum((v - mu) ** 2 for v in vals)
    out = []
    for lag in range(1, max_lag + 1):
        if n - lag < 3:
            out.append(None)
            continue
        num = sum((vals[i] - mu) * (vals[i + lag] - mu) for i in range(n - lag))
        out.append(num / var if var else None)
    return out


def n_eff(rhos, k):
    s = sum(r for r in rhos[:k - 1] if r is not None)
    return k / (1 + 2 * s)


def pearson(xs, ys):
    mx, my = mean(xs), mean(ys)
    num = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    dx = math.sqrt(sum((a - mx) ** 2 for a in xs))
    dy = math.sqrt(sum((b - my) ** 2 for b in ys))
    return num / (dx * dy) if dx and dy else None


def fmt(v, nd=3):
    return '-' if v is None else ('%.*f' % (nd, v))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--base', action='append', required=True, help='label=dir (same recipe, different seed)')
    ap.add_argument('--arm', action='append', default=[], help='label=dir')
    ap.add_argument('--metrics', nargs='+', default=['Overall_3D_moderate', 'Car_3D_moderate_strict'])
    ap.add_argument('--window', nargs=2, type=int, default=[12, 16])
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    bases = {s.split('=', 1)[0]: s.split('=', 1)[1] for s in args.base}
    arms = {s.split('=', 1)[0]: s.split('=', 1)[1] for s in args.arm}
    win = list(range(args.window[0], args.window[1] + 1))
    report = dict(window=dict(start=args.window[0], end=args.window[1], epochs=win), metrics={},
                  bases=list(bases), arms=list(arms), status='running')
    Path(args.out).write_text(json.dumps(report, indent=2))

    for metric in args.metrics:
        b = {lab: series(d, metric) for lab, d in bases.items()}
        a = {lab: series(d, metric) for lab, d in arms.items()}
        common = sorted(set.intersection(*[set(v) for v in b.values()]))
        m = dict()

        # ---- 1. estimator noise floor (same-recipe baselines) --------------
        estimators = {}
        for e in common:
            estimators['single_ep%02d' % e] = {lab: v[e] for lab, v in b.items()}
        for lo, hi in ((6, 10), (10, 14), (12, 16), (14, 18), (16, 20), (17, 21)):
            estimators['win_ep%02d_%02d' % (lo, hi)] = {
                lab: window_mean(v, range(lo, hi + 1))[0] for lab, v in b.items()}
        estimators['all_epoch_mean_ep%02d_%02d' % (common[0], common[-1])] = {
            lab: window_mean(v, common)[0] for lab, v in b.items()}
        estimators['all_epoch_peak'] = {lab: max(v.values()) for lab, v in b.items()}
        rows = {}
        for name, per in estimators.items():
            vals = [per[lab] for lab in bases]
            sd = stdev(vals) if len(vals) > 1 else 0.0
            rows[name] = dict(per_seed=per, mean=mean(vals), sd=sd,
                              resolution_3v3=2.776 * sd * math.sqrt(2 / 3))
        m['noise_floor'] = rows

        # ---- 2. effective sample size of a k-epoch window ------------------
        rho_rows = {}
        for lab, v in b.items():
            vals = [v[e] for e in common]
            rhos = autocorr(vals, 4)
            rho_rows[lab] = dict(rho=rhos, n_eff_win5=n_eff(rhos, 5))
        m['autocorrelation'] = rho_rows

        # cross-run correlation at matched epochs (how much pairing buys)
        labs = list(bases)
        cross = {}
        for i in range(len(labs)):
            for j in range(i + 1, len(labs)):
                xs = [b[labs[i]][e] for e in common]
                ys = [b[labs[j]][e] for e in common]
                cross['%s_vs_%s' % (labs[i], labs[j])] = pearson(xs, ys)
        for alab, av in a.items():                     # how correlated is an ARM with a baseline?
            for blab in bases:
                cross['%s_vs_%s' % (alab, blab)] = pearson(
                    [av[e] for e in common], [b[blab][e] for e in common])
        m['cross_run_corr_at_matched_epochs'] = cross

        # ---- 3. window sensitivity of the arms ----------------------------
        sens = {}
        for lab, v in list(a.items()) + list(b.items()):
            per_win = {}
            for lo, hi in ((6, 10), (8, 12), (10, 14), (12, 16), (14, 18), (16, 20), (17, 21)):
                per_win['ep%02d_%02d' % (lo, hi)] = window_mean(v, range(lo, hi + 1))[0]
            sens[lab] = per_win
        deltas = {}
        for lab in a:
            deltas[lab] = {}
            for key in next(iter(sens.values())):
                av = sens[lab][key]
                bvs = [sens[bl][key] for bl in bases]
                deltas[lab][key] = dict(arm=av, base_mean=mean(bvs), delta=av - mean(bvs),
                                        base_sd=stdev(bvs))
        m['window_sensitivity'] = dict(values=sens, deltas=deltas)

        # ---- 4. power: how many seeds to detect delta at 80% --------------
        sd = rows['win_ep%02d_%02d' % (args.window[0], args.window[1])]['sd']
        rho_bar = mean([r for lab in bases for r in rho_rows[lab]['rho'] if r is not None])
        rho_cross = mean([v for v in cross.values() if v is not None])
        power = {}
        for delta in (0.5, 1.0, 2.0, 3.0, 5.0):
            n_unpaired = N_PER_GROUP_FACTOR * sd ** 2 / delta ** 2
            sd_paired = math.sqrt(max(2 * sd ** 2 * (1 - rho_cross), 1e-9))
            n_paired = (Z_A + Z_B) ** 2 * sd_paired ** 2 / delta ** 2
            power['delta_%.1f' % delta] = dict(
                n_per_group_unpaired=n_unpaired, n_pairs_paired=n_paired)
        m['power'] = dict(window_sd=sd, mean_autocorr_lag1_4=rho_bar,
                          mean_cross_run_corr=rho_cross, table=power)
        # ---- 5. seed-null calibration (the honest yardstick) --------------
        # Every estimator is recomputed as a LEAVE-ONE-OUT paired delta inside
        # the same-recipe baseline family.  Those three numbers ARE what "a pure
        # seed change" looks like under this estimator; an arm claim smaller
        # than their spread is not evidence of improvement.
        n_eff_w = mean([r['n_eff_win5'] for r in rho_rows.values()])
        calib = dict(n_eff_window=n_eff_w, null={}, arms={})
        for i, lab in enumerate(bases):
            others = [l for l in bases if l != lab]
            per_ep = [b[lab][e] - mean([b[o][e] for o in others]) for e in common]
            wm_self = window_mean(b[lab], win)[0]
            wm_others = [window_mean(b[o], win)[0] for o in others]
            calib['null'][lab] = dict(
                per_epoch_mean=mean(per_ep), per_epoch_pos=sum(1 for x in per_ep if x > 0),
                n_epochs=len(per_ep), window_delta=wm_self - mean(wm_others),
                per_epoch_t=mean(per_ep) / (stdev(per_ep) / math.sqrt(len(per_ep))) if len(per_ep) > 2 else None)
        null_ep = [calib['null'][l]['per_epoch_mean'] for l in bases]
        null_wm = [calib['null'][l]['window_delta'] for l in bases]
        calib['null_spread'] = dict(
            per_epoch_sd=stdev(null_ep), per_epoch_range=max(null_ep) - min(null_ep),
            window_sd=stdev(null_wm), window_range=max(null_wm) - min(null_wm))
        for lab, v in a.items():
            per_ep = [v[e] - mean([b[o][e] for o in bases]) for e in common]
            wm_arm = window_mean(v, win)[0]
            wm_base = mean([window_mean(b[o], win)[0] for o in bases])
            calib['arms'][lab] = dict(
                per_epoch_mean=mean(per_ep), per_epoch_pos=sum(1 for x in per_ep if x > 0),
                n_epochs=len(per_ep), window_delta=wm_arm - wm_base,
                z_per_epoch=(mean(per_ep) / calib['null_spread']['per_epoch_sd']
                             if calib['null_spread']['per_epoch_sd'] else None),
                z_window=(wm_arm - wm_base) / calib['null_spread']['window_sd']
                if calib['null_spread']['window_sd'] else None,
                outside_null_per_epoch=mean(per_ep) > max(null_ep),
                outside_null_window=(wm_arm - wm_base) > max(null_wm))
        m['seed_null_calibration'] = calib

        report['metrics'][metric] = m

    report['status'] = 'ok'
    Path(args.out).write_text(json.dumps(report, indent=2, default=float) + '\n')

    # ---------------- console ----------------
    for metric, m in report['metrics'].items():
        print('\n' + '=' * 78)
        print('METRIC %s' % metric)
        print('== 1. estimator noise floor (3 same-recipe baselines = pure seed noise)')
        print('| estimator | s0 | s1 | s2 | mean | sd | 3v3 resolution |')
        print('|---|---:|---:|---:|---:|---:|---:|')
        labs = list(bases)
        for name, r in m['noise_floor'].items():
            print('| %s | %s | %s | %s | %s | %s | ±%s |' % (
                name, *[fmt(r['per_seed'][l], 2) for l in labs], fmt(r['mean'], 2),
                fmt(r['sd'], 2), fmt(r['resolution_3v3'], 2)))
        print('\n== 2. epoch-to-epoch autocorrelation / effective n of a 5-epoch window')
        for lab, r in m['autocorrelation'].items():
            print('  %-12s rho(lag1..4)=%s  n_eff(win5)=%.2f' % (
                lab, [None if x is None else round(x, 2) for x in r['rho']], r['n_eff_win5']))
        print('  cross-run corr at matched epochs: %s' % {
            k: (None if v is None else round(v, 3))
            for k, v in m['cross_run_corr_at_matched_epochs'].items()})
        print('\n== 3. window sensitivity of the arm-vs-baseline delta')
        for lab, per in m['window_sensitivity']['deltas'].items():
            print('  %s:' % lab)
            for key, d in per.items():
                star = '  <-- current caliber' if key == 'ep%d_%d' % (args.window[0], args.window[1]) else ''
                print('    %-10s arm %s  base %s  delta %+s  (base sd %s)%s' % (
                    key, fmt(d['arm'], 2), fmt(d['base_mean'], 2), fmt(d['delta'], 2),
                    fmt(d['base_sd'], 2), star))
        p = m['power']
        print('\n== 4. seeds needed (80%% power, alpha 0.05)   window_sd=%.3f  mean rho=%.3f  cross-run rho=%.3f'
              % (p['window_sd'], p['mean_autocorr_lag1_4'], p['mean_cross_run_corr']))
        print('| effect to detect | n per group (unpaired) | n pairs (epoch-paired) |')
        print('|---|---:|---:|')
        for k, v in p['table'].items():
            print('| %s | %.1f | %.1f |' % (k, v['n_per_group_unpaired'], v['n_pairs_paired']))
        c = m['seed_null_calibration']
        print('\n== 5. seed-null calibration: what does a PURE SEED CHANGE look like?')
        print('   (leave-one-out paired deltas inside the same-recipe baseline family; n_eff(win5)=%.2f)'
              % c['n_eff_window'])
        print('| series | per-epoch mean delta | pos/n | window delta |')
        print('|---|---:|---:|---:|')
        for lab, r in c['null'].items():
            print('| NULL %s | %+s | %d/%d | %+s |' % (lab, fmt(r['per_epoch_mean'], 3),
                                                      r['per_epoch_pos'], r['n_epochs'],
                                                      fmt(r['window_delta'], 3)))
        for lab, r in c['arms'].items():
            print('| ARM  %s | %+s | %d/%d | %+s |' % (lab, fmt(r['per_epoch_mean'], 3),
                                                      r['per_epoch_pos'], r['n_epochs'],
                                                      fmt(r['window_delta'], 3)))
        s = c['null_spread']
        print('   seed-null spread: per-epoch sd %.3f (range %.3f) | window sd %.3f (range %.3f)'
              % (s['per_epoch_sd'], s['per_epoch_range'], s['window_sd'], s['window_range']))
        for lab, r in c['arms'].items():
            print('   %-8s z(per-epoch)=%+s  z(window)=%+s  outside null range: per-epoch=%s window=%s'
                  % (lab, fmt(r['z_per_epoch'], 2), fmt(r['z_window'], 2),
                     r['outside_null_per_epoch'], r['outside_null_window']))
    print('\n[json] %s' % args.out)


if __name__ == '__main__':
    main()
