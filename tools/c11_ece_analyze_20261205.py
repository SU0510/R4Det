"""C11 ECE analysis: aggregate per-frame accumulators into calibration
readouts (2026-12-05).

Reads the c11_ece_score_dump frames (val_*.npz) of one arm and produces:
  - overall + per-class ECE/MCE (15 equal-width bins) for the (anchor,class)
    calibration unit, targets IoU>=0.1 and >=0.3, all-candidates scope and
    positives-only scope, plus the max-class variant
  - reliability diagram data (bin conf/acc/count per class)
  - ranking readouts: mean IoU@100 under score-ranking vs IoU-ranking,
    spearman(pmax, iou_dec) on top rows
  - signed calibration error (mean conf - mean acc) per class
Usage:
  python -I tools/c11_ece_analyze_20261205.py --dump-dir <dir> --out <json>
"""
import argparse
import glob
import json
import os

for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_v, '4')
import numpy as np  # noqa: E402

CLASSES = ('Pedestrian', 'Cyclist', 'Car', 'Truck')
N_BINS = 15


def ece_from_bins(bins, conf, corr):
    """bins/conf/corr: (C, N_BINS) sums. Returns per-class ece, mce, signed
    calibration error, and reliability diagram rows."""
    out = {}
    n_cls = bins.shape[0]
    for c in range(n_cls):
        n = bins[c].sum()
        if n == 0:
            out[CLASSES[c] if c < 4 else str(c)] = None
            continue
        acc = corr[c] / np.maximum(bins[c], 1)
        cf = conf[c] / np.maximum(bins[c], 1)
        w = bins[c] / n
        ece = float((w * np.abs(acc - cf)).sum())
        mce = float(np.max(np.abs(acc - cf) * (bins[c] > 0)))
        signed = float((w * (cf - acc)).sum())
        rows = [{'bin_lo': i / N_BINS, 'bin_hi': (i + 1) / N_BINS,
                 'count': int(bins[c][i]), 'conf': float(cf[i]),
                 'acc': float(acc[i])} for i in range(N_BINS)]
        out[CLASSES[c] if c < 4 else str(c)] = {
            'ece': ece, 'mce': mce, 'signed_calib_err': signed,
            'n': int(n), 'reliability': rows}
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dump-dir', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--tau', type=float, default=0.1)
    args = p.parse_args()

    files = sorted(glob.glob(os.path.join(args.dump_dir, 'frames',
                                          'val_*.npz')))
    keys_bins = {}
    top100_bins = np.zeros(N_BINS)
    top100_conf = np.zeros(N_BINS)
    top100_corr = np.zeros(N_BINS)
    top100_cls_bins = {c: np.zeros(N_BINS) for c in range(4)}
    top100_cls_conf = {c: np.zeros(N_BINS) for c in range(4)}
    top100_cls_corr = {c: np.zeros(N_BINS) for c in range(4)}
    n_disagree_top100 = 0
    n_top100 = 0
    rank_rows = []
    meta_rows = []
    for f in files:
        d = np.load(f)
        for k in d.files:
            if k.startswith('ece_') and k.endswith('_bins'):
                base = k[4:-5]
                if base not in keys_bins:
                    keys_bins[base] = {'bins': 0, 'conf': 0, 'corr': 0,
                                       'per_frame_ece': []}
                b = d[f'ece_{base}_bins']
                cf = d[f'ece_{base}_conf']
                cr = d[f'ece_{base}_corr']
                keys_bins[base]['bins'] = keys_bins[base]['bins'] + b
                keys_bins[base]['conf'] = keys_bins[base]['conf'] + cf
                keys_bins[base]['corr'] = keys_bins[base]['corr'] + cr
                # per-frame ECE for dispersion
                if b.ndim == 1:
                    if b.sum() > 0:
                        a1 = cr / np.maximum(b, 1)
                        c1 = cf / np.maximum(b, 1)
                        keys_bins[base]['per_frame_ece'].append(
                            float(np.abs(a1 - c1).mean()))
                else:
                    n = b.sum(axis=1, keepdims=True)
                    if (n > 0).any():
                        acc = cr / np.maximum(b, 1)
                        cfv = cf / np.maximum(b, 1)
                        w = b / np.maximum(n, 1)
                        ece_fr = (w * np.abs(acc - cfv)).sum(axis=1)
                        keys_bins[base]['per_frame_ece'].extend(
                            ece_fr[n[:, 0] > 0].tolist())
        # deployment-relevant ECE: top-100 by pmax among saved rows
        # (true per-frame top-100 by score; saved rows contain the true
        # top-300 by score, so this is exact)
        pm = d['pmax'].astype(np.float64)
        idec = d['iou_dec'].astype(np.float64)
        cmax = d['cmax'].astype(np.int64)
        acl = d['anchor_cls'].astype(np.int64)
        k = min(100, len(pm))
        tidx = np.argsort(-pm, kind='mergesort')[:k]
        agree = cmax[tidx] == acl[tidx]
        n_disagree_top100 += int((~agree).sum())
        n_top100 += k
        for i in tidx[agree]:
            y = 1.0 if idec[i] >= args.tau else 0.0
            b = min(int(pm[i] * N_BINS), N_BINS - 1)
            top100_bins[b] += 1
            top100_conf[b] += pm[i]
            top100_corr[b] += y
            c = int(cmax[i])
            top100_cls_bins[c][b] += 1
            top100_cls_conf[c][b] += pm[i]
            top100_cls_corr[c][b] += y
        rank_rows.append({
            's100': float(d['rank_mean_iou_at100_by_score']),
            'i100': float(d['rank_mean_iou_at100_by_iou']),
            'sp_union': float(d['rank_spearman_pmax_ioudec_union']),
            'sp_top1k': float(d['rank_spearman_pmax_ioudec_top1k']),
            'M': int(d['meta_num_gt']), 'n_loc': int(d['meta_n_loc'])})

    results = {'meta': {'dump_dir': args.dump_dir, 'n_frames': len(files),
                        'tau': args.tau, 'n_bins': N_BINS},
               'calibration': {}, 'ranking': {}}
    # deployment top-100 calibration (argmax-class candidates only)
    n = top100_bins.sum()
    if n > 0:
        acc = top100_corr / np.maximum(top100_bins, 1)
        cf = top100_conf / np.maximum(top100_bins, 1)
        w = top100_bins / n
        results['calibration']['top100_deploy'] = {
            'n': int(n), 'n_frames': len(files),
            'class_disagree_rate': float(n_disagree_top100 / max(n_top100, 1)),
            'ece': float((w * np.abs(acc - cf)).sum()),
            'mce': float(np.max(np.abs(acc - cf) * (top100_bins > 0))),
            'signed_calib_err': float((w * (cf - acc)).sum()),
            'mean_score': float((w * cf).sum()),
            'pos_rate': float(top100_corr.sum() / n),
            'reliability': [
                {'bin_lo': i / N_BINS, 'bin_hi': (i + 1) / N_BINS,
                 'count': int(top100_bins[i]), 'conf': float(cf[i]),
                 'acc': float(acc[i])} for i in range(N_BINS)]}
        per_cls = {}
        for c in range(4):
            nb = top100_cls_bins[c]
            if nb.sum() == 0:
                continue
            a2 = top100_cls_corr[c] / np.maximum(nb, 1)
            c2 = top100_cls_conf[c] / np.maximum(nb, 1)
            w2 = nb / nb.sum()
            per_cls[CLASSES[c]] = {
                'n': int(nb.sum()), 'ece': float((w2 * np.abs(a2 - c2)).sum()),
                'signed_calib_err': float((w2 * (c2 - a2)).sum()),
                'pos_rate': float(top100_cls_corr[c].sum() / nb.sum())}
        results['calibration']['top100_deploy_by_class'] = per_cls
    for base, acc in keys_bins.items():
        b = np.asarray(acc['bins'])
        cf = np.asarray(acc['conf'])
        cr = np.asarray(acc['corr'])
        if b.ndim == 1:
            b, cf, cr = b[None], cf[None], cr[None]
        results['calibration'][base] = ece_from_bins(b, cf, cr)
        pfe = np.array(acc['per_frame_ece'])
        results['calibration'][base + '_per_frame'] = {
            'pct50': float(np.median(pfe)), 'pct90': float(
                np.percentile(pfe, 90)) if len(pfe) else None}

    s100 = np.array([r['s100'] for r in rank_rows])
    i100 = np.array([r['i100'] for r in rank_rows])
    sp = np.array([r['sp_union'] for r in rank_rows])
    sp1k = np.array([r['sp_top1k'] for r in rank_rows])
    results['ranking'] = {
        'mean_iou_at100_by_score': float(np.mean(s100)),
        'mean_iou_at100_by_iou': float(np.mean(i100)),
        'iou_oracle_gain_at100': float(np.mean(i100 - s100)),
        'iou_oracle_gain_at100_pct50': float(np.median(i100 - s100)),
        'frames_score_better': int((s100 > i100).sum()),
        'spearman_union_pct50': float(np.nanmedian(sp)),
        'spearman_top1k_pct50': float(np.nanmedian(sp1k)),
        'n_frames': int(len(s100)),
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(results, f, indent=2)
    print(json.dumps({'ranking': results['ranking']}, indent=2))
    for base in results['calibration']:
        if base.endswith('_per_frame'):
            continue
        cal = results['calibration'][base]
        if not isinstance(cal, dict) or 'ece' in cal:
            v = cal.get('ece') if isinstance(cal, dict) else None
            print(base, '-> ece', None if v is None else round(v, 4))
            continue
        summ = {k: (round(v['ece'], 4) if isinstance(v, dict) and v else None)
                for k, v in cal.items()}
        print(base, '->', summ)


if __name__ == '__main__':
    main()
