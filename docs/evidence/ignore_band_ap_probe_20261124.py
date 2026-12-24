"""Oracle AP headroom of the assigner's ignore band (CPU, read-only).

Question before any CDN-style hard-negative training: if every final detection
whose same-class IoU lies in the assigner's ignore band
(neg_iou_thr <= IoU < pos_iou_thr) were suppressed, how much AP would move?
This is an oracle gate, not a deployable rule; it bounds the training target.

Assigner thresholds from the official config:
  Ped/Cyc: neg 0.20, pos 0.35
  Car/Truck: neg 0.35, pos 0.50
AP thresholds: Ped/Cyc 0.25, Car/Truck 0.50 (3D IoU).
"""
import json
import os
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
import numpy as np
import torch

DUMP = ('/data/lurui/source/r4det_laca_sgcb_20261105/'
        'diagnostics_20261108/probe5_death_chain/probe5_dump.npz')
OUT = '/home/lurui/workspace/R4Det/docs/evidence/ignore_band_ap_probe_20261124.json'
CLASSES = ['Pedestrian', 'Cyclist', 'Car', 'Truck']
AP_THR = {'Pedestrian': 0.25, 'Cyclist': 0.25, 'Car': 0.50, 'Truck': 0.50}
NEG = {'Pedestrian': 0.20, 'Cyclist': 0.20, 'Car': 0.35, 'Truck': 0.35}
POS = {'Pedestrian': 0.35, 'Cyclist': 0.35, 'Car': 0.50, 'Truck': 0.50}


def load():
    z = np.load(DUMP)
    frames = []
    for k in range(len(z['sample_idx'])):
        f = '%05d' % k
        frames.append(dict(
            det=torch.tensor(z['final7_f' + f]).float(),
            lab=torch.tensor(z['finallab_f' + f]).long(),
            sc=z['finalsc_f' + f].astype(np.float64),
            gt=torch.tensor(z['gt7_f' + f]).float(),
            gl=torch.tensor(z['gtlab_f' + f]).long(),
        ))
    return frames


def cache_iou(frames):
    from mmdet3d.core.bbox import LiDARInstance3DBoxes
    cache = []
    for fr in frames:
        per = []
        for ci in range(4):
            dm = fr['lab'] == ci
            gm = fr['gl'] == ci
            if int(dm.sum()) and int(gm.sum()):
                ov = LiDARInstance3DBoxes.overlaps(
                    LiDARInstance3DBoxes(fr['det'][dm]),
                    LiDARInstance3DBoxes(fr['gt'][gm])).numpy()
                best, bi = ov.max(1), ov.argmax(1)
            else:
                best = np.zeros(int(dm.sum()), np.float32)
                bi = np.full(int(dm.sum()), -1, np.int64)
            per.append((best, bi))
        cache.append(per)
    return cache


def rows(frames, cache, ci):
    out = []
    for fi, fr in enumerate(frames):
        dm = fr['lab'] == ci
        if not int(dm.sum()):
            continue
        best, bi = cache[fi][ci]
        sc = fr['sc'][dm]
        for j in range(len(sc)):
            out.append(dict(fi=fi, score=float(sc[j]), iou=float(best[j]),
                            gt=int(bi[j])))
    out.sort(key=lambda r: -r['score'])
    return out


def ap(rows, total_gt, thr, drop_band=None):
    used = set(); tp = fp = 0; pts = []
    dropped = 0
    for r in rows:
        if drop_band is not None:
            lo, hi = drop_band
            if lo <= r['iou'] < hi:
                dropped += 1
                continue
        ok = r['iou'] >= thr and r['gt'] >= 0 and (r['fi'], r['gt']) not in used
        if ok:
            used.add((r['fi'], r['gt'])); tp += 1
            pts.append((tp, fp))
        else:
            fp += 1
            pts.append((tp, fp))
    if not pts or total_gt == 0:
        return 0.0, dropped, tp, fp
    rec = np.array([p[0] / total_gt for p in pts])
    prec = np.array([p[0] / (p[0] + p[1]) for p in pts])
    val = float(sum((prec[rec >= r - 1e-12].max()
                     if (rec >= r - 1e-12).any() else 0.0)
                    for r in np.linspace(0, 1, 41)) / 40.0)
    return val, dropped, tp, fp


def main():
    frames = load()
    cache = cache_iou(frames)
    total_gt = {c: int(sum((fr['gl'] == i).sum() for fr in frames))
                for i, c in enumerate(CLASSES)}
    out = dict(protocol='oracle suppression of final detections with '
                        'neg_iou_thr <= same-class 3D IoU < pos_iou_thr; '
                        'post-NMS, not deployable', per_class={})
    print('=== ignore-band oracle AP ===')
    for ci, cname in enumerate(CLASSES):
        rr = rows(frames, cache, ci)
        base, _, tp0, fp0 = ap(rr, total_gt[cname], AP_THR[cname])
        band, dropped, tp1, fp1 = ap(rr, total_gt[cname], AP_THR[cname],
                                     (NEG[cname], POS[cname]))
        # score composition of the dropped band
        band_rows = [r for r in rr if NEG[cname] <= r['iou'] < POS[cname]]
        comp = {}
        for lo, hi, name in [(-1, 0.05, '<0.05'), (0.05, 0.1, '0.05-0.1'),
                             (0.1, 0.3, '0.1-0.3'), (0.3, 9.9, '>=0.3')]:
            comp[name] = sum(1 for r in band_rows if lo <= r['score'] < hi)
        out['per_class'][cname] = dict(
            n=len(rr), total_gt=total_gt[cname],
            ap_base=base, ap_drop_ignore=band, delta=band - base,
            dropped=dropped, tp_base=tp0, fp_base=fp0, tp_after=tp1, fp_after=fp1,
            band_n=len(band_rows), band_score=comp,
            neg_thr=NEG[cname], pos_thr=POS[cname], ap_thr=AP_THR[cname])
        print('%-12s base %.2f -> drop_ignore %.2f (%+0.2f) | band n=%4d %s'
              % (cname, 100*base, 100*band, 100*(band-base),
                 len(band_rows), comp))
    overall0 = np.mean([out['per_class'][c]['ap_base'] for c in CLASSES])
    overall1 = np.mean([out['per_class'][c]['ap_drop_ignore'] for c in CLASSES])
    out['overall'] = dict(ap_base=overall0, ap_drop_ignore=overall1,
                          delta=overall1 - overall0)
    print('Overall %.2f -> %.2f (%+0.2f)' % (100*overall0, 100*overall1,
                                             100*(overall1-overall0)))
    json.dump(out, open(OUT, 'w'), indent=1)
    print('written', OUT)


if __name__ == '__main__':
    main()
