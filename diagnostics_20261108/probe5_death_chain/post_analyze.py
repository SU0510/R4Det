#!/usr/bin/env python
"""Probe 5 post-analysis: bucket every missed GT into anchor / score / NMS.

Reads probe5_dump.npz (written by probe5_dump.py) and reproduces probe4's
final-output matching, then for every missed GT (no same-class prediction
with 3D IoU > 0.1 in the final output) assigns ONE pre-registered bucket:

  (3) nms    : the pre-NMS candidate list (decoded topK=1000) contains a box
               with IoU > 0.1 and class-c score > 0.3, but the final output
               does not -> lost in post-processing (per-class NMS or the
               max_num=300 cross-class truncation).
  (2) score  : raw anchor max class-c score within 3 m of the GT centre is
               >= 0.05 -> anchors/spatial support exist, the score is not
               good enough to win the topK/NMS competition.
  (1) anchor : raw anchor max class-c score < 0.05 -> anchor/feature score
               gap (sub-split into no-anchor-at-all vs anchors-but-low-score).

Priority is 3 > 2 > 1 (a decisive pre-NMS match is post-processing loss).

Also reports: per-class self-check against probe4's full-val match rates,
distance strata (<20 m / 20-40 m / >40 m), radar support (points inside the
GT box) per bucket, and sub-causes inside each bucket.

Outputs: probe5_death_chain.json, probe5_death_chain.md
"""

import argparse
import json
import os

import numpy as np
import torch

from mmdet3d.core.bbox.structures.lidar_box3d import LiDARInstance3DBoxes

CLASS_NAMES = ['Pedestrian', 'Cyclist', 'Car', 'Truck']
IOU_THR = 0.1
RAW_SCORE_THR = 0.05
PRE_SCORE_THR = 0.3
NMS_BEV_THR = 0.5
PROBE4_FULL = {'Pedestrian': (967, 613, 0.634), 'Cyclist': (2051, 1804, 0.880),
               'Car': (4308, 3568, 0.828), 'Truck': (1391, 876, 0.630)}
DIST_BINS = [(0, 20), (20, 40), (40, 1e9)]
DIST_NAMES = ['<20m', '20-40m', '>40m']


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--dump', required=True)
    p.add_argument('--out-dir', required=True)
    return p.parse_args()


def iou_mat(pred, gt):
    """3D rotated IoU, (n, m). Empty inputs -> zeros."""
    if len(pred) == 0 or len(gt) == 0:
        return np.zeros((len(pred), len(gt)), np.float32)
    P = LiDARInstance3DBoxes(torch.from_numpy(np.ascontiguousarray(pred))
                             .float())
    G = LiDARInstance3DBoxes(torch.from_numpy(np.ascontiguousarray(gt))
                             .float())
    return LiDARInstance3DBoxes.overlaps(P, G).numpy()


def bev_iou_mat(pred, gt):
    """BEV rotated IoU via the 3D IoU with cz=0, h=1 on both sides."""
    if len(pred) == 0 or len(gt) == 0:
        return np.zeros((len(pred), len(gt)), np.float32)
    a = np.array(pred, dtype=np.float32, copy=True)
    b = np.array(gt, dtype=np.float32, copy=True)
    for x in (a, b):
        x[:, 2] = 0.0
        x[:, 5] = 1.0
    return iou_mat(a, b)


def halfdiag(boxes):
    if len(boxes) == 0:
        return np.zeros(0, np.float32)
    return 0.5 * np.sqrt(boxes[:, 3] ** 2 + boxes[:, 4] ** 2).astype(np.float32)


def dist_bin(d):
    for i, (lo, hi) in enumerate(DIST_BINS):
        if d <= hi:
            return DIST_NAMES[i]
    return DIST_NAMES[-1]


def classify(rec):
    if rec['pre_has_hi']:
        return 'nms'
    if rec['raw3'] >= RAW_SCORE_THR:
        return 'score'
    return 'anchor'


def main():
    args = parse_args()
    d = np.load(args.dump, allow_pickle=True)
    n = sum(1 for k in d.files if k.startswith('final7_f'))
    sample_idx = [str(s) for s in d['sample_idx']]

    missed = {c: [] for c in range(4)}
    stats = {c: dict(n_gt=0, n_pred=0, n_matched=0, frames_with_gt=0,
                     raw3_match=[], raw6_match=[], radar_match=[],
                     radar_miss=[], dist_match=[], dist_miss=[],
                     final_score=[]) for c in range(4)}
    pred_counts = {c: [] for c in range(4)}
    n_saturated = 0
    total_pred = []

    for i in range(n):
        final = d[f'final7_f{i:05d}']
        fin_lab = d[f'finallab_f{i:05d}']
        gt = d[f'gt7_f{i:05d}']
        gt_lab = d[f'gtlab_f{i:05d}']
        pre = d[f'pre7_f{i:05d}']
        pre_sc = d[f'presc_f{i:05d}']
        n_anchor = d[f'astat_n_anchor_3m_f{i:05d}']
        raw3 = d[f'astat_max_score_3m_f{i:05d}']
        raw6 = d[f'astat_max_score_6m_f{i:05d}']
        n_radar = d[f'astat_n_radar_f{i:05d}']
        fin_sc = d[f'finalsc_f{i:05d}']

        total_pred.append(len(final))
        if len(final) >= 300:
            n_saturated += 1
        for c in range(4):
            pred_counts[c].append(int((fin_lab == c).sum()))
            stats[c]['final_score'] += fin_sc[fin_lab == c].tolist()

        valid = (gt_lab >= 0) & (gt_lab < 4)
        for c in range(4):
            gm = np.where(valid & (gt_lab == c))[0]
            pm = np.where(fin_lab == c)[0]
            stats[c]['n_gt'] += int(gm.size)
            stats[c]['n_pred'] += int(pm.size)
            if gm.size:
                stats[c]['frames_with_gt'] += 1
            if gm.size == 0:
                continue
            if pm.size:
                M = iou_mat(final[pm], gt[gm])          # (n_pred, n_gt)
                best = M.max(axis=0)
            else:
                best = np.zeros(gm.size, np.float32)
            matched = best > IOU_THR
            stats[c]['n_matched'] += int(matched.sum())
            stats[c]['raw3_match'] += raw3[gm[matched]].tolist()
            stats[c]['raw6_match'] += raw6[gm[matched]].tolist()
            gd_all = np.linalg.norm(gt[gm][:, :2], axis=1)
            stats[c]['radar_match'] += n_radar[gm[matched]].tolist()
            stats[c]['radar_miss'] += n_radar[gm[~matched]].tolist()
            stats[c]['dist_match'] += gd_all[matched].tolist()
            stats[c]['dist_miss'] += gd_all[~matched].tolist()
            miss_local = np.where(~matched)[0]
            if miss_local.size == 0:
                continue

            G_miss = gt[gm[miss_local]]
            gd = np.linalg.norm(G_miss[:, :2], axis=1)

            # best final-output IoU with ANY class (confusion view)
            if len(final):
                Mf_all = iou_mat(final, G_miss)          # (F, K)
                best_all = Mf_all.max(axis=0)
                best_all_lab = fin_lab[Mf_all.argmax(axis=0)]
            else:
                best_all = np.zeros(miss_local.size, np.float32)
                best_all_lab = np.full(miss_local.size, -1, np.int64)

            hd_g = halfdiag(G_miss)
            if len(pre):
                hd_p = halfdiag(pre)
                dmat = np.linalg.norm(
                    pre[:, None, :2] - G_miss[None, :, :2], axis=2)  # (F, K)

            for k in range(miss_local.size):
                j_gt = int(gm[miss_local[k]])
                rec = dict(
                    frame=i, gt_index=j_gt, gt_class=int(c),
                    dist=float(gd[k]), dist_bin=dist_bin(float(gd[k])),
                    raw3=float(raw3[j_gt]), raw6=float(raw6[j_gt]),
                    n_anchor=int(n_anchor[j_gt]),
                    n_radar=int(n_radar[j_gt]),
                    final_best_any=float(best_all[k]),
                    final_best_any_lab=int(best_all_lab[k]),
                    pre_has_overlap=False, pre_has_hi=False,
                    pre_max_iou=0.0, pre_max_score_c=0.0,
                )
                if len(pre):
                    sel = np.where(dmat[:, k] <= hd_p + hd_g[k] + 0.5)[0]
                    if sel.size:
                        ious = iou_mat(pre[sel], G_miss[k:k + 1])[:, 0]
                        ov = ious > IOU_THR
                        if ov.any():
                            cand = sel[ov]
                            scs = pre_sc[cand, c]
                            rec['pre_has_overlap'] = True
                            rec['pre_max_iou'] = float(ious[ov].max())
                            rec['pre_max_score_c'] = float(scs.max())
                            hi = scs > PRE_SCORE_THR
                            if hi.any():
                                jb = int(np.argmax(scs))
                                rec['pre_has_hi'] = True
                                rec['pre_best_iou_hi'] = float(ious[ov][jb])
                                rec['pre_best_score_c_hi'] = float(scs[jb])
                                cbox = pre[cand[jb]].astype(np.float32)
                                rec['pre_best_box'] = cbox
                                rec['pre_best_argmax'] = int(
                                    np.argmax(pre_sc[cand[jb]]))
                                # was the candidate suppressed by a
                                # same-class final detection (BEV IoU>0.5)?
                                fl = np.where(fin_lab == rec['pre_best_argmax'])[0]
                                if fl.size:
                                    bm = bev_iou_mat(
                                        final[fl], cbox[None, :])[:, 0]
                                    rec['nms_face_bev_iou'] = float(bm.max())
                                else:
                                    rec['nms_face_bev_iou'] = 0.0
                                rec['nms_suppressed_same_class'] = bool(
                                    rec['nms_face_bev_iou'] > NMS_BEV_THR)
                rec['bucket'] = classify(rec)
                missed[c].append(rec)

    report = dict(
        probe='probe5 death chain',
        dump=os.path.abspath(args.dump),
        frames=int(n),
        sample_idx_first_last=[sample_idx[0], sample_idx[-1]]
        if sample_idx else None,
        iou_thr=IOU_THR,
        nms_bev_thr_for_suppression=NMS_BEV_THR,
        bucket_rules=dict(
            nms='pre-NMS candidate IoU>0.1 and class-c score>%.1f, absent '
                'from final output' % PRE_SCORE_THR,
            score='raw anchor max class-c score >= %.2f within 3 m'
                  % RAW_SCORE_THR,
            anchor='raw anchor max class-c score < %.2f within 3 m'
                   % RAW_SCORE_THR,
            priority='nms > score > anchor',
        ),
        self_check={}, final_output={}, death_chain={},
    )

    for c, cname in enumerate(CLASS_NAMES):
        st = stats[c]
        n_gt, n_mat = st['n_gt'], st['n_matched']
        rate = (n_mat / n_gt) if n_gt else None
        p4 = PROBE4_FULL[cname]
        recs = missed[c]
        n_miss = len(recs)

        by_bucket = {}
        for b in ('anchor', 'score', 'nms'):
            rb = [r for r in recs if r['bucket'] == b]
            by_bucket[b] = dict(
                n=len(rb),
                share=(round(len(rb) / n_miss, 4) if n_miss else None),
                by_dist={dn: sum(1 for r in rb if r['dist_bin'] == dn)
                         for dn in DIST_NAMES},
                raw3_median=(float(np.median([r['raw3'] for r in rb]))
                             if rb else None),
                raw6_median=(float(np.median([r['raw6'] for r in rb]))
                             if rb else None),
                n_radar_zero=sum(1 for r in rb if r['n_radar'] == 0),
                n_radar_median=(float(np.median([r['n_radar'] for r in rb]))
                                if rb else None),
                final_best_any_over_0p1=sum(1 for r in rb
                                            if r['final_best_any'] > IOU_THR),
            )

        nms_recs = [r for r in recs if r['bucket'] == 'nms']
        miss_raw3 = np.array([r['raw3'] for r in recs], np.float32)
        match_raw3 = np.array(st['raw3_match'], np.float32)
        sep = dict(
            n_matched=int(match_raw3.size), n_missed=int(miss_raw3.size),
            raw3_median_matched=(float(np.median(match_raw3))
                                 if match_raw3.size else None),
            raw3_p90_matched=(float(np.percentile(match_raw3, 90))
                              if match_raw3.size else None),
            raw3_median_missed=(float(np.median(miss_raw3))
                                if miss_raw3.size else None),
            raw3_p90_missed=(float(np.percentile(miss_raw3, 90))
                             if miss_raw3.size else None),
            matched_frac_raw3_below_0p05=(
                round(float((match_raw3 < RAW_SCORE_THR).mean()), 4)
                if match_raw3.size else None),
            missed_frac_raw3_below={
                str(t): (round(float((miss_raw3 < t).mean()), 4)
                         if miss_raw3.size else None)
                for t in (0.01, 0.02, 0.05, 0.1, 0.3)},
        )
        pre_stats = dict(
            n_pre_overlap_any=sum(1 for r in recs if r['pre_has_overlap']),
            n_pre_overlap_score_gt_0p05=sum(
                1 for r in recs if r['pre_max_score_c'] > 0.05),
            n_pre_overlap_score_gt_0p1=sum(
                1 for r in recs if r['pre_max_score_c'] > 0.1),
            n_pre_overlap_score_gt_0p3=sum(
                1 for r in recs if r['pre_max_score_c'] > 0.3),
            pre_max_score_c_median=(float(np.median(
                [r['pre_max_score_c'] for r in recs if r['pre_has_overlap']]))
                if any(r['pre_has_overlap'] for r in recs) else None),
        )
        radar_line = dict(
            matched_radar_zero_share=(
                round(float((np.array(st['radar_match']) == 0).mean()), 4)
                if st['radar_match'] else None),
            matched_radar_median=(float(np.median(st['radar_match']))
                                  if st['radar_match'] else None),
            missed_radar_zero_share=(
                round(float((np.array(st['radar_miss']) == 0).mean()), 4)
                if st['radar_miss'] else None),
            missed_radar_median=(float(np.median(st['radar_miss']))
                                 if st['radar_miss'] else None),
            matched_dist_median=(float(np.median(st['dist_match']))
                                 if st['dist_match'] else None),
            missed_dist_median=(float(np.median(st['dist_miss']))
                                if st['dist_miss'] else None),
        )
        fs = np.array(st['final_score'], np.float32)
        final_score = dict(
            n=int(fs.size),
            median=float(np.median(fs)) if fs.size else None,
            p95=float(np.percentile(fs, 95)) if fs.size else None,
            max=float(fs.max()) if fs.size else None,
            frac_below_0p05=float((fs < 0.05).mean()) if fs.size else None,
        )
        sub = dict(
            anchor_no_anchor_3m=sum(1 for r in recs if r['bucket'] == 'anchor'
                                    and r['n_anchor'] == 0),
            anchor_anchors_but_low=sum(1 for r in recs
                                       if r['bucket'] == 'anchor'
                                       and r['n_anchor'] > 0),
            anchor_low_no_pre_overlap=sum(
                1 for r in recs if r['bucket'] == 'anchor'
                and not r['pre_has_overlap']),
            anchor_low_with_pre_overlap=sum(
                1 for r in recs if r['bucket'] == 'anchor'
                and r['pre_has_overlap']),
            score_mid_0p05_0p3=sum(1 for r in recs if r['bucket'] == 'score'
                                   and r['raw3'] < 0.3),
            score_high_ge_0p3=sum(1 for r in recs if r['bucket'] == 'score'
                                  and r['raw3'] >= 0.3),
            score_with_pre_overlap=sum(1 for r in recs
                                       if r['bucket'] == 'score'
                                       and r['pre_has_overlap']),
            score_without_pre_overlap=sum(1 for r in recs
                                          if r['bucket'] == 'score'
                                          and not r['pre_has_overlap']),
            nms_suppressed_same_class=sum(
                1 for r in nms_recs if r.get('nms_suppressed_same_class')),
            nms_other=sum(1 for r in nms_recs
                          if not r.get('nms_suppressed_same_class')),
            nms_pre_best_iou_median=(float(np.median(
                [r.get('pre_best_iou_hi', 0.0) for r in nms_recs]))
                if nms_recs else None),
            nms_pre_best_score_median=(float(np.median(
                [r.get('pre_best_score_c_hi', 0.0) for r in nms_recs]))
                if nms_recs else None),
            nms_pre_argmax_label_hist={
                CLASS_NAMES[k]: sum(1 for r in nms_recs
                                    if r.get('pre_best_argmax') == k)
                for k in range(4)},
        )

        by_dist = {}
        for dn in DIST_NAMES:
            rb = [r for r in recs if r['dist_bin'] == dn]
            n_rb = len(rb)
            by_dist[dn] = dict(
                n_missed=n_rb,
                anchor=sum(1 for r in rb if r['bucket'] == 'anchor'),
                score=sum(1 for r in rb if r['bucket'] == 'score'),
                nms=sum(1 for r in rb if r['bucket'] == 'nms'),
            )
            for b in ('anchor', 'score', 'nms'):
                by_dist[dn]['share_' + b] = (round(by_dist[dn][b] / n_rb, 4)
                                             if n_rb else None)

        report['self_check'][cname] = dict(
            n_gt=n_gt, n_matched=n_mat,
            match_rate=None if rate is None else round(rate, 4),
            probe4_full=dict(n_gt=p4[0], n_matched=p4[1], match_rate=p4[2]),
            delta_vs_probe4=None if rate is None else round(rate - p4[2], 4),
            n_pred_final=st['n_pred'],
            mean_pred_per_frame=round(float(np.mean(pred_counts[c])), 2),
        )
        report['death_chain'][cname] = dict(
            n_gt=n_gt, n_matched=n_mat, n_missed=n_miss,
            bucket_counts={b: by_bucket[b]['n']
                           for b in ('anchor', 'score', 'nms')},
            bucket_share={b: by_bucket[b]['share']
                          for b in ('anchor', 'score', 'nms')},
            by_bucket=by_bucket, by_dist=by_dist, sub=sub,
            anchor_score_separation=sep, pre_nms_coverage=pre_stats,
            radar_matched_vs_missed=radar_line,
            final_score_by_class=final_score,
        )

    report['final_output'] = dict(
        frames=int(n),
        total_pred_mean=round(float(np.mean(total_pred)), 2),
        frames_at_max_num_300=int(n_saturated),
        mean_pred_per_class={CLASS_NAMES[c]: round(float(np.mean(
            pred_counts[c])), 2) for c in range(4)},
    )

    with open(os.path.join(args.out_dir, 'probe5_death_chain.json'), 'w') as f:
        json.dump(report, f, indent=2)
    write_md(report, os.path.join(args.out_dir, 'probe5_death_chain.md'))
    print(json.dumps({c: report['death_chain'][c]['bucket_share']
                      for c in CLASS_NAMES}, indent=2))


def _pct(x):
    return 0.0 if x is None else 100.0 * x


def write_md(rep, path):
    L = []
    L.append('# Probe 5: missed-GT death chain (anchor / score / NMS)\n')
    L.append('- frames: %d (uniform val subsample)' % rep['frames'])
    meta_path = os.path.join(os.path.dirname(os.path.abspath(path)),
                             'probe5_dump_meta.json')
    if os.path.exists(meta_path):
        with open(meta_path) as fh:
            meta = json.load(fh)
        L.append('- checkpoint: `%s`' % meta.get('checkpoint'))
        L.append('- config: `%s` (v1 SGCB-ON arm, same as probe4)'
                 % meta.get('config'))
        L.append('- test_cfg: %s; dir_offset=%s'
                 % (meta.get('test_cfg'), meta.get('dir_offset')))
        L.append('- GT per class (subsample): %s' % meta.get('gt_per_class'))
        L.append('- GPU4 protocol: free floor %s MiB, training-pid own-memory '
                 'ceiling %s MiB'
                 % (meta.get('gpu_memory_protocol', {}).get('free_floor_mb'),
                    meta.get('gpu_memory_protocol', {}).get(
                        'train_pid_own_mem_ceiling_mb')))
        csv_path = os.path.join(os.path.dirname(os.path.abspath(path)),
                                'probe5_gpu_mem.csv')
        if os.path.exists(csv_path):
            rows = [ln.strip().split(',') for ln in open(csv_path)
                    if ln.strip() and not ln.startswith('frame')]
            frees = [int(r[4]) for r in rows]
            tmems = [int(r[5]) for r in rows if r[5] != 'na']
            pids = set(r[2] for r in rows)
            L.append('- memory log (%d samples, every 50 frames): free min/max '
                     '= %d/%d MiB; training own alloc min/max = %s/%s MiB; '
                     'training pid alive in every sample = %s'
                     % (len(rows), min(frees), max(frees),
                        min(tmems) if tmems else 'n/a',
                        max(tmems) if tmems else 'n/a', pids == {'1'}))
        L.append('- memory-guard deviation: %s'
                 % meta.get('gpu_memory_protocol', {}).get('note'))
    L.append('- bucket priority: nms > score > anchor; IoU thr %.2f; raw-score '
             'thr %.2f; pre-NMS score thr %.1f; NMS-suppression BEV thr %.1f'
             % (IOU_THR, RAW_SCORE_THR, PRE_SCORE_THR, NMS_BEV_THR))
    L.append('\n## Self-check vs probe4 (final-output match rate)\n')
    L.append('| class | n_GT | n_matched | match rate | probe4 full | delta |')
    L.append('|---|---|---|---|---|---|')
    for c in CLASS_NAMES:
        s = rep['self_check'][c]
        L.append('| %s | %d | %d | %.3f | %.3f | %+.3f |'
                 % (c, s['n_gt'], s['n_matched'], s['match_rate'],
                    s['probe4_full']['match_rate'], s['delta_vs_probe4']))
    L.append('\n## Death-chain core table (share of missed GT)\n')
    L.append('| class | n_missed | anchor (1) | score (2) | nms (3) |')
    L.append('|---|---|---|---|---|')
    for c in CLASS_NAMES:
        dc = rep['death_chain'][c]
        bs = dc['bucket_share']
        L.append('| %s | %d | %d (%.1f%%) | %d (%.1f%%) | %d (%.1f%%) |'
                 % (c, dc['n_missed'], dc['bucket_counts']['anchor'],
                    _pct(bs['anchor']), dc['bucket_counts']['score'],
                    _pct(bs['score']), dc['bucket_counts']['nms'],
                    _pct(bs['nms'])))
    L.append('\n## By distance\n')
    for c in CLASS_NAMES:
        dc = rep['death_chain'][c]
        L.append('\n### %s (n_missed=%d)\n' % (c, dc['n_missed']))
        L.append('| distance | n_missed | anchor | score | nms |')
        L.append('|---|---|---|---|---|')
        for dn in DIST_NAMES:
            v = dc['by_dist'][dn]
            L.append('| %s | %d | %d (%.0f%%) | %d (%.0f%%) | %d (%.0f%%) |'
                     % (dn, v['n_missed'], v['anchor'],
                        100 * (v['share_anchor'] or 0), v['score'],
                        100 * (v['share_score'] or 0), v['nms'],
                        100 * (v['share_nms'] or 0)))
    L.append('\n## Anchor-score separation (matched vs missed GT)\n')
    L.append('| class | raw3 med matched | raw3 p90 matched | raw3 med missed '
             '| raw3 p90 missed | matched <0.05 | missed <0.01 | missed <0.05 '
             '| missed <0.1 |')
    L.append('|---|---|---|---|---|---|---|---|---|')
    for c in CLASS_NAMES:
        s = rep['death_chain'][c]['anchor_score_separation']
        fb = s['missed_frac_raw3_below']
        L.append('| %s | %.3f | %.3f | %.3f | %.3f | %.1f%% | %.1f%% | %.1f%% '
                 '| %.1f%% |'
                 % (c, s['raw3_median_matched'], s['raw3_p90_matched'],
                    s['raw3_median_missed'], s['raw3_p90_missed'],
                    100 * s['matched_frac_raw3_below_0p05'],
                    100 * fb['0.01'], 100 * fb['0.05'], 100 * fb['0.1']))
    L.append('\n## Pre-NMS coverage of missed GTs\n')
    L.append('| class | n_missed | pre overlap (any score) | ...score>0.05 | '
             '...score>0.1 | ...score>0.3 | pre max class score median |')
    L.append('|---|---|---|---|---|---|---|')
    for c in CLASS_NAMES:
        p = rep['death_chain'][c]['pre_nms_coverage']
        L.append('| %s | %d | %d | %d | %d | %d | %s |'
                 % (c, rep['death_chain'][c]['n_missed'],
                    p['n_pre_overlap_any'], p['n_pre_overlap_score_gt_0p05'],
                    p['n_pre_overlap_score_gt_0p1'],
                    p['n_pre_overlap_score_gt_0p3'],
                    'n/a' if p['pre_max_score_c_median'] is None
                    else '%.3f' % p['pre_max_score_c_median']))
    L.append('\n## Sub-causes\n')
    L.append('| class | (1) no anchor@3m | (1) anchors<0.05, no pre box | '
             '(1) anchors<0.05, pre box exists | (2) raw 0.05-0.3 | '
             '(2) raw >=0.3 | (3) NMS-suppressed | (3) other(max_num) |')
    L.append('|---|---|---|---|---|---|---|')
    for c in CLASS_NAMES:
        s = rep['death_chain'][c]['sub']
        L.append('| %s | %d | %d | %d | %d | %d | %d | %d |'
                 % (c, s['anchor_no_anchor_3m'],
                    s['anchor_low_no_pre_overlap'],
                    s['anchor_low_with_pre_overlap'],
                    s['score_mid_0p05_0p3'], s['score_high_ge_0p3'],
                    s['nms_suppressed_same_class'], s['nms_other']))
    L.append('\n## Radar support: matched vs missed GT\n')
    L.append('| class | matched radar=0 | matched radar med | matched dist med | '
             'missed radar=0 | missed radar med | missed dist med |')
    L.append('|---|---|---|---|---|---|---|')
    for c in CLASS_NAMES:
        v = rep['death_chain'][c]['radar_matched_vs_missed']
        L.append('| %s | %.1f%% | %.1f | %.1f m | %.1f%% | %.1f | %.1f m |'
                 % (c, 100 * v['matched_radar_zero_share'],
                    v['matched_radar_median'], v['matched_dist_median'],
                    100 * v['missed_radar_zero_share'],
                    v['missed_radar_median'], v['missed_dist_median']))
    L.append('\n## Final-output score distribution per class (max_num saturation)'
             '\n')
    L.append('| class | n_boxes | score median | score p95 | max | <0.05 |')
    L.append('|---|---|---|---|---|---|')
    for c in CLASS_NAMES:
        v = rep['death_chain'][c]['final_score_by_class']
        L.append('| %s | %d | %.3f | %.3f | %.3f | %.1f%% |'
                 % (c, v['n'], v['median'], v['p95'], v['max'],
                    100 * v['frac_below_0p05']))
    L.append('\n## Radar support per bucket\n')
    L.append('| class | bucket | n | radar=0 | radar median | 3D-IoU>0.1 with '
             'ANY-class final box |')
    L.append('|---|---|---|---|---|---|')
    for c in CLASS_NAMES:
        for b in ('anchor', 'score', 'nms'):
            v = rep['death_chain'][c]['by_bucket'][b]
            L.append('| %s | %s | %d | %d | %s | %d |'
                     % (c, b, v['n'], v['n_radar_zero'],
                        'n/a' if v['n_radar_median'] is None
                        else '%.1f' % v['n_radar_median'],
                        v['final_best_any_over_0p1']))
    fo = rep['final_output']
    L.append('\n## Final output saturation\n')
    L.append('- frames at max_num=300: %d/%d' % (fo['frames_at_max_num_300'],
                                                fo['frames']))
    L.append('- mean predictions per frame: %.1f (per class: %s)'
             % (fo['total_pred_mean'],
                ', '.join('%s %.1f' % (k, v)
                          for k, v in fo['mean_pred_per_class'].items())))
    with open(path, 'w') as f:
        f.write('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
