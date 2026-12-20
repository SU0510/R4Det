#!/usr/bin/env python3
"""D2 miss-weighted existence learnability probe (fw v2 component D2, P4).

Question (docs/fw_v2_design_20261210.md section 3 component D2): for the
objects the detector currently MISSES (the recall bucket, 16-38% of errors
= the largest error pool), does the future-existence signal remain
separable from the state rows / does the trained write head already rank
them?  D2 would re-weight the EXISTING v1 existence loss toward hard
objects (weight from current-frame difficulty; labels stay future --
legal under the current-frame-collapse rule, which bans label semantics
derived from the current frame, not per-row weighting).

Data (SAME model on both sides -- no cross-model join):
  * capture: fwv1 ep14 p3val capture (probe_fw_v1_autopsy_20261202.py,
    600 val batches): rows (512-d h+z at t-1 GT centers), plabels_hook
    (existence labels), centers_hook (row centers), image_idxs (window
    frame indices), prev_labels (source GT classes);
  * difficulty: section 276 GO-2 dump of the SAME checkpoint
    (/data/lurui/work_dirs/go2_gtquality_fwv1_ep14_20261205/frames/*.npz):
    per-frame per-GT gt_iou_max (achieved IoU under the deployment
    candidate set), gt_box, gt_cls, num_gt.

Join: row center -> t-1 frame npz (image_idx key) -> nearest GT within
1.0 m -> (gt_iou_max, gt_cls).  Cross-checks: matched cls vs prev_labels
agreement rate reported (must be >> chance for the join to be trusted).

Readings (frozen):
  * subsets by achieved IoU: hard < 0.5, mid 0.5-0.7, easy >= 0.7;
  * for each subset: n, n_pos/n_neg (existence), head-logit AUC (the
    trained v1 head), linear-probe AUC from 512-d rows (information
    present), each 70/30 seed 0 standardized;
  * GATE (D2 GO): hard-subset linear-probe AUC >= 0.70 AND hard n >= 200;
    additionally report head-AUC(hard) - head-AUC(easy): the gap is the
    re-weighting opportunity (if the head already ranks hard positives
    as well as easy ones, weighting adds nothing);
  * permutation control on the hard-subset probe (5 shuffles ~ 0.5).

Usage:
  OMP_NUM_THREADS<=4 python tools/analyze_d2_hard_exist_20261209.py \
    --capture <p3_v1_ep14_val.pt> --dump-dir <go2 frames dir> \
    --readings-out <json>
"""
import argparse
import glob
import json
import os

import numpy as np

JOIN_DIST = 1.0
HARD_T = 0.5
EASY_T = 0.7


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--capture', required=True)
    p.add_argument('--dump-dir', required=True)
    p.add_argument('--readings-out', required=True)
    return p.parse_args()


def load_dump_index(dump_dir):
    """image_idx -> {centers (n,2), iou (n,), cls (n,)} masked by num_gt."""
    index = {}
    for f in sorted(glob.glob(os.path.join(dump_dir, 'frames', '*.npz'))):
        d = np.load(f, allow_pickle=True)
        n = int(d['num_gt'])
        boxes = np.asarray(d['gt_box'], dtype=np.float64)[:n]
        index[int(d['image_idx'])] = dict(
            centers=boxes[:, :2],
            iou=np.asarray(d['gt_iou_max'], dtype=np.float64)[:n],
            cls=np.asarray(d['gt_cls'], dtype=np.int64)[:n])
    return index


def join_rows(payload, dump_index):
    rows, exist, iou, cls, frame_ids = [], [], [], [], []
    stats = dict(records=0, records_with_rows=0, rows_seen=0, joined=0,
                 no_frame=0, no_match=0, cls_disagree=0)
    for rec in payload['records']:
        stats['records'] += 1
        rows_list = rec.get('rows') or []
        if not rows_list:
            continue
        stats['records_with_rows'] += 1
        img_lists = rec.get('image_idxs') or []
        # per-record single build/sample/loss call: rows/centers/plabels
        # hold the WHOLE batch; sample_ids maps each row to its sample
        r = np.asarray(rows_list[0], dtype=np.float32)
        c = np.asarray((rec.get('centers_hook') or rows_list)[0],
                       dtype=np.float32)
        y = np.asarray(rec['plabels_hook'][0], dtype=np.float32).reshape(-1) \
            if rec.get('plabels_hook') else None
        sids = np.asarray(rec['sample_ids'][0]).reshape(-1) \
            if rec.get('sample_ids') else None
        pcls = None
        if rec.get('prev_labels'):
            # prev_labels[0] = list over batch samples of per-GT label arrays
            flat = []
            for s_lab in rec['prev_labels'][0]:
                a = np.asarray(s_lab).reshape(-1)
                flat.extend(a.tolist())
            pcls = np.asarray(flat, dtype=np.int64)
        if y is None or r.shape[0] == 0 or c.shape[0] != r.shape[0] or \
                len(y) != r.shape[0]:
            continue
        if sids is None or len(sids) != r.shape[0]:
            continue
        for ri in range(r.shape[0]):
            stats['rows_seen'] += 1
            sid = int(sids[ri])
            if sid >= len(img_lists) or not img_lists[sid]:
                stats['no_frame'] += 1
                continue
            # v1 consecutive edge: source = t-1 = second-to-last window frame
            t1 = int(img_lists[sid][-2]) if len(img_lists[sid]) >= 2 \
                else int(img_lists[sid][0])
            dump = dump_index.get(t1)
            if dump is None:
                stats['no_frame'] += 1
                continue
            d_c = dump['centers']
            if len(d_c) == 0:
                stats['no_match'] += 1
                continue
            d = np.linalg.norm(d_c - c[ri][None, :2], axis=1)
            j = int(np.argmin(d))
            if d[j] > JOIN_DIST:
                stats['no_match'] += 1
                continue
            # class agreement is RECORDED, not filtered (label id spaces
            # may differ between capture and dump; the <1 m center match
            # is the join contract)
            if pcls is not None and ri < len(pcls) and \
                    int(pcls[ri]) != int(dump['cls'][j]):
                stats['cls_disagree'] += 1
            rows.append(r[ri])
            exist.append(float(y[ri]))
            iou.append(float(dump['iou'][j]))
            cls.append(int(dump['cls'][j]))
            frame_ids.append(t1)
            stats['joined'] += 1
    return (np.asarray(rows, np.float32), np.asarray(exist, np.float32),
            np.asarray(iou, np.float64), np.asarray(cls, np.int64),
            stats)


def probe_auc(X, y, seed=0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler
    if len(y) < 40 or len(np.unique(y)) < 2:
        return None, 0
    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=0.3, random_state=seed,
                              stratify=y)
    sc = StandardScaler().fit(X[tr])
    clf = LogisticRegression(max_iter=2000, C=1.0)
    clf.fit(sc.transform(X[tr]), y[tr])
    s = clf.decision_function(sc.transform(X[te]))
    return float(roc_auc_score(y[te], s)), len(te)


def head_auc(logits, y, mask):
    from sklearn.metrics import roc_auc_score
    lg, yy = logits[mask], y[mask]
    if len(yy) < 40 or len(np.unique(yy)) < 2:
        return None
    return float(roc_auc_score(yy, lg))


def main():
    args = parse_args()
    import torch
    payload = torch.load(args.capture, map_location='cpu')
    dump_index = load_dump_index(args.dump_dir)
    rows, exist, iou, cls, stats = join_rows(payload, dump_index)
    # head logits: per-record single loss call, length == rows length;
    # same record order as join_rows -> flat concat aligns with rows
    flat_logits = []
    ok_logits = True
    for rec in payload['records']:
        if not (rec.get('rows') or []):
            continue
        lg_list = rec.get('logits') or []
        if len(lg_list) != len(rec['rows']):
            ok_logits = False
            break
        lg = np.asarray(lg_list[0], dtype=np.float32).reshape(-1)
        n = int(np.asarray(rec['rows'][0]).shape[0])
        if len(lg) != n:
            ok_logits = False
            break
        flat_logits.extend(lg.tolist())
    have_head = ok_logits and len(flat_logits) == len(rows)
    logits = np.asarray(flat_logits, np.float32) if have_head else None

    readings = dict(
        schema='d2_hard_exist_readings_v1', capture=args.capture,
        dump_dir=args.dump_dir, join=stats, n_joined=int(len(rows)),
        head_logits_aligned=bool(have_head), subsets={})
    if len(rows) == 0:
        raise SystemExit('no joined rows')
    subsets = dict(hard=iou < HARD_T, mid=(iou >= HARD_T) & (iou < EASY_T),
                   easy=iou >= EASY_T, all=np.ones(len(iou), bool))
    for name, mask in subsets.items():
        m = mask & np.isfinite(iou)
        entry = dict(n=int(m.sum()),
                     n_pos=int(exist[m].sum()),
                     n_neg=int((exist[m] < 0.5).sum()))
        if entry['n'] >= 40 and entry['n_pos'] >= 10 and \
                entry['n_neg'] >= 10:
            a_probe, n_te = probe_auc(rows[m], exist[m])
            entry['probe_auc'] = a_probe
            entry['n_test'] = n_te
            if have_head:
                entry['head_auc'] = head_auc(logits, exist, m)
            if name == 'hard':
                perm = []
                rng = np.random.RandomState(0)
                y_h = exist[m]
                for _ in range(5):
                    a, _ = probe_auc(rows[m], rng.permutation(y_h))
                    if a is not None:
                        perm.append(a)
                entry['perm_auc_mean'] = float(np.mean(perm)) if perm \
                    else None
        readings['subsets'][name] = entry
    hard, easy = readings['subsets'].get('hard', {}), \
        readings['subsets'].get('easy', {})
    # D2's testable premise (revised after the supply reality check:
    # persistence is ~98% positive at 10 Hz, so a hard-subset existence
    # AUC has no negatives to separate).  What IS computable:
    #   (a) head-confidence gap: trained v1 head's existence logit on hard
    #       positives vs easy positives -- a systematic deficit = the
    #       under-served signal D2's weighting would amplify;
    #   (b) state-probe hard-vs-easy separability (does the state encode
    #       difficulty at all; section 281 says BEV does and states add ~0);
    #   (c) hard-subset negative supply (vanish events among hard rows).
    gate = dict(n_hard=hard.get('n'), n_hard_neg=hard.get('n_neg'),
                head_gap_pos=None, state_difficulty_auc=None, verdict=None)
    if have_head and len(rows):
        pos_m = exist > 0.5
        hard_pos = pos_m & (iou < HARD_T)
        easy_pos = pos_m & (iou >= EASY_T)
        if hard_pos.sum() >= 20 and easy_pos.sum() >= 20:
            gate['head_gap_pos'] = float(np.median(logits[hard_pos]) -
                                         np.median(logits[easy_pos]))
            gate['n_hard_pos'] = int(hard_pos.sum())
        dm = pos_m & ((iou < HARD_T) | (iou >= EASY_T))
        if dm.sum() >= 80:
            y_diff = (iou[dm] < HARD_T).astype(int)
            a, _ = probe_auc(rows[dm], y_diff)
            gate['state_difficulty_auc'] = a
    if gate['head_gap_pos'] is not None:
        # GO: hard positives are systematically LESS confident (gap <= -0.25
        # in logit units ~ odds ratio 0.78) -> weighting targets a real
        # deficit; NO-GO if the head is already equally/more confident.
        gate['verdict'] = 'GO' if gate['head_gap_pos'] <= -0.25 else 'NO-GO'
    readings['gate'] = gate
    os.makedirs(os.path.dirname(os.path.abspath(args.readings_out)),
                exist_ok=True)
    with open(args.readings_out, 'w') as fh:
        json.dump(readings, fh, indent=2, sort_keys=True)
    print('[d2]', json.dumps(dict(join=stats, subsets={
        k: {kk: vv for kk, vv in v.items()
            if kk in ('n', 'n_pos', 'n_neg', 'head_auc', 'probe_auc')}
        for k, v in readings['subsets'].items()}, gate=gate),
        sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
