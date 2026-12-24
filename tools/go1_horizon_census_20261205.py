#!/usr/bin/env python3
"""GO-1③ (horizon extension) existence-label census probe (2026-12-05).

Preregistered gate (frozen in the task brief, before running):
  * horizon-2 (t-1 -> t+1, skip one frame) per-frame negatives >= 2x the v1
    log-caliber 0.31/frame (i.e. >= 0.62), AND true negatives (after removing
    occlusion/truncation/near-edge contamination) still non-zero.
  * horizon-3 censused alongside as secondary intelligence.

Semantics replicated 1:1 from the fw line (v1 existence target + v2a negative
denoise definitions):
  * frame pairs = infos indices (i, i+h) with image_idx diff exactly h
    (consecutive inside one TJ4D sequence; gaps = sequence boundaries).
  * source candidates = GT with label in {Ped, Cyc, Car, Truck} and BEV
    centre inside point_cloud_range (0, -39.68) - (69.12, 39.68).
  * target pool   = GT with valid class label (no range filter), same as
    build_batch_future_write_target keep_dst = labels >= 0.
  * match         = same-class nearest-first greedy one-to-one within 2.0 m
    (stable tie-break on (source idx, target idx)), identical to
    me_rssm/future_write.py.
  * label         = 1 if matched (exists at t+h), 0 otherwise (existence BCE).
  * contamination taxonomy for negatives (v2a fw-line definitions, P4
    precedence near_edge > occluded_ge2 > truncated_ge08 > true_disappear):
      near_edge     = BEV centre within 3.0 m of the pc_range boundary
      occluded_ge2  = annos occluded >= 2
      truncated_ge08= annos truncated >= 0.8
      true_disappear= none of the above (clean negative)
  * BEV centres use exactly the TJ4DDataset.get_ann_info conversion:
    [loc, 1] @ inv(R0_rect @ Tr_velo_to_cam).T  (numpy re-implementation,
    parity-checked against mmdet3d CameraInstance3DBoxes.convert_to to
    <1e-5 m on val frames 0-2).

Learnability pre-check (cheap add-on): per horizon, fit a plain logistic
regression on PURE-GEOMETRY features of the source object (position at the
source frame + the one-frame displacement INTO the source frame, i.e. what
is knowable at source time; no RSSM state, no future observation) on train
and evaluate existence-label AUC on val.  AUC > 0.9 => the horizon label is
largely a kinematics replay (information-content warning for the arm).

Pure CPU, read-only on the dataset; OMP <= 8 (rule 12).  No model, no GPU.
Outputs: docs/evidence/go1_horizon_census_20261205/census_readings.json
"""
import os

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '8')

import argparse
import json
import pickle
import time

import numpy as np

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_ROOT = os.path.join(WS, 'data', 'TJ4D')
OUT_DIR = os.path.join(WS, 'docs', 'evidence', 'go1_horizon_census_20261205')

CLASSES = ('Pedestrian', 'Cyclist', 'Car', 'Truck')
PC_RANGE = (0.0, -39.68, -4.0, 69.12, 39.68, 2.0)
MATCH_DIST = 2.0
BOUNDARY_M = 3.0
OCC_THR = 2
TRUNC_THR = 0.8
HORIZONS = (1, 2, 3)

# v1 reference readings for calibration / parity (from
# docs/evidence/fw_v1_autopsy_20261202/p4_readings.json, train, horizon-1)
V1_LOG_NEG_PER_FRAME = 0.31   # training-log caliber (GA bucket mean)
V1_LOG_POS_PER_FRAME = 7.75
P4_REFERENCE = {  # train horizon-1 census parity target
    'n_pairs': 5672, 'n_candidates': 22931, 'n_neg': 858,
    'pos_per_class': {'Pedestrian': 3120, 'Cyclist': 4983,
                      'Car': 10504, 'Truck': 3466},
    'neg_mode_x_class': {
        'near_range_edge': {'Pedestrian': 4, 'Cyclist': 7,
                            'Car': 46, 'Truck': 16},
        'occluded_ge2': {'Pedestrian': 12, 'Cyclist': 38,
                         'Car': 72, 'Truck': 18},
        'truncated_ge08': {'Pedestrian': 3, 'Cyclist': 6,
                           'Car': 22, 'Truck': 16},
        'true_disappear': {'Pedestrian': 94, 'Cyclist': 71,
                           'Car': 334, 'Truck': 99},
    },
}

NEG_MODES = ('near_range_edge', 'occluded_ge2', 'truncated_ge08',
             'true_disappear')


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', default=os.path.join(OUT_DIR,
                    'census_readings.json'))
    ap.add_argument('--splits', default='train,val')
    return ap.parse_args()


def load_infos(split):
    path = os.path.join(DATA_ROOT, f'TJ4D_infos_{split}.pkl')
    with open(path, 'rb') as f:
        return pickle.load(f)


def frame_arrays(info):
    """Replicate TJ4DDataset.get_ann_info field-for-field (numpy only)."""
    annos = info['annos']
    names = np.asarray(annos['name']).reshape(-1)
    dc = names != 'DontCare'
    names = names[dc]
    labels = np.array([CLASSES.index(n) if n in CLASSES else -1
                       for n in names], dtype=np.int64)
    occ = np.asarray(annos['occluded']).reshape(-1)[dc].astype(np.int64)
    trn = np.asarray(annos['truncated']).reshape(-1)[dc].astype(np.float64)
    loc = np.asarray(annos['location'], dtype=np.float64)[dc]
    rect = np.asarray(info['calib']['R0_rect'], dtype=np.float64)
    trv2c = np.asarray(info['calib']['Tr_velo_to_cam'], dtype=np.float64)
    M = np.linalg.inv(rect @ trv2c)
    xyz1 = np.concatenate([loc, np.ones((len(loc), 1))], axis=1)
    # float32 cast mirrors the pipeline: LiDARInstance3DBoxes tensors are
    # float32, and P4's in_range/near_edge/cdist all ran on float32 values
    centers = (xyz1 @ M.T)[:, :2].astype(np.float32)
    return dict(labels=labels, centers=centers, occ=occ, trn=trn)


def in_range(xy):
    x_min = np.float32(PC_RANGE[0])
    y_min = np.float32(PC_RANGE[1])
    x_max = np.float32(PC_RANGE[3])
    y_max = np.float32(PC_RANGE[4])
    return ((xy[:, 0] >= x_min) & (xy[:, 0] <= x_max) &
            (xy[:, 1] >= y_min) & (xy[:, 1] <= y_max))


def near_edge(xy):
    x_min = np.float32(PC_RANGE[0] + BOUNDARY_M)
    y_min = np.float32(PC_RANGE[1] + BOUNDARY_M)
    x_max = np.float32(PC_RANGE[3] - BOUNDARY_M)
    y_max = np.float32(PC_RANGE[4] - BOUNDARY_M)
    return ((xy[:, 0] <= x_min) | (xy[:, 0] >= x_max) |
            (xy[:, 1] <= y_min) | (xy[:, 1] >= y_max))


def greedy_match(src_xy, src_lab, dst_xy, dst_lab):
    """Nearest-first greedy one-to-one same-class matching within 2 m.

    Deterministic tie-break (distance, source idx, target idx) matches the
    torch implementation in me_rssm/future_write.py.
    """
    matched = np.zeros(len(src_xy), dtype=bool)
    if len(src_xy) == 0 or len(dst_xy) == 0:
        return matched
    # float32 arithmetic mirrors the torch.cdist(float32) gate in
    # me_rssm/future_write.py (one train Truck pair sits exactly on the
    # 2.0 m boundary; float64 would flip its label vs the P4 reference)
    s32 = np.asarray(src_xy, dtype=np.float32)
    d32 = np.asarray(dst_xy, dtype=np.float32)
    d = np.sqrt(((s32[:, None, :2] - d32[None, :, :2]) ** 2).sum(-1))
    cls_ok = (src_lab[:, None] == dst_lab[None, :]) & (src_lab[:, None] >= 0)
    cand = np.argwhere((d <= MATCH_DIST) & cls_ok)
    if len(cand) == 0:
        return matched
    dist_c = d[cand[:, 0], cand[:, 1]]
    order = np.lexsort((cand[:, 1], cand[:, 0], dist_c))
    used_s, used_d = set(), set()
    for k in order:
        i, j = int(cand[k, 0]), int(cand[k, 1])
        if i in used_s or j in used_d:
            continue
        used_s.add(i)
        used_d.add(j)
        matched[i] = True
    return matched


def new_table():
    tab = {}
    for cls in CLASSES + ('overall',):
        tab[cls] = dict(n_pairs=0, n_pairs_scored=0, n_src=0, n_pos=0,
                        n_neg=0, modes={m: 0 for m in NEG_MODES})
    return tab


def add_pair(tab, split_frames, i, h):
    src = split_frames[i]
    dst = split_frames[i + h]
    # v1 builder semantics: matching runs over ALL valid-label sources
    # (before the in_range filter), so an out-of-range source can win a
    # one-to-one target away from an in-range one; the in_range filter is
    # applied only afterwards for scoring/census.
    src_valid = src['labels'] >= 0
    # v1 builder semantics: with an empty target frame every in-range source
    # is simply unmatched (matched=False), i.e. counted as negatives; only
    # pairs with no in-range source contribute nothing.
    matched = np.zeros(len(src['labels']), dtype=bool)
    n_dst = int((dst['labels'] >= 0).sum())
    if n_dst > 0:
        matched_all = greedy_match(
            src['centers'][src_valid], src['labels'][src_valid],
            dst['centers'][dst['labels'] >= 0],
            dst['labels'][dst['labels'] >= 0])
        matched[src_valid] = matched_all
    keep = src_valid & in_range(src['centers'])
    for cls in CLASSES + ('overall',):
        tab[cls]['n_pairs'] += 1
        if int(keep.sum()) == 0:
            continue  # no in-range source -> no scored objects
        tab[cls]['n_pairs_scored'] += 1
    if int(keep.sum()) == 0:
        return
    keep_idx = np.where(keep)[0]
    edge = near_edge(src['centers'][keep])
    occ = src['occ'][keep]
    trn = src['trn'][keep]
    is_edge = edge
    is_occ = occ >= OCC_THR
    is_trn = trn >= TRUNC_THR
    for k, gidx in enumerate(keep_idx):
        name = CLASSES[int(src['labels'][gidx])]
        for key in (name, 'overall'):
            tab[key]['n_src'] += 1
            if matched[gidx]:
                tab[key]['n_pos'] += 1
            else:
                tab[key]['n_neg'] += 1
                if is_edge[k]:
                    mode = 'near_range_edge'
                elif is_occ[k]:
                    mode = 'occluded_ge2'
                elif is_trn[k]:
                    mode = 'truncated_ge08'
                else:
                    mode = 'true_disappear'
                tab[key]['modes'][mode] += 1
    return


def finalize_table(tab):
    out = {}
    for cls, row in tab.items():
        n_pairs = row['n_pairs']
        n_scored = row['n_pairs_scored']
        n_src = row['n_src']
        n_neg = row['n_neg']
        n_true_neg = row['modes']['true_disappear']
        out[cls] = dict(
            n_pairs=n_pairs,
            n_pairs_scored=n_scored,
            n_pairs_empty_or_srcless=n_pairs - n_scored,
            n_src=n_src,
            n_pos=row['n_pos'],
            n_neg=n_neg,
            pos_rate=round(row['n_pos'] / n_src, 6) if n_src else None,
            neg_per_pair=round(n_neg / n_pairs, 6) if n_pairs else None,
            true_neg_per_pair=round(n_true_neg / n_pairs, 6)
            if n_pairs else None,
            neg_per_pair_scored=round(n_neg / n_scored, 6)
            if n_scored else None,
            modes={m: row['modes'][m] for m in NEG_MODES},
            neg_contamination_share=round(
                (n_neg - n_true_neg) / n_neg, 6) if n_neg else None,
        )
    return out


def census_split(split, horizons):
    infos = load_infos(split)
    image_idx = np.array([int(it['image']['image_idx']) for it in infos])
    print(f'[{split}] {len(infos)} infos', flush=True)
    t0 = time.time()
    frames = [frame_arrays(it) for it in infos]
    print(f'[{split}] frames parsed in {time.time()-t0:.1f}s', flush=True)
    tables = {}
    for h in horizons:
        tab = new_table()
        contig = np.where(image_idx[h:] - image_idx[:-h] == h)[0]
        for i in contig:
            add_pair(tab, frames, int(i), h)
        tables[str(h)] = finalize_table(tab)
        n_pairs = tables[str(h)]['overall']['n_pairs']
        print(f'[{split}] h={h}: {n_pairs} pairs '
              f'({time.time()-t0:.1f}s)', flush=True)
    # learnability records: existence label at i+h, pure-geometry features
    records = {}
    for h in horizons:
        rows = {c: {'feat': [], 'label': [], 'pair': []} for c in CLASSES + ('overall',)}
        contig = np.where(image_idx[h:] - image_idx[:-h] == h)[0]
        for i in contig:
            i = int(i)
            src = frames[i]
            dst = frames[i + h]
            src_valid = src['labels'] >= 0
            dst_ok = dst['labels'] >= 0
            keep = src_valid & in_range(src['centers'])
            if int(keep.sum()) == 0:
                continue
            matched = np.zeros(len(src['labels']), dtype=bool)
            if int(dst_ok.sum()) > 0:
                matched_all = greedy_match(
                    src['centers'][src_valid], src['labels'][src_valid],
                    dst['centers'][dst_ok], dst['labels'][dst_ok])
                matched[src_valid] = matched_all
            # one-frame displacement INTO the source frame (knowable at the
            # source time; zero when the previous frame is not contiguous)
            if i > 0 and image_idx[i] - image_idx[i - 1] == 1:
                prev = frames[i - 1]['centers']
                cur = src['centers'][keep]
                # nearest previous-frame same-object proxy: nearest prev GT
                dprev = np.sqrt(((cur[:, None, :] - prev[None, :, :])
                                 ** 2).sum(-1))
                j = dprev.argmin(axis=1)
                disp = prev[j] - cur
                has_prev = np.ones(len(cur), dtype=bool)
            else:
                cur = src['centers'][keep]
                disp = np.zeros((int(keep.sum()), 2))
                has_prev = np.zeros(int(keep.sum()), dtype=bool)
            x, y = cur[:, 0], cur[:, 1]
            x_min, y_min = PC_RANGE[0], PC_RANGE[1]
            x_max, y_max = PC_RANGE[3], PC_RANGE[4]
            feat = np.stack([
                x, y, np.sqrt(x ** 2 + y ** 2),
                x - x_min, x_max - x, y - y_min, y_max - y,
                disp[:, 0], disp[:, 1], np.sqrt((disp ** 2).sum(1)),
                has_prev.astype(np.float64),
            ], axis=1)
            labs = src['labels'][keep]
            for k, gidx in enumerate(np.where(keep)[0]):
                name = CLASSES[int(labs[k])]
                for key in (name, 'overall'):
                    rows[key]['feat'].append(feat[k])
                    rows[key]['label'].append(int(matched[k]))
                    rows[key]['pair'].append(i)
        records[str(h)] = rows
    return tables, records


def auc_score(y, s):
    y = np.asarray(y).astype(np.int64)
    s = np.asarray(s, dtype=np.float64)
    if len(y) == 0 or y.min() == y.max():
        return None
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s))


def learnability_precheck(train_records, val_records, horizons):
    """Fit plain logistic on pure geometry (train) -> AUC on val."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    out = {}
    for h in horizons:
        tr = train_records[str(h)]['overall']
        va = val_records[str(h)]['overall']
        Xtr = np.stack(tr['feat'])
        ytr = np.array(tr['label'])
        Xva = np.stack(va['feat'])
        yva = np.array(va['label'])
        scaler = StandardScaler().fit(Xtr)
        Xtr_s, Xva_s = scaler.transform(Xtr), scaler.transform(Xva)
        clf = LogisticRegression(max_iter=1000, C=1.0)
        clf.fit(Xtr_s, ytr)
        entry = dict(
            n_train=len(ytr), n_val=len(yva),
            pos_rate_train=round(float(ytr.mean()), 6),
            pos_rate_val=round(float(yva.mean()), 6),
            auc_val_geometry_logistic=auc_score(yva, clf.predict_proba(Xva_s)[:, 1]))
        per_class = {}
        for cls in CLASSES:
            feat_va = np.stack(val_records[str(h)][cls]['feat'])
            lab_va = np.array(val_records[str(h)][cls]['label'])
            per_class[cls] = auc_score(
                lab_va, clf.predict_proba(scaler.transform(feat_va))[:, 1])
        entry['auc_val_per_class'] = per_class
        # train-fit-train-eval as ceiling sanity (in-sample)
        entry['auc_train_insample'] = auc_score(
            ytr, clf.predict_proba(Xtr_s)[:, 1])
        out[str(h)] = entry
        print(f'[learn] h={h}: val AUC(geom logistic) = '
              f'{entry["auc_val_geometry_logistic"]}', flush=True)
    return out


def main():
    args = parse_args()
    splits = [s.strip() for s in args.splits.split(',')]
    tables, records = {}, {}
    for split in splits:
        tables[split], records[split] = census_split(split, HORIZONS)

    # ---- parity check vs P4 reference (train, h=1) ----
    parity = {}
    if 'train' in tables:
        t = tables['train']['1']['overall']
        parity['n_pairs'] = [t['n_pairs'], P4_REFERENCE['n_pairs']]
        parity['n_candidates'] = [t['n_src'], P4_REFERENCE['n_candidates']]
        parity['n_neg'] = [t['n_neg'], P4_REFERENCE['n_neg']]
        parity['pos_per_class'] = {
            c: [tables['train']['1'][c]['n_pos'],
                P4_REFERENCE['pos_per_class'][c]] for c in CLASSES}
        parity['neg_mode_x_class'] = {
            m: {c: [tables['train']['1'][c]['modes'][m],
                    P4_REFERENCE['neg_mode_x_class'][m][c]]
                for c in CLASSES} for m in NEG_MODES}
        ok = (parity['n_pairs'][0] == parity['n_pairs'][1] and
              parity['n_candidates'][0] == parity['n_candidates'][1] and
              parity['n_neg'][0] == parity['n_neg'][1] and
              all(v[0] == v[1] for v in parity['pos_per_class'].values()) and
              all(v[0] == v[1] for mm in parity['neg_mode_x_class'].values()
                  for v in mm.values()))
        parity['match'] = bool(ok)
        print(f'[parity] P4 train h=1 reproduction: '
              f'{"EXACT" if ok else "MISMATCH"}', flush=True)

    # ---- calibration census caliber -> v1 log caliber ----
    calib = {}
    if 'train' in tables:
        h1 = tables['train']['1']['overall']
        calib['census_h1_neg_per_pair'] = h1['neg_per_pair']
        calib['census_to_log_factor'] = round(
            V1_LOG_NEG_PER_FRAME / h1['neg_per_pair'], 4)
        calib['census_to_log_factor_pos'] = round(
            V1_LOG_POS_PER_FRAME /
            (tables['train']['1']['overall']['n_pos'] / h1['n_pairs']), 4)

    # ---- preregistered gate ----
    gate = {}
    for split in splits:
        g = {}
        for h in ('2', '3'):
            hh = tables[split][h]['overall']
            h1n = tables[split]['1']['overall']['neg_per_pair']
            g[f'h{h}'] = dict(
                raw_neg_per_pair=hh['neg_per_pair'],
                true_neg_per_pair=hh['true_neg_per_pair'],
                ratio_vs_h1_neg=round(hh['neg_per_pair'] / h1n, 4)
                if h1n else None,
                ratio_vs_h1_true_neg=round(
                    hh['true_neg_per_pair'] /
                    tables[split]['1']['overall']['true_neg_per_pair'], 4)
                if tables[split]['1']['overall']['true_neg_per_pair'] else None,
                log_caliber_neg_per_frame=round(
                    hh['neg_per_pair'] * calib.get('census_to_log_factor', 2.0), 4),
                log_caliber_true_neg_per_frame=round(
                    hh['true_neg_per_pair'] *
                    calib.get('census_to_log_factor', 2.0), 4),
                gate_raw_ge_2x_h1=bool(
                    hh['neg_per_pair'] >= 2.0 * h1n),
                gate_true_neg_nonzero=bool(hh['true_neg_per_pair'] > 0),
            )
        gate[split] = g

    # ---- learnability ----
    learn = None
    if 'train' in records and 'val' in records:
        learn = learnability_precheck(
            records['train'], records['val'], HORIZONS)

    # ---- positive-rate decay curve (expect monotone decay with horizon) ----
    curve = {}
    for split in splits:
        curve[split] = {
            f'h{h}': {
                'overall': tables[split][str(h)]['overall']['pos_rate'],
                **{c: tables[split][str(h)][c]['pos_rate']
                   for c in CLASSES},
            } for h in HORIZONS}

    payload = dict(
        schema='go1_horizon_census_v1',
        created_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        probe='GO-1(3) horizon existence-label census (t -> t+h), pure CPU',
        preregistered_gate=dict(
            primary='horizon-2 per-frame negatives >= 2x v1 log-caliber 0.31 '
                    '(>= 0.62); census-caliber scale-invariant form: '
                    'h2_neg_per_pair >= 2 x h1_neg_per_pair',
            secondary='true negatives (occl/trunc/edge removed) still nonzero',
            also_census='horizon-3 alongside; per-class negative structure vs '
                        'fw autopsy D (Car=true-disappear dominant, '
                        'Truck=occlusion-contaminated)'),
        caliber_notes=dict(
            pc_range=list(PC_RANGE),
            match_dist_m=MATCH_DIST,
            boundary_m=BOUNDARY_M,
            occluded_thr=OCC_THR,
            truncated_thr=TRUNC_THR,
            negative_modes_precedence='near_range_edge > occluded_ge2 > '
                                      'truncated_ge08 > true_disappear',
            log_vs_census='v1 training log pos/neg (7.75/0.31) counts each '
                          'sample edge under a 2-frame denominator; the '
                          'dataset census (P4 caliber) counts per source '
                          'frame (per pair). factor = 0.31 / census_h1.',
            flags_note='occluded/truncated taken from raw annos aligned to '
                       'the DontCare-filtered GT rows (same as TJ4DDataset '
                       'v2a flags); no flags_unknown bucket occurs at '
                       'dataset level'),
        p4_parity=parity,
        caliber_calibration=calib,
        census=tables,
        gate=gate,
        pos_rate_curve=curve,
        learnability=learn,
    )
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(payload, f, indent=1)
    print(f'[out] {args.out}', flush=True)

    # console summary
    for split in splits:
        print(f'\n=== {split} ===')
        header = (f'{"h":>2} {"class":>10} {"src":>6} {"pos":>6} {"neg":>5} '
                  f'{"posrate":>8} {"neg/pp":>8} {"tneg/pp":>8} '
                  f'{"edge":>5} {"occ":>5} {"trunc":>5} {"true":>5}')
        print(header)
        for h in HORIZONS:
            for cls in CLASSES + ('overall',):
                r = tables[split][str(h)][cls]
                m = r['modes']
                print(f'{h:>2} {cls:>10} {r["n_src"]:>6} {r["n_pos"]:>6} '
                      f'{r["n_neg"]:>5} {r["pos_rate"]:>8} '
                      f'{r["neg_per_pair"]:>8} {r["true_neg_per_pair"]:>8} '
                      f'{m["near_range_edge"]:>5} {m["occluded_ge2"]:>5} '
                      f'{m["truncated_ge08"]:>5} {m["true_disappear"]:>5}')
    if learn:
        print('\n=== learnability pre-check (geometry logistic, train->val) ===')
        for h in HORIZONS:
            e = learn[str(h)]
            print(f'h={h}: AUC val = {e["auc_val_geometry_logistic"]} '
                  f'(in-sample train {e["auc_train_insample"]}), '
                  f'per-class {e["auc_val_per_class"]}')


if __name__ == '__main__':
    main()
