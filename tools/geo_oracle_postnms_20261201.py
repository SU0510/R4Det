#!/usr/bin/env python3
"""Post-NMS geometry oracle upper bound (offline, zero-GPU).

Question: if every near-threshold surviving post-NMS box could have its
geometry perfectly corrected, how much would Overall_3D_moderate improve?

Arms (same official KITTI eval, mmdet3d pipeline, CPU):
  actual      : raw post-NMS dump boxes/scores/labels (must reproduce 42.5520)
  geo_full    : for each frame GT, take the same-class post-NMS survivor with
                highest IoU; if that IoU >= 0.15 (convertible set), replace the
                survivor's 7-DoF geometry with the GT box (score/label kept,
                box count unchanged).
  geo_near    : same but only GTs whose best-survivor IoU is in
                [0.15, mixed_threshold)  (0.25 Ped/Cyc, 0.5 Car/Truck)
  geo_full+rerank : geo_full geometry AND every box rescored to its max IoU
                against same-class GTs (rank tiebreak like the existing
                score-oracle arm) -> overlap between the two oracle routes.

Matching/dedup rules:
  - assignment: per GT, best same-class survivor (ties -> lowest box index);
  - dedup: a survivor that is best for several GTs serves only the GT with the
    highest IoU (ties -> lowest GT index); losing GTs stay unconverted;
  - no box is added or removed; a converted box keeps its identity.

Run from the repo root (needs data/TJ4D/ relative path + module registration):
  cd /home/lurui/workspace/R4Det && OMP_NUM_THREADS=8 \
    CUDA_VISIBLE_DEVICES= /home/lurui/envs/miniforge3/envs/r4det/bin/python \
    tools/geo_oracle_postnms_20261201.py ...
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / 'tools'))
# Module root comes from cwd: run from the repo/snapshot root that contains
# mmdet3d/, me_rssm/ and data/TJ4D/ (snapshot roots also carry the training
# custom_imports modules mmdet3d.kl_hook and me_rssm.sgcb).
sys.path.insert(0, os.getcwd())

from pre_nms_geometry import pairwise_iou64  # noqa: E402

CLASS_NAMES = ('Pedestrian', 'Cyclist', 'Car', 'Truck')
CONVERT_MIN_IOU = 0.15
TIE_EPS = 1e-9          # rank tiebreak on oracle scores (same as merge_analyze)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--anatomy-dir', default=str(
        REPO / 'docs/evidence/basq_q_anatomy_ep16_20261201/ep16'))
    ap.add_argument('--audit-report', default=str(
        REPO / 'docs/evidence/basq_ep12_prenms_audit_20261130/report.json'))
    ap.add_argument('--config', default=str(
        '/data/lurui/work_dirs/basq_v1_18e_20261128/'
        'TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_basq_18e.py'))
    ap.add_argument('--out-dir', default=str(
        REPO / 'docs/evidence/basq_q_anatomy_ep16_20261201/'
        'geometry_oracle_20261201'))
    ap.add_argument('--arms', default='actual,geo_full,geo_near,geo_full_rerank')
    ap.add_argument('--no-eval', action='store_true',
                    help='only build arms + sanity checks (no KITTI eval)')
    ap.add_argument('--iou-check-frames', type=int, default=64,
                    help='frames used for dump-iou_s consistency check')
    return ap.parse_args()


def load_post_rows(anatomy_dir: Path):
    rows = {}
    for shard in sorted(anatomy_dir.glob('shard*/frames.jsonl')):
        with open(shard) as stream:
            for line in stream:
                row = json.loads(line)
                rows[row['sample_idx']] = row
    return rows


def load_gt(anatomy_report: str):
    rep = json.load(open(anatomy_report))
    thr = {int(k): float(v) for k, v in rep['mixed_thresholds'].items()}
    gt = {}
    for frame in rep['frames']:
        gt[str(frame['sample_idx'])] = [
            (np.asarray(r['gt_box'], dtype=np.float64), int(r['label']))
            for r in frame['gt_rows']]
    return gt, thr


def assign_gt_to_survivors(P, L, G, GL, I):
    """Per-GT best same-class survivor assignment with dedup.

    Returns (list of (gt_idx, box_idx, iou) after dedup, n_conflict_frames,
    n_gts_with_same_class_candidate).
    A conflict frame = one where some survivor was best for >1 GT.
    """
    assigns = {}
    n_gts_with_cand = 0
    for j in range(len(G)):
        same = np.nonzero(L == GL[j])[0]
        if not len(same):
            continue
        n_gts_with_cand += 1
        ious = I[same, j]
        k = int(np.argmax(ious))          # ties -> first (lowest box index)
        i = int(same[k])
        assigns.setdefault(i, []).append((float(ious[k]), j))
    n_conflict = sum(1 for c in assigns.values() if len(c) > 1)
    out = []
    for i, cands in assigns.items():
        # survivor serves only its highest-IoU GT (ties -> lowest GT index)
        cands.sort(key=lambda t: (-t[0], t[1]))
        iou, j = cands[0]
        out.append((j, i, iou))
    out.sort()
    return out, n_conflict, n_gts_with_cand


def build_arms(rows, gt, thr, iou_check_frames=64):
    """Return {arm: {sample_idx: (box, score, label)}} plus stats."""
    arms = [a.strip() for a in args_arms.split(',') if a.strip()]
    stats = dict(n_frames=0, n_gt=0, n_assign=0, n_dedup_dropped=0,
                 n_full=0, n_near=0, no_same_class_gt=0,
                 dedup_conflict_frames=0)
    per_class = {c: dict(n_gt=0, n_full=0, n_near=0) for c in range(4)}
    out = {a: {} for a in arms}
    iou_check = []
    for sid, row in rows.items():
        P = np.asarray(row['post']['box'], dtype=np.float64)
        S = np.asarray(row['post']['score'], dtype=np.float64)
        L = np.asarray(row['post']['label'], dtype=np.int64)
        gts = gt.get(sid, [])
        stats['n_frames'] += 1
        stats['n_gt'] += len(gts)
        if not len(gts) or not len(P):
            for a in arms:
                out[a][sid] = (P, S, L)
            continue
        G = np.stack([g[0] for g in gts])
        GL = np.asarray([g[1] for g in gts], dtype=np.int64)
        I, _ = pairwise_iou64(P, G)

        # sanity: dump iou_s should equal max IoU vs same-class GTs
        # (compare only boxes whose class has >=1 GT in the frame)
        if len(iou_check) < iou_check_frames:
            iou_s_dump = np.asarray(row['post']['iou_s'], dtype=np.float64)
            diffs = []
            for c in np.unique(L):
                m = L == c
                gm = GL == c
                if gm.any():
                    cmp = I[np.nonzero(m)[0]][:, gm].max(axis=1)
                    diffs.append(np.abs(iou_s_dump[m] - cmp).max())
            if diffs:
                iou_check.append(max(diffs))

        assigns, n_conflict, n_gts_with_cand = assign_gt_to_survivors(
            P, L, G, GL, I)
        stats['n_assign'] += len(assigns)
        stats['dedup_conflict_frames'] += n_conflict
        stats['no_same_class_gt'] += len(G) - n_gts_with_cand
        full_set = [(j, i, v) for (j, i, v) in assigns
                    if v >= CONVERT_MIN_IOU]
        near_set = [(j, i, v) for (j, i, v) in assigns
                    if CONVERT_MIN_IOU <= v < thr[int(GL[j])]]
        for (j, i, v) in full_set:
            stats['n_full'] += 1
            per_class[int(GL[j])]['n_full'] += 1
        for (j, i, v) in near_set:
            stats['n_near'] += 1
            per_class[int(GL[j])]['n_near'] += 1
        for j in range(len(G)):
            per_class[int(GL[j])]['n_gt'] += 1

        def make(mod_geo, rerank):
            P2 = P.copy()
            if mod_geo:
                for (j, i, v) in mod_geo:
                    P2[i] = G[j]
            if rerank:
                I2, _ = pairwise_iou64(P2, G)
                iou_s_new = np.full(len(P2), -1.0)
                for c in np.unique(L):
                    m = L == c
                    gm = GL == c
                    if gm.any():
                        iou_s_new[m] = \
                            I2[np.nonzero(m)[0]][:, gm].max(axis=1)
                rank = np.arange(len(P2), dtype=np.float64)
                S2 = np.clip(iou_s_new - TIE_EPS * rank, 0.0, 1.0)
            else:
                S2 = S
            return (P2, S2, L)

        if 'actual' in out:
            out['actual'][sid] = (P, S, L)
        if 'geo_full' in out:
            out['geo_full'][sid] = make(full_set, False)
        if 'geo_near' in out:
            out['geo_near'][sid] = make(near_set, False)
        if 'geo_full_rerank' in out:
            out['geo_full_rerank'][sid] = make(full_set, True)
    stats['iou_check_max_abs_diff'] = (
        float(max(iou_check)) if iou_check else None)
    stats['iou_check_frames'] = len(iou_check)
    stats['per_class'] = {CLASS_NAMES[c]: v for c, v in per_class.items()}
    return out, stats, arms


def run_eval(arm, boxes, dataset):
    import torch  # noqa: E402
    from mmdet3d.core.bbox.structures.lidar_box3d import \
        LiDARInstance3DBoxes
    results = []
    for idx in range(len(dataset)):
        sid = str(dataset.data_infos[idx]['image']['image_idx'])
        P, S, L = boxes[sid]
        results.append(dict(pts_bbox=dict(
            boxes_3d=LiDARInstance3DBoxes(
                torch.tensor(P, dtype=torch.float32).reshape(-1, 7)),
            scores_3d=torch.tensor(S, dtype=torch.float32),
            labels_3d=torch.tensor(L, dtype=torch.long))))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ap_dict = dataset.evaluate(results, metric='kitti')
    return ap_dict, buf.getvalue()


def cpu_rotate_iou_patch():
    """CPU replacement for the kitti eval's rotate_iou_gpu_eval.

    This repo's KITTI eval computes rotated IoU with a CUDA kernel; on a
    CUDA-less box we substitute the repo's own numba CPU fallback
    (mmdet3d/core/evaluation/kitti_utils/rotate_iou.rotate_iou_cpu_numba,
    same polygon-clip helpers), njit-compiling its Python double loop.
    Parity is checked by the 'actual' arm against the GPU-kernel reference
    42.5520 (see report).
    """
    import numba
    import mmdet3d.core.evaluation.kitti_utils.rotate_iou as rio
    fast = numba.njit(rio.rotate_iou_cpu_numba)

    def rotate_iou_cpu_eval(boxes, qboxes, criterion=-1, device_id=0):
        return fast(np.asarray(boxes, dtype=np.float32),
                    np.asarray(qboxes, dtype=np.float32), criterion)

    rio.rotate_iou_gpu_eval = rotate_iou_cpu_eval
    return rotate_iou_cpu_eval


def main():
    global args_arms
    ns = parse_args()
    args_arms = ns.arms
    out_dir = Path(ns.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    rows = load_post_rows(Path(ns.anatomy_dir))
    gt, thr = load_gt(ns.audit_report)
    print(f'[load] post frames={len(rows)} gt frames={len(gt)} '
          f'thr={thr} ({time.monotonic()-t0:.1f}s)', flush=True)
    assert set(rows) == set(gt), 'sample_idx mismatch dump vs audit report'
    boxes, stats, arms = build_arms(rows, gt, thr, ns.iou_check_frames)
    print('[arms]', json.dumps(stats), flush=True)

    if ns.no_eval:
        return 0

    os.environ.setdefault('OMP_NUM_THREADS', '8')
    import torch  # noqa: E402  (after env)
    # Some repo ops assert torch.cuda.is_available() at import time (they only
    # dlopen a prebuilt .so). With CUDA_VISIBLE_DEVICES empty no GPU is
    # visible/used, so fake the flag for the duration of the imports only.
    real_is_available = torch.cuda.is_available
    torch.cuda.is_available = lambda: True
    try:
        from mmcv import Config
        from mmdet3d.datasets import build_dataset
        try:
            from mmdet.utils import compat_cfg
        except ImportError:
            from mmdet3d.utils import compat_cfg
    finally:
        torch.cuda.is_available = real_is_available
    cfg = compat_cfg(Config.fromfile(ns.config))
    cpu_iou = None
    if not os.environ.get('CUDA_VISIBLE_DEVICES'):
        # kitti eval needs a CUDA rotated-IoU kernel; substitute the numba
        # CPU port (parity documented via the 'actual' arm reference).
        cpu_iou = cpu_rotate_iou_patch()
    cfg.data.val.test_mode = True
    dataset = build_dataset(cfg.data.val)
    assert len(dataset) == len(rows), (len(dataset), len(rows))
    # coverage check: every dataset frame present in dump
    ref = boxes[arms[0]]
    for idx in range(len(dataset)):
        sid = str(dataset.data_infos[idx]['image']['image_idx'])
        assert sid in ref, f'missing frame {sid}'

    summary = dict(stats=stats, config=ns.config, arms=arms,
                   convert_min_iou=CONVERT_MIN_IOU,
                   iou_engine=('cpu_numba_port'
                               if cpu_iou is not None else 'cuda_kernel'),
                   eval={})
    for arm in arms:
        t1 = time.monotonic()
        ap_dict, stdout = run_eval(arm, boxes[arm], dataset)
        (out_dir / f'eval_stdout_{arm}.txt').write_text(stdout)
        summary['eval'][arm] = ap_dict
        om = ap_dict.get('pts_bbox/KITTI/Overall_3D_moderate')
        print(f'[eval] {arm}: Overall_3D_moderate={om} '
              f'({time.monotonic()-t1:.1f}s)', flush=True)
        (out_dir / 'summary.json').write_text(
            json.dumps(summary, indent=2, allow_nan=False))
    print(f'[done] total {time.monotonic()-t0:.1f}s', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
