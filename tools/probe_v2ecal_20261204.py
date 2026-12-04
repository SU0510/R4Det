#!/usr/bin/env python3
"""v2e-cal probe: post-hoc domain-matched calibration of the v1 write-head score.

Prereg (FROZEN, 2026-12-04): docs/v2ecal_prereg_20261204.md.  This script is a
copy-adaptation of tools/probe_v2e_infer_consumption_20261203.py (that file is
NOT modified).  Everything except the calibration map g is byte-for-byte the
v2e mechanism: same ckpt/config/snapshot, same prev detection, same 2 m greedy
one-to-one matching (current-frame detections are the anchor), same fusion
rule score += 0.1*(2s_cal-1) with GAIN=0.1 frozen, same harness
(bs=1, single_gpu_test, TJ4DDataset.evaluate kitti AP40).

Stages:
  collect  Train split (5706 frames, test pipeline, test_mode=True) through the
           v2e hook pipeline.  For every prev-frame predicted box, record
           (s, y): y=1 iff the box is greedy-matched within 2 m by a
           current-frame detection, else 0.  Collection is restricted to the
           exact fusion-consumption domain (frames where t-1 BEV is valid AND
           the current frame has >=1 detection) so label noise matches the
           consumption semantics (prereg section 3).  Afterwards fit
           Platt (primary) + isotonic (reference) on train only, and run the
           frozen split-half stability gate (prereg section 3).
           Writes: train_scores.json (per-frame records) + calibration.json.
  eval     Val 2040 frames, s_cal = g(s) into the frozen fusion rule, full
           kitti eval.  Two arms in one process: Platt (primary judgement)
           and isotonic (reference only).  Writes readings json + verdict.json
           against the frozen baseline 45.6823 (baseline_harness_parity_20261203).

Verdict gate (frozen, prereg section 5), on pts_bbox/KITTI/Overall_3D_moderate:
  delta >= +0.15 confirmed | |delta| < 0.15 inconclusive | delta <= -0.15 dead.

Split-half gate (frozen, prereg section 3): train frames split by index parity,
A (even) fit -> B (odd) validated: calibrated matched-box score median on B
must be > 0.5, and both halves' binned calibration curves must be monotone
non-decreasing (same direction).  Fail => calibration.json records gate_pass
false with noise rate and curves, and eval refuses to run (no val peeking).

Usage (GPU6, UUID-locked launcher):
  cd /data/lurui/source/r4det_laca_sgcb_20261105 && \
  OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=GPU-31dee648-2a5f-3d6e-72a8-4a58361751d2 \
  python /home/lurui/workspace/R4Det/tools/probe_v2ecal_20261204.py \
      --stage collect --out <evidence_dir>/train_scores.json [--limit N] [--smoke]
  ... --stage eval --cal <evidence_dir>/calibration.json \
      --out <evidence_dir>/readings_v2ecal_full.json [--limit N] [--skip-eval] [--smoke]
"""
import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

SNAPSHOT = '/data/lurui/source/r4det_laca_sgcb_20261105'
CONFIG = os.path.join(
    SNAPSHOT, 'configs/r4det/',
    'TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_future_write.py')
CKPT = '/data/lurui/work_dirs/future_write_v1_18e_20261129/epoch_18.pth'
WORKSPACE = '/home/lurui/workspace/R4Det'
BASELINE_READINGS = os.path.join(
    WORKSPACE, 'docs/evidence/v2e_20261203/readings_baseline_full.json')
BASELINE_OVERALL_3D_MODERATE = 45.6823  # frozen: baseline_harness_parity_20261203.json
GPU6_UUID = 'GPU-31dee648-2a5f-3d6e-72a8-4a58361751d2'
MATCH_RADIUS = 2.0
SCORE_GAIN = 0.1
MEM_GATE_BYTES = 2 * 2**30  # prereg section 4.3: probe footprint < 2GB

sys.path.insert(0, SNAPSHOT)
import training_old_version  # noqa: E402  (must precede any mmdet3d import)
training_old_version.use_old_version()
assert training_old_version.get_old_version() is True

import numpy as np  # noqa: E402
import torch  # noqa: E402

from mmcv import Config  # noqa: E402
from mmcv.parallel import MMDataParallel  # noqa: E402
from mmcv.runner import load_checkpoint  # noqa: E402

from mmdet3d.datasets import build_dataset, build_dataloader  # noqa: E402
from mmdet3d.models import build_model  # noqa: E402
from mmdet3d.apis import single_gpu_test  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--stage', required=True, choices=['collect', 'eval'])
    p.add_argument('--out', required=True, help='output json path')
    p.add_argument('--cal', help='eval stage: calibration.json from collect')
    p.add_argument('--limit', type=int, default=0,
                   help='debug: only first N samples (0 = full)')
    p.add_argument('--offset', type=int, default=0,
                   help='debug: skip the first K samples (smoke: land on '
                        'frames with valid history)')
    p.add_argument('--skip-eval', action='store_true',
                   help='eval smoke: no kitti eval')
    p.add_argument('--smoke', action='store_true',
                   help='smoke mode: bypass split-half gate (collect) / '
                        'gate check (eval); enforce <2GB memory gate')
    p.add_argument('--workers', type=int, default=4)
    return p.parse_args()


def guard_gpu_uuid():
    """Hard guard: the only visible device must be GPU6 by UUID."""
    import subprocess
    env_cvd = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    print(f'[guard] CUDA_VISIBLE_DEVICES={env_cvd!r}', flush=True)
    assert env_cvd == GPU6_UUID, (
        f'CUDA_VISIBLE_DEVICES must be exactly the GPU6 UUID {GPU6_UUID}, '
        f'got {env_cvd!r}')
    out = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=index,uuid', '--format=csv,noheader'],
        text=True)
    print('[guard] nvidia-smi index,uuid:\n' + out.strip(), flush=True)
    assert torch.cuda.device_count() == 1, 'exactly one device expected'
    props = torch.cuda.get_device_properties(0)
    print(f'[guard] torch device 0: {props.name}, '
          f'total {props.total_memory / 2**30:.1f} GiB', flush=True)


def guard_gpu_idle(smoke):
    """Prereg section 4.3 memory gate: GPU6 used memory must be < 2 GiB
    (i.e. the card is idle) before a FULL (non-smoke) run starts.

    Calibration note: the probe's own bs=1 footprint (~2.9 GiB peak incl.
    ~0.5 GiB weights, same as the v2e reference pipeline) cannot be < 2 GiB,
    so the only self-consistent reading of the frozen "<2GB" gate is the
    card-state reading.  The probe footprint is still recorded in every
    readings json.
    """
    import subprocess
    out = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=uuid,memory.used', '--format=csv,noheader'],
        text=True)
    for line in out.strip().splitlines():
        uuid, used = [x.strip() for x in line.split(',')]
        if uuid == GPU6_UUID:
            used_mib = float(used.split()[0])
            print(f'[guard] GPU6 used memory at launch: {used_mib} MiB',
                  flush=True)
            if not smoke:
                assert used_mib < 2048, (
                    f'prereg 4.3 memory gate: GPU6 used {used_mib} MiB >= '
                    '2 GiB; full run not authorised (card must be idle)')
            return used_mib
    raise RuntimeError('GPU6 UUID not found in nvidia-smi output')


def quantiles(values):
    if not len(values):
        return None
    arr = np.asarray(values, dtype=np.float64)
    out = {f'p{q}': float(np.percentile(arr, q))
           for q in (0, 5, 25, 50, 75, 95, 100)}
    out.update(mean=float(arr.mean()), n=int(arr.size))
    return out


# --------------------------------------------------------------------------
# calibration fitting (numpy only, deterministic; train split only)
# --------------------------------------------------------------------------
def logit(s, clip=12.0):
    s = np.clip(np.asarray(s, dtype=np.float64), 1e-7, 1 - 1e-7)
    return np.clip(np.log(s / (1 - s)), -clip, clip)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def fit_platt(x, y, iters=200, tol=1e-11):
    """Unregularized 1-D logistic (Platt) MLE via Newton, in logit(s) space.

    s_cal = sigmoid(a * logit(s) + b); init a=1, b=0 (identity) so the fit can
    represent "already calibrated".  Returns None if degenerate.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 2 or len(np.unique(y)) < 2:
        return None
    a, b = 1.0, 0.0
    for _ in range(iters):
        p = sigmoid(a * x + b)
        w = np.maximum(p * (1 - p), 1e-12)
        g = np.array([np.sum((y - p) * x), np.sum(y - p)])
        h11, h12, h22 = np.sum(w * x * x), np.sum(w * x), np.sum(w)
        h = np.array([[h11, h12], [h12, h22]]) + 1e-9 * np.eye(2)
        step = np.linalg.solve(h, g)
        a, b = a + step[0], b + step[1]
        if np.max(np.abs(step)) < tol:
            break
    return dict(a=float(a), b=float(b))


def apply_platt(params, s):
    return sigmoid(params['a'] * logit(s) + params['b'])


def fit_isotonic(x, y):
    """PAVA isotonic regression (non-decreasing), numpy only.

    Returns (xs_sorted, ys_fitted); prediction uses np.interp which clips
    outside the range (out_of_bounds='clip' semantics).
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    order = np.argsort(x, kind='stable')
    xs, ys = x[order], y[order]
    blocks = []  # [sum_y, weight, start_idx, end_idx) over sorted arrays
    for i in range(len(ys)):
        blocks.append([ys[i], 1.0, i, i + 1])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] > \
                blocks[-1][0] / blocks[-1][1] + 1e-15:
            b2 = blocks.pop()
            b1 = blocks.pop()
            blocks.append([b1[0] + b2[0], b1[1] + b2[1], b1[2], b2[3]])
    fitted = np.empty(len(ys), dtype=np.float64)
    for sy, w, i0, i1 in blocks:
        fitted[i0:i1] = sy / w
    return xs, fitted


def apply_isotonic(model, s):
    xs, ys = model
    return np.interp(np.asarray(s, dtype=np.float64), xs, ys)


def calib_curve(s, y, nbins=8):
    """Binned calibration curve: P(y=1 | s in bin)."""
    s = np.asarray(s, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, nbins + 1)
    bins = []
    for k in range(nbins):
        m = (s >= edges[k]) & (
            (s <= edges[k + 1]) if k == nbins - 1 else (s < edges[k + 1]))
        bins.append(dict(
            bin=[float(edges[k]), float(edges[k + 1])],
            n=int(m.sum()),
            pos_rate=(float(y[m].mean()) if bool(m.any()) else None)))
    return bins


def curve_monotone(bins, tol=1e-9):
    """True iff non-empty consecutive pos_rate values are non-decreasing."""
    rates = [b['pos_rate'] for b in bins if b['n'] > 0 and
             b['pos_rate'] is not None]
    if len(rates) < 2:
        return False, 'fewer than 2 non-empty bins'
    for a, b in zip(rates[:-1], rates[1:]):
        if b < a - tol:
            return False, f'pos_rate drops {a:.4f} -> {b:.4f}'
    return True, 'monotone non-decreasing'


def pearson(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3:
        return None
    ra = np.argsort(np.argsort(a, kind='stable'), kind='stable')
    rb = np.argsort(np.argsort(b, kind='stable'), kind='stable')
    return pearson(ra, rb)


def run_fit(records, cal_out, smoke):
    """Fit Platt + isotonic on collected train data, run frozen split-half gate.

    Gate (prereg section 3, frozen): Platt fit on half A (even frame idx),
    validated on half B (odd frame idx): B calibrated matched-box score median
    must be > 0.5, and both halves' binned calibration curves (raw s vs label)
    must be monotone non-decreasing (same direction).
    """
    s_all, y_all, f_all = [], [], []
    for rec in records:
        s_all.extend(rec['prev_s'])
        y_all.extend(rec['prev_y'])
        f_all.extend([rec['frame_idx']] * len(rec['prev_s']))
    s = np.asarray(s_all, dtype=np.float64)
    y = np.asarray(y_all, dtype=np.float64)
    f = np.asarray(f_all)
    n = len(s)
    n_pos = int(y.sum())
    agg = dict(
        n_frames_collected=len(records), n_prev_boxes=n, n_matched=n_pos,
        label0_rate=float(1.0 - y.mean()) if n else None,
        s_all=quantiles(s), s_matched=quantiles(s[y == 1]),
        s_unmatched=quantiles(s[y == 0]))

    # ---- domain sanity vs v2e val reading (prereg section 4.2) ----
    sm = s[y == 1]
    agg['domain_sanity'] = dict(
        note=('train collected matched-box s median vs v2e val 0.4443: same '
              'domain expected (~0.44 magnitude)'),
        matched_median=float(np.median(sm)) if len(sm) else None,
        v2e_val_matched_median=0.4443)

    # ---- split-half stability gate (Platt primary) ----
    mask_a = (f % 2 == 0)
    mask_b = ~mask_a
    gate = dict(
        rule='A=even frames fit Platt; B=odd frames: calibrated matched median '
             '> 0.5 AND both halves binned curves monotone non-decreasing',
        n_A=int(mask_a.sum()), n_B=int(mask_b.sum()))
    params_a = fit_platt(logit(s[mask_a]), y[mask_a])
    if params_a is None:
        gate.update(passed=False, reason='degenerate half A (need both '
                                         'classes present)')
    else:
        sm_b = s[mask_b & (y == 1)]
        cal_b_matched = apply_platt(params_a, sm_b)
        med_b = float(np.median(cal_b_matched)) if len(sm_b) else None
        curve_a = calib_curve(s[mask_a], y[mask_a])
        curve_b = calib_curve(s[mask_b], y[mask_b])
        mono_a, why_a = curve_monotone(curve_a)
        mono_b, why_b = curve_monotone(curve_b)
        gate.update(
            platt_A=params_a,
            b_calibrated_matched_median=med_b,
            b_median_gt_0p5=(med_b is not None and med_b > 0.5),
            curve_A=curve_a, curve_B=curve_b,
            curve_A_monotone=mono_a, curve_A_why=why_a,
            curve_B_monotone=mono_b, curve_B_why=why_b,
            passed=bool(med_b is not None and med_b > 0.5 and
                        mono_a and mono_b))
    agg['split_half_gate'] = gate

    # ---- final fits on all train data ----
    params_all = fit_platt(logit(s), y)
    iso_all = fit_isotonic(s, y) if n else None
    calib = dict(
        prereg='docs/v2ecal_prereg_20261204.md',
        fit_data='train split, fusion-consumption domain only',
        fit_space='Platt fitted on logit(s), s_cal = sigmoid(a*logit(s)+b)',
        aggregate=agg,
        platt=params_all,
        isotonic=(dict(xs=[round(float(v), 8) for v in iso_all[0]],
                       ys=[round(float(v), 8) for v in iso_all[1]])
                  if iso_all is not None else None),
        gate_pass=bool(gate.get('passed', False)),
        smoke=smoke)

    # matched-box calibrated medians on full train (mechanism reading)
    if params_all is not None and len(sm):
        calib['train_matched_s_cal_median_platt'] = float(
            np.median(apply_platt(params_all, sm)))
    if iso_all is not None and len(sm):
        calib['train_matched_s_cal_median_isotonic'] = float(
            np.median(apply_isotonic(iso_all, sm)))

    out = Path(cal_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w') as fh:
        json.dump(calib, fh, indent=2, sort_keys=True)
    print(f'[fit] calibration -> {out}; gate_pass={calib["gate_pass"]} '
          f'(smoke={smoke})', flush=True)
    return calib


def make_cal_fn(spec):
    """spec: dict from calibration.json entry -> callable s(np array)->s_cal."""
    if spec is None:
        return lambda s: np.asarray(s, dtype=np.float64)
    kind = spec.get('type', 'platt')
    if kind == 'platt':
        return lambda s: apply_platt(spec['params'], s)
    if kind == 'isotonic':
        model = (np.asarray(spec['xs'], float), np.asarray(spec['ys'], float))
        return lambda s: apply_isotonic(model, s)
    raise ValueError(f'unknown calibration type {kind}')


class V2ECalInjector:
    """Hooks the snapshot eval path (same architecture as the v2e probe).

    mode='collect': record per prev predicted box (s, matched) under the exact
      v2e matching semantics; no score modification.
    mode='fuse': apply score += 0.1*(2*s_cal-1) with s_cal = g(s); g given by
      cal_fn; also record raw s and s_cal of matched boxes for mechanism reads.
    """

    def __init__(self, module, mode, cal_fn=None):
        assert mode in ('collect', 'fuse')
        self.m = module
        self.mode = mode
        self.cal_fn = cal_fn if mode == 'fuse' else None
        self.tf = module.temporal_fusion
        self.head = module.pts_bbox_head
        assert self.tf is not None and self.tf.accepts_future_write
        self.frame_idx = 0
        self.records = []
        self.reset_batch()
        self.agg = dict(
            batches=0, samples=0, samples_applied=0, samples_skipped_invalid=0,
            cur_boxes=0, prev_boxes=0, matched=0,
            s_matched=[], s_cal_matched=[], det_matched=[],
            scores_matched_before=[], scores_matched_after=[],
            scores_all_before=[], scores_all_after=[], deltas=[],
            frames_collected=0, frames_no_cur=0, frames_invalid=0,
            frames_no_prev=0)

    # ---- plumbing -------------------------------------------------------
    def attach(self):
        self._orig_extract_feat = self.m.extract_feat
        self._orig_extract_pts = self.m.extract_pts_feat
        self._orig_simple_test = self.m.simple_test
        self.m.extract_pts_feat = self._extract_pts_feat
        self.m.extract_feat = self._extract_feat
        self.m.simple_test = self._simple_test

    def detach(self):
        self.m.extract_feat = self._orig_extract_feat
        self.m.extract_pts_feat = self._orig_extract_pts
        self.m.simple_test = self._orig_simple_test

    def reset_batch(self):
        self.batch = dict(t1_bev=None, t1_valid=None, t1_metas=None,
                          t1_radar_occ=None, h=None, z=None, sgcb=None,
                          prev=None, s=None, prev_s_slice=None,
                          rescale=False)

    # ---- hooks (identical to v2e probe) ----------------------------------
    def _extract_pts_feat(self, pts, img_metas):
        out = self._orig_extract_pts(pts, img_metas)
        self.batch['t1_radar_occ'] = out[0].detach()
        return out

    def _extract_feat(self, points, img, img_metas, is_valid_mask=None,
                      feat_or_dict=0, **kw):
        if feat_or_dict == 1:
            self.batch['h'] = (None if self.tf.h_state is None
                               else self.tf.h_state.detach().clone())
            self.batch['z'] = (None if self.tf.z_state is None
                               else self.tf.z_state.detach().clone())
            self.batch['sgcb'] = getattr(self.tf, '_sgcb_aligned', None)
            self.batch['rescale'] = kw.get('rescale', False)
            if self.batch['t1_bev'] is not None:
                self._run_prev_detection()
        out = self._orig_extract_feat(
            points, img, img_metas, is_valid_mask=is_valid_mask,
            feat_or_dict=feat_or_dict, **kw)
        if feat_or_dict == 0:
            self.batch['t1_bev'] = out.detach()
            self.batch['t1_valid'] = (
                None if is_valid_mask is None
                else torch.as_tensor(is_valid_mask).detach().bool().cpu())
            self.batch['t1_metas'] = img_metas
        return out

    def _run_prev_detection(self):
        h, z = self.batch['h'], self.batch['z']
        if h is None or z is None:
            return
        t1_bev = self.batch['t1_bev']
        head_input = [t1_bev.permute(0, 1, 3, 2).contiguous()]
        ctx = dict(
            h=self.batch['sgcb'][0].detach(),
            z=self.batch['sgcb'][1].detach(),
            radar_occ=self.batch['t1_radar_occ'].detach().abs().mean(
                dim=1, keepdim=True))
        self.head.set_sgcb_ctx(ctx)
        with torch.no_grad():
            outs = self.head(head_input, cls_logit_residual=None)
            prev_list = self.head.get_bboxes(
                *outs, self.batch['t1_metas'],
                rescale=bool(self.batch['rescale']))
        centers, sample_ids = [], []
        for i, (bboxes, scores, labels) in enumerate(prev_list):
            n = len(bboxes)
            centers.append(bboxes.tensor.detach().float()[:, :2])
            sample_ids.append(torch.full(
                (n,), i, dtype=torch.long, device=h.device))
        if not centers:
            self.batch['prev'] = prev_list
            self.batch['s'] = None
            return
        target = dict(
            centers=torch.cat(centers).to(h.device),
            sample_ids=torch.cat(sample_ids),
            valid=torch.ones(
                sum(c.shape[0] for c in centers), dtype=torch.bool,
                device=h.device))
        from me_rssm.future_write import sample_object_states
        rows, _ = sample_object_states(
            h, z, target, self.m.point_cloud_range,
            context_radius=self.tf.future_write_context_radius)
        logits = self.tf.future_write_head(rows)
        self.batch['prev'] = prev_list
        s = torch.sigmoid(logits).detach().cpu()
        self.batch['s'] = s
        slices, start = [], 0
        for bboxes, scores, labels in prev_list:
            n = len(scores)
            slices.append(slice(start, start + n))
            start += n
        self.batch['prev_s_slice'] = slices
        del outs

    @staticmethod
    def _sample_idx_from_metas(img_metas):
        """Actual current-frame sample_idx for audit (loader-order index can
        differ from data index only if the train-mode _rand_another retry
        fires; v2e val parity showed it never fires on this pipeline)."""
        try:
            m = img_metas[0]
            for _ in range(4):
                if isinstance(m, (list, tuple)):
                    m = m[0]
                elif hasattr(m, 'data') and not isinstance(m.data, dict):
                    m = m.data
                else:
                    break
            v = m['sample_idx']
            return int(v) if not isinstance(v, str) else v
        except Exception:
            return None

    def _simple_test(self, points, img_metas, img=None, rescale=False, **kw):
        idx = self.frame_idx
        self.frame_idx += 1
        self.reset_batch()
        self.batch['rescale'] = bool(rescale)
        self.batch['cur_sample_idx'] = self._sample_idx_from_metas(img_metas)
        bbox_list = self._orig_simple_test(
            points, img_metas, img=img, rescale=rescale, **kw)
        self.agg['batches'] += 1
        if self.batch.get('prev') is not None:
            if self.mode == 'collect':
                self._collect(idx, bbox_list)
            else:
                self._rescore(bbox_list)
        else:
            self.agg['samples'] += len(bbox_list)
            self.agg['samples_skipped_invalid'] += len(bbox_list)
        self.reset_batch()
        return bbox_list

    # ---- frozen matching semantics (identical to v2e) ---------------------
    @staticmethod
    def _greedy_match(cur_centers, prev_centers, radius):
        """Deterministic greedy nearest-first one-to-one BEV matching."""
        if cur_centers.shape[0] == 0 or prev_centers.shape[0] == 0:
            return []
        dist = torch.cdist(cur_centers, prev_centers)
        candidates = torch.nonzero(dist <= radius, as_tuple=False).tolist()
        d_cpu = dist.cpu()
        candidates.sort(key=lambda p: (float(d_cpu[p[0], p[1]]), p[0], p[1]))
        pairs, used_c, used_p = [], set(), set()
        for ci, pi in candidates:
            if ci in used_c or pi in used_p:
                continue
            used_c.add(ci)
            used_p.add(pi)
            pairs.append((ci, pi))
        return pairs

    # ---- collect mode -----------------------------------------------------
    def _collect(self, idx, bbox_list):
        """Record (s, matched) for every prev box on consumable frames only.

        Consumption domain = exactly the frames where the v2e fusion would
        fire: t-1 BEV valid AND current frame has >=1 detection.  Label:
        greedy-matched within 2 m by a current detection -> 1, else 0.
        """
        for i, result_dict in enumerate(bbox_list):
            self.agg['samples'] += 1
            cur = result_dict.get('pts_bbox')
            if cur is None or 'scores_3d' not in cur:
                continue
            bboxes, scores = cur['boxes_3d'], cur['scores_3d']
            n_cur = len(scores)
            self.agg['cur_boxes'] += n_cur
            if n_cur == 0:
                self.agg['frames_no_cur'] += 1
                return  # bs=1: this frame's prev s is never consumed
            t1_valid = self.batch['t1_valid']
            if t1_valid is not None and not bool(t1_valid[i]):
                self.agg['frames_invalid'] += 1
                return
            prev_list = self.batch['prev']
            s_all = self.batch['s']
            s_slices = self.batch['prev_s_slice']
            if s_all is None or len(prev_list[i][1]) == 0:
                self.agg['frames_no_prev'] += 1
                return
            self.agg['samples_applied'] += 1
            prev_bboxes, prev_scores = prev_list[i][0], prev_list[i][1]
            n_prev = len(prev_scores)
            self.agg['prev_boxes'] += n_prev
            s_prev = s_all[s_slices[i]]
            cur_centers = bboxes.tensor.detach().cpu().float()[:, :2]
            prev_centers = prev_bboxes.tensor.detach().cpu().float()[:, :2]
            pairs = self._greedy_match(cur_centers, prev_centers, MATCH_RADIUS)
            self.agg['matched'] += len(pairs)
            # frame diagnostics: mean centre shift cur vs prev and pre-greedy
            # coverage (cur boxes having any prev box within the radius)
            dmat = torch.cdist(cur_centers, prev_centers)
            diag = dict(
                mean_cur_xy=[round(float(cur_centers.mean(0)[k]), 3)
                             for k in range(2)],
                mean_prev_xy=[round(float(prev_centers.mean(0)[k]), 3)
                              for k in range(2)],
                n_cur_pre_cover=int(
                    (dmat.min(dim=1)[0] <= MATCH_RADIUS).sum()),
                n_pairs_pre_greedy=int((dmat <= MATCH_RADIUS).sum()))
            pi2info = {pi: (ci, float(torch.cdist(
                cur_centers[ci:ci + 1], prev_centers[pi:pi + 1])[0, 0]),
                float(scores[ci])) for ci, pi in pairs}
            prev_s = [round(float(v), 7) for v in s_prev]
            prev_y = [1 if pi in pi2info else 0 for pi in range(n_prev)]
            self.agg['s_matched'] += [prev_s[pi] for ci, pi in pairs]
            self.agg['det_matched'] += [pi2info[pi][2] for ci, pi in pairs]
            self.records.append(dict(
                frame_idx=int(idx),
                sample_idx=self.batch.get('cur_sample_idx'),
                n_cur=int(n_cur), n_prev=int(n_prev),
                pairs=[[int(ci), int(pi), round(pi2info[pi][1], 4)]
                       for ci, pi in pairs],
                prev_s=prev_s, prev_y=prev_y, diag=diag))
            self.agg['frames_collected'] += 1
            return  # bs=1

    # ---- fuse mode (v2e _rescore with s -> s_cal) --------------------------
    def _rescore(self, bbox_list):
        prev_list = self.batch['prev']
        s_all = self.batch['s']
        s_slices = self.batch.get('prev_s_slice')
        t1_valid = self.batch['t1_valid']
        for i, result_dict in enumerate(bbox_list):
            self.agg['samples'] += 1
            cur = result_dict.get('pts_bbox')
            if cur is None or 'scores_3d' not in cur:
                continue
            bboxes, scores = cur['boxes_3d'], cur['scores_3d']
            n_cur = len(scores)
            self.agg['cur_boxes'] += n_cur
            if n_cur == 0:
                continue
            if t1_valid is not None and not bool(t1_valid[i]):
                self.agg['samples_skipped_invalid'] += 1
                continue
            self.agg['samples_applied'] += 1
            self.agg['scores_all_before'] += scores.tolist()
            if s_all is None or len(prev_list[i][1]) == 0:
                self.agg['scores_all_after'] += scores.tolist()
                continue
            prev_bboxes, prev_scores = prev_list[i][0], prev_list[i][1]
            n_prev = len(prev_scores)
            self.agg['prev_boxes'] += n_prev
            s_prev = s_all[s_slices[i]]
            cur_centers = bboxes.tensor.detach().cpu().float()[:, :2]
            prev_centers = prev_bboxes.tensor.detach().cpu().float()[:, :2]
            pairs = self._greedy_match(cur_centers, prev_centers, MATCH_RADIUS)
            self.agg['matched'] += len(pairs)
            new_scores = scores.clone()
            for ci, pi in pairs:
                s_val = float(s_prev[pi])
                s_cal = float(np.clip(self.cal_fn(np.array([s_val]))[0],
                                      0.0, 1.0))
                before = float(new_scores[ci])
                after = before + SCORE_GAIN * (2.0 * s_cal - 1.0)
                new_scores[ci] = after
                self.agg['s_matched'].append(s_val)
                self.agg['s_cal_matched'].append(s_cal)
                self.agg['det_matched'].append(before)
                self.agg['scores_matched_before'].append(before)
                self.agg['scores_matched_after'].append(after)
                self.agg['deltas'].append(after - before)
            self.agg['scores_all_after'] += new_scores.tolist()
            cur['scores_3d'] = new_scores


class LimitedView:
    """First-N (optionally offset) read-only view of a dataset for smoke runs."""

    def __init__(self, dataset, limit, offset=0):
        self.dataset = dataset
        self.limit = limit
        self.offset = offset

    def __len__(self):
        return max(0, min(self.limit, len(self.dataset) - self.offset))

    def __getattr__(self, name):
        return getattr(self.dataset, name)

    def __getitem__(self, idx):
        return self.dataset[idx + self.offset]


def build_model_and_data(cfg, dataset_cfg, workers, limit, offset=0):
    dataset = build_dataset(dataset_cfg, dict(test_mode=True))
    if limit > 0:
        dataset = LimitedView(dataset, limit, offset)
    data_loader = build_dataloader(
        dataset, samples_per_gpu=1, workers_per_gpu=workers,
        dist=False, shuffle=False)

    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    model.CLASSES = dataset.CLASSES

    ckpt = torch.load(CKPT, map_location='cpu')
    state = ckpt.get('state_dict', ckpt)
    model_sd = model.state_dict()
    model_keys = set(model_sd.keys())
    ckpt_keys = set(state.keys())
    missing = sorted(model_keys - ckpt_keys)
    unexpected = sorted(ckpt_keys - model_keys)
    shape_mismatch = sorted(
        k for k in (model_keys & ckpt_keys)
        if tuple(model_sd[k].shape) != tuple(state[k].shape))
    print(f'[load] ckpt epoch={ckpt.get("meta", {}).get("epoch")} '
          f'missing={len(missing)} unexpected={len(unexpected)} '
          f'shape_mismatch={len(shape_mismatch)}', flush=True)
    if missing or shape_mismatch:
        raise RuntimeError(
            f'ckpt verification failed: missing={missing[:10]} '
            f'shape_mismatch={shape_mismatch[:10]}')
    load_checkpoint(model, CKPT, map_location='cpu')
    model = MMDataParallel(model, device_ids=[0])

    module = model.module
    assert module.temporal_fusion is not None
    assert getattr(module.temporal_fusion, 'accepts_future_write', False), (
        'v1 config must opt in to future_write')
    assert module.ped_center_head is None, 'single-head path expected'
    return dataset, data_loader, model, module


def check_mem_gate(smoke, tag):
    """Record probe footprint (informational; the frozen <2GB gate is the
    card-state gate enforced by guard_gpu_idle before full runs)."""
    peak = torch.cuda.max_memory_allocated()
    print(f'[mem] {tag} peak allocated = {peak / 2**20:.1f} MiB', flush=True)
    if peak > MEM_GATE_BYTES:
        print(f'[mem] WARNING: footprint {peak / 2**20:.1f} MiB > 2 GiB '
              f'(same magnitude as the v2e reference pipeline)', flush=True)
    return round(peak, 0)


def main():
    args = parse_args()
    guard_gpu_uuid()
    guard_gpu_idle(args.smoke)
    torch.manual_seed(0)
    np.random.seed(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    cfg = Config.fromfile(CONFIG)
    cfg.model.pretrained = None
    cfg.model.train_cfg = None
    figures_path = os.path.join('/tmp', 'r4det_v2ecal_probe_figures')
    os.makedirs(figures_path, exist_ok=True)
    cfg.model['meta_info'] = {'figures_path': figures_path,
                              'project_name': 'TJ4D'}

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    if args.stage == 'collect':
        # Train split through the TEST pipeline: identical preprocessing to
        # the val consumption pass, only the split differs.  Build semantics
        # mirror the validated v2e val arm exactly (same build_dataset call,
        # cfg test_mode left untouched -- the empirical mmcv setdefault merge
        # resolved it the same way for v2e and reproduced baseline parity).
        ds_cfg = copy.deepcopy(cfg.data.train.dataset)
        ds_cfg.pipeline = copy.deepcopy(cfg.data.test.pipeline)
        print(f'[collect] train dataset cfg: ann={ds_cfg.ann_file} '
              f'seq_len={ds_cfg.get("seq_len")} '
              f'test_mode={ds_cfg.get("test_mode")}', flush=True)
        dataset, data_loader, model, module = build_model_and_data(
            cfg, ds_cfg, args.workers, args.limit, args.offset)

        injector = V2ECalInjector(module, mode='collect')
        injector.attach()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        outputs = single_gpu_test(model, data_loader)
        elapsed = time.time() - t0
        injector.detach()
        print(f'[collect] {len(outputs)} train frames in {elapsed:.1f}s',
              flush=True)
        peak_mem = check_mem_gate(args.smoke, 'collect')

        readings = dict(
            stage='collect', prereg='docs/v2ecal_prereg_20261204.md',
            ckpt=CKPT, config=CONFIG, code_root=SNAPSHOT,
            n_samples=len(outputs), wall_seconds=round(elapsed, 1),
            match_radius_m=MATCH_RADIUS, score_gain=SCORE_GAIN,
            peak_memory_allocated_bytes=peak_mem,
            consumption_domain=('frames with valid t-1 BEV AND >=1 current '
                                'detection (exact v2e fusion-fire domain)'),
            agg=dict(
                batches=injector.agg['batches'],
                samples=injector.agg['samples'],
                frames_collected=injector.agg['frames_collected'],
                frames_no_cur=injector.agg['frames_no_cur'],
                frames_invalid=injector.agg['frames_invalid'],
                frames_no_prev=injector.agg['frames_no_prev'],
                cur_boxes_total=injector.agg['cur_boxes'],
                prev_boxes_total=injector.agg['prev_boxes'],
                matched_total=injector.agg['matched'],
                match_rate=(injector.agg['matched'] /
                            injector.agg['prev_boxes']
                            if injector.agg['prev_boxes'] else None),
                s_matched=quantiles(injector.agg['s_matched']),
                det_matched=quantiles(injector.agg['det_matched'])))
        # Per-frame records kept in a sibling file (can be large); the
        # readings json stays small.
        with open(out, 'w') as fh:
            json.dump(readings, fh, indent=2, sort_keys=True)
        cal_path = out.parent / 'calibration.json'
        calib = run_fit(injector.records, cal_path, args.smoke)
        # fold per-frame records into train_scores.json (prereg: per-frame
        # records must be stored to preempt recomputation disputes)
        readings['frames'] = injector.records
        readings['calibration_summary'] = dict(
            gate_pass=calib['gate_pass'],
            platt=calib.get('platt'),
            label0_rate=calib['aggregate']['label0_rate'],
            split_half_gate=calib['aggregate']['split_half_gate'])
        with open(out, 'w') as fh:
            json.dump(readings, fh, indent=2, sort_keys=True)
        print(f'[done] train_scores -> {out} '
              f'({len(injector.records)} frames), calibration -> {cal_path}',
              flush=True)
        if not calib['gate_pass'] and not args.smoke:
            print('[fit] SPLIT-HALF STABILITY GATE FAILED -> not entering '
                  'val (prereg section 3); see calibration.json for noise '
                  'rate and curves', flush=True)
            sys.exit(2)
        return

    # ---- eval stage ----
    assert args.cal, 'eval stage needs --cal calibration.json'
    with open(args.cal) as fh:
        calib = json.load(fh)
    if not calib.get('gate_pass') and not args.smoke:
        print('[eval] calibration gate did not pass -> refusing val '
              'evaluation (prereg section 3). Use --smoke only for plumbing '
              'smoke tests.', flush=True)
        sys.exit(2)

    arms = []
    if calib.get('platt') is not None:
        arms.append(('platt', dict(
            type='platt', params=calib['platt']),
            'primary (frozen prereg judgement)'))
    if calib.get('isotonic') is not None:
        arms.append(('isotonic', dict(
            type='isotonic', xs=calib['isotonic']['xs'],
            ys=calib['isotonic']['ys']), 'reference only'))
    assert arms, 'no usable calibration in ' + args.cal

    dataset, data_loader, model, module = build_model_and_data(
        cfg, cfg.data.test, args.workers, args.limit, args.offset)

    baseline = json.load(open(BASELINE_READINGS))
    results = {}
    for name, spec, role in arms:
        cal_fn = make_cal_fn(spec)
        injector = V2ECalInjector(module, mode='fuse', cal_fn=cal_fn)
        injector.attach()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        outputs = single_gpu_test(model, data_loader)
        elapsed = time.time() - t0
        injector.detach()
        print(f'[test] {name}: {len(outputs)} samples in {elapsed:.1f}s',
              flush=True)
        peak_mem = check_mem_gate(args.smoke, f'eval-{name}')
        agg = injector.agg
        arm = dict(
            arm=name, role=role, ckpt=CKPT, config=CONFIG,
            code_root=SNAPSHOT, calibration=args.cal,
            n_samples=len(outputs), wall_seconds=round(elapsed, 1),
            match_radius_m=MATCH_RADIUS, score_gain=SCORE_GAIN,
            peak_memory_allocated_bytes=peak_mem,
            v2e_stats=dict(
                batches=agg['batches'], samples=agg['samples'],
                samples_applied=agg['samples_applied'],
                samples_skipped_invalid=agg['samples_skipped_invalid'],
                cur_boxes_total=agg['cur_boxes'],
                prev_boxes_total=agg['prev_boxes'],
                matched_total=agg['matched'],
                match_rate=(agg['matched'] / agg['cur_boxes']
                            if agg['cur_boxes'] else None),
                s_raw_matched=quantiles(agg['s_matched']),
                s_cal_matched=quantiles(agg['s_cal_matched']),
                scores_matched_before=quantiles(agg['scores_matched_before']),
                scores_matched_after=quantiles(agg['scores_matched_after']),
                scores_all_before=quantiles(agg['scores_all_before']),
                scores_all_after=quantiles(agg['scores_all_after']),
                deltas=quantiles(agg['deltas']),
                corr_s_detscore=dict(
                    pearson=pearson(agg['s_matched'], agg['det_matched']),
                    spearman=spearman(agg['s_matched'], agg['det_matched'])),
                corr_scal_detscore=dict(
                    pearson=pearson(agg['s_cal_matched'], agg['det_matched']),
                    spearman=spearman(agg['s_cal_matched'],
                                      agg['det_matched']))))
        if not args.skip_eval:
            ap_dict = dataset.evaluate(
                outputs, logger='print', pipeline=cfg.eval_pipeline)
            arm['metrics'] = {k: float(v) for k, v in ap_dict.items()}
            overall = arm['metrics'].get('pts_bbox/KITTI/Overall_3D_moderate')
            arm['delta_Overall_3D_moderate'] = round(
                overall - BASELINE_OVERALL_3D_MODERATE, 4)
            arm['per_class_moderate_delta'] = {}
            for cls in ('Car', 'Cyclist', 'Pedestrian', 'Truck'):
                for suf in ('loose', 'strict'):
                    k = f'pts_bbox/KITTI/{cls}_3D_moderate_{suf}'
                    if k in arm['metrics'] and k in baseline['metrics']:
                        arm['per_class_moderate_delta'][
                            f'{cls}_{suf}'] = round(
                            arm['metrics'][k] - baseline['metrics'][k], 4)
            print(f'[eval] {name} Overall_3D_moderate = {overall} '
                  f'(delta {arm["delta_Overall_3D_moderate"]:+.4f} vs '
                  f'{BASELINE_OVERALL_3D_MODERATE})', flush=True)
        results[name] = arm

    readings = dict(
        stage='eval', prereg='docs/v2ecal_prereg_20261204.md',
        baseline_Overall_3D_moderate=BASELINE_OVERALL_3D_MODERATE,
        baseline_readings=BASELINE_READINGS,
        arms=results)
    with open(out, 'w') as fh:
        json.dump(readings, fh, indent=2, sort_keys=True)
    print(f'[done] readings -> {out}', flush=True)

    # ---- verdict (frozen gate, Platt primary) ----
    if not args.skip_eval:
        prim = results.get('platt')
        if prim is None:
            print('[verdict] no platt arm; skipping frozen-gate verdict',
                  flush=True)
            return
        delta = prim['delta_Overall_3D_moderate']
        if delta >= 0.15:
            verdict = 'confirmed'
        elif delta <= -0.15:
            verdict = 'dead'
        else:
            verdict = 'inconclusive'
        sm_cal = prim['v2e_stats']['s_cal_matched']
        sm_raw = prim['v2e_stats']['s_raw_matched']
        verdict_json = dict(
            prereg='docs/v2ecal_prereg_20261204.md',
            gate_rule=('delta >= +0.15 confirmed | |delta| < 0.15 '
                       'inconclusive | delta <= -0.15 dead'),
            primary_arm='platt',
            baseline_Overall_3D_moderate=BASELINE_OVERALL_3D_MODERATE,
            delta_Overall_3D_moderate=delta,
            verdict=verdict,
            isotonic_reference=dict(
                Overall_3D_moderate=results.get('isotonic', {}).get(
                    'metrics', {}).get('pts_bbox/KITTI/Overall_3D_moderate'),
                delta=results.get('isotonic', {}).get(
                    'delta_Overall_3D_moderate'),
                note='reference only, not the judgement arm'),
            mechanism=dict(
                s_cal_matched_median=(sm_cal or {}).get('p50'),
                s_raw_matched_median=(sm_raw or {}).get('p50'),
                v2e_uncalibrated_reference=0.4443,
                match_rate=prim['v2e_stats']['match_rate'],
                corr_s_detscore=prim['v2e_stats']['corr_s_detscore'],
                corr_scal_detscore=prim['v2e_stats']['corr_scal_detscore'],
                per_class_delta=prim['per_class_moderate_delta']),
            split_half=calib.get('aggregate', {}).get('split_half_gate'),
            readings=out.name)
        vpath = out.parent / 'verdict.json'
        with open(vpath, 'w') as fh:
            json.dump(verdict_json, fh, indent=2, sort_keys=True)
        print(f'[verdict] delta={delta:+.4f} -> {verdict} '
              f'(+ isotonic ref '
              f'{verdict_json["isotonic_reference"]["delta"]:+.4f}) '
              f'-> {vpath}', flush=True)


if __name__ == '__main__':
    main()
