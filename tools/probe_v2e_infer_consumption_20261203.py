#!/usr/bin/env python3
"""v2e probe: inference-time consumption of the v1 future-write head.

Frozen prereg (2026-12-03, no search, no variants):

  - ckpt:  v1 ep18 = /data/lurui/work_dirs/future_write_v1_18e_20261129/epoch_18.pth
  - config: laca snapshot configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_future_write.py
  - code root: the laca snapshot (git read-only) -- the tree v1 was trained on
    (SGCB head, snapshot future_write semantics).  The probe runs entirely
    against the snapshot; the workspace only hosts this script.
  - mechanism (default OFF, baseline arm runs the untouched eval path):
      1. run the pts detection head once on the LAST history frame (t-1)
         fused BEV feature -> previous-frame predicted boxes (centers+scores);
      2. sample the v1-trained write head at those predicted-box centers
         with the training-time sampling semantics
         (snapshot me_rssm.future_write.sample_object_states with the config's
         future_write_context_radius=1) -> s = sigmoid(logit) existence prob;
      3. greedy nearest-neighbour one-to-one BEV matching between current
         detections and previous-frame predictions, radius 2.0 m;
      4. matched current boxes: score += 0.1 * (2s - 1); unmatched unchanged.

  NOTE on "3x3 avg-pool": the frozen rule text says "3x3 avg-pool +
  grid_sample", but the v1-trained snapshot code applies avg_pool2d only when
  context_radius > 1 and the v1 config pins context_radius=1, so the actual
  training-time semantics at radius 1 is a pure centre grid_sample.  This
  probe calls the snapshot's own sample_object_states with the config value,
  i.e. exactly the training-time code path ("same as training" wins over the
  rule text's parenthetical).  The effective behaviour is recorded in the
  readings json under sampling_semantics.

Eval protocol mirrors the training-loop EvalHook exactly: bs=1, workers from
cfg, single_gpu_test with rescale=True, TJ4DDataset.evaluate (kitti AP40 via
the repo harness).  Judgement gate (frozen): d = v2e - baseline on
pts_bbox/KITTI/Overall_3D_moderate; d >= +0.15 channel confirmed; |d| < 0.15
inconclusive; d <= -0.15 harmful.

Usage (GPU5, UUID-locked in the launcher):
  cd /data/lurui/source/r4det_laca_sgcb_20261105 && \
  OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=GPU-31776cd7-2c41-cc9f-9c2b-5261c893f745 \
  python /home/lurui/workspace/R4Det/tools/probe_v2e_infer_consumption_20261203.py \
      --arm baseline|v2e --out <json> [--limit N] [--skip-eval]
"""
import argparse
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
GPU5_UUID = 'GPU-31776cd7-2c41-cc9f-9c2b-5261c893f745'
MATCH_RADIUS = 2.0
SCORE_GAIN = 0.1

sys.path.insert(0, SNAPSHOT)
import training_old_version  # noqa: E402  (must precede any mmdet3d import)
training_old_version.use_old_version()
assert training_old_version.get_old_version() is True

import numpy as np  # noqa: E402
import torch  # noqa: E402
import mmcv  # noqa: E402

from mmcv import Config  # noqa: E402
from mmcv.parallel import MMDataParallel  # noqa: E402
from mmcv.runner import load_checkpoint  # noqa: E402

import mmdet3d  # noqa: E402
from mmdet3d.datasets import build_dataset, build_dataloader  # noqa: E402
from mmdet3d.models import build_model  # noqa: E402
from mmdet3d.apis import single_gpu_test  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--arm', required=True, choices=['baseline', 'v2e'])
    p.add_argument('--out', required=True, help='readings json path')
    p.add_argument('--limit', type=int, default=0,
                   help='debug: only first N samples (0 = full 2040)')
    p.add_argument('--skip-eval', action='store_true',
                   help='smoke mode: no kitti_eval')
    p.add_argument('--workers', type=int, default=4)
    return p.parse_args()


def guard_gpu_uuid():
    """Hard guard: the only visible device must be GPU5 by UUID."""
    import subprocess
    env_cvd = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    print(f'[guard] CUDA_VISIBLE_DEVICES={env_cvd!r}', flush=True)
    assert env_cvd == GPU5_UUID, (
        f'CUDA_VISIBLE_DEVICES must be exactly the GPU5 UUID {GPU5_UUID}, '
        f'got {env_cvd!r}')
    out = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=index,uuid', '--format=csv,noheader'],
        text=True)
    print('[guard] nvidia-smi index,uuid:\n' + out.strip(), flush=True)
    assert torch.cuda.device_count() == 1, 'exactly one device expected'
    props = torch.cuda.get_device_properties(0)
    print(f'[guard] torch device 0: {props.name}, '
          f'total {props.total_memory / 2**30:.1f} GiB', flush=True)


def quantiles(values):
    if not len(values):
        return None
    arr = np.asarray(values, dtype=np.float64)
    out = {f'p{q}': float(np.percentile(arr, q))
           for q in (0, 5, 25, 50, 75, 95, 100)}
    out.update(mean=float(arr.mean()), n=int(arr.size))
    return out


class V2EInjector:
    """Hooks the snapshot eval path to add the v2e score adjustment.

    Hook points (snapshot R4Det.py):
      - extract_pts_feat: record the last per-frame radar BEV (t-1's is the
        last call before the current-frame extract_feat starts).
      - extract_feat (feat_or_dict==0): record the returned fused BEV of the
        last history frame (t-1), its validity mask and its img_metas.
      - extract_feat (feat_or_dict==1, BEFORE the original call): snapshot the
        persistent h/z state and the published SGCB aligned context -- both
        correspond to the t-1 fusion step at this moment -- then run the
        t-1 detection (head + get_bboxes with the t-1 SGCB context, exactly
        what a t-1-time detection would have used) and sample the write head
        at the predicted centers.
      - simple_test (wrapper): reset per-batch state; after the untouched
        original simple_test returns, apply greedy matching + score update.
    """

    def __init__(self, module):
        self.m = module
        self.tf = module.temporal_fusion
        self.head = module.pts_bbox_head
        assert self.tf is not None and self.tf.accepts_future_write
        self.reset_batch()
        self.agg = dict(
            batches=0, samples=0, samples_applied=0, samples_skipped_invalid=0,
            cur_boxes=0, prev_boxes=0, matched=0,
            s_matched=[], scores_matched_before=[], scores_matched_after=[],
            scores_all_before=[], scores_all_after=[], deltas=[],
            prev_score_quantiles=[])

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

    # ---- hooks ----------------------------------------------------------
    def _extract_pts_feat(self, pts, img_metas):
        out = self._orig_extract_pts(pts, img_metas)
        self.batch['t1_radar_occ'] = out[0].detach()
        return out

    def _extract_feat(self, points, img, img_metas, is_valid_mask=None,
                      feat_or_dict=0, **kw):
        if feat_or_dict == 1:
            # Snapshot the t-1-time RSSM state and SGCB context BEFORE the
            # current-frame forward overwrites/publishes them.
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
            # History calls run t = 0 .. N-2 in order; the last one is t-1.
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
        # Head-input layout = fusion output transposed (snapshot convention;
        # same frozen-v1 approximation the in-repo cbm_observe documents).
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
        # Existence probability at every predicted previous-frame centre,
        # using the training-time sampling semantics (snapshot code).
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
        # free the head graph promptly
        del outs

    def _simple_test(self, points, img_metas, img=None, rescale=False, **kw):
        self.reset_batch()
        self.batch['rescale'] = bool(rescale)
        bbox_list = self._orig_simple_test(
            points, img_metas, img=img, rescale=rescale, **kw)
        if self.batch.get('prev') is not None:
            self._rescore(bbox_list)
            self.agg['batches'] += 1
        else:
            self.agg['batches'] += 1
            self.agg['samples'] += len(bbox_list)
            self.agg['samples_skipped_invalid'] += len(bbox_list)
        self.reset_batch()
        return bbox_list

    # ---- frozen mechanism ------------------------------------------------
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
                before = float(new_scores[ci])
                after = before + SCORE_GAIN * (2.0 * s_val - 1.0)
                new_scores[ci] = after
                self.agg['s_matched'].append(s_val)
                self.agg['scores_matched_before'].append(before)
                self.agg['scores_matched_after'].append(after)
                self.agg['deltas'].append(after - before)
            self.agg['scores_all_after'] += new_scores.tolist()
            cur['scores_3d'] = new_scores

    def _accumulate(self, bbox_list):
        self.agg['batches'] += 1


class LimitedView:
    """First-N read-only view of a dataset for smoke runs."""

    def __init__(self, dataset, limit):
        self.dataset = dataset
        self.limit = limit

    def __len__(self):
        return min(self.limit, len(self.dataset))

    def __getattr__(self, name):
        return getattr(self.dataset, name)

    def __getitem__(self, idx):
        return self.dataset[idx]


def main():
    args = parse_args()
    guard_gpu_uuid()
    torch.manual_seed(0)
    np.random.seed(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    cfg = Config.fromfile(CONFIG)
    cfg.model.pretrained = None
    cfg.model.train_cfg = None
    figures_path = os.path.join('/tmp', 'r4det_v2e_probe_figures')
    os.makedirs(figures_path, exist_ok=True)
    cfg.model['meta_info'] = {'figures_path': figures_path,
                              'project_name': 'TJ4D'}

    dataset = build_dataset(cfg.data.val, dict(test_mode=True))
    if args.limit > 0:
        dataset = LimitedView(dataset, args.limit)
    data_loader = build_dataloader(
        dataset, samples_per_gpu=1, workers_per_gpu=args.workers,
        dist=False, shuffle=False)

    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    model.CLASSES = dataset.CLASSES

    # Key/shape verification BEFORE loading: a silently skipped key or a
    # size-mismatched tensor would corrupt the probe undetected.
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

    injector = None
    if args.arm == 'v2e':
        injector = V2EInjector(module)
        injector.attach()

    t0 = time.time()
    outputs = single_gpu_test(model, data_loader)
    elapsed = time.time() - t0
    print(f'[test] {args.arm}: {len(outputs)} samples in {elapsed:.1f}s',
          flush=True)
    if injector is not None:
        injector.detach()

    readings = dict(
        arm=args.arm,
        ckpt=CKPT,
        config=CONFIG,
        code_root=SNAPSHOT,
        n_samples=len(outputs),
        wall_seconds=round(elapsed, 1),
        match_radius_m=MATCH_RADIUS,
        score_gain=SCORE_GAIN,
        sampling_semantics=dict(
            code='snapshot me_rssm.future_write.sample_object_states',
            context_radius_cfg=int(
                module.temporal_fusion.future_write_context_radius),
            avg_pool_applied=bool(
                module.temporal_fusion.future_write_context_radius > 1),
            note=('v1-trained semantics: pure centre grid_sample at '
                  'context_radius=1; the rule-text "3x3 avg-pool" does not '
                  'match the trained code path and was NOT applied')),
    )
    if injector is not None:
        agg = injector.agg
        readings['v2e_stats'] = dict(
            batches=agg['batches'],
            samples=agg['samples'],
            samples_applied=agg['samples_applied'],
            samples_skipped_invalid=agg['samples_skipped_invalid'],
            cur_boxes_total=agg['cur_boxes'],
            prev_boxes_total=agg['prev_boxes'],
            matched_total=agg['matched'],
            match_rate=(agg['matched'] / agg['cur_boxes']
                        if agg['cur_boxes'] else None),
            s_matched=quantiles(agg['s_matched']),
            scores_matched_before=quantiles(agg['scores_matched_before']),
            scores_matched_after=quantiles(agg['scores_matched_after']),
            scores_all_before=quantiles(agg['scores_all_before']),
            scores_all_after=quantiles(agg['scores_all_after']),
            deltas=quantiles(agg['deltas']),
        )

    if not args.skip_eval:
        logger = 'print'
        ap_dict = dataset.evaluate(
            outputs, logger=logger, pipeline=cfg.eval_pipeline)
        readings['metrics'] = {k: float(v) for k, v in ap_dict.items()}
        overall = readings['metrics'].get(
            'pts_bbox/KITTI/Overall_3D_moderate')
        print(f'[eval] {args.arm} Overall_3D_moderate = {overall}', flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w') as f:
        json.dump(readings, f, indent=2, sort_keys=True)
    print(f'[done] readings -> {out}', flush=True)


if __name__ == '__main__':
    main()
