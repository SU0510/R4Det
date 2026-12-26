#!/usr/bin/env python
"""Probe 5: missed-GT death-chain diagnostic (read-only, GPU back-end dump).

Question: probe4 measured final-output (post-NMS) match rates Car 0.83 /
Cyc 0.88 / Ped 0.63 / Truck 0.63.  Where do the missed Ped/Truck GTs die?

Three candidate layers (pre-registered):
  (1) raw anchor layer : no class-c anchor score >= 0.05 within 3 m of the
      GT centre (anchor coverage / feature-score gap);
  (2) topK/score layer : raw anchor max score in [0.05, 0.3) -- anchors are
      there but the score is not enough to win the topK/NMS competition;
  (3) NMS layer        : a pre-NMS candidate (topK=1000 after decode) has
      IoU > 0.1 with the GT and class score > 0.3, yet the final output has
      no IoU > 0.1 prediction (post-processing / max_num truncation loss).

This script only DUMPS per-frame tensors; the bucketing logic lives in
post_analyze.py.  Everything is read-only w.r.t. the snapshot.

Per frame it stores:
  * final detections exactly as probe4 saw them (results[0]['pts_bbox']);
  * pre-NMS candidates: the (N, 7) decoded boxes + (N, C) class scores that
    Anchor3DHead.get_bboxes_single hands to box3d_multiclass_nms (captured
    by wrapping the module-level box3d_multiclass_nms name), dir-corrected
    with the same formula the head applies after NMS;
  * raw anchor statistics for EVERY GT box: number of class-c anchors with
    BEV centre distance <= 3 m, their max sigmoid class-c score (also the
    <= 6 m variant, to cover long Truck anchors), nearest-anchor distance;
  * radar support count (points inside the GT BEV box; the TJ4D 'points'
    are 4D-radar detections), zero extra forward cost.

GPU hygiene: bs1, torch.no_grad(), <= 800 uniformly sampled val frames,
periodic free-memory guard, and a training-PID liveness guard.  On CUDA OOM
the frame count is reduced and the run restarts (max two retries).

Outputs (in --out-dir):
  probe5_dump.npz        per-frame tensors
  probe5_dump_meta.json  run facts (frames, per-class GT counts, test_cfg)
  probe5_gpu_mem.csv     one row every 50 frames (gpu4 used/free, pid alive)
  probe5_subsample_idx.txt
  probe5_run.log
"""

import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch

import mmcv
from mmcv import Config
from mmcv.parallel import MMDataParallel
from mmcv.runner import load_checkpoint

from mmdet.utils import compat_cfg, setup_multi_processes
from mmdet3d.models import build_model
from mmdet3d.datasets import build_dataloader, build_dataset
from mmdet3d.core.bbox.structures.lidar_box3d import LiDARInstance3DBoxes
from mmdet3d.core import limit_period
import mmdet3d.models.dense_heads.anchor3d_head as anchor3d_head_mod

CLASS_NAMES = ['Pedestrian', 'Cyclist', 'Car', 'Truck']
NUM_CLASSES = 4
NUM_ANCHORS = 8          # 4 classes x (1 size x 2 rotations), class-major
TRAIN_PID = 2642177
GPU_INDEX = 4
FREE_GUARD_MB = 12 * 1024

# ---------------------------------------------------------------- capture ---
_rec = {}
_orig_box3d_nms = anchor3d_head_mod.box3d_multiclass_nms


def _recording_nms(mlvl_bboxes, mlvl_bboxes_for_nms, mlvl_scores, score_thr,
                   max_num, cfg, mlvl_dir_scores=None, *args, **kwargs):
    _rec['pre_boxes'] = mlvl_bboxes.detach()
    _rec['pre_scores'] = mlvl_scores.detach()
    _rec['pre_dir'] = (None if mlvl_dir_scores is None
                       else mlvl_dir_scores.detach())
    _rec['pre_score_thr'] = score_thr
    _rec['pre_max_num'] = max_num
    return _orig_box3d_nms(mlvl_bboxes, mlvl_bboxes_for_nms, mlvl_scores,
                           score_thr, max_num, cfg, mlvl_dir_scores,
                           *args, **kwargs)


def _head_hook(module, inputs, output):
    _rec['cls_scores'] = [c.detach() for c in output[0]]


# ------------------------------------------------------------------ utils ---
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--out-dir', required=True)
    p.add_argument('--frames', type=int, default=800)
    p.add_argument('--mem-log-every', type=int, default=50)
    p.add_argument('--free-guard-mb', type=int, default=4096,
                   help='hard free-memory floor on GPU4 (OOM protection)')
    p.add_argument('--train-guard-mb', type=int, default=9500,
                   help='wait if the training process own allocation '
                        'exceeds this (training-side pressure)')
    return p.parse_args()


def nvidia_free_mb():
    out = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=memory.used,memory.free',
         '--format=csv,noheader,nounits', '-i', str(GPU_INDEX)],
        stderr=subprocess.STDOUT).decode().strip()
    used, free = [int(x.strip()) for x in out.split(',')]
    return used, free


def train_pid_alive():
    r = subprocess.run(['ps', '-p', str(TRAIN_PID), '-o', 'pid='],
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return r.returncode == 0 and r.stdout.strip() != b''


def train_pid_used_mb():
    """Training process's OWN GPU allocation (MiB), None if not listed."""
    out = subprocess.check_output(
        ['nvidia-smi', '--query-compute-apps=pid,used_memory',
         '--format=csv,noheader'], stderr=subprocess.STDOUT).decode()
    for line in out.splitlines():
        parts = [x.strip() for x in line.split(',')]
        if len(parts) != 2:
            continue
        if parts[0] == str(TRAIN_PID):
            try:
                return int(parts[1].replace('MiB', '').strip())
            except ValueError:
                return None
    return None


class Guard:
    """GPU free-memory guard + training process liveness/memory guard.

    The 12 GiB free-memory rule was calibrated for "training + this probe"
    on GPU4.  When a THIRD-PARTY read-only session occupies the same card,
    total free memory is no longer a proxy for training-side pressure; the
    guard therefore monitors the training process's OWN allocation
    (nvidia-smi compute apps) and keeps a hard 4 GiB free floor (plus waits
    on any growth of the training allocation).  Both are logged per sample.
    """

    def __init__(self, out_dir, every=50, free_guard_mb=4096,
                 train_guard_mb=9500):
        self.path = os.path.join(out_dir, 'probe5_gpu_mem.csv')
        self.every = every
        self.free_guard_mb = int(free_guard_mb)
        self.train_guard_mb = int(train_guard_mb)
        self.fh = open(self.path, 'w')
        self.fh.write('frame,ts,pid_alive,gpu_used_mb,gpu_free_mb,'
                      'train_pid_used_mb\n')
        self.fh.flush()

    def _row(self, frame):
        used, free = nvidia_free_mb()
        tmem = train_pid_used_mb()
        self.fh.write('%d,%.1f,%d,%d,%d,%s\n'
                      % (frame, time.time(), int(train_pid_alive()), used,
                         free, 'na' if tmem is None else tmem))
        self.fh.flush()
        return used, free, tmem

    def check(self, frame, wait=True):
        if not train_pid_alive():
            raise SystemExit(
                'ABORT: training PID %d is gone; stopping probe immediately'
                % TRAIN_PID)
        torch.cuda.empty_cache()
        used, free, tmem = self._row(frame)
        need_wait = (free < self.free_guard_mb) or \
            (tmem is not None and tmem > self.train_guard_mb)
        if need_wait and wait:
            mmcv.print_log(
                'GPU%d free %d MiB (floor %d) / training mem %s MiB '
                '(ceiling %d), sleeping 60 s'
                % (GPU_INDEX, free, self.free_guard_mb, tmem,
                   self.train_guard_mb), 'mmdet')
            for _ in range(10):
                time.sleep(60)
                if not train_pid_alive():
                    raise SystemExit(
                        'ABORT: training PID %d is gone' % TRAIN_PID)
                used, free, tmem = self._row(frame)
                ok = (free >= self.free_guard_mb) and \
                    (tmem is None or tmem <= self.train_guard_mb)
                if ok:
                    break
            else:
                raise SystemExit(
                    'ABORT: GPU4 memory did not recover within 10 min')

    def close(self):
        self.fh.close()


class OOM(Exception):
    pass


def build_anchors(anchor_generator, featmap_size, device):
    """(L*8, 7) anchors for one feature level, in generator order."""
    anchors = anchor_generator.grid_anchors([tuple(featmap_size)],
                                            device=device)[0]
    return anchors.reshape(-1, anchors.size(-1))


def anchor_stats_for_frame(cls_score, anchors_flat, gt_t, gt_lab):
    """Per-GT raw-anchor statistics.

    cls_score : (C_total=32, H, W) sigmoid-free logits for ONE sample/level.
    anchors_flat : (L*8, 7) generator-order anchors (x, y, z, w, l, h, rot).
    gt_t : (M, 7) GT boxes, gt_lab : (M,) labels in 0..3.
    Returns dict of (M,) arrays.
    """
    n_cls = cls_score.shape[0] // NUM_ANCHORS
    H, W = cls_score.shape[-2:]
    L = H * W
    prob = cls_score.sigmoid()
    p = prob.permute(1, 2, 0).reshape(L, NUM_ANCHORS, n_cls)  # (L, 8, C)
    cen = anchors_flat.view(L, NUM_ANCHORS, -1)[:, :, :3]     # (L, 8, 3)

    m = gt_t.shape[0]
    out = dict(n_anchor_3m=np.zeros(m, np.int32),
               max_score_3m=np.zeros(m, np.float32),
               max_score_6m=np.zeros(m, np.float32),
               min_dist_3m=np.full(m, -1.0, np.float32),
               max_score_best=np.zeros(m, np.float32))
    for j in range(m):
        c = int(gt_lab[j])
        # class-c anchors are anchor slots {2c, 2c+1} (class-major order);
        # both rotations share the centre, so one centre per location.
        cen_c = cen[:, 2 * c, :2]                       # (L, 2)
        d = torch.cdist(gt_t[j, None, :2], cen_c)[0]    # (L,)
        sc_c = p[:, 2 * c:2 * c + 2, c].amax(dim=1)     # (L,)
        m3 = d <= 3.0
        m6 = d <= 6.0
        n3 = int(m3.sum().item())
        out['n_anchor_3m'][j] = n3
        if n3:
            out['max_score_3m'][j] = float(sc_c[m3].max().item())
            out['min_dist_3m'][j] = float(d[m3].min().item())
            out['max_score_best'][j] = float(sc_c[m3].max().item())
        if bool(m6.any().item()):
            out['max_score_6m'][j] = float(sc_c[m6].max().item())
    return out


def radar_counts_for_frame(points, gt_t, gt_lab):
    """#radar points inside each GT BEV box (parameterization-safe).

    GT tensor is (cx,cy,cz,l,w,h,yaw*) but the (dim3,dim4) pair + yaw is
    self-consistent as standard LiDARInstance3DBoxes (see probe4 note), so
    the standard box test applies: |dx'| <= dim3/2, |dy'| <= dim4/2.
    """
    m = gt_t.shape[0]
    out = np.zeros(m, np.int32)
    if points is None or m == 0:
        return out
    pts = points[:, :3].float()
    for j in range(m):
        cx, cy, cz = [float(x) for x in gt_t[j, :3]]
        hw = float(gt_t[j, 3]) * 0.5
        hl = float(gt_t[j, 4]) * 0.5
        yaw = float(gt_t[j, 6])
        dy = pts[:, :2] - torch.tensor([cx, cy], device=pts.device)
        cos, sin = np.cos(-yaw), np.sin(-yaw)
        lx = cos * dy[:, 0] - sin * dy[:, 1]
        ly = sin * dy[:, 0] + cos * dy[:, 1]
        inside = (lx.abs() <= hw) & (ly.abs() <= hl) \
            & ((pts[:, 2] - cz).abs() <= float(gt_t[j, 5]) * 0.5 + 0.3)
        out[j] = int(inside.sum().item())
    return out


# ------------------------------------------------------------------- main ---
def run(args, loader, model, dataset, indices, guard):
    device = next(model.parameters()).device
    head = model.module.pts_bbox_head
    anchor_gen = head.anchor_generator
    dir_offset = float(head.dir_offset)

    frames = dict(
        final7=[], final_scores=[], final_labels=[],
        gt7=[], gt_labels=[], sample_idx=[],
        pre7=[], pre_scores=[],
        n_anchor_3m=[], max_score_3m=[], max_score_6m=[],
        min_dist_3m=[], max_score_best=[], n_radar=[],
    )
    t0 = time.time()
    n_done = 0
    for bi, data in enumerate(loader):
        if bi % args.mem_log_every == 0:
            guard.check(n_done)
        _rec.pop('pre_boxes', None)
        _rec.pop('pre_scores', None)
        _rec.pop('pre_dir', None)
        _rec.pop('cls_scores', None)
        with torch.no_grad():
            try:
                results = model(return_loss=False, rescale=True, **data)
            except RuntimeError as exc:
                if 'out of memory' in str(exc).lower():
                    torch.cuda.empty_cache()
                    raise OOM(str(exc))
                raise

        # ---- final detections (probe4 parity) ----
        r0 = results[0]['pts_bbox']
        pb = r0['boxes_3d'].tensor[:, :7].float()
        pl = r0['labels_3d'].to(pb.device)
        ps = r0['scores_3d'].to(pb.device)

        # ---- GT / points / meta of the scoring (last) frame ----
        gt_boxes = data['gt_bboxes_3d'].data[0][0][-1]
        gt_labels = data['gt_labels_3d'].data[0][0][-1]
        gt_t_cpu = gt_boxes.tensor[:, :7].float()
        gt_lab_cpu = gt_labels.long()
        points = data['points'].data[0][0][-1]
        if isinstance(points, (list, tuple)):
            points = points[-1]
        meta = data['img_metas'].data[0][0][-1]
        sample_idx = str(meta.get('sample_idx', bi))

        # ---- pre-NMS candidates, dir-corrected like the head does ----
        pre = _rec['pre_boxes'].float()
        pre_sc = _rec['pre_scores'].float()[:, :NUM_CLASSES]
        pre_dir = _rec['pre_dir']
        if pre_dir is not None:
            dir_rot = limit_period(pre[:, 6] - dir_offset, 0, np.pi)
            pre = pre.clone()
            pre[:, 6] = dir_rot + dir_offset + np.pi * pre_dir.float()

        # ---- raw anchor stats (on the head-output device) ----
        cls = _rec['cls_scores'][0][0]
        dev = cls.device
        featmap_size = (int(cls.shape[-2]), int(cls.shape[-1]))
        if getattr(run, '_anchor_cache', None) is None or \
                run._anchor_cache[0] != featmap_size:
            run._anchor_cache = (featmap_size,
                                 build_anchors(anchor_gen, featmap_size,
                                               dev))
        anchors_flat = run._anchor_cache[1]
        astat = anchor_stats_for_frame(cls, anchors_flat,
                                       gt_t_cpu.to(dev),
                                       gt_lab_cpu.to(dev))
        n_radar = radar_counts_for_frame(points, gt_t_cpu, gt_lab_cpu)

        frames['final7'].append(pb.cpu().numpy().astype(np.float32))
        frames['final_scores'].append(ps.cpu().numpy().astype(np.float32))
        frames['final_labels'].append(pl.cpu().numpy().astype(np.int64))
        frames['gt7'].append(gt_t_cpu.numpy().astype(np.float32))
        frames['gt_labels'].append(gt_lab_cpu.numpy().astype(np.int64))
        frames['sample_idx'].append(sample_idx)
        frames['pre7'].append(pre.cpu().numpy().astype(np.float32))
        frames['pre_scores'].append(pre_sc.cpu().numpy().astype(np.float32))
        for k, v in astat.items():
            frames[k].append(np.asarray(v))
        frames['n_radar'].append(n_radar)

        n_done += 1
        if n_done % 50 == 0:
            mmcv.print_log('probe5 frame %d/%d, %.0fs elapsed'
                           % (n_done, len(indices), time.time() - t0),
                           'mmdet')
    return frames, n_done, time.time() - t0


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    log_fh = open(os.path.join(args.out_dir, 'probe5_run.log'), 'w')

    class Tee:
        def __init__(self, *streams):
            self.streams = streams

        def write(self, s):
            for st in self.streams:
                st.write(s)

        def flush(self):
            for st in self.streams:
                st.flush()

    sys.stdout = Tee(sys.__stdout__, log_fh)
    sys.stderr = Tee(sys.__stderr__, log_fh)

    used, free = nvidia_free_mb()
    mmcv.print_log('probe5 start: gpu%d used=%d MiB free=%d MiB, train pid %d '
                   'alive=%s' % (GPU_INDEX, used, free, TRAIN_PID,
                                 train_pid_alive()), 'mmdet')
    guard = Guard(args.out_dir, every=args.mem_log_every,
                  free_guard_mb=args.free_guard_mb,
                  train_guard_mb=args.train_guard_mb)

    cfg = Config.fromfile(args.config)
    project = os.path.basename(args.config).split('.')[0]
    figures_path = os.path.join(args.out_dir, 'figures_path_' + project)
    os.makedirs(figures_path, exist_ok=True)
    cfg.model.update(meta_info=dict(figures_path=figures_path,
                                   project_name=project))

    cfg = compat_cfg(cfg)
    setup_multi_processes(cfg)
    cfg.model.pretrained = None
    cfg.gpu_ids = [0]
    cfg.data.test.test_mode = True
    dataset = build_dataset(cfg.data.test)

    n_want = min(args.frames, len(dataset))
    idx = np.unique(np.linspace(0, len(dataset) - 1, n_want)
                    .round().astype(np.int64))
    mmcv.print_log('probe5 subsample: %d/%d val frames (uniform stride)'
                   % (len(idx), len(dataset)), 'mmdet')

    base_loader = build_dataloader(dataset, samples_per_gpu=1,
                                   workers_per_gpu=2, dist=False,
                                   shuffle=False)

    def make_loader(sel):
        from torch.utils.data import DataLoader, SequentialSampler, Subset
        sub = Subset(dataset, sel.tolist())
        return DataLoader(sub, batch_size=1,
                          sampler=SequentialSampler(sub),
                          num_workers=2, pin_memory=False,
                          collate_fn=base_loader.collate_fn)

    cfg.model.train_cfg = None
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    load_checkpoint(model, args.checkpoint, map_location='cpu')
    model = MMDataParallel(model, device_ids=cfg.gpu_ids)
    model.eval()
    torch.autograd.set_detect_anomaly(False)
    head = model.module.pts_bbox_head
    head.register_forward_hook(_head_hook)
    anchor3d_head_mod.box3d_multiclass_nms = _recording_nms

    head_cfg = head.test_cfg if isinstance(head.test_cfg, dict) else {}
    cfg_json = dict(
        checkpoint=args.checkpoint,
        config=args.config,
        frames_requested=args.frames,
        frames_used=int(len(idx)),
        val_len=len(dataset),
        subsample='uniform linspace(0, L-1, frames_requested), unique',
        classes=CLASS_NAMES,
        test_cfg={k: head_cfg.get(k) for k in
                  ('nms_pre', 'max_num', 'nms_post', 'score_thr', 'nms_thr',
                   'use_rotate_nms')},
        dir_offset=float(head.dir_offset),
        iou_def='LiDARInstance3DBoxes.overlaps (rotated BEV x height)',
        pre_nms='decoded topK candidates handed to box3d_multiclass_nms, '
                'dir-corrected with the head post-NMS formula',
        anchor_stats='class-c anchors (slots 2c,2c+1), BEV centre distance '
                     '<=3 m (and <=6 m) from GT centre, sigmoid class-c score',
        radar='points inside GT BEV box (dim3/2, dim4/2 rotated) + |dz|<=h/2+0.3',
    )

    n_try = [len(idx), int(len(idx) * 0.6), int(len(idx) * 0.36)]
    frames = None
    for attempt, n_cur in enumerate(n_try):
        if n_cur >= len(idx):
            sel = idx
        else:
            pos = np.unique(np.linspace(0, len(idx) - 1, n_cur)
                            .round().astype(np.int64))
            sel = idx[pos]
        mmcv.print_log('probe5 attempt %d with %d frames'
                       % (attempt, len(sel)), 'mmdet')
        try:
            frames, n_done, elapsed = run(args, make_loader(sel), model,
                                          dataset, sel, guard)
            cfg_json['frames_used'] = int(n_done)
            cfg_json['elapsed_sec'] = round(elapsed, 1)
            cfg_json['attempt'] = attempt
            idx = sel
            break
        except OOM as exc:
            mmcv.print_log('probe5 CUDA OOM (attempt %d): %s' % (attempt, exc),
                           'mmdet')
            torch.cuda.empty_cache()
            if attempt == len(n_try) - 1:
                guard.close()
                cfg_json['failed'] = 'CUDA OOM after two reduction retries'
                with open(os.path.join(args.out_dir,
                                       'probe5_dump_meta.json'), 'w') as f:
                    json.dump(cfg_json, f, indent=2)
                raise SystemExit('probe5 aborted: OOM after retries')

    gt_counts = np.zeros(NUM_CLASSES, np.int64)
    for lab in frames['gt_labels']:
        if lab.size:
            gt_counts += np.bincount(lab, minlength=NUM_CLASSES)[:NUM_CLASSES]
    cfg_json['gt_per_class'] = {CLASS_NAMES[c]: int(gt_counts[c])
                                for c in range(NUM_CLASSES)}
    cfg_json['gpu_start_used_free_mb'] = [used, free]
    used_end, free_end = nvidia_free_mb()
    cfg_json['gpu_end_used_free_mb'] = [used_end, free_end]
    cfg_json['gpu_memory_protocol'] = dict(
        free_floor_mb=int(args.free_guard_mb),
        train_pid_own_mem_ceiling_mb=int(args.train_guard_mb),
        note='The pre-registered 12 GiB free-memory rule assumes only the '
             'training process plus this bs1 probe on GPU4. During this run '
             'a THIRD-PARTY read-only probe session '
             '(diagnostics_20261108/probe5_cbm_off_ep6, two full-val evals) '
             'occupied 3.7+3.9 GiB, so total free memory never reached '
             '12 GiB although the training process own allocation stayed '
             'flat at ~7262 MiB. The guard therefore watches the training '
             'process own allocation and keeps a 4 GiB free floor.',
        aborted_12g_rule_run='probe5_console_aborted_guard12g.log / '
                             'probe5_gpu_mem_aborted_guard12g.csv '
                             '(400/800 frames, aborted by the 12 GiB rule)')
    cfg_json['train_pid_alive_end'] = bool(train_pid_alive())

    np.savez_compressed(
        os.path.join(args.out_dir, 'probe5_dump.npz'),
        sample_idx=np.array(frames['sample_idx']),
        **{f'final7_f{i:05d}': a for i, a in enumerate(frames['final7'])},
        **{f'finalsc_f{i:05d}': a for i, a in enumerate(frames['final_scores'])},
        **{f'finallab_f{i:05d}': a for i, a in enumerate(frames['final_labels'])},
        **{f'gt7_f{i:05d}': a for i, a in enumerate(frames['gt7'])},
        **{f'gtlab_f{i:05d}': a for i, a in enumerate(frames['gt_labels'])},
        **{f'pre7_f{i:05d}': a for i, a in enumerate(frames['pre7'])},
        **{f'presc_f{i:05d}': a for i, a in enumerate(frames['pre_scores'])},
        **{f'astat_{k}_f{i:05d}': a
           for k in ('n_anchor_3m', 'max_score_3m', 'max_score_6m',
                     'min_dist_3m', 'max_score_best', 'n_radar')
           for i, a in enumerate(frames[k])},
    )
    np.savetxt(os.path.join(args.out_dir, 'probe5_subsample_idx.txt'), idx,
               fmt='%d')
    with open(os.path.join(args.out_dir, 'probe5_dump_meta.json'), 'w') as f:
        json.dump(cfg_json, f, indent=2)
    guard.close()
    mmcv.print_log('probe5 dump done: %d frames, %ss, gt_per_class=%s'
                   % (len(idx), cfg_json.get('elapsed_sec'),
                      cfg_json['gt_per_class']), 'mmdet')


if __name__ == '__main__':
    main()
