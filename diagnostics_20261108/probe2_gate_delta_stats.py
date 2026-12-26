#!/usr/bin/env python
"""Probe 2 (+ Probe 3 capture): per-class SGCB gate/delta mechanism stats with
RAW per-frame array export.

Read-only diagnostic. Runs the SGCB ON-arm config with epoch_16 checkpoint over
the TJ4D val set, with runtime monkey-patches (no repo file modified) that
capture, per level per frame: the refiner's per-anchor delta/logvar/gate, the
parent (pre-SGCB) bbox_pred, published (h, z), level BEV feature.

Raw export (chunked .npz, one per --raw-chunk frames):
  gate_f16 (N,), delta_f16 (N,7), logvar_f16 (N,7),
  decoff_f16 (N,7)  = decoded_box - anchor  (decoded = anchors + decoff;
                      anchors table is constant and stored once in meta),
  mode_u8 (N,)      anchor constant (size,rot) mode id (class = mode // 2),
  gt7_f32 (G,7), gt_lab_u8 (G,),
  pos_a_i32 (P,) pos_gt_i16 (P,) pos_iou_f16 (P,) pos_cls_u8 (P,)
  sample_idx str
meta.npz: anchors_f32 (N,7), kp_offsets_m (M,9,2) world-metre BEV keypoint
offsets per mode, ranges, class_names, log of the run.

Summary stats (per class, class_names = [Pedestrian, Cyclist, Car, Truck]):
  gate mean / frac>0.1 / frac>0.5 over ALL anchors;
  |delta| L2 (trans/size/yaw) mean + q50/90/99 (reservoir 200k/class);
  delta saturation: per-dim frac(|delta_d| / bound_d > 0.95),
    bounds = [2,2,2,1,1,1,0.5];
  gate coverage: frac(positives with gate>0.3), frac(GT covered by >=1
    positive with gate>0.3) per class;
  head-protocol positives (per-class MaxIoUAssigner, exactly the
    train_mixins.anchor_target_3d_single logic, no sampler subsample):
    corr(delta_d, gt_res_d) + sign-agreement (raw and |res|>0.05 masked),
    gt_res = GT - decode(anchors, parent bbox_pred), yaw via sin-diff.
Pedestrian positives additionally dump pooled features (h/z 512-d, BEV 256-d)
for the probe-3 ridge script.
"""
import argparse
import copy
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

import mmcv
from mmcv import Config
from mmcv.parallel import MMDataParallel
from mmcv.runner import load_checkpoint

from mmdet.core import build_assigner          # same builder the head uses
from mmdet.utils import compat_cfg, setup_multi_processes
from mmdet3d.models import build_model
from mmdet3d.datasets import build_dataloader, build_dataset

import me_rssm.sgcb.sgcb_head as sgcb_mod

CLASS_NAMES = ['Pedestrian', 'Cyclist', 'Car', 'Truck']
DELTA_BOUNDS = np.array([2.0, 2.0, 2.0, 1.0, 1.0, 1.0, 0.5], dtype=np.float32)
RESERVOIR_CAP = 200_000
SUBSAMPLE_PER_FRAME = 2000        # per class, per metric, per frame
PED_FEAT_CAP = 64                 # feature records kept per frame for Ped
SIGN_EPS = 0.05
GATE_COV_THR = 0.3
SAT_THR = 0.95
RAW_CHUNK = 50                    # frames per raw .npz


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--out-dir', required=True)
    p.add_argument('--max-batches', type=int, default=0,
                   help='0 = full val pass')
    p.add_argument('--raw-every', type=int, default=1,
                   help='dump raw arrays for every k-th frame (1 = all)')
    p.add_argument('--raw-chunk', type=int, default=RAW_CHUNK)
    return p.parse_args()


class Reservoir:
    def __init__(self, cap):
        self.cap = cap
        self.data = np.empty(cap, dtype=np.float64)
        self.n_seen = 0
        self.n_stored = 0
        self.sum = 0.0
        self.rng = np.random.default_rng(20261108)

    def add(self, values):
        v = np.asarray(values, dtype=np.float64).ravel()
        if v.size == 0:
            return
        self.sum += float(v.sum())
        t_start = self.n_seen
        self.n_seen += v.size
        room = self.cap - self.n_stored
        if room > 0:
            take = min(room, v.size)
            self.data[self.n_stored:self.n_stored + take] = v[:take]
            self.n_stored += take
            v = v[take:]
            t_start = self.n_seen - v.size
        if v.size == 0:
            return
        j = self.rng.integers(0, t_start + v.size, size=v.size)
        mask = j < self.cap
        self.data[j[mask]] = v[mask]

    def stats(self):
        if self.n_stored == 0:
            return dict(mean=None, q50=None, q90=None, q99=None, n_seen=0)
        d = self.data[:self.n_stored]
        return dict(
            mean=self.sum / max(self.n_seen, 1),
            q50=float(np.percentile(d, 50)),
            q90=float(np.percentile(d, 90)),
            q99=float(np.percentile(d, 99)),
            n_seen=int(self.n_seen),
        )


class ClassStats:
    def __init__(self):
        self.gate_sum = 0.0
        self.gate_cnt = 0
        self.gate_hi10 = 0
        self.gate_hi50 = 0
        self.gate_hi30 = 0
        self.res_trans = Reservoir(RESERVOIR_CAP)
        self.res_size = Reservoir(RESERVOIR_CAP)
        self.res_yaw = Reservoir(RESERVOIR_CAP)
        # saturation counters (per dim, over all anchors of this class)
        self.sat_cnt = np.zeros(7, dtype=np.int64)
        self.sat_any = 0
        # positives
        self.n_pos = 0
        self.pos_gate_sum = 0.0
        self.pos_gate30 = 0
        self.pos_abs_delta_sum = np.zeros(7)
        self.pos_abs_res_sum = np.zeros(7)
        self.corr = np.zeros((7, 5))          # sum_x, sum_y, sum_xy, x2, y2
        self.sign_agree = np.zeros(7)
        self.sign_agree_masked = np.zeros(7)
        self.sign_masked_n = np.zeros(7)
        # GT coverage
        self.n_gt = 0
        self.n_gt_covered = 0                 # >=1 pos anchor with gate>0.3


def pool_points(feat, grid):
    """feat: (B, C, H, W); grid: (B, P, 2) normalised -> (B, P, C)."""
    out = F.grid_sample(
        feat, grid.reshape(grid.size(0), -1, 1, 2), mode='bilinear',
        padding_mode='zeros', align_corners=False)
    return out.squeeze(-1).permute(0, 2, 1)          # (B, P, C)


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    cfg = Config.fromfile(args.config)
    # same meta_info injection as tools/test_vod.py does before build_model
    project = os.path.basename(args.config).split('.')[0]
    figures_path = os.path.join(args.out_dir, 'figures_path_' + project)
    os.makedirs(figures_path, exist_ok=True)
    cfg.model.update(meta_info=dict(figures_path=figures_path,
                                    project_name=project))

    # assigners needed for head-protocol matching: build them exactly like
    # Anchor3DHead._init_assigner_sampler does, from the train_cfg present in
    # the config (the model itself is built with train_cfg=None, exactly as
    # tools/test_vod.py does).
    assigner_cfgs = copy.deepcopy(cfg.model.train_cfg.pts.assigner)
    assigners = [build_assigner(a) for a in assigner_cfgs]

    # ---- exact tools/test_vod.py build path ----
    cfg = compat_cfg(cfg)
    setup_multi_processes(cfg)
    cfg.model.pretrained = None
    cfg.gpu_ids = [0]
    cfg.data.test.test_mode = True
    dataset = build_dataset(cfg.data.test)
    loader = build_dataloader(
        dataset,
        samples_per_gpu=1,
        workers_per_gpu=2,
        dist=False,
        shuffle=False)
    cfg.model.train_cfg = None
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    load_checkpoint(model, args.checkpoint, map_location='cpu')
    model = MMDataParallel(model, device_ids=cfg.gpu_ids)
    model.eval()

    # ---- runtime capture patches (no repo file modified) ----
    orig_chunk = sgcb_mod.SGCBRefiner._anchor_chunk
    orig_fwd = sgcb_mod.SGCBRefiner.forward
    state = {'chunks': [], 'sources': None, 'frames': []}

    def patched_chunk(self, level_feat, h, z, radar_occ, pos, offsets_norm,
                      mode_ids, start=0, end=None):
        d, lv, g = orig_chunk(self, level_feat, h, z, radar_occ, pos,
                              offsets_norm, mode_ids, start, end)
        state['chunks'].append((d.detach(), lv.detach(), g.detach()))
        state['sources'] = (level_feat.detach(), h.detach(), z.detach())
        return d, lv, g

    def patched_fwd(self, head, level_feat, level_index, bbox_pred):
        state['chunks'] = []
        state['sources'] = None
        out = orig_fwd(self, head, level_feat, level_index, bbox_pred)
        delta = torch.cat([c[0] for c in state['chunks']], dim=1)
        logvar = torch.cat([c[1] for c in state['chunks']], dim=1)
        gate = torch.cat([c[2] for c in state['chunks']], dim=1)
        state['frames'].append(dict(
            level_index=level_index,
            delta=delta, logvar=logvar, gate=gate,
            pre_bbox_pred=bbox_pred.detach(),
            head=head, sources=state['sources']))
        state['chunks'] = []
        return out

    sgcb_mod.SGCBRefiner._anchor_chunk = patched_chunk
    sgcb_mod.SGCBRefiner.forward = patched_fwd

    stats = [ClassStats() for _ in CLASS_NAMES]
    ped_feats = dict(feat_hz=[], feat_level=[], res_cx=[], res_cy=[],
                     frame=[], gate=[], iou=[])
    raw_buf = []
    raw_meta = {'sample_idx': []}
    anchors_meta = None
    kp_offsets_meta = None
    ranges_meta = None
    raw_written = 0
    raw_skipped = 0
    t0 = time.time()
    n_frames = 0

    def flush_raw():
        nonlocal raw_buf, raw_meta, raw_written
        if not raw_buf:
            return
        start_f = raw_written + raw_skipped
        fn = os.path.join(
            args.out_dir,
            f'raw_frames_{start_f:05d}_{start_f + len(raw_buf):05d}.npz')
        arrs = {}
        for i, rec in enumerate(raw_buf):
            fid = start_f + i
            for k, v in rec.items():
                arrs[f'f{fid:05d}_{k}'] = v
        arrs['sample_idx'] = np.array(raw_meta['sample_idx'])
        np.savez_compressed(fn, **arrs)
        raw_written += len(raw_buf)
        raw_buf = []
        raw_meta = {'sample_idx': []}

    try:
        for bi, data in enumerate(loader):
            if args.max_batches and bi >= args.max_batches:
                break
            with torch.no_grad():
                model(return_loss=False, rescale=True, **data)
            frames = state['frames']
            state['frames'] = []
            # batch nesting under MMDataParallel+bs1:
            #   data[k].data[0] = [per_sample]; per_sample = [3 frame lists],
            #   only the LAST frame is the current frame and carries GT.
            gt_boxes_all = data['gt_bboxes_3d'].data[0]
            gt_labels_all = data['gt_labels_3d'].data[0]
            B = len(gt_boxes_all)
            gt_boxes_list = [gb[-1] for gb in gt_boxes_all]
            gt_labels_list = [gl[-1] for gl in gt_labels_all]
            metas = data['img_metas'].data[0]

            for f in frames:
                head = f['head']
                refiner = head.sgcb_refiner
                lvl = f['sources'][0]
                Bf, C, H, W = lvl.shape
                anchors, mode_ids, offsets_norm = refiner._anchor_context(
                    head, (H, W), lvl.device)
                N = anchors.size(0)
                cls_dev = (mode_ids // 2).to(lvl.device)
                flat = f['pre_bbox_pred'].permute(0, 2, 3, 1).reshape(
                    Bf, N, head.box_code_size)
                decoded = head.bbox_coder.decode(anchors, flat)  # (B,N,7)
                delta, logvar, gate = f['delta'], f['logvar'], f['gate']

                if anchors_meta is None:
                    anchors_meta = anchors.cpu().numpy().astype(np.float32)
                    kp_offsets_meta = refiner._mode_offsets_norm(
                        head, torch.device('cpu')).numpy() * np.array(
                            [head.anchor_generator.ranges[0][3]
                             - head.anchor_generator.ranges[0][0],
                             head.anchor_generator.ranges[0][4]
                             - head.anchor_generator.ranges[0][1]],
                            dtype=np.float32)
                    ranges_meta = np.array(
                        head.anchor_generator.ranges[0], dtype=np.float32)

                # ---- all-anchor gate / delta / saturation stats ----
                for c in range(len(CLASS_NAMES)):
                    sel = (cls_dev == c).nonzero(as_tuple=False).squeeze(-1)
                    if sel.numel() == 0:
                        continue
                    g = gate[:, sel, 0]
                    st = stats[c]
                    st.gate_sum += float(g.sum().item())
                    st.gate_cnt += int(g.numel())
                    st.gate_hi10 += int((g > 0.1).sum().item())
                    st.gate_hi30 += int((g > GATE_COV_THR).sum().item())
                    st.gate_hi50 += int((g > 0.5).sum().item())
                    dsel = delta[:, sel]
                    sat = (dsel.abs() / torch.as_tensor(
                        DELTA_BOUNDS, device=dsel.device)[None, None, :]
                           > SAT_THR)
                    st.sat_cnt += sat.sum(dim=(0, 1)).cpu().numpy()
                    st.sat_any += int(
                        (sat.sum(dim=-1) > 0).sum().item())
                    n_sel = sel.numel()
                    if n_sel > SUBSAMPLE_PER_FRAME:
                        keep = np.random.default_rng(
                            20261108 + bi).choice(
                                n_sel, SUBSAMPLE_PER_FRAME, replace=False)
                        dsel = dsel[:, torch.as_tensor(
                            np.sort(keep), device=dsel.device)]
                    st.res_trans.add(
                        dsel[..., :3].norm(dim=-1).cpu().numpy())
                    st.res_size.add(
                        dsel[..., 3:6].norm(dim=-1).cpu().numpy())
                    st.res_yaw.add(dsel[..., 6].abs().cpu().numpy())

                # ---- positive-anchor matching (head assigner logic) ----
                pc = head.anchor_generator.ranges[0]
                pos_all = []                       # per-batch raw records
                for b in range(B):
                    gt_b = gt_boxes_list[b]
                    gt_l = gt_labels_list[b]
                    if gt_l is None or len(gt_b) == 0:
                        continue
                    gt7 = gt_b.tensor[:, :7].to(lvl.device)
                    for c in range(len(CLASS_NAMES)):
                        gt_mask = (gt_l.to(lvl.device) == c)
                        n_gt_c = int(gt_mask.sum().item())
                        if n_gt_c == 0:
                            continue
                        sel = (cls_dev == c).nonzero(
                            as_tuple=False).squeeze(-1)
                        if sel.numel() == 0:
                            continue
                        assigner = assigners[c]
                        assign_result = assigner.assign(
                            anchors[sel], gt7, None, gt_l.to(lvl.device))
                        # mmdet 2.x AssignResult: positives are gt_inds > 0
                        pos = (assign_result.gt_inds > 0).nonzero(
                            as_tuple=False).reshape(-1)
                        st = stats[c]
                        st.n_gt += n_gt_c
                        if pos.numel() == 0:
                            continue
                        gt_inds = (assign_result.gt_inds[pos] - 1).long()
                        ious = assign_result.max_overlaps[pos]
                        a_idx = sel[pos]
                        dec = decoded[b, a_idx]
                        gt_pos = gt7[gt_inds]
                        res = gt_pos.clone()
                        res[:, :6] = gt_pos[:, :6] - dec[:, :6]
                        pr, gr = dec[:, 6], gt_pos[:, 6]
                        res[:, 6] = (torch.cos(pr) * torch.sin(gr)
                                     - torch.sin(pr) * torch.cos(gr))
                        dlt = delta[b, a_idx]
                        gtv = gate[b, a_idx, 0]
                        st.n_pos += int(dlt.size(0))
                        st.pos_gate_sum += float(gtv.sum().item())
                        st.pos_gate30 += int((gtv > GATE_COV_THR).sum().item())
                        st.pos_abs_delta_sum += dlt.abs().sum(0).cpu().numpy()
                        st.pos_abs_res_sum += res.abs().sum(0).cpu().numpy()
                        cov = bool((gtv > GATE_COV_THR).any().item())
                        st.n_gt_covered += int(cov)
                        x = dlt.cpu().numpy().astype(np.float64)
                        y = res.cpu().numpy().astype(np.float64)
                        st.corr[:, 0] += x.sum(0)
                        st.corr[:, 1] += y.sum(0)
                        st.corr[:, 2] += (x * y).sum(0)
                        st.corr[:, 3] += (x * x).sum(0)
                        st.corr[:, 4] += (y * y).sum(0)
                        sx, sy = np.sign(x), np.sign(y)
                        st.sign_agree += (sx == sy).sum(0)
                        mask = np.abs(y) > SIGN_EPS
                        st.sign_agree_masked += ((sx == sy) & mask).sum(0)
                        st.sign_masked_n += mask.sum(0)
                        pos_all.append(dict(
                            a=a_idx.cpu().numpy().astype(np.int32),
                            gt=gt_inds.cpu().numpy().astype(np.int16),
                            iou=ious.cpu().numpy().astype(np.float16),
                            cls=np.full(a_idx.numel(), c, dtype=np.uint8),
                            b=b,
                        ))

                        # probe-3 features: Pedestrian only, capped
                        if c == 0:
                            P = dlt.size(0)
                            if P > PED_FEAT_CAP:
                                keep = np.random.default_rng(
                                    20261109 + bi).choice(
                                        P, PED_FEAT_CAP, replace=False)
                                keep_t = torch.as_tensor(
                                    np.sort(keep), device=lvl.device)
                            else:
                                keep_t = torch.arange(P, device=lvl.device)
                            ctr = dec[keep_t]
                            u = (ctr[:, 0] - pc[0]) / (pc[3] - pc[0])
                            v = (ctr[:, 1] - pc[1]) / (pc[4] - pc[1])
                            kpt = torch.stack([u, v], dim=-1)
                            gy = kpt.unsqueeze(0)
                            gxy = gy.flip(-1)
                            lf = f['sources'][0][b:b + 1]
                            hz = torch.cat(
                                [f['sources'][1][b:b + 1],
                                 f['sources'][2][b:b + 1]], dim=1)
                            fl = pool_points(lf, gy)[0]
                            fh = pool_points(hz, gxy)[0]
                            ped_feats['feat_level'].append(
                                fl.half().cpu().numpy())
                            ped_feats['feat_hz'].append(
                                fh.half().cpu().numpy())
                            ped_feats['res_cx'].append(
                                res[keep_t, 0].cpu().numpy())
                            ped_feats['res_cy'].append(
                                res[keep_t, 1].cpu().numpy())
                            ped_feats['frame'].append(
                                np.full(keep_t.numel(), n_frames + b))
                            ped_feats['gate'].append(
                                gtv[keep_t].cpu().numpy())
                            ped_feats['iou'].append(
                                ious[keep_t].cpu().numpy())

                # ---- raw per-frame export ----
                for b in range(B):
                    if (n_frames + b) % args.raw_every != 0:
                        raw_skipped += 1
                        continue
                    pos_b = [p for p in pos_all if p['b'] == b]
                    if pos_b:
                        pos_arr = dict(
                            pos_a_i32=np.concatenate(
                                [p['a'] for p in pos_b], 0),
                            pos_gt_i16=np.concatenate(
                                [p['gt'] for p in pos_b], 0),
                            pos_iou_f16=np.concatenate(
                                [p['iou'] for p in pos_b], 0),
                            pos_cls_u8=np.concatenate(
                                [p['cls'] for p in pos_b], 0),
                        )
                    else:
                        pos_arr = dict(
                            pos_a_i32=np.zeros(0, np.int32),
                            pos_gt_i16=np.zeros(0, np.int16),
                            pos_iou_f16=np.zeros(0, np.float16),
                            pos_cls_u8=np.zeros(0, np.uint8))
                    gt_l_b = gt_labels_list[b]
                    gt_l_arr = (gt_l_b.cpu().numpy().astype(np.uint8)
                                if gt_l_b is not None and len(gt_l_b)
                                else np.zeros(0, np.uint8))
                    gt7_arr = (gt_boxes_list[b].tensor[:, :7].cpu().numpy()
                               .astype(np.float32)
                               if gt_l_b is not None and len(gt_l_b)
                               else np.zeros((0, 7), np.float32))
                    rec = dict(
                        gate_f16=gate[b, :, 0].half().cpu().numpy(),
                        delta_f16=delta[b].half().cpu().numpy(),
                        logvar_f16=logvar[b].half().cpu().numpy(),
                        decoff_f16=(decoded[b] - anchors).half()
                        .cpu().numpy(),
                        mode_u8=mode_ids.cpu().numpy().astype(np.uint8),
                        gt7_f32=gt7_arr,
                        gt_lab_u8=gt_l_arr,
                        **pos_arr)
                    raw_buf.append(rec)
                    m_b = metas[b] if b < len(metas) else metas[-1]
                    if isinstance(m_b, list):
                        m_b = m_b[-1]
                    if isinstance(m_b, list):
                        m_b = m_b[-1]
                    raw_meta['sample_idx'].append(
                        str(m_b.get('sample_idx', f'{n_frames + b}'))
                        if isinstance(m_b, dict) else f'{n_frames + b}')
                if len(raw_buf) >= args.raw_chunk:
                    flush_raw()
            n_frames += B
            if bi % 50 == 0:
                mmcv.print_log(
                    f'probe2 batch {bi}, frames {n_frames}, '
                    f'elapsed {time.time()-t0:.0f}s', 'mmdet')
    finally:
        sgcb_mod.SGCBRefiner._anchor_chunk = orig_chunk
        sgcb_mod.SGCBRefiner.forward = orig_fwd
        flush_raw()
        np.savez_compressed(
            os.path.join(args.out_dir, 'raw_meta.npz'),
            anchors_f32=anchors_meta if anchors_meta is not None
            else np.zeros((0, 7), np.float32),
            kp_offsets_m=(kp_offsets_meta if kp_offsets_meta is not None
                          else np.zeros((0, 9, 2), np.float32)),
            ranges=ranges_meta if ranges_meta is not None
            else np.zeros(6, np.float32),
            class_names=np.array(CLASS_NAMES),
            raw_every=np.int64(args.raw_every),
            frames_dumped=np.int64(raw_written),
            frames_skipped=np.int64(raw_skipped),
        )
        if ped_feats['feat_hz']:
            np.savez_compressed(
                os.path.join(args.out_dir, 'ped_probe_features.npz'),
                feat_hz=np.concatenate(ped_feats['feat_hz'], 0),
                feat_level=np.concatenate(ped_feats['feat_level'], 0),
                res_cx=np.concatenate(ped_feats['res_cx'], 0),
                res_cy=np.concatenate(ped_feats['res_cy'], 0),
                frame=np.concatenate(ped_feats['frame'], 0),
                gate=np.concatenate(ped_feats['gate'], 0),
                iou=np.concatenate(ped_feats['iou'], 0),
            )
        else:
            mmcv.print_log('probe2 WARNING: no Pedestrian positives captured',
                           'mmdet')

    # ---- aggregate ----
    dims = ['cx', 'cy', 'cz', 'w', 'l', 'h', 'yaw']
    report = dict(
        checkpoint=args.checkpoint,
        config=args.config,
        frames=n_frames,
        elapsed_sec=round(time.time() - t0, 1),
        raw_every=args.raw_every,
        raw_frames_dumped=raw_written,
        classes={},
    )
    for c, name in enumerate(CLASS_NAMES):
        st = stats[c]
        corr, sign, sign_masked = {}, {}, {}
        for d, dn in enumerate(dims):
            s = st.corr[d]
            n = st.n_pos
            if n > 0:
                cov = s[2] / n - (s[0] / n) * (s[1] / n)
                vx = s[3] / n - (s[0] / n) ** 2
                vy = s[4] / n - (s[1] / n) ** 2
                r = float(cov / np.sqrt(vx * vy)) if vx > 0 and vy > 0 \
                    else None
            else:
                r = None
            corr[dn] = r
            sign[dn] = float(st.sign_agree[d] / n) if n else None
            sign_masked[dn] = (
                float(st.sign_agree_masked[d] / st.sign_masked_n[d])
                if st.sign_masked_n[d] > 0 else None)
        report['classes'][name] = dict(
            gate=dict(
                mean=st.gate_sum / max(st.gate_cnt, 1),
                frac_gt_0p1=st.gate_hi10 / max(st.gate_cnt, 1),
                frac_gt_0p3=st.gate_hi30 / max(st.gate_cnt, 1),
                frac_gt_0p5=st.gate_hi50 / max(st.gate_cnt, 1),
                n_anchors=st.gate_cnt,
            ),
            abs_delta=dict(
                trans=st.res_trans.stats(),
                size=st.res_size.stats(),
                yaw=st.res_yaw.stats(),
            ),
            delta_saturation=dict(
                thr=SAT_THR,
                bounds=DELTA_BOUNDS.tolist(),
                per_dim_frac=(
                    st.sat_cnt / max(st.gate_cnt, 1)).tolist(),
                any_dim_frac=st.sat_any / max(st.gate_cnt, 1),
            ),
            positives=dict(
                n_pos=st.n_pos,
                gate_mean_on_pos=st.pos_gate_sum / max(st.n_pos, 1),
                frac_pos_gate_gt03=st.pos_gate30 / max(st.n_pos, 1),
                frac_gt_covered_gate03=st.n_gt_covered / max(st.n_gt, 1),
                n_gt=st.n_gt,
                corr_delta_vs_gtres=corr,
                sign_agree=sign,
                sign_agree_absres_gt005=sign_masked,
                sign_masked_n=int(st.sign_masked_n.sum()),
            ),
        )
        if st.n_pos:
            report['classes'][name]['positives']['mean_delta_per_dim'] = (
                (st.corr[:, 0] / st.n_pos).tolist())
            report['classes'][name]['positives']['mean_abs_delta_per_dim'] = (
                (st.pos_abs_delta_sum / st.n_pos).tolist())
            report['classes'][name]['positives']['mean_res_per_dim'] = (
                (st.corr[:, 1] / st.n_pos).tolist())
            report['classes'][name]['positives']['mean_abs_res_per_dim'] = (
                (st.pos_abs_res_sum / st.n_pos).tolist())

    with open(os.path.join(args.out_dir, 'probe2_gate_delta_stats.json'),
              'w') as fp:
        json.dump(report, fp, indent=2)
    mmcv.print_log(
        'probe2 done: '
        f'{os.path.join(args.out_dir, "probe2_gate_delta_stats.json")}',
        'mmdet')


if __name__ == '__main__':
    main()
