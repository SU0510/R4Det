"""SCD probe anchor-level mini-dump: h_cur/z_cur (2026-12-05).

Companion to scd_probe_dump_20261205.py (which covered the PUBLISHED
aligned-history states). This dump covers the missing hypothesis-tree link:
the CURRENT-FRAME post-transition posterior states h_t/z_t, injected by the
detector as ctx['h_cur']/ctx['z_cur'] (R4Det.py L1538-1563, fusion_out[3]/[4])
but consumed by nobody in this config (P3_publish_structure.md §3).

Per frame, for the same selection protocol as the main dump (seed 0,
pos_iou=0.1, pos_cap=250, negatives=200 -> row-identical anchors):
  - sampled features: bev (level_feat) a1+a3 (redundant covariate),
    h_cur/z_cur a1/a3/a9/d1/d3/d9 (1pt / patched-3x3 / 9kp, anchor- and
    decoded-coords), published h/z a1 (same-row cross-check)
  - *_alt 1pt keys for hcur/zcur (smoke only): empirical grid-convention check
  - scalars: anchors/decoded/iou/gt_idx/gt_cls/gt_box/offset_agt/offset_dgt
  - per-channel RMS/mean of h_cur/z_cur (P5 scale check, z/h ratio)
fp16 storage; hard stop at --max-gb; progress json every --progress-every
frames (dump_hcur_progress.json) so partial state is always on disk.

Usage (from the r4det snapshot root so custom modules import):
  cd /data/lurui/source/r4det_laca_sgcb_20261105
  OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=7 python \
      /home/lurui/workspace/R4Det/tools/scd_probe_dump_hcur_20261205.py \
      --config <cfg> --checkpoint <pth> --out-dir <dir> [--smoke 8] ...
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

SNAPSHOT = '/data/lurui/source/r4det_laca_sgcb_20261105'
sys.path.insert(0, SNAPSHOT)

import mmcv  # noqa: E402
from mmdet3d.core.bbox.structures.lidar_box3d import (  # noqa: E402
    LiDARInstance3DBoxes)
from mmcv.ops import box_iou_rotated  # noqa: E402
from mmdet3d.models import build_detector  # noqa: E402
from mmdet3d.datasets import build_dataset  # noqa: E402
from mmcv.runner import load_checkpoint  # noqa: E402
from mmcv.parallel import collate  # noqa: E402

_KEYPOINT_LOCAL_UNITS = (
    (0.0, 0.0),
    (1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0),
    (1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0),
)

# map name -> granularities dumped
MAP_GRANS = {
    'bev': ('a1', 'a3'),
    'hcur': ('a1', 'a3', 'a9', 'd1', 'd3', 'd9'),
    'zcur': ('a1', 'a3', 'a9', 'd1', 'd3', 'd9'),
    'h': ('a1',),
    'z': ('a1',),
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--out-dir', required=True)
    p.add_argument('--smoke', type=int, default=0)
    p.add_argument('--max-frames', type=int, default=0)
    p.add_argument('--negatives', type=int, default=200)
    p.add_argument('--pos-cap', type=int, default=250)
    p.add_argument('--pos-iou', type=float, default=0.1)
    p.add_argument('--max-gb', type=float, default=15.0)
    p.add_argument('--progress-every', type=int, default=50)
    p.add_argument('--seed', type=int, default=0)
    return p.parse_args()


def kpt_world(centers, w, l, yaw):
    """(N,9,2) world keypoints: centre + R(yaw) @ local units * half extents."""
    units = torch.tensor(_KEYPOINT_LOCAL_UNITS, device=centers.device)
    local = units.unsqueeze(0) * torch.stack(
        [w * 0.5, l * 0.5], dim=-1).unsqueeze(1)          # (N,9,2)
    cos, sin = torch.cos(yaw).unsqueeze(-1), torch.sin(yaw).unsqueeze(-1)
    kx = centers[:, 0:1] + local[..., 0] * cos - local[..., 1] * sin
    ky = centers[:, 1:1 + 1] + local[..., 0] * sin + local[..., 1] * cos
    return torch.stack([kx, ky], dim=-1)                   # (N,9,2)


def norm01(pts, pc):
    """Physical (x,y) -> [0,1] over anchor range extent."""
    ext = torch.tensor([pc[3] - pc[0], pc[4] - pc[1]],
                       device=pts.device, dtype=pts.dtype)
    return (pts - torch.tensor([pc[0], pc[1]], device=pts.device,
                               dtype=pts.dtype)) / ext


def grid_for_map(map_name, xn, yn):
    """grid_sample grid for one map from normalised (x,y) queries.

    Head-frame maps (level_feat): dim0=y, dim1=x -> grid=(x,y).
    Fusion-frame maps (h/z, h_cur/z_cur): dim0=x, dim1=y -> grid=(y,x)
    [refiner gxy; empirically verified on the published h/z dump].
    """
    if map_name == 'bev':
        return torch.stack([2.0 * xn - 1.0, 2.0 * yn - 1.0], dim=-1)
    return torch.stack([2.0 * yn - 1.0, 2.0 * xn - 1.0], dim=-1)


def sample_map(feat, map_name, xn, yn):
    """feat (1,C,H,W); queries (...,2) normalised; returns (..., C)."""
    grid = grid_for_map(map_name, xn, yn)
    g = grid.reshape(1, -1, 1, 2)
    out = F.grid_sample(feat, g, mode='bilinear', padding_mode='zeros',
                        align_corners=False)
    C = feat.shape[1]
    return out.reshape(C, -1).t()


def sample_gran(feat, map_name, cen_n, kpt_n, gran):
    """cen_n (N,2), kpt_n (N,9,2) normalised queries -> (N,C) tensor.

    3x3 branch is the PATCHED version: neighbourhood steps come from the
    physical (x,y) grid (both map families cover 216(x) x 248(y)); the
    storage transpose is handled solely by grid_for_map.
    """
    if gran.endswith('1'):
        return sample_map(feat, map_name, cen_n[:, 0], cen_n[:, 1])
    if gran.endswith('3'):
        if map_name == 'bev':
            x_res, y_res = feat.shape[3], feat.shape[2]
        else:
            x_res, y_res = feat.shape[2], feat.shape[3]
        dx, dy = 2.0 / x_res, 2.0 / y_res
        offs = torch.tensor([(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)],
                            device=cen_n.device, dtype=cen_n.dtype)
        gx = cen_n[:, 0:1] + offs[:, 0] * dx
        gy = cen_n[:, 1:2] + offs[:, 1] * dy
        return sample_map(feat, map_name, gx, gy) \
            .reshape(-1, 9, feat.shape[1]).mean(dim=1)
    return sample_map(feat, map_name, kpt_n[..., 0], kpt_n[..., 1]) \
        .reshape(-1, 9, feat.shape[1]).mean(dim=1)


class Dumper:
    def __init__(self, args, model):
        self.args = args
        self.model = model
        self.head = model.pts_bbox_head
        self.refiner = self.head.sgcb_refiner
        self.gen = self.head.anchor_generator
        self.pc = self.gen.ranges[0]
        self.bbox_coder = self.head.bbox_coder
        self.rng = np.random.RandomState(args.seed)
        self.frame_dir = os.path.join(args.out_dir, 'frames')
        os.makedirs(self.frame_dir, exist_ok=True)
        self.cum_bytes = 0
        self.frame_idx = 0
        self.per_frame_bytes = []
        self.stash = {}
        self.refiner.register_forward_pre_hook(self._refiner_pre_hook)

    # ------------------------------------------------------------------
    def _refiner_pre_hook(self, module, args):
        if self.stash.get('done'):
            return
        head, level_feat, level_index, bbox_pred = args[0], args[1], \
            args[2], args[3]
        if level_index != 0:
            return
        with torch.no_grad():
            self._dump_frame(head, level_feat, bbox_pred)

    # ------------------------------------------------------------------
    def _dump_frame(self, head, level_feat, bbox_pred):
        a = self.args
        dev = level_feat.device
        _, _, H, W = level_feat.shape
        ctx = head.sgcb_ctx
        if ctx is None or ctx.get('h_cur') is None or \
                ctx.get('z_cur') is None:
            raise RuntimeError('sgcb_ctx missing h_cur/z_cur; fusion_out '
                               'did not carry current-frame states')
        hcur_map, zcur_map = ctx['h_cur'].float(), ctx['z_cur'].float()
        h_pub_map, z_pub_map = ctx['h'].float(), ctx['z'].float()

        anchors, mode_ids, _ = self.refiner._anchor_context(
            head, (H, W), dev)
        n_loc = anchors.shape[0]
        code_size = self.bbox_coder.code_size
        flat = bbox_pred.permute(0, 2, 3, 1).reshape(1, n_loc, code_size)
        decoded = self.bbox_coder.decode(anchors, flat)[0]   # (N, 7)

        anchor_cls = (mode_ids // 2).long()
        yy = torch.arange(n_loc, device=dev) // (2 * W)
        rem = torch.arange(n_loc, device=dev) % (2 * W)
        j_idx = rem // W
        k_idx = rem % W

        # ---- GT matching ----------------------------------------------
        gt_boxes = self.stash.get('gt_boxes')
        gt_labels = self.stash.get('gt_labels')
        M = 0 if gt_boxes is None else len(gt_boxes)
        anchor_boxes = LiDARInstance3DBoxes(anchors.detach().clone())
        iou = torch.zeros(n_loc, device=dev)
        gt_idx = torch.full((n_loc,), -1, dtype=torch.long, device=dev)
        if M > 0:
            gt_b = gt_boxes.tensor.to(dev)
            iou_mat = box_iou_rotated(anchor_boxes.bev,
                                      LiDARInstance3DBoxes(gt_b).bev)
            same = anchor_cls.unsqueeze(1) == gt_labels.to(dev).unsqueeze(0)
            iou_mat = iou_mat * same.float()
            iou, am = iou_mat.max(dim=1)
            gt_idx = torch.where(iou > 0, am, torch.full_like(am, -1))

        # ---- selection (identical protocol/seed as main dump) ----------
        pos_mask = iou >= a.pos_iou
        pos_ids = torch.nonzero(pos_mask).flatten()
        if pos_ids.numel() > a.pos_cap:
            top = iou[pos_ids].argsort(descending=True)[:a.pos_cap]
            pos_ids = pos_ids[top]
        neg_pool = torch.nonzero(~pos_mask).flatten()
        n_neg = min(a.negatives, neg_pool.numel())
        neg_sel = self.rng.choice(neg_pool.cpu().numpy(), size=n_neg,
                                  replace=False)
        neg_ids = torch.from_numpy(np.sort(neg_sel)).to(dev)
        sel = torch.cat([pos_ids, neg_ids])
        S = sel.numel()

        # ---- feature sampling ------------------------------------------
        an = anchors[sel]
        de = decoded[sel]
        a_w, a_l, a_rot = an[:, 3], an[:, 4], an[:, 6]
        ms, my = self.refiner.max_delta_size, self.refiner.max_delta_yaw
        eff_w = (de[:, 3] - a_w).clamp(-ms, ms) + a_w
        eff_l = (de[:, 4] - a_l).clamp(-ms, ms) + a_l
        eff_yaw = (de[:, 6] - a_rot).clamp(-my, my) + a_rot
        kpt_dec = kpt_world(de[:, :2], eff_w, eff_l, eff_yaw)
        kpt_anc = kpt_world(an[:, :2], an[:, 3], an[:, 4], an[:, 6])
        cen_an = norm01(an[:, :2], self.pc)
        cen_de = norm01(de[:, :2], self.pc)

        feats = {'bev': level_feat.float(), 'hcur': hcur_map,
                 'zcur': zcur_map, 'h': h_pub_map, 'z': z_pub_map}

        out = {}
        for m, grans in MAP_GRANS.items():
            f = feats[m]
            for g in grans:
                if g.startswith('a'):
                    out[f'{m}_{g}'] = sample_gran(
                        f, m, cen_an, kpt_anc, g).half().cpu()
                else:
                    out[f'{m}_{g}'] = sample_gran(
                        f, m, cen_de, kpt_dec, g).half().cpu()
        # alt 1pt keys kept on ALL frames: the convention check needs frames
        # with valid history (frame-0/first-sequence states are degenerate —
        # published h/z are all-zero and h_cur transposition-invariant there)
        for m in ('hcur', 'zcur'):
            f = feats[m]
            out[f'{m}_a1_alt'] = sample_map(
                f, m, cen_an[:, 1], cen_an[:, 0]).half().cpu()

        # ---- scalars -----------------------------------------------------
        gt_box = torch.zeros(S, 7)
        gt_cls_s = torch.full((S,), -1, dtype=torch.long)
        gsel = gt_idx[sel]
        if M > 0:
            has = gsel >= 0
            if has.any():
                gt_box[has] = gt_b[gsel[has]].float().cpu()
                gt_cls_s[has] = gt_labels.to(dev)[gsel[has].long()].cpu()

        scal = {
            'anchors': an.float().cpu().numpy().astype(np.float16),
            'decoded': de.float().cpu().numpy().astype(np.float16),
            'anchor_cls': anchor_cls[sel].cpu().numpy().astype(np.int16),
            'cell_yx': torch.stack([j_idx[sel], k_idx[sel]], -1).cpu()
                       .numpy().astype(np.int32),
            'iou': iou[sel].float().cpu().numpy().astype(np.float16),
            'gt_idx': gsel.cpu().numpy().astype(np.int32),
            'gt_cls': gt_cls_s.numpy().astype(np.int16),
            'gt_box': gt_box.numpy().astype(np.float16),
            'offset_agt': (gt_box.numpy()[:, :3] -
                           an[:, :3].float().cpu().numpy()).astype(np.float16),
            'offset_dgt': (gt_box.numpy()[:, :3] -
                           de[:, :3].float().cpu().numpy()).astype(np.float16),
        }
        # per-channel RMS/mean of the new maps (P5 scale check)
        for name, mp in (('hcur', hcur_map), ('zcur', zcur_map)):
            out[f'{name}_chan_rms'] = mp.pow(2).mean(
                dim=(0, 2, 3)).sqrt().half().cpu()
            out[f'{name}_chan_mean'] = mp.mean(dim=(0, 2, 3)).half().cpu()

        meta = {
            'frame_valid': np.asarray(self.stash['frame_valid'],
                                      dtype=np.int8),
            'num_gt': int(M),
            'n_loc': int(n_loc),
            'code_size': int(code_size),
            'n_sel': int(S),
        }
        self._save(meta, out, scal)

    # ------------------------------------------------------------------
    def _save(self, meta, out, scal):
        a = self.args
        arrays = {}
        for k, v in out.items():
            arrays[k] = v.numpy() if torch.is_tensor(v) else np.asarray(v)
        for k, v in scal.items():
            arrays[k] = v
        path = os.path.join(self.frame_dir, f'val_{self.frame_idx:05d}.npz')
        np.savez(path, **arrays, **{f'meta_{k}': v for k, v in meta.items()})
        nbytes = os.path.getsize(path)
        self.cum_bytes += nbytes
        self.per_frame_bytes.append(nbytes)
        self.frame_idx += 1
        avg = np.mean(self.per_frame_bytes) / 1e6
        print(f'[dump] frame {self.frame_idx - 1} S={meta["n_sel"]} '
              f'{nbytes / 1e6:.2f} MB | cum {self.cum_bytes / 1e9:.3f} GB | '
              f'avg {avg:.2f} MB/fr', flush=True)
        if self.cum_bytes > a.max_gb * 1e9:
            print(f'[dump] STOP: cumulative {self.cum_bytes / 1e9:.2f} GB '
                  f'exceeds budget {a.max_gb} GB', flush=True)
            self.write_progress(force=True)
            sys.stdout.flush()
            sys.exit(3)

    def write_progress(self, force=False):
        if not force and (self.frame_idx % self.args.progress_every or
                          self.frame_idx == 0):
            return
        prog = {
            'frames_dumped': self.frame_idx,
            'cum_bytes': self.cum_bytes,
            'avg_mb_per_frame': float(np.mean(self.per_frame_bytes)) / 1e6
            if self.per_frame_bytes else 0.0,
            'elapsed_s': time.time() - self.t0,
        }
        with open(os.path.join(self.args.out_dir,
                               'dump_hcur_progress.json'), 'w') as f:
            json.dump(prog, f, indent=2)


def unwrap_frames(d):
    """DC.data[0] for a batch of 1 gives [frame_list]; strip that level."""
    if isinstance(d, (list, tuple)) and len(d) == 1 \
            and isinstance(d[0], (list, tuple)):
        return d[0]
    return d


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    import me_rssm.sgcb  # noqa: F401  (custom head registration)
    import mmdet3d.kl_hook  # noqa: F401
    try:
        import me_rssm.nan_guard  # noqa: F401
    except ImportError:
        pass

    cfg = mmcv.Config.fromfile(args.config)
    cfg.model.pretrained = None
    model = build_detector(cfg.model, test_cfg=cfg.get('test_cfg'))
    load_checkpoint(model, args.checkpoint, map_location='cpu')
    model.eval()
    model.cuda()

    dataset = build_dataset(cfg.data.val)
    from mmdet3d.datasets import build_dataloader
    loader = build_dataloader(dataset, samples_per_gpu=1,
                              workers_per_gpu=2, dist=False, shuffle=False)

    dumper = Dumper(args, model)
    dumper.t0 = time.time()

    n_frames = args.smoke if args.smoke else (
        args.max_frames if args.max_frames else len(dataset))
    done = 0
    for i, batch in enumerate(loader):
        if done >= n_frames:
            break
        data = {k: (v.data[0] if hasattr(v, 'data') else v)
                for k, v in batch.items()}
        pts = unwrap_frames(data['points'])
        img_metas = unwrap_frames(data['img_metas'])
        N = len(img_metas)
        points = [[p.to('cuda') for p in pts]]
        img = data['img']
        if not torch.is_tensor(img):
            img = img.data
        if img.dim() == 4:
            img = img.unsqueeze(1)
        img = img.cuda(non_blocking=True)
        gt3d = unwrap_frames(data.get('gt_bboxes_3d'))
        gtl3d = unwrap_frames(data.get('gt_labels_3d'))
        gt2d = unwrap_frames(data.get('gt_bboxes'))
        gtl2d = unwrap_frames(data.get('gt_labels'))
        cur_boxes = gt3d[N - 1] if isinstance(gt3d, (list, tuple)) else gt3d
        cur_labels = gtl3d[N - 1] if isinstance(gtl3d, (list, tuple)) \
            else gtl3d
        dumper.stash = {
            'gt_boxes': cur_boxes,
            'gt_labels': cur_labels,
            'frame_valid': [m.get('is_prev_frame_valid', True)
                            for m in img_metas],
        }
        with torch.no_grad():
            model.simple_test(
                points=points, img_metas=img_metas, img=img,
                gt_bboxes_3d=[gt3d], gt_labels_3d=[gtl3d],
                gt_bboxes=[gt2d] if gt2d is not None else None,
                gt_labels=[gtl2d] if gtl2d is not None else None)
        done += 1
        dumper.write_progress()
        if i % 20 == 0:
            print(f'[loop] item {i} done {done}/{n_frames} '
                  f'elapsed {time.time() - dumper.t0:.0f}s', flush=True)

    summary = {
        'checkpoint': args.checkpoint,
        'config': args.config,
        'frames_dumped': dumper.frame_idx,
        'cum_bytes': dumper.cum_bytes,
        'avg_mb_per_frame': float(np.mean(dumper.per_frame_bytes)) / 1e6
        if dumper.per_frame_bytes else 0.0,
        'elapsed_s': time.time() - dumper.t0,
        'smoke': bool(args.smoke),
        'negatives': args.negatives,
        'pos_cap': args.pos_cap,
        'pos_iou': args.pos_iou,
        'seed': args.seed,
    }
    with open(os.path.join(args.out_dir, 'dump_log.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    dumper.write_progress(force=True)
    print('[done]', json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
