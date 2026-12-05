"""SCD probe anchor-level dump (2026-12-05).

Runs the DKP-det ep18 checkpoint over the TJ4D val set (2040 frames, test
semantics: deterministic posterior mean, identity augs) and dumps, for a
selected anchor subset per frame:

  - anchor params, parent-decoded box, BEV rotated IoU to best same-class GT,
    gt idx/class, anchor->GT centre offsets, GT box
  - sampled features per anchor for three maps (level_feat BEV, published
    aligned h, published aligned z) at granularities:
      a1/a3/a9 = anchor-position coords, 1pt / 3x3avg / 9-keypoint mean
      d1/d3/d9 = decoded-position coords, same granularities
  - per-frame per-channel RMS/mean of the full h and z maps (P5 data for free)

Selection: all anchors with same-class BEV IoU >= 0.1 (capped at --pos-cap,
top by IoU) + --negatives random negatives. fp16 storage. Hard stop at
--max-gb cumulative.

Smoke mode (--smoke N): first N frames only, plus alt-convention 1pt samples
(``*_alt`` keys) so the h/z and BEV grid conventions can be verified
empirically before the full run.

Usage (from the r4det snapshot root so custom modules import):
  cd /data/lurui/source/r4det_laca_sgcb_20261105
  OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=7 python \
      /home/lurui/workspace/R4Det/tools/scd_probe_dump_20261205.py \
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

MAPS = ('bev', 'h', 'z')
GRANS = ('a1', 'a3', 'a9', 'd1', 'd3', 'd9')


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--out-dir', required=True)
    p.add_argument('--smoke', type=int, default=0)
    p.add_argument('--max-frames', type=int, default=0)
    p.add_argument('--negatives', type=int, default=400)
    p.add_argument('--pos-cap', type=int, default=300)
    p.add_argument('--pos-iou', type=float, default=0.1)
    p.add_argument('--max-gb', type=float, default=15.0)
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
    Fusion-frame maps (h/z):     dim0=x, dim1=y -> grid=(y,x)  [refiner gxy].
    """
    if map_name == 'bev':
        return torch.stack([2.0 * xn - 1.0, 2.0 * yn - 1.0], dim=-1)
    return torch.stack([2.0 * yn - 1.0, 2.0 * xn - 1.0], dim=-1)


def sample_map(feat, map_name, xn_pts, yn_pts):
    """feat (1,C,H,W); queries (...,2) normalised; returns (..., C)."""
    grid = grid_for_map(map_name, xn_pts, yn_pts)
    g = grid.reshape(1, -1, 1, 2)
    out = F.grid_sample(feat, g, mode='bilinear', padding_mode='zeros',
                        align_corners=False)
    C = feat.shape[1]
    return out.reshape(C, -1).t()


def sample_gran(feat, map_name, cen_n, kpt_n, gran, H, W):
    """cen_n (N,2), kpt_n (N,9,2) normalised queries -> (N,C) tensor."""
    if gran.endswith('1'):
        return sample_map(feat, map_name, cen_n[:, 0], cen_n[:, 1])
    if gran.endswith('3'):
        # 3x3 pixel neighbourhood in PHYSICAL (x, y) space. level_feat is
        # stored [y, x] (248 rows x 216 cols); published h/z are stored
        # [x, y] (216 rows x 248 cols). Both cover the same 216(x) x 248(y)
        # physical grid, so the normalized steps are dx = 2/216, dy = 2/248
        # for every map; the storage transpose is handled solely by
        # grid_for_map's flip. Do NOT re-swap here.
        # v1 bug (scd_probe_dump_20261205 run): steps were taken from the
        # storage shape AND the axes were re-swapped, so h/z a3/d3 samples
        # were read from the transposed position (verified: corr(h_a1,
        # h_a3) = 0.10 vs corr(h_a1, h_a9) = 0.70). The a3/d3 keys for h/z
        # in that dump are INVALID; a1/a9/d1/d9 are unaffected.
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
    # 9 keypoints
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
        h_map, z_map = ctx['h'], ctx['z']

        anchors, mode_ids, _ = self.refiner._anchor_context(
            head, (H, W), dev)
        n_loc = anchors.shape[0]
        code_size = self.bbox_coder.code_size
        flat = bbox_pred.permute(0, 2, 3, 1).reshape(1, n_loc, code_size)
        decoded = self.bbox_coder.decode(anchors, flat)[0]   # (N, 7)

        # ---- anchor class & cell -------------------------------------
        anchor_cls = (mode_ids // 2).long()                  # 2 rots per class
        yy = torch.arange(n_loc, device=dev) // (2 * W)
        rem = torch.arange(n_loc, device=dev) % (2 * W)
        j_idx = rem // W                                     # dim0 index
        k_idx = rem % W                                      # dim1 index

        # ---- GT matching ----------------------------------------------
        gt_boxes = self.stash.get('gt_boxes')                # LiDARInstance3DBoxes
        gt_labels = self.stash.get('gt_labels')
        M = 0 if gt_boxes is None else len(gt_boxes)
        anchor_boxes = LiDARInstance3DBoxes(anchors.detach().clone())
        iou = torch.zeros(n_loc, device=dev)
        gt_idx = torch.full((n_loc,), -1, dtype=torch.long, device=dev)
        if M > 0:
            gt_b = gt_boxes.tensor.to(dev)
            # BEV rotated IoU anchors x GT
            iou_mat = box_iou_rotated(anchor_boxes.bev,
                                      LiDARInstance3DBoxes(gt_b).bev)
            same = anchor_cls.unsqueeze(1) == gt_labels.to(dev).unsqueeze(0)
            iou_mat = iou_mat * same.float()
            iou, am = iou_mat.max(dim=1)
            gt_idx = torch.where(iou > 0, am, torch.full_like(am, -1))

        # ---- selection -------------------------------------------------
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
        mi = mode_ids[sel]
        # decoded-position kpts (v2 clamped, replicates refiner exactly)
        a_w, a_l, a_rot = an[:, 3], an[:, 4], an[:, 6]
        ms, my = self.refiner.max_delta_size, self.refiner.max_delta_yaw
        eff_w = (de[:, 3] - a_w).clamp(-ms, ms) + a_w
        eff_l = (de[:, 4] - a_l).clamp(-ms, ms) + a_l
        eff_yaw = (de[:, 6] - a_rot).clamp(-my, my) + a_rot
        kpt_dec = kpt_world(de[:, :2], eff_w, eff_l, eff_yaw)
        kpt_anc = kpt_world(an[:, :2], an[:, 3], an[:, 4], an[:, 6])

        feats = {'bev': level_feat.float(), 'h': h_map.float(),
                 'z': z_map.float()}
        shapes = {m: list(feats[m].shape) for m in MAPS}

        out = {}
        for m in MAPS:
            f = feats[m]
            fm = f.shape[2], f.shape[3]
            for g in GRANS:
                if g.startswith('a'):
                    out[f'{m}_{g}'] = sample_gran(
                        f, m, norm01(an[:, :2], self.pc),
                        norm01(kpt_anc, self.pc), g, fm[0], fm[1]
                    ).half().cpu()
                else:
                    out[f'{m}_{g}'] = sample_gran(
                        f, m, norm01(de[:, :2], self.pc),
                        norm01(kpt_dec, self.pc), g, fm[0], fm[1]
                    ).half().cpu()
            if m in ('h', 'z'):
                # alt grid convention (1pt): the refiner's h/z flip vs the
                # level_feat convention — resolved empirically downstream
                cen_an = norm01(an[:, :2], self.pc)
                cen_de = norm01(de[:, :2], self.pc)
                out[f'{m}_a1_alt'] = sample_map(
                    f, m, cen_an[:, 1], cen_an[:, 0]).half().cpu()
                out[f'{m}_d1_alt'] = sample_map(
                    f, m, cen_de[:, 1], cen_de[:, 0]).half().cpu()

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
            'mode_ids': mi.cpu().numpy().astype(np.int16),
            'cell_yx': torch.stack([j_idx[sel], k_idx[sel]], -1).cpu().numpy()
                       .astype(np.int32),
            'iou': iou[sel].float().cpu().numpy().astype(np.float16),
            'gt_idx': gsel.cpu().numpy().astype(np.int32),
            'gt_cls': gt_cls_s.numpy().astype(np.int16),
            'gt_box': gt_box.numpy().astype(np.float16),
            'offset_agt': (gt_box.numpy()[:, :3] -
                           an[:, :3].float().cpu().numpy()).astype(np.float16),
            'offset_dgt': (gt_box.numpy()[:, :3] -
                           de[:, :3].float().cpu().numpy()).astype(np.float16),
        }
        # per-channel RMS/mean of full maps (P5 for free)
        for name, mp in (('h', h_map), ('z', z_map)):
            out[f'{name}_chan_rms'] = mp.pow(2).mean(
                dim=(0, 2, 3)).sqrt().half().cpu()
            out[f'{name}_chan_mean'] = mp.mean(dim=(0, 2, 3)).half().cpu()

        meta = {
            'sample_idx': str(self.stash['sample_idx']),
            'frame_valid': np.asarray(self.stash['frame_valid'], dtype=np.int8),
            'num_gt': int(M),
            'n_loc': int(n_loc),
            'code_size': int(code_size),
            'n_sel': int(S),
        }

        self._save(self.frame_idx, meta, out, scal)

    # ------------------------------------------------------------------
    def _save(self, idx, meta, out, scal):
        a = self.args
        arrays = {}
        for k, v in out.items():
            arrays[k] = v.numpy() if torch.is_tensor(v) else np.asarray(v)
        for k, v in scal.items():
            arrays[k] = v
        path = os.path.join(self.frame_dir, f'val_{idx:05d}.npz')
        np.savez(path, **arrays, **{f'meta_{k}': v for k, v in meta.items()
                                    if k != 'sample_idx'})
        nbytes = os.path.getsize(path)
        self.cum_bytes += nbytes
        self.per_frame_bytes.append(nbytes)
        self.frame_idx += 1
        avg = np.mean(self.per_frame_bytes) / 1e6
        est_total = avg * 2040 / 1e3
        print(f'[dump] frame {idx} sample {meta["sample_idx"]} '
              f'S={meta["n_sel"]} {nbytes/1e6:.2f} MB | '
              f'cum {self.cum_bytes/1e9:.3f} GB | '
              f'avg {avg:.2f} MB/fr | est total {est_total:.1f} GB',
              flush=True)
        if self.cum_bytes > a.max_gb * 1e9:
            print(f'[dump] STOP: cumulative {self.cum_bytes/1e9:.2f} GB '
                  f'exceeds budget {a.max_gb} GB', flush=True)
            sys.stdout.flush()
            sys.exit(3)


def unwrap_frames(d):
    """DC.data[0] for a batch of 1 gives [frame_list]; strip that level."""
    if isinstance(d, (list, tuple)) and len(d) == 1 \
            and isinstance(d[0], (list, tuple)):
        return d[0]
    return d


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    log_path = os.path.join(args.out_dir, 'dump_log.json')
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

    n_frames = args.smoke if args.smoke else (
        args.max_frames if args.max_frames else len(dataset))
    t0 = time.time()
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
            img = img.unsqueeze(1)  # (B, N, C, H, W)
        img = img.cuda(non_blocking=True)
        gt3d = unwrap_frames(data.get('gt_bboxes_3d'))
        gtl3d = unwrap_frames(data.get('gt_labels_3d'))
        gt2d = unwrap_frames(data.get('gt_bboxes'))
        gtl2d = unwrap_frames(data.get('gt_labels'))
        # GT for the current frame (last), per sample
        cur_boxes = gt3d[N - 1] if isinstance(gt3d, (list, tuple)) else gt3d
        cur_labels = gtl3d[N - 1] if isinstance(gtl3d, (list, tuple)) else gtl3d
        dumper.stash = {
            'gt_boxes': cur_boxes,
            'gt_labels': cur_labels,
            'sample_idx': img_metas[N - 1].get('sample_idx', i),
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
        if i % 20 == 0:
            print(f'[loop] item {i} done {done}/{n_frames} '
                  f'elapsed {time.time()-t0:.0f}s', flush=True)

    summary = {
        'checkpoint': args.checkpoint,
        'config': args.config,
        'frames_dumped': dumper.frame_idx,
        'cum_bytes': dumper.cum_bytes,
        'avg_mb_per_frame': float(np.mean(dumper.per_frame_bytes)) / 1e6
        if dumper.per_frame_bytes else 0.0,
        'elapsed_s': time.time() - t0,
        'smoke': bool(args.smoke),
        'negatives': args.negatives,
        'pos_cap': args.pos_cap,
        'pos_iou': args.pos_iou,
    }
    with open(log_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print('[done]', json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
