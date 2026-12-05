"""C11 ECE calibration probe: CPU-side cls-score dump (2026-12-05).

WHY THIS EXISTS
---------------
The 2026-12-05 scd dumps (scd_probe_dump_20261205, scd_probe_dump_hcur_fwv1)
do NOT contain classification scores: ``anchor_cls`` in those files is the
anchor's integer class index (mode_ids // 2), not a score. ECE needs
(score, correctness) pairs, so this script re-runs the model on CPU over a
sampled subset of val frames and dumps, per frame:

  - per-anchor per-class sigmoid probs (all candidates, saved as online
    15-bin ECE/MCE accumulators, NOT as raw arrays)
  - per-row records for: all positives (iou>=0.1), top-K by score, top-K by
    iou  (rows: probs(4), iou_anc, iou_dec, decoded_refined(7), anchor_cls)
  - per-frame aggregates: spearman(score, iou) on top rows, mean IoU@100
    under score-ranking vs iou-ranking
  - pre-refinement decoded boxes for the first --verify frames so the CPU
    forward can be checked against the GPU scd dump ``decoded`` field
    (forward-fidelity validation).

Faithful to the scd dump protocol: same config/checkpoint family, same test
semantics (deterministic posterior, identity augs), same GT matching
(same-class BEV rotated IoU, anchors from refiner._anchor_context).

CPU ONLY: no .cuda() anywhere. Run with OMP_NUM_THREADS<=8,
PYTHONDONTWRITEBYTECODE=1 (do not write __pycache__ into source trees).

Usage:
  cd /home/lurui/workspace/R4Det
  OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 \
    python -I tools/c11_ece_score_dump_20261205.py \
      --config <cfg.py> --checkpoint <pth> --out-dir <dir> \
      [--stride 7 --max-frames 300] [--smoke 2] [--verify 3]
"""
import argparse
import json
import os
import sys
import tempfile
import time

for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_v, '8')

import numpy as np  # noqa: E402
import torch  # noqa: E402
# HARD CPU-ONLY ENFORCEMENT. The snapshot model code (a) asserts
# torch.cuda.is_available() at some module-import time and (b) guards
# runtime ops with torch.cuda.is_available(). So: keep is_available() True
# during model BUILD (imports succeed), then flip _CPU_MODE[0] = True right
# after the checkpoint load so every runtime guard takes the CPU branch.
# Any UNGUARDED .cuda() call still raises (fail-fast), which is desired.
_CPU_MODE = [False]

def _is_available():
    return not _CPU_MODE[0]

def _device_count():
    return 0 if _CPU_MODE[0] else 1

torch.cuda.is_available = _is_available
torch.cuda.device_count = _device_count
import torch.nn.functional as F  # noqa: E402

SNAPSHOT_DEFAULT = '/data/lurui/source/r4det_laca_sgcb_20261105'

CLASSES = ('Pedestrian', 'Cyclist', 'Car', 'Truck')
N_BINS = 15
TOP_K = 300


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--out-dir', required=True)
    p.add_argument('--stride', type=int, default=1,
                   help='take every stride-th val item')
    p.add_argument('--max-frames', type=int, default=0,
                   help='stop after this many dumped frames (0=all)')
    p.add_argument('--smoke', type=int, default=0,
                   help='first N items only (ignores stride)')
    p.add_argument('--verify', type=int, default=0,
                   help='also dump pre-refine decoded boxes for first N '
                        'frames (fidelity check vs scd dump)')
    p.add_argument('--tau', type=float, default=0.1,
                   help='positive IoU threshold for the main ECE target')
    p.add_argument('--progress-every', type=int, default=10)
    p.add_argument('--snapshot', default=SNAPSHOT_DEFAULT,
                   help='read-only source snapshot whose code produced the '
                        'scd dumps; inserted at sys.path[0] so the model '
                        'code matches the dump protocol. Never written to '
                        '(run with PYTHONDONTWRITEBYTECODE=1).')
    return p.parse_args()


class FrameCapture:
    """Captures head outputs (cls logits) and refiner inputs (level_feat,
    pre-refine bbox_pred) for the scoring frame."""

    def __init__(self, head):
        self.head = head
        self.reset()
        self.head.register_forward_hook(self._head_hook)
        self.head.sgcb_refiner.register_forward_pre_hook(self._ref_hook)

    def reset(self):
        self.level_feat = None
        self.bbox_pred_pre = None
        self.level_index = None
        self.cls_scores = None
        self.bbox_preds = None
        self.active = False

    def _ref_hook(self, module, args):
        if not self.active:
            return
        head, level_feat, level_index, bbox_pred = \
            args[0], args[1], args[2], args[3]
        if level_index != 0:
            return
        self.level_feat = level_feat
        self.bbox_pred_pre = bbox_pred
        self.level_index = level_index

    def _head_hook(self, module, inputs, output):
        if not self.active:
            return
        cls_scores, bbox_preds, dir_preds = output
        self.cls_scores = cls_scores
        self.bbox_preds = bbox_preds


def save_rows(path, arrays):
    np.savez_compressed(path, **arrays)


def main():
    args = parse_args()
    if args.snapshot:
        # READ-ONLY: snapshot code == the code that produced the scd dumps
        # (workspace main-repo code has diverged: MotionAlignedRSSMFusion
        # kwargs differ). PYTHONDONTWRITEBYTECODE=1 must be set so no
        # __pycache__ is created inside the snapshot.
        assert os.environ.get('PYTHONDONTWRITEBYTECODE') == '1', \
            'set PYTHONDONTWRITEBYTECODE=1: the snapshot must never be ' \
            'written to'
        sys.path.insert(0, args.snapshot)
    import mmcv  # noqa: E402
    from mmdet3d.core.bbox.structures.lidar_box3d import (  # noqa: E402
        LiDARInstance3DBoxes)
    from mmcv.ops import box_iou_rotated  # noqa: E402
    from mmdet3d.models import build_detector  # noqa: E402
    from mmdet3d.datasets import build_dataset  # noqa: E402
    from mmcv.runner import load_checkpoint  # noqa: E402
    from mmdet3d.datasets import build_dataloader  # noqa: E402
    import me_rssm.sgcb  # noqa: F401  (custom head registration)
    import mmdet3d.kl_hook  # noqa: F401

    os.makedirs(args.out_dir, exist_ok=True)
    frame_dir = os.path.join(args.out_dir, 'frames')
    os.makedirs(frame_dir, exist_ok=True)

    cfg = mmcv.Config.fromfile(args.config)
    cfg.model.pretrained = None
    cfg.model.update(meta_info=dict(
        figures_path=tempfile.mkdtemp(prefix='c11_dump_fig_'),
        project_name='tj4d_c11_ece_dump'))
    model = build_detector(cfg.model, test_cfg=cfg.get('test_cfg'))
    load_checkpoint(model, args.checkpoint, map_location='cpu')
    model.eval()
    _CPU_MODE[0] = True   # from here on, every cuda guard takes the CPU path
    # DFA3D deformable attention has no CPU branch (depth_score unbound ->
    # UnboundLocalError, verified); install the pure-torch shim + guard
    # rewrite BEFORE any forward.
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import c11_cpu_dfa3d_ref_20261205 as dfa3d_cpu
    mod, patched = dfa3d_cpu.install()
    print(f'[c11] DFA3D CPU shim installed: patched {patched}', flush=True)

    dataset = build_dataset(cfg.data.val)
    loader = build_dataloader(dataset, samples_per_gpu=1, workers_per_gpu=2,
                              dist=False, shuffle=False)
    head = model.pts_bbox_head
    cap = FrameCapture(head)
    bbox_coder = head.bbox_coder
    gen = head.anchor_generator
    pc = gen.ranges[0]

    n_items = args.smoke if args.smoke else len(dataset)
    t0 = time.time()
    dumped = 0
    per_frame_s = []
    log = []

    def progress(force=False):
        if not force and dumped % args.progress_every:
            return
        prog = {
            'dumped': dumped,
            'avg_s_per_frame': float(np.mean(per_frame_s))
            if per_frame_s else 0.0,
            'elapsed_s': time.time() - t0,
        }
        with open(os.path.join(args.out_dir, 'c11_dump_progress.json'),
                  'w') as f:
            json.dump(prog, f, indent=2)

    for i, batch in enumerate(loader):
        if (args.smoke and i >= n_items) or \
                (args.max_frames and dumped >= args.max_frames):
            break
        if not args.smoke and i % args.stride != 0:
            continue
        ts = time.time()
        data = {k: (v.data[0] if hasattr(v, 'data') else v)
                for k, v in batch.items()}

        def unwrap(d):
            if isinstance(d, (list, tuple)) and len(d) == 1 \
                    and isinstance(d[0], (list, tuple)):
                return d[0]
            return d

        pts = unwrap(data['points'])
        img_metas = unwrap(data['img_metas'])
        N = len(img_metas)
        img = data['img']
        if not torch.is_tensor(img):
            img = img.data
        if img.dim() == 4:
            img = img.unsqueeze(1)
        gt3d = unwrap(data.get('gt_bboxes_3d'))
        gtl3d = unwrap(data.get('gt_labels_3d'))
        gt2d = unwrap(data.get('gt_bboxes'))
        gtl2d = unwrap(data.get('gt_labels'))
        cur_boxes = gt3d[N - 1] if isinstance(gt3d, (list, tuple)) else gt3d
        cur_labels = gtl3d[N - 1] if isinstance(gtl3d, (list, tuple)) \
            else gtl3d

        cap.reset()
        cap.active = True
        with torch.no_grad():
            model.simple_test(
                points=[[p for p in pts]], img_metas=img_metas, img=img,
                gt_bboxes_3d=[gt3d], gt_labels_3d=[gtl3d],
                gt_bboxes=[gt2d] if gt2d is not None else None,
                gt_labels=[gtl2d] if gtl2d is not None else None)
        cap.active = False

        # ---------------- per-anchor quantities --------------------------
        level_feat = cap.level_feat
        _, _, H, W = level_feat.shape
        anchors, mode_ids, _ = head.sgcb_refiner._anchor_context(
            head, (H, W), level_feat.device)
        n_loc = anchors.shape[0]
        code_size = bbox_coder.code_size
        anchor_cls = (mode_ids // 2).long()

        # cls logits: head output level 0. Inference layout
        # (anchor3d_head.get_bboxes_single): cls_score.permute(1,2,0)
        # .reshape(-1, num_classes) has rows = (cell, a_local) with
        # a_local = class*2 + rot, exactly the _anchor_context n_loc
        # ordering (h, w, class, rot). One reshape recovers (n_loc, n_cls)
        # aligned with anchors/mode_ids.
        cls_logit = cap.cls_scores[0]          # (1, A*nc, H, W)
        n_per_cell = n_loc // (H * W)          # = 8 (4 classes x 2 rots)
        n_cls = cls_logit.shape[1] // n_per_cell
        assert n_cls == head.num_classes, (n_cls, head.num_classes)
        probs = cls_logit.permute(0, 2, 3, 1).reshape(
            n_loc, n_cls).sigmoid()            # (n_loc, 4), n_loc order

        # refined (test-faithful) and pre-refine decoded boxes
        flat_ref = cap.bbox_preds[0].permute(0, 2, 3, 1).reshape(
            1, n_loc, code_size)
        decoded_ref = bbox_coder.decode(anchors, flat_ref)[0]     # (N,7)
        flat_pre = cap.bbox_pred_pre.permute(0, 2, 3, 1).reshape(
            1, n_loc, code_size)
        decoded_pre = bbox_coder.decode(anchors, flat_pre)[0]

        # ---------------- GT matching (same-class BEV IoU) ---------------
        M = 0 if cur_boxes is None else len(cur_boxes)
        iou_anc = torch.zeros(n_loc)
        iou_dec = torch.zeros(n_loc)
        if M > 0:
            gt_b = cur_boxes.tensor
            gt_labels = cur_labels
            a_bev = LiDARInstance3DBoxes(anchors).bev
            d_bev = LiDARInstance3DBoxes(decoded_ref.detach()).bev
            g_bev = LiDARInstance3DBoxes(gt_b).bev
            same = anchor_cls.unsqueeze(1) == gt_labels.unsqueeze(0)
            iou_a = box_iou_rotated(a_bev, g_bev) * same.float()
            iou_d = box_iou_rotated(d_bev, g_bev) * same.float()
            iou_anc, _ = iou_a.max(dim=1)
            iou_dec, _ = iou_d.max(dim=1)

        iou_anc = iou_anc.float()
        iou_dec = iou_dec.float()
        pmax, cmax = probs.max(dim=1)

        # ---------------- online ECE/MCE accumulators --------------------
        # primary unit: (anchor, class) pair, target = same-class iou>=tau
        ece = {}
        for tau in (args.tau, 0.3):
            for scope in ('all', 'pos'):
                ece[f'tau{tau}_{scope}'] = {'bins': np.zeros((n_cls, N_BINS)),
                                            'conf': np.zeros((n_cls, N_BINS)),
                                            'corr': np.zeros((n_cls, N_BINS))}
        y10 = (iou_anc >= args.tau).numpy().astype(np.float64)
        y30 = (iou_anc >= 0.3).numpy().astype(np.float64)
        pn = probs.double().cpu().numpy()
        for c in range(n_cls):
            for tau, y in ((args.tau, y10), (0.3, y30)):
                yc = y * (anchor_cls.numpy() == c)
                idx = np.clip((pn[:, c] * N_BINS).astype(int), 0, N_BINS - 1)
                for scope, mask in (('all', np.ones(n_loc, bool)),
                                    ('pos', yc.astype(bool))):
                    m = mask
                    b = idx[m]
                    bc = np.bincount(b, minlength=N_BINS)
                    ece[f'tau{tau}_{scope}']['bins'][c] += bc
                    ece[f'tau{tau}_{scope}']['conf'][c] += \
                        np.bincount(b, weights=pn[m, c], minlength=N_BINS)
                    ece[f'tau{tau}_{scope}']['corr'][c] += \
                        np.bincount(b, weights=yc[m], minlength=N_BINS)
        # max-class variant: p=pmax, y = same-class iou>=tau of argmax class
        ece['maxcls'] = {'bins': np.zeros(N_BINS), 'conf': np.zeros(N_BINS),
                         'corr': np.zeros(N_BINS)}
        bidx = np.clip((pmax.double().numpy() * N_BINS).astype(int),
                       0, N_BINS - 1)
        cls_np = anchor_cls.numpy()
        ece['maxcls']['bins'] += np.bincount(bidx, minlength=N_BINS)
        ece['maxcls']['conf'] += np.bincount(
            bidx, weights=pmax.double().numpy(), minlength=N_BINS)
        ece['maxcls']['corr'] += np.bincount(
            bidx, weights=y10 * (cls_np == cmax.numpy()), minlength=N_BINS)

        # ---------------- row selection ----------------------------------
        pos_mask = (iou_anc >= args.tau) | (iou_dec >= args.tau)
        top_score = torch.topk(pmax, min(TOP_K, n_loc)).indices
        top_iou = torch.topk(iou_dec, min(TOP_K, n_loc)).indices
        sel = torch.unique(torch.cat([
            torch.nonzero(pos_mask).flatten(), top_score, top_iou]))

        sel = sel.numpy()
        rows = {
            'probs': probs[sel].half().numpy(),
            'pmax': pmax[sel].half().numpy(),
            'cmax': cmax[sel].short().numpy(),
            'anchor_cls': anchor_cls[sel].short().numpy(),
            'iou_anc': iou_anc[sel].half().numpy(),
            'iou_dec': iou_dec[sel].half().numpy(),
            'decoded_ref': decoded_ref[sel].half().numpy(),
            'anchors': anchors[sel].half().numpy(),
        }
        meta = {
            'meta_n_loc': int(n_loc),
            'meta_num_gt': int(M),
            'meta_n_sel': int(len(sel)),
            'meta_sample_idx': str(img_metas[N - 1].get('sample_idx', i)),
        }
        if dumped < args.verify:
            rows['decoded_pre'] = decoded_pre[sel].half().numpy()

        # ---------------- per-frame ranking readouts ---------------------
        # mean IoU@100: score ranking vs iou ranking (top-100/frame)
        k = min(100, len(sel))
        s_ord = np.argsort(-pmax[sel].numpy(), kind='mergesort')[:k]
        i_ord = np.argsort(-iou_dec[sel].numpy(), kind='mergesort')[:k]
        rank = {
            'mean_iou_at100_by_score':
                float(iou_dec[sel][s_ord].mean()),
            'mean_iou_at100_by_iou':
                float(iou_dec[sel][i_ord].mean()),
            'mean_score_at100_by_iou':
                float(pmax[sel][i_ord].mean()),
        }
        # spearman(pmax, iou_dec) on union rows (approx, upper tail focus)
        def spearman(a, b):
            ra = np.argsort(np.argsort(a)).astype(np.float64)
            rb = np.argsort(np.argsort(b)).astype(np.float64)
            if ra.std() == 0 or rb.std() == 0:
                return float('nan')
            return float(np.corrcoef(ra, rb)[0, 1])
        rank['spearman_pmax_ioudec_union'] = spearman(
            pmax[sel].numpy(), iou_dec[sel].numpy())
        rank['spearman_pmax_ioudec_top1k'] = spearman(
            pmax[top_score[:min(1000, len(top_score))]].numpy(),
            iou_dec[top_score[:min(1000, len(top_score))]].numpy())

        out = dict(rows)
        out.update(meta)
        out.update({f'rank_{k2}': np.array(v) for k2, v in rank.items()})
        for key, d in ece.items():
            out[f'ece_{key}_bins'] = d['bins'].astype(np.float64)
            out[f'ece_{key}_conf'] = d['conf'].astype(np.float64)
            out[f'ece_{key}_corr'] = d['corr'].astype(np.float64)

        save_rows(os.path.join(frame_dir, f'val_{i:05d}.npz'), out)
        dumped += 1
        dt = time.time() - ts
        per_frame_s.append(dt)
        log.append({'item': i, 's': dt, 'n_loc': int(n_loc), 'M': int(M)})
        print(f'[c11] frame {dumped} (item {i}) {dt:.1f}s '
              f'n_sel={len(sel)} M={M}', flush=True)
        progress()

    summary = {
        'checkpoint': args.checkpoint,
        'config': args.config,
        'stride': args.stride,
        'smoke': bool(args.smoke),
        'verify': args.verify,
        'tau': args.tau,
        'frames_dumped': dumped,
        'avg_s_per_frame': float(np.mean(per_frame_s)) if per_frame_s else 0,
        'elapsed_s': time.time() - t0,
    }
    with open(os.path.join(args.out_dir, 'c11_dump_log.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(args.out_dir, 'c11_frame_times.json'), 'w') as f:
        json.dump(log, f)
    progress(force=True)
    print('[done]', json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
