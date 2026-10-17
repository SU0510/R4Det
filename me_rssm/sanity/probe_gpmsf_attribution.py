#!/usr/bin/env python3
"""Inference-time attribution battery for GP-MSF (GeometryPairedMultiScaleFusion).

Read-only w.r.t. every training artefact: loads ONE checkpoint, replays the val
split once per arm, and stores per-arm predictions + AP + per-sample message
magnitudes.  No training, no config/model/source rewriting, no queue changes.

Why this battery exists (user request 2026-10-17): "mine GP-MSF BPTT0 -- where
does the AP gain actually come from, and which direction can raise AP".

The fusion module's deployed combine is exactly::

    c_new = img_bev  + proj_r2c(m_r) * valid_r     # (B,64)->(B,256)
    r_new = radar_bev + proj_i2r(m_i) * valid_i    # (B,64)->(B,384)
    out   = fusion_conv(cat([c_new, r_new]))

and ``proj_r2c`` / ``proj_i2r`` are the ONLY parameters of the new geometry
branch (both zero-initialised, so at step 0 the arm is bitwise identical to the
same-seed ConcatConv baseline).  Zeroing a projection at inference therefore
removes exactly one message and nothing else -- it is the tightest possible
counterfactual for "what did this branch do to the deployed detector".

Arms
  reference    deployed path, no patch at all.
  identity     all probe plumbing installed, zero intervention (bit-exact gate).
  no_branch    both messages removed  -> same weights, ConcatConv functional form.
  no_r2c       radar -> camera message removed (``c_new = img_bev``).
  no_i2r       image -> radar message removed (``r_new = radar_bev``).

Per arm the battery stores
  * ``preds_<arm>.pkl``  raw per-sample predictions + GT in the LiDAR frame
                         (same schema as ``tools/dump_predictions.py``), so a
                         CPU-only analysis can do per-GT matching / error
                         decomposition without touching CUDA again;
  * ``ap_<arm>.json``    the repository's own ``dataset.evaluate`` output;
  * per-sample feature magnitudes (see ``record_norms``) inside report.json.

Usage::

  CUDA_VISIBLE_DEVICES=4 python me_rssm/sanity/probe_gpmsf_attribution.py \
    --config   <run>/TJ4D-...gpmsf...py \
    --checkpoint <run>/epoch_15.pth \
    --out-dir  <run>/gpmsf_attribution_ep15 \
    --arms reference,identity,no_branch,no_r2c,no_i2r
"""

import argparse
import hashlib
import inspect
import json
import os
import pickle
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings('ignore')

import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ARMS = ('reference', 'identity', 'no_branch', 'no_r2c', 'no_i2r')
PRIMARY = 'pts_bbox/KITTI/Overall_3D_moderate'
PER_CLASS = {
    'Car': 'pts_bbox/KITTI/Car_3D_moderate_strict',
    'Truck': 'pts_bbox/KITTI/Truck_3D_moderate_strict',
    'Pedestrian': 'pts_bbox/KITTI/Pedestrian_3D_moderate_loose',
    'Cyclist': 'pts_bbox/KITTI/Cyclist_3D_moderate_loose',
}
BEV_PRIMARY = 'pts_bbox/KITTI/Overall_BEV_moderate'
# persistent=False geometry constants of GP-MSF (recomputed by __init__).
GP_MSF_NON_PERSISTENT_KEYS = frozenset({
    'cross_attention.offset_bounds',
    'cross_attention.z_refs',
    'cross_attention._pos_enc'})


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--arms', default='reference,identity,no_branch,no_r2c,no_i2r')
    parser.add_argument('--limit', type=int, default=None,
                        help='evenly spaced IndexSubset prefix; wiring smoke only, no AP')
    parser.add_argument('--samples-per-gpu', type=int, default=2)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--resume', action='store_true',
                        help='skip arms whose preds+ap already exist')
    parser.add_argument('--no-dump', action='store_true',
                        help='skip writing preds_<arm>.pkl (AP still computed)')
    return parser.parse_args()


class IndexSubset(torch.utils.data.Dataset):
    """Index remap that keeps the inner dataset's own history logic intact.

    Slicing ``dataset.data_infos`` directly would mark every sampled frame as
    history-invalid (docs/training_runs_full.md 104.37.8 landmine 1).
    """

    def __init__(self, dataset, indices):
        self.dataset = dataset
        self.indices = list(indices)
        self.CLASSES = dataset.CLASSES
        self.flag = np.zeros(len(self.indices), dtype=np.uint8)
        self.test_mode = getattr(dataset, 'test_mode', True)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        return self.dataset[self.indices[index]]


class NormRecorder:
    """Per-sample L2 bookkeeping for the two GP-MSF messages."""

    KEYS = ('img_bev_norm', 'radar_bev_norm', 'r2c_msg_norm', 'i2r_msg_norm',
            'fused_in_norm', 'r2c_rel', 'i2r_rel')

    def __init__(self):
        self.rows = {key: [] for key in self.KEYS}
        self._pending = {}

    @staticmethod
    def _flat_norm(tensor):
        return tensor.detach().double().flatten(1).norm(dim=1)

    def module_forward(self, img_bev, radar_bev, geo):
        self._pending['img'] = self._flat_norm(img_bev)
        self._pending['radar'] = self._flat_norm(radar_bev)

    def fused_input(self, cat_tensor):
        # fusion_conv(cat([c_new, r_new])): split on the stored channel sizes.
        out_ch = self.out_channels
        rad_ch = self.rad_channels
        c_new = cat_tensor[:, :out_ch]
        r_new = cat_tensor[:, out_ch:out_ch + rad_ch]
        img, radar = self._pending.get('img'), self._pending.get('radar')
        if img is None or radar is None:
            return
        msg_c = self._flat_norm(c_new - self._img_ref)
        msg_r = self._flat_norm(r_new - self._radar_ref)
        self.rows['img_bev_norm'].extend(img.tolist())
        self.rows['radar_bev_norm'].extend(radar.tolist())
        self.rows['fused_in_norm'].extend(self._flat_norm(cat_tensor).tolist())
        self.rows['r2c_msg_norm'].extend(msg_c.tolist())
        self.rows['i2r_msg_norm'].extend(msg_r.tolist())
        self.rows['r2c_rel'].extend((msg_c / img.clamp_min(1e-12)).tolist())
        self.rows['i2r_rel'].extend((msg_r / radar.clamp_min(1e-12)).tolist())


def zero_projection(module):
    """Return a stand-in forward that yields exactly zeros for a 1x1 Conv2d."""
    out_channels = int(module.weight.shape[0])

    def fwd(x):
        return x.new_zeros((x.shape[0], out_channels) + tuple(x.shape[2:]))

    return fwd


def install_arm(fusion, arm, recorder):
    """Patch one counterfactual onto the live GP-MSF module.

    Returns a restore() callable.  Every patch is an instance attribute on the
    submodule (never a tensor/parameter write), so the model's state_dict and
    every buffer stay byte-identical -- checked by state_sha around the run.
    """
    undos = []

    def patch_zero(name):
        module = getattr(fusion, name)
        original = module.forward
        module.forward = zero_projection(module)
        undos.append(lambda: setattr(module, 'forward', original))

    if arm in ('no_branch', 'no_r2c'):
        patch_zero('proj_r2c')
    if arm in ('no_branch', 'no_i2r'):
        patch_zero('proj_i2r')

    if recorder is not None:
        # capture img_bev / radar_bev of the current call via the module
        # forward, and the combine result via a pre-hook on fusion_conv
        orig_forward = fusion.forward
        recorder.out_channels = int(fusion.out_channels)
        recorder.rad_channels = int(fusion.rad_channels)

        def wrapped(img_bev, radar_bev, geo=None):
            recorder._img_ref = img_bev.detach().double()
            recorder._radar_ref = radar_bev.detach().double()
            recorder.module_forward(img_bev, radar_bev, geo)
            return orig_forward(img_bev, radar_bev, geo)

        fusion.forward = wrapped
        undos.append(lambda: setattr(fusion, 'forward', orig_forward))

        def hook(module, inputs):
            recorder.fused_input(inputs[0].detach().double())

        handle = fusion.fusion_conv.register_forward_pre_hook(hook)
        undos.append(handle.remove)

    def restore():
        for undo in reversed(undos):
            undo()

    return restore


def dump_predictions(dataset, outputs, out_path, limit=None):
    """Same schema as tools/dump_predictions.py (LiDAR frame, raw scores)."""
    n = len(outputs) if limit is None else min(limit, len(outputs))
    sample_preds, sample_gts = [], []
    for i in range(n):
        ppts = outputs[i]['pts_bbox']
        sample_preds.append({
            'tensor': ppts['boxes_3d'].tensor.cpu().numpy(),
            'scores': ppts['scores_3d'].cpu().numpy(),
            'labels': ppts['labels_3d'].cpu().numpy(),
        })
        ann = dataset.get_ann_info(i)
        gt_boxes = ann['gt_bboxes_3d']
        sample_gts.append({
            'tensor': np.asarray(gt_boxes.tensor.cpu().numpy()),
            'labels': ann['gt_labels_3d'],
            'names': list(ann['gt_names']),
        })
    with open(out_path, 'wb') as handle:
        pickle.dump({
            'class_names': list(dataset.CLASSES),
            'preds': sample_preds,
            'gts': sample_gts,
            'meta': {'source': str(out_path)},
        }, handle, protocol=4)


def main():
    args = parse_args()
    arm_list = [a.strip() for a in args.arms.split(',') if a.strip()]
    unknown = [a for a in arm_list if a not in ARMS]
    if unknown:
        raise SystemExit('unknown arms: ' + ', '.join(unknown))

    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if visible not in ('4', '5', '6', '7'):
        raise SystemExit(
            'set CUDA_VISIBLE_DEVICES to exactly one of 4,5,6,7 '
            '(4 = spare probe GPU; 5/6/7 only when the formal runs are stopped)')

    import training_old_version
    training_old_version.use_old_version()
    import mmcv
    from mmcv import Config
    from mmcv.parallel import MMDataParallel
    from mmdet3d.apis import single_gpu_test
    from mmdet3d.datasets import build_dataset, build_dataloader
    from mmdet3d.models import build_model
    from me_rssm.sanity.eval_dump_c import eval_kwargs_from_cfg
    from me_rssm.sanity.probe_history_necessity import fingerprint
    try:
        from mmdet.utils import compat_cfg, setup_multi_processes
    except ImportError:  # pragma: no cover
        from mmdet3d.utils import compat_cfg, setup_multi_processes

    if not torch.cuda.is_available():
        raise SystemExit('CUDA unavailable; --help and CPU tests need no GPU')

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_cfg = Config.fromfile(args.config)
    cfg = compat_cfg(raw_cfg)
    setup_multi_processes(cfg)
    cfg.model.pretrained, cfg.model.train_cfg = None, None
    cfg.data.val.test_mode = True
    dataset = build_dataset(cfg.data.val)
    full_count = len(dataset)

    loader_dataset = dataset
    evaluated_count = full_count
    smoke = args.limit is not None
    if smoke:
        step = max(1, full_count // args.limit)
        indices = list(range(0, full_count, step))[:args.limit]
        loader_dataset = IndexSubset(dataset, indices)
        evaluated_count = len(indices)

    cfg.model.meta_info = dict(project_name=Path(args.config).stem,
                               figures_path=str(out_dir / 'figures'))
    (out_dir / 'figures').mkdir(exist_ok=True)
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))

    ckpt = torch.load(args.checkpoint, map_location='cpu')
    raw_state = ckpt.get('state_dict', ckpt)
    raw_state = {('.'.join(k.split('.')[1:]) if k.startswith('module.') else k): v
                 for k, v in raw_state.items()}
    result = model.load_state_dict(raw_state, strict=False)
    if result.missing_keys:
        raise RuntimeError('missing learned keys: %s' % sorted(result.missing_keys))
    extra = set(result.unexpected_keys) - GP_MSF_NON_PERSISTENT_KEYS
    if extra:
        raise RuntimeError('unexpected non-geometry keys: %s' % sorted(extra))
    epoch = ckpt.get('meta', {}).get('epoch')
    del ckpt, raw_state
    model.CLASSES = dataset.CLASSES
    model.eval()

    fusion = model.cross_attention
    if type(fusion).__name__ != 'GeometryPairedMultiScaleFusion':
        raise ValueError('GP-MSF (GeometryPairedMultiScaleFusion) expected, got '
                         + type(fusion).__name__)

    parallel = MMDataParallel(model, device_ids=[0])
    parallel.cuda(0).eval()

    state_sha_before = fingerprint(model.state_dict())
    sources = [args.config, args.checkpoint, cfg.data.val.ann_file, __file__,
               ROOT / 'mmdet3d/models/detectors/R4Det.py',
               ROOT / 'mmdet3d/models/fusion_layers/geometry_multiscale_fusion.py',
               ROOT / 'mmdet3d/models/fusion_layers/concat_conv_fusion.py',
               ROOT / 'me_rssm/sanity/eval_dump_c.py']
    report = dict(
        status='running', scope='GP-MSF inference-time attribution',
        config=str(Path(args.config).resolve()),
        checkpoint=str(Path(args.checkpoint).resolve()),
        checkpoint_epoch=epoch, cuda_visible_devices=visible,
        samples_per_gpu=args.samples_per_gpu, workers=args.workers,
        full_val_count=full_count, evaluated_count=evaluated_count,
        limit=args.limit, smoke=smoke, classes=list(dataset.CLASSES),
        state_sha_before=state_sha_before,
        sources={str(Path(p).resolve()): sha256_file(p) for p in sources},
        arms={}, ap_deltas={}, norms={})
    report['torch'] = dict(version=torch.__version__, cuda=torch.version.cuda,
                           device=torch.cuda.get_device_name(0))

    def save_report():
        with open(out_dir / 'report.json', 'w') as handle:
            json.dump(report, handle, indent=2, sort_keys=True)

    save_report()
    reference_ap = None
    try:
        for arm in arm_list:
            preds_path = out_dir / ('preds_%s_ep%s.pkl' % (arm, epoch))
            ap_path = out_dir / ('ap_%s_ep%s.json' % (arm, epoch))
            if args.resume and ap_path.exists() and (args.no_dump or preds_path.exists()):
                print('[resume] %s already evaluated' % arm)
                report['arms'][arm] = json.load(open(ap_path))
                continue
            recorder = NormRecorder()
            restore = install_arm(fusion, arm, recorder)
            try:
                loader = build_dataloader(
                    loader_dataset, samples_per_gpu=args.samples_per_gpu,
                    workers_per_gpu=args.workers, dist=False, shuffle=False)
                torch.cuda.reset_peak_memory_stats(0)
                start = time.time()
                outputs = single_gpu_test(parallel, loader)
                elapsed = time.time() - start
                peak = torch.cuda.max_memory_allocated(0)
                torch.cuda.empty_cache()
                if not args.no_dump:
                    dump_predictions(dataset, outputs, preds_path)
                if smoke:
                    ap = None
                    print('[smoke] %s: %d samples in %.1f s, no AP' %
                          (arm, len(outputs), elapsed))
                else:
                    ap = dataset.evaluate(outputs, **eval_kwargs_from_cfg(cfg, 'bbox'))
                    with open(ap_path, 'w') as handle:
                        json.dump(ap, handle, indent=2, sort_keys=True)
            finally:
                restore()
            row = dict(wall_seconds=round(elapsed, 1),
                       peak_memory_bytes=int(peak),
                       samples=len(outputs))
            if ap is not None:
                row.update(ap)
                row['primary_3d_moderate'] = ap[PRIMARY]
                if reference_ap is None and arm == 'reference':
                    reference_ap = ap
                if reference_ap is not None:
                    report['ap_deltas'][arm] = {
                        '--primary--': ap[PRIMARY] - reference_ap[PRIMARY]}
                    for name, key in PER_CLASS.items():
                        report['ap_deltas'][arm][name] = ap[key] - reference_ap[key]
                    report['ap_deltas'][arm]['BEV_moderate'] = \
                        ap[BEV_PRIMARY] - reference_ap[BEV_PRIMARY]
            report['arms'][arm] = row
            if recorder is not None:
                summary = {}
                for key, values in recorder.rows.items():
                    arr = np.asarray(values, dtype=np.float64)
                    if not arr.size:
                        continue
                    summary[key] = dict(
                        n=int(arr.size), mean=float(arr.mean()),
                        median=float(np.median(arr)),
                        p10=float(np.percentile(arr, 10)),
                        p90=float(np.percentile(arr, 90)),
                        min=float(arr.min()), max=float(arr.max()))
                report['norms'][arm] = summary
                with open(out_dir / ('norms_%s_ep%s.json' % (arm, epoch)), 'w') as handle:
                    json.dump(recorder.rows, handle)
            del outputs
            report['status'] = 'arm %s done' % arm
            save_report()
            print('[arm] %-10s 3D_mod=%s  %s' % (
                arm,
                'n/a' if 'primary_3d_moderate' not in row else
                format(row['primary_3d_moderate'], '.4f'),
                '%.1f s  peak %.2f GiB' % (elapsed, peak / 2 ** 30)))
    except BaseException:
        report['status'] = 'failed'
        save_report()
        raise

    state_sha_after = fingerprint(model.state_dict())
    report['state_sha_after'] = state_sha_after
    report['state_unchanged'] = state_sha_after == state_sha_before
    report['status'] = 'complete' if report['state_unchanged'] else 'STATE CHANGED'
    save_report()

    print('\n[GP-MSF attribution] ' + report['status'])
    for arm in arm_list:
        row = report['arms'].get(arm, {})
        primary = row.get('primary_3d_moderate')
        delta = report['ap_deltas'].get(arm, {}).get('--primary--')
        print('  {:10s} 3D_mod={}  d={}'.format(
            arm,
            'n/a' if primary is None else format(primary, '.4f'),
            'n/a' if delta is None else format(delta, '+.4f')))
    print('[json] %s' % (out_dir / 'report.json'))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
