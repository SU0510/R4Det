#!/usr/bin/env python3
"""P0-2: AP ceiling of a foreground-gated oracle future posterior.

Read-only counterfactual extending A-4 (probe_oracle_future.py).  A-4 blends
the next-frame posterior into the current posterior and applies the unchanged
readout EVERYWHERE (`feat + output_proj(z_oracle)`).  This probe keeps the
mainline contract `feat + output_proj(z_t)` intact and adds the oracle future
readout delta only inside a per-cell gate G:

    output = feat + output_proj(z_t) + G * (output_proj(z_oracle) - output_proj(z_t))

G == 1 reproduces the recorded A-4 future arm exactly (wiring control);
G == 0 reproduces the reference.  Gated arms:

  nogate        G = 1 everywhere              (= A-4 replay, wiring control)
  gt_cur        G = 1(frame t GT fg mask)     (perfect current-frame gate)
  gt_next       G = 1(frame t+1 GT fg mask)   (perfect PREDICTED-fg gate:
                                               what an ideal next-frame
                                               foreground predictor would give)
  gt_cur_dil4   G = 1(GT fg mask dilated 4 cells)   (spatial-slack ceiling)
  frpn_former05 G = 1(sigmoid(bev_mask_logit_former) > 0.5)  (deployable gate,
                available at inference without GT)

alpha is fixed at 0.25 -- the recorded A-4 optimum (large injections are
catastrophic, alpha=1.0 gives -14.45).

Decision inputs this probe produces:
  - gate increment = delta(gated arm) - delta(nogate), per gate source
  - whether gating by where fg WILL BE beats gating by where fg IS
  - how much of the oracle gain a deployable (FRPN) gate retains

Usage:
  CUDA_VISIBLE_DEVICES=5 python me_rssm/sanity/probe_fg_gated_oracle.py \
    --config configs/r4det/TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0.py \
    --checkpoint /data/lurui/work_dirs/fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed0_20261022/epoch_18.pth \
    --out-dir /data/lurui/work_dirs/fg_gated_oracle_ep18_seed0_20261031

Smoke (wiring only; skips AP):
  ... --limit 8
"""

import argparse
import json
import os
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

from me_rssm.sanity.probe_history_necessity import (  # noqa: E402
    fingerprint, sha256_file,
)
from me_rssm.sanity.fg_probe_common import (  # noqa: E402
    GTMaskCache, dilate_mask,
)
from me_rssm.sanity.probe_oracle_future import (  # noqa: E402
    IndexSubset, image_index, is_consecutive_pair,
)

PRIMARY = 'pts_bbox/KITTI/Overall_3D_moderate'
PER_CLASS = {
    'Car': 'pts_bbox/KITTI/Car_3D_moderate_strict',
    'Truck': 'pts_bbox/KITTI/Truck_3D_moderate_strict',
    'Pedestrian': 'pts_bbox/KITTI/Pedestrian_3D_moderate_loose',
    'Cyclist': 'pts_bbox/KITTI/Cyclist_3D_moderate_loose',
}
ARMS = ('nogate', 'gt_cur', 'gt_next', 'gt_cur_dil4', 'frpn_former05',
        'anti_gt_cur', 'anti_gt_next')
WIRING_CHECK_TOL = 1e-4


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--limit', type=int,
                        help='prefix smoke; deliberately skips AP')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--alpha', type=float, default=0.25)
    parser.add_argument('--dilate-radius', type=int, default=4)
    parser.add_argument('--frpn-threshold', type=float, default=0.5)
    parser.add_argument('--reference-report', default=(
        '/data/lurui/work_dirs/oracle_future_a4_frozen_b403963_ep18_alpha025_'
        'seed0_20261031/report.json'))
    parser.add_argument('--arms', nargs='+', choices=ARMS, default=list(ARMS))
    return parser.parse_args()


class GatedOracleState:
    """One-sample future-z cache, gate computation and bookkeeping."""

    def __init__(self, mode, infos, indices, alpha, gate_name, seq_len,
                 masks, probe):
        if mode not in ('reference', 'future'):
            raise ValueError('bad mode: ' + mode)
        self.mode = mode
        self.alpha = float(alpha)
        self.gate_name = gate_name
        self.seq_len = int(seq_len)
        self.masks = masks          # GTMaskCache
        self.probe = probe          # dict for frpn stash / model access
        self.infos = infos
        self.indices = indices
        self.batch_offset = 0
        self.current_index = None
        self.future_z = None
        self.used_future = []
        self.pair_available = []
        self.gate_fraction = []
        self.delta_rms_inside = []
        self.delta_rms_outside = []
        self.oracle_feature_delta = []

    def begin_sample(self):
        self.current_index = self.indices[self.batch_offset]
        self.probe['frpn_logit'] = None

    def _gate_map(self, pair_ok):
        """(H, W) float gate for the current frame, on CPU."""
        idx = self.current_index
        name = self.gate_name
        if name == 'nogate':
            return None
        if name in ('gt_cur', 'gt_cur_dil4', 'anti_gt_cur'):
            gate = self.masks.get(idx).float()
            if name == 'gt_cur_dil4':
                gate = dilate_mask(gate > 0.5, self.probe['dilate_radius']
                                   ).float()
            if name == 'anti_gt_cur':
                gate = 1.0 - gate  # inject everywhere EXCEPT current fg
            return gate
        if name in ('gt_next', 'anti_gt_next'):
            if pair_ok:
                gate = self.masks.get(idx + 1).float()
            else:
                # no future pair: fall back to the current-frame gate; the
                # delta is not applied on these samples anyway.
                gate = self.masks.get(idx).float()
            if name == 'anti_gt_next':
                gate = 1.0 - gate  # inject everywhere EXCEPT future fg
            return gate
        if name == 'frpn_former05':
            logit = self.probe.get('frpn_logit')
            if logit is None:
                raise RuntimeError(
                    'frpn gate requested but no bev_mask_logit_former was '
                    'captured for the current frame')
            return (torch.sigmoid(logit.detach().cpu()[0, 0])
                    > self.probe['frpn_threshold']).float()
        raise ValueError('unknown gate: ' + name)

    def finish_current(self, feat, out):
        pair_ok = is_consecutive_pair(self.infos, self.current_index)
        use_future = (
            self.mode == 'future' and pair_ok and self.future_z is not None)
        next_out = out
        if use_future:
            fusion = self.probe['fusion']
            gate = self._gate_map(pair_ok)
            z_t = out[4]
            z_oracle = ((1.0 - self.alpha) * z_t
                        + self.alpha * self.future_z)
            base_readout = fusion.output_proj(z_t)
            oracle_readout = fusion.output_proj(z_oracle)
            delta = oracle_readout - base_readout
            if gate is not None:
                gate = gate.to(device=delta.device, dtype=delta.dtype)
                self.gate_fraction.append(float(gate.mean()))
                d2 = delta.detach().float().square()
                inside = d2 * gate
                outside = d2 * (1.0 - gate)
                gsum = float(gate.sum())
                self.delta_rms_inside.append(
                    float(inside.sum().sqrt() / max(gsum, 1.0)))
                self.delta_rms_outside.append(
                    float(outside.sum().sqrt()
                          / max(gate.numel() - gsum, 1.0)))
                oracle_feat = feat + base_readout + gate * delta
            else:
                self.gate_fraction.append(1.0)
                oracle_feat = feat + oracle_readout
            next_out = (oracle_feat,) + out[1:]
            self.oracle_feature_delta.append(float(
                (oracle_feat - out[0]).detach().float().square().mean().sqrt()))
        self.pair_available.append(bool(pair_ok))
        self.used_future.append(bool(use_future))
        # The next reverse-order sample is index-1; this is its future z.
        self.future_z = out[4].detach().clone()
        return next_out

    def summary(self):
        used = np.asarray(self.used_future, dtype=bool)
        avail = np.asarray(self.pair_available, dtype=bool)
        delta = np.asarray(self.oracle_feature_delta, dtype=np.float64)
        frac = np.asarray(self.gate_fraction, dtype=np.float64)
        inside = [x for x in self.delta_rms_inside if x == x]
        outside = [x for x in self.delta_rms_outside if x == x]
        return dict(
            n_samples=int(used.size),
            pair_available=int(avail.sum()),
            pair_fraction=float(avail.mean()) if avail.size else 0.0,
            future_used=int(used.sum()),
            future_fraction=float(used.mean()) if used.size else 0.0,
            gate_fraction_mean=(
                float(frac.mean()) if frac.size else None),
            delta_rms_inside_mean=(
                float(np.mean(inside)) if inside else None),
            delta_rms_outside_mean=(
                float(np.mean(outside)) if outside else None),
            oracle_feature_delta_mean=(
                float(delta.mean()) if delta.size else None),
        )


def install_oracle_hook(model, mode, infos, indices, alpha, gate_name,
                        seq_len, masks, probe):
    fusion = model.temporal_fusion
    if type(fusion).__name__ != 'MotionAlignedRSSMFusion':
        raise ValueError(
            'fixed to standard MotionAlignedRSSMFusion, got %s'
            % type(fusion).__name__)
    if not hasattr(fusion, 'output_proj'):
        raise ValueError('fusion has no output_proj')
    state = GatedOracleState(
        mode, infos, indices, alpha, gate_name, seq_len, masks, probe)
    probe['fusion'] = fusion
    original_forward = fusion.forward
    original_extract = model.extract_feat
    extract_sig = inspect_signature(model.extract_feat)

    def forward_wrapped(feat, **kwargs):
        if state.role != 'current':
            return original_forward(feat, **kwargs)
        out = original_forward(feat, **kwargs)
        return state.finish_current(feat, out)

    def extract_wrapped(*args, **kwargs):
        bound = extract_sig.bind(*args, **kwargs)
        bound.apply_defaults()
        state.role = (
            'current' if bound.arguments['feat_or_dict'] == 1 else 'history')
        try:
            return original_extract(*args, **kwargs)
        finally:
            state.role = None

    fusion.forward = forward_wrapped
    model.extract_feat = extract_wrapped

    frpn_handle = None
    if gate_name == 'frpn_former05':
        former = getattr(model, 'proposal_layer_former', None)
        if former is None:
            raise RuntimeError('model has no proposal_layer_former')

        def frpn_hook(_module, _inputs, output):
            if state.role == 'current':
                probe['frpn_logit'] = output.detach()
            return output

        frpn_handle = former.register_forward_hook(frpn_hook)

    def restore():
        if 'forward' in fusion.__dict__:
            del fusion.__dict__['forward']
        if 'extract_feat' in model.__dict__:
            del model.__dict__['extract_feat']
        if frpn_handle is not None:
            frpn_handle.remove()

    return state, restore


def inspect_signature(func):
    import inspect
    return inspect.signature(func)


def main():
    args = parse_args()
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if visible not in ('5', '6', '7'):
        raise SystemExit(
            'set CUDA_VISIBLE_DEVICES to exactly one of 5,6,7')
    if not torch.cuda.is_available():
        raise SystemExit('CUDA unavailable')

    import training_old_version
    training_old_version.use_old_version()
    import mmcv
    from mmcv import Config
    from mmcv.parallel import MMDataParallel
    from mmcv.runner import load_checkpoint
    from mmdet3d.datasets import build_dataset, build_dataloader
    from mmdet3d.models import build_model
    from me_rssm.sanity.eval_dump_c import eval_kwargs_from_cfg
    try:
        from mmdet.utils import compat_cfg, setup_multi_processes
    except ImportError:
        from mmdet3d.utils import compat_cfg, setup_multi_processes

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)

    reference = None
    if args.limit is None:
        ref_path = Path(args.reference_report)
        if ref_path.exists():
            with open(ref_path) as handle:
                recorded = json.load(handle)
            reference = dict(
                primary=recorded['arms']['reference']['primary_3d_moderate'],
                per_class=recorded['arms']['reference']['per_class'],
                recorded_future=(
                    recorded['arms']['future']['primary_3d_moderate']),
                source=str(ref_path))
        else:
            raise SystemExit(
                'reference report not found: %s (needed for deltas)'
                % ref_path)

    raw_cfg = Config.fromfile(args.config)
    cfg = compat_cfg(raw_cfg)
    setup_multi_processes(cfg)
    cfg.model.pretrained, cfg.model.train_cfg = None, None
    cfg.data.val.test_mode = True
    dataset = build_dataset(cfg.data.val)
    infos = dataset.data_infos
    if args.limit is not None:
        dataset.data_infos = dataset.data_infos[:args.limit]
        infos = dataset.data_infos
    if not len(dataset):
        raise ValueError('empty validation dataset')

    cfg.model.meta_info = dict(project_name=Path(args.config).stem,
                               figures_path=str(out_dir / 'figures'))
    (out_dir / 'figures').mkdir(exist_ok=True)
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    checkpoint = load_checkpoint(
        model, args.checkpoint, map_location='cpu', strict=True)
    epoch = checkpoint.get('meta', {}).get('epoch')
    del checkpoint
    model.CLASSES = dataset.CLASSES
    model.eval()
    parallel = MMDataParallel(model, device_ids=[0])
    parallel.cuda(0).eval()

    seq_len = int(cfg.model.seq_len)
    masks = GTMaskCache(model, dataset)
    probe = dict(dilate_radius=args.dilate_radius,
                 frpn_threshold=args.frpn_threshold)

    indices = list(range(len(dataset) - 1, -1, -1))
    loader_dataset = IndexSubset(dataset, indices)
    loader = build_dataloader(
        loader_dataset, samples_per_gpu=1, workers_per_gpu=args.workers,
        dist=False, shuffle=False, seed=0)

    sources = [args.config, args.checkpoint, cfg.data.val.ann_file,
               __file__,
               ROOT / 'me_rssm/sanity/fg_probe_common.py',
               ROOT / 'me_rssm/sanity/probe_oracle_future.py',
               ROOT / 'mmdet3d/models/detectors/R4Det.py',
               ROOT / 'mmdet3d/models/fusion_layers/rssm_fusion.py',
               ROOT / 'mmdet3d/models/dense_heads/anchor3d_head.py',
               ROOT / 'me_rssm/sanity/probe_history_necessity.py']
    state_sha = fingerprint(model.state_dict())
    report = dict(
        status='running',
        scope='P0-2 foreground-gated oracle future posterior ceiling',
        config=str(Path(args.config).resolve()),
        checkpoint=str(Path(args.checkpoint).resolve()),
        checkpoint_epoch=epoch, cuda_visible_devices=visible,
        limit=args.limit, samples_per_gpu=1, seq_len=seq_len,
        n_dataset=len(dataset), evaluation_order='reverse',
        primary=PRIMARY, alpha=args.alpha,
        dilate_radius=args.dilate_radius,
        frpn_threshold=args.frpn_threshold,
        requested_arms=args.arms,
        reference=reference,
        arms=dict(),
        sources={str(Path(p).resolve()): sha256_file(p) for p in sources},
    )

    def save_report():
        with open(out_dir / 'report.json', 'w') as handle:
            json.dump(report, handle, indent=2, sort_keys=True)

    try:
        for gate_name in args.arms:
            state, restore = install_oracle_hook(
                model, 'future', infos, indices, args.alpha, gate_name,
                seq_len, masks, probe)
            outputs = []
            started = time.time()
            try:
                for data in loader:
                    state.begin_sample()
                    with torch.no_grad():
                        results = parallel(
                            return_loss=False, rescale=True, **data)
                    outputs.extend(results)
                    state.batch_offset += len(results)
            finally:
                restore()
            if len(outputs) != len(dataset):
                raise AssertionError('prediction/dataset length mismatch')
            if fingerprint(model.state_dict()) != state_sha:
                raise AssertionError('parameters or buffers changed')
            restored = [None] * len(dataset)
            for original_index, result in zip(indices, outputs):
                restored[original_index] = result
            row = dict(
                gate=gate_name, seconds=time.time() - started,
                n=len(outputs), state=state.summary(),
                primary_3d_moderate=None, per_class=None, ap=None)
            if args.limit is None:
                ap = dataset.evaluate(
                    restored, **eval_kwargs_from_cfg(cfg, 'bbox'))
                row['ap'] = ap
                row['primary_3d_moderate'] = ap.get(PRIMARY)
                row['per_class'] = {k: ap.get(v) for k, v in PER_CLASS.items()}
                with open(out_dir / (gate_name + '_ap.json'), 'w') as handle:
                    json.dump(ap, handle, indent=2, sort_keys=True)
            report['arms'][gate_name] = row
            save_report()
            del outputs, restored
            torch.cuda.empty_cache()

        if args.limit is None and reference is not None \
                and 'nogate' in report['arms']:
            nogate = report['arms']['nogate']['primary_3d_moderate']
            recorded_future = reference.get('recorded_future')
            ok = (recorded_future is not None and nogate is not None
                  and abs(nogate - recorded_future) <= WIRING_CHECK_TOL)
            report['wiring_check'] = dict(
                nogate_primary=nogate,
                recorded_a4_future_primary=recorded_future,
                passed=bool(ok), tolerance=WIRING_CHECK_TOL)
            if not ok:
                raise AssertionError(
                    'wiring check failed: nogate arm %r != recorded A-4 '
                    'future arm %r; the gate path changed behaviour'
                    % (nogate, recorded_future))
        if args.limit is None:
            deltas = {}
            for gate_name, row in report['arms'].items():
                if row['primary_3d_moderate'] is None or not reference:
                    continue
                deltas[gate_name] = dict(
                    delta_overall_3d=(
                        row['primary_3d_moderate'] - reference['primary']),
                    delta_per_class={
                        k: row['per_class'][k] - reference['per_class'][k]
                        for k in PER_CLASS})
            if 'nogate' in deltas:
                base = deltas['nogate']['delta_overall_3d']
                for gate_name, d in deltas.items():
                    d['gate_increment_over_nogate'] = (
                        d['delta_overall_3d'] - base)
                    d['gate_increment_per_class'] = {
                        k: (d['delta_per_class'][k]
                            - deltas['nogate']['delta_per_class'][k])
                        for k in PER_CLASS}
            report['ap_delta_vs_reference'] = deltas
        report['status'] = (
            'smoke_complete_no_ap' if args.limit is not None
            else 'full_val_complete')
        report['state_sha_unchanged'] = (
            fingerprint(model.state_dict()) == state_sha)
        save_report()
    except BaseException as error:
        report['status'] = 'failed'
        report['error'] = type(error).__name__ + ': ' + str(error)
        save_report()
        raise

    print('\n[P0-2 fg-gated oracle] ' + report['status'])
    for gate_name, row in report['arms'].items():
        print('  %-14s 3D_mod=%s gate_frac=%s' % (
            gate_name,
            'n/a' if row['primary_3d_moderate'] is None
            else format(row['primary_3d_moderate'], '.4f'),
            row['state'].get('gate_fraction_mean')))
    if 'ap_delta_vs_reference' in report:
        for gate_name, d in report['ap_delta_vs_reference'].items():
            print('  %-14s delta=%+.4f incr_vs_nogate=%s' % (
                gate_name, d['delta_overall_3d'],
                d.get('gate_increment_over_nogate')))
    print('[json] ' + str(out_dir / 'report.json'))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
