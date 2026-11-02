#!/usr/bin/env python3
"""WM-0: evaluation-only frame/drop test for the deployed RSSM readout.

The evaluator reuses ``tools/test_vod.py`` unchanged.  After the checkpoint is
loaded, it monkey-patches the detector's ``extract_feat`` and the configured
temporal fusion's ``forward`` for this process only.

Drop semantics
--------------
``--drop-count 0``
    Normal evaluation: posterior readout for every history/current frame.

``--drop-count 1``
    The current frame's posterior is replaced by the prior mean.  The fusion
    output is reduced to its prior residual (the current ``feat`` bypass is
    removed), so the detection head cannot recover the dropped observation
    through the standard residual base.

``--drop-count 2``
    Same as k=1, and the most recent history frame also uses the prior path.
    Early sequences with invalid history may not have that frame available;
    the report records the observed drop counts.

For the original MotionAlignedRSSM this remains a deliberately conservative
WM-0 baseline: current feat still deform-aligns the recurrent state before
``mu_p``.  For ``StrictPriorReadoutRSSMFusion`` the transition/prior boundary is
strict; the report's ``hook_stats.strictness`` records which case was run.

Usage:
  CUDA_VISIBLE_DEVICES=4 python me_rssm/sanity/eval_prior_frame_drop.py \
    --config configs/r4det/...py \
    --checkpoint /data/lurui/work_dirs/.../epoch_12.pth \
    --drop-count 1 \
    --out /data/lurui/work_dirs/.../wm0_k1.pkl \
    --saveoutput /data/lurui/work_dirs/.../wm0_k1.json \
    --report /data/lurui/work_dirs/.../wm0_k1_report.json
"""

import argparse
import hashlib
import json
import os
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _strictness_label(fusion):
    if getattr(fusion, 'current_feat_excluded_from_prior', False):
        return (
            'strict: current feat is excluded from the recurrent transition '
            'and prior; frame-drop k=1/2 also removes the current feat bypass')
    return (
        'diagnostic only: current feat still participates in '
        'MotionAlignedRSSM deform alignment')


class PriorDropInstaller:
    """Install process-local prior-drop hooks around a built R4Det model."""

    def __init__(self, model, drop_count):
        if drop_count not in (0, 1, 2):
            raise ValueError('drop_count must be 0, 1, or 2')
        if drop_count and not hasattr(model, 'temporal_fusion'):
            raise ValueError('model has no temporal_fusion module')
        if drop_count and model.temporal_fusion is None:
            raise ValueError('model.temporal_fusion is None')

        self.model = model
        self.fusion = getattr(model, 'temporal_fusion', None)
        self.drop_count = int(drop_count)
        self.seq_len = int(getattr(model, 'seq_len', 0))
        self.stats = dict(
            drop_count=self.drop_count,
            current_calls=0,
            current_prior_calls=0,
            history_calls=0,
            history_prior_calls=0,
            current_prior_fallbacks=0,
            sequences_started=0,
            semantics=(
                'current posterior replaced by prior and residual feat removed'
                if self.drop_count else 'normal posterior evaluation'),
            strictness=_strictness_label(self.fusion),
        )

    def install(self):
        if self.drop_count == 0:
            return self.stats

        fusion = self.fusion
        model = self.model
        original_fusion_forward = fusion.forward
        original_reset_state = fusion.reset_state
        original_extract_feat = model.extract_feat

        def reset_state(module_self, *args, **kwargs):
            module_self._wm0_history_seen = 0
            module_self._wm0_drop_this = False
            self.stats['sequences_started'] += 1
            return original_reset_state(*args, **kwargs)

        def extract_feat(module_self, points, img, img_metas,
                         is_valid_mask=None, feat_or_dict=0, *args, **kwargs):
            if feat_or_dict == 0:
                seen = int(getattr(fusion, '_wm0_history_seen', 0))
                # N-2 is the zero-based index of the last history frame when
                # all N-1 history frames exist.  For invalid early sequences
                # fewer calls occur, so this deliberately records the miss.
                drop_history = (
                    self.drop_count >= 2 and self.seq_len > 1
                    and seen == self.seq_len - 2)
                fusion._wm0_drop_this = bool(drop_history)
                fusion._wm0_history_seen = seen + 1
                fusion._wm0_last_stage = 'history'
                self.stats['history_calls'] += 1
            else:
                fusion._wm0_drop_this = self.drop_count >= 1
                fusion._wm0_last_stage = 'current'
                self.stats['current_calls'] += 1

            out = original_extract_feat(
                points, img, img_metas, is_valid_mask, feat_or_dict,
                *args, **kwargs)

            if feat_or_dict != 0 and is_valid_mask is not None:
                invalid = ~is_valid_mask.bool()
                if bool(invalid.any()):
                    self.stats['current_prior_fallbacks'] += int(
                        invalid.sum().item())
            return out

        def fusion_forward(module_self, *args, **kwargs):
            if not getattr(module_self, '_wm0_drop_this', False):
                return original_fusion_forward(*args, **kwargs)

            module_self._wm0_drop_this = False
            feat = kwargs.get('feat')
            if feat is None:
                if not args:
                    raise RuntimeError('fusion forward called without feat')
                feat = args[0]

            kwargs['use_posterior'] = False
            output = original_fusion_forward(*args, **kwargs)
            prior_only = output[0] - feat
            if getattr(module_self, 'training', False):
                raise RuntimeError('frame-drop evaluator must run in eval mode')

            if getattr(module_self, '_wm0_last_stage', None) == 'history':
                self.stats['history_prior_calls'] += 1
            else:
                self.stats['current_prior_calls'] += 1

            module_self._wm0_last_stage = None
            return (prior_only,) + tuple(output[1:])

        fusion.forward = types.MethodType(fusion_forward, fusion)
        fusion.reset_state = types.MethodType(reset_state, fusion)
        model.extract_feat = types.MethodType(extract_feat, model)
        self.stats['installed'] = True
        return self.stats


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--drop-count', type=int, choices=(0, 1, 2), required=True)
    parser.add_argument('--out', required=True, help='prediction pickle')
    parser.add_argument('--saveoutput', required=True, help='AP JSON')
    parser.add_argument('--report', required=True, help='WM-0 provenance JSON')
    return parser.parse_args()


def main():
    args = parse_args()
    expected_gpu = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if expected_gpu != '4':
        raise SystemExit('WM-0 is GPU4-only; set CUDA_VISIBLE_DEVICES=4')

    sys.path.insert(0, str(ROOT))
    import training_old_version
    training_old_version.use_old_version()
    import tools.test_vod as test_vod

    report = dict(
        experiment='WM-0 prior-use frame-drop evaluator',
        config=str(Path(args.config).resolve()),
        checkpoint=str(Path(args.checkpoint).resolve()),
        config_sha256=sha256_file(args.config),
        checkpoint_sha256=sha256_file(args.checkpoint),
        gpu=4,
        drop_count=args.drop_count,
        outputs=dict(prediction=args.out, ap=args.saveoutput),
        status='running',
    )
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    original_single_gpu_test = test_vod.single_gpu_test
    installer_holder = {}

    def patched_single_gpu_test(model, data_loader, show=False, out_dir=None,
                                show_score_thr=0.3):
        detector = getattr(model, 'module', model)
        installer = PriorDropInstaller(detector, args.drop_count)
        installer_holder['installer'] = installer
        report['hook_stats'] = installer.install()
        return original_single_gpu_test(
            model, data_loader, show, out_dir, show_score_thr)

    test_vod.single_gpu_test = patched_single_gpu_test
    test_vod_argv = [
        str(ROOT / 'tools' / 'test_vod.py'),
        '--config', args.config,
        '--checkpoint', args.checkpoint,
        '--gpu-id', '0',
        '--out', args.out,
        '--saveoutput', args.saveoutput,
        '--eval', 'bbox',
    ]
    old_argv = sys.argv
    try:
        sys.argv = test_vod_argv
        test_vod.main()
        if 'installer' in installer_holder:
            report['hook_stats'] = installer_holder['installer'].stats
        report['status'] = 'completed'
    except Exception as exc:
        report['status'] = 'failed'
        report['error'] = repr(exc)
        raise
    finally:
        sys.argv = old_argv
        with open(report_path, 'w') as handle:
            json.dump(report, handle, indent=2, sort_keys=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
