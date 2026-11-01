#!/usr/bin/env python
"""Preflight the matched corrected-dataflow GRU control on one GPU.

This intentionally exercises the real train dataset and the complete loss
dictionary.  The detector head returns vector-valued class losses (for
example ``loss_cls`` with one element per class), so reducing only scalar
losses silently skips the 3D objective.  Here every key beginning with
``loss`` is reduced over all elements before backward.

Run from the repository root with the frozen runtime snapshot first on
``sys.path``:

    R4DET_SOURCE_ROOT=/data/lurui/source/r4det_b403963_20261022 \
    CUDA_VISIBLE_DEVICES=5 python me_rssm/sanity/preflight_matched_gru_phase1.py \
      --config configs/r4det/...temporal_baseline.py --out ...
"""

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


ROOT = Path(__file__).resolve().parents[2]
SOURCE_ROOT = Path(os.environ.get(
    'R4DET_SOURCE_ROOT', '/data/lurui/source/r4det_b403963_20261022'
)).resolve()
# The script lives in the worktree, but the runtime must come from the frozen
# snapshot shared by the three RSSM runs.
sys.path.insert(0, str(SOURCE_ROOT))

import torch  # noqa: E402
from mmcv import Config  # noqa: E402
from mmcv.parallel import MMDataParallel, collate  # noqa: E402
from mmcv.runner import build_optimizer, load_checkpoint  # noqa: E402
from mmdet3d.datasets import build_dataset  # noqa: E402
from mmdet3d.models import build_model  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402


def _sha256(path):
    h = __import__('hashlib').sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def _tensor(value):
    if isinstance(value, torch.Tensor):
        return value
    if hasattr(value, 'data'):
        return _tensor(value.data)
    if isinstance(value, (list, tuple)):
        return sum((_tensor(item) for item in value), torch.tensor(0.0))
    raise TypeError('unsupported loss value type: {}'.format(type(value)))


def _git(*args):
    return subprocess.check_output(
        ['git', '-C', str(SOURCE_ROOT)] + list(args), text=True).strip()


def _git_clean():
    for args in (('diff', '--quiet'), ('diff', '--cached', '--quiet')):
        if subprocess.run(
                ['git', '-C', str(SOURCE_ROOT)] + list(args),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL).returncode != 0:
            return False
    return True


def _plain(value):
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _recursive_diff(left, right, path=''):
    out = []
    if type(left) is not type(right):
        return [(path, left, right)]
    if isinstance(left, dict):
        for key in sorted(set(left) | set(right)):
            child = '{}/{}'.format(path, key)
            if key not in left or key not in right:
                out.append((child, left.get(key, '<missing>'),
                            right.get(key, '<missing>')))
            else:
                out.extend(_recursive_diff(left[key], right[key], child))
    elif isinstance(left, list):
        if len(left) != len(right):
            return [(path, left, right)]
        for index, pair in enumerate(zip(left, right)):
            out.extend(_recursive_diff(pair[0], pair[1],
                                       '{}[{}]'.format(path, index)))
    elif left != right:
        out.append((path, left, right))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--max-val-samples', type=int, default=2)
    args = parser.parse_args()

    if os.environ.get('CUDA_VISIBLE_DEVICES') != '5':
        raise SystemExit('preflight must run with CUDA_VISIBLE_DEVICES=5')

    import mmdet3d
    actual = Path(mmdet3d.__file__).resolve()
    if os.path.commonpath([str(actual), str(SOURCE_ROOT)]) != str(SOURCE_ROOT):
        raise SystemExit('mmdet3d imported outside frozen snapshot: {}'.format(actual))

    config_path = Path(args.config).resolve()
    cfg = Config.fromfile(str(config_path))
    base_config_path = config_path.parent / (
        'TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0.py')
    base_cfg = Config.fromfile(str(base_config_path))
    # Protocol contract.  These are the invariants that make the comparison a
    # corrected N3 / BPTT0 control rather than a new experiment.
    assert cfg.model.type == 'R4Det'
    assert cfg.model.seq_len == 3
    assert cfg.model.rssm_bptt_steps == 0
    assert cfg.model.temporal_fusion.type == 'TemporalDeformableFusionBaseline'
    assert cfg.model.get('img_rpn_head') is None
    assert cfg.model.get('img_roi_head') is None
    assert cfg.model.get('shared_stem') is None
    assert cfg.model.get('RCFusion', {}).get('type') == 'ConcatConvFusion'
    assert cfg.model.use_box3d_supervision is True
    # These auxiliary supervision flags are inherited unchanged from the RSSM
    # mainline; changing them would make this a different data/loss protocol.
    assert cfg.model.get('use_depth_supervision') is True
    assert cfg.model.get('use_props_supervision') is True
    assert cfg.model.get('use_msk2d_supervision') is True
    assert cfg.get('custom_hooks') == []
    assert cfg.data.samples_per_gpu == 2
    assert cfg.optimizer_config.cumulative_iters == 2
    assert cfg.runner.max_epochs == 24
    assert cfg.evaluation.interval == 1
    assert cfg.optimizer.lr == 1.5e-4

    # Exhaustive config equivalence outside the temporal module and the RSSM
    # scheduler: no accidental dataflow, loss, optimizer, evaluator or
    # postprocessing drift is allowed to enter this control.
    base_plain = _plain(base_cfg._cfg_dict)
    control_plain = _plain(cfg._cfg_dict)
    base_plain.pop('_cfg_dir', None)
    control_plain.pop('_cfg_dir', None)
    base_plain.pop('custom_hooks', None)
    control_plain.pop('custom_hooks', None)
    base_plain['model'].pop('temporal_fusion', None)
    control_plain['model'].pop('temporal_fusion', None)
    config_diff = _recursive_diff(base_plain, control_plain)
    if config_diff:
        raise AssertionError('control config drift outside treatment: {}'.format(
            config_diff[:20]))

    cfg.model.update(meta_info=dict(
        figures_path=tempfile.mkdtemp(prefix='phase1_preflight_fig_'),
        project_name='phase1_gru_preflight'))

    checkpoint = cfg.get('load_from')
    assert checkpoint, 'load_from must be the fixed TJ4D initialization'
    checkpoint = str((SOURCE_ROOT / checkpoint).resolve()
                     if not os.path.isabs(checkpoint) else Path(checkpoint))
    assert Path(checkpoint).is_file(), checkpoint

    model = build_model(cfg.model)
    load_checkpoint(model, checkpoint, map_location='cpu', strict=False, logger=None)
    optimizer = build_optimizer(model, cfg.optimizer)
    model = MMDataParallel(model.cuda().train(), device_ids=[0])

    train_ds = build_dataset(cfg.data.train)
    train_loader = DataLoader(
        train_ds, batch_size=cfg.data.samples_per_gpu, shuffle=False,
        num_workers=2, collate_fn=lambda x: collate(
            x, samples_per_gpu=cfg.data.samples_per_gpu))
    batch = next(iter(train_loader))

    started = time.time()
    losses = model(return_loss=True, **batch)
    loss_terms = {
        key: _tensor(value)
        for key, value in losses.items() if key.startswith('loss')
    }
    required = {'loss_cls', 'loss_bbox'}
    missing = sorted(required - set(loss_terms))
    if missing:
        raise AssertionError('missing core 3D losses: {}; got {}'.format(
            missing, sorted(loss_terms)))
    for key, value in loss_terms.items():
        if not torch.isfinite(value).all():
            raise AssertionError('non-finite loss {}={}'.format(key, value))
    total = sum(value.sum() for value in loss_terms.values())
    if not torch.isfinite(total):
        raise AssertionError('non-finite total loss {}'.format(total))
    for key in required:
        if float(loss_terms[key].sum()) == 0.0:
            raise AssertionError('core loss is identically zero: {}'.format(key))

    optimizer.zero_grad()
    total.backward()
    finite_grads = 0
    nonzero_grads = 0
    grad_sq = 0.0
    for param in model.parameters():
        if param.grad is None:
            continue
        finite_grads += 1
        if not torch.isfinite(param.grad).all():
            raise AssertionError('non-finite gradient for a parameter')
        grad_sq += float(param.grad.detach().float().pow(2).sum())
        if param.grad.detach().abs().sum() > 0:
            nonzero_grads += 1
    if finite_grads == 0 or nonzero_grads == 0:
        raise AssertionError('no usable gradients: finite={} nonzero={}'.format(
            finite_grads, nonzero_grads))
    optimizer.step()
    torch.cuda.synchronize()

    model.eval()
    val_cfg = cfg.data.val.copy()
    val_cfg.pop('samples_per_gpu', None)
    val_ds = build_dataset(val_cfg)
    if len(val_ds) != 2040:
        raise AssertionError('validation split changed: {} != 2040'.format(
            len(val_ds)))
    val_loader = DataLoader(
        val_ds, batch_size=1, shuffle=False, num_workers=2,
        collate_fn=lambda x: collate(x, samples_per_gpu=1))
    val_boxes = []
    for index, val_batch in enumerate(val_loader):
        if index >= args.max_val_samples:
            break
        with torch.no_grad():
            results = model(return_loss=False, rescale=True, **val_batch)
        count = len(results[0]['pts_bbox']['boxes_3d'])
        if count <= 0:
            raise AssertionError('empty validation result {}'.format(index))
        val_boxes.append(count)
    if len(val_boxes) != args.max_val_samples:
        raise AssertionError('validation forward incomplete: {}'.format(val_boxes))

    peak_gib = torch.cuda.max_memory_allocated() / 2**30
    record = {
        'status': 'PREFLIGHT_OK',
        'elapsed_sec': round(time.time() - started, 3),
        'source_root': str(SOURCE_ROOT),
        'source_commit': _git('rev-parse', 'HEAD'),
        'source_tree': _git('rev-parse', 'HEAD^{tree}'),
        'source_tracked_clean': _git_clean(),
        'mmdet3d_file': str(actual),
        'config': str(config_path),
        'config_sha256': _sha256(config_path),
        'base_config_sha256': _sha256(config_path.parent / 'TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0.py'),
        'config_diff_paths_outside_treatment_and_hooks': [],
        'checkpoint': checkpoint,
        'checkpoint_sha256': _sha256(checkpoint),
        'train_samples': len(train_ds),
        'val_samples': len(val_ds),
        'loss_keys': sorted(losses),
        'loss_shapes': {k: list(v.shape) for k, v in loss_terms.items()},
        'loss_values': {k: float(v.sum()) for k, v in loss_terms.items()},
        'total_loss': float(total),
        'finite_grad_tensors': finite_grads,
        'nonzero_grad_tensors': nonzero_grads,
        'grad_norm': math.sqrt(grad_sq),
        'val_boxes_per_sample': val_boxes,
        'peak_memory_gib': round(peak_gib, 2),
        'temporal_fusion_type': cfg.model.temporal_fusion.type,
        'seq_len': cfg.model.seq_len,
        'rssm_bptt_steps': cfg.model.rssm_bptt_steps,
        'custom_hooks': cfg.get('custom_hooks'),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w') as handle:
        json.dump(record, handle, indent=2, sort_keys=True)
        handle.write('\n')
    print('PREFLIGHT_OK', json.dumps(record, sort_keys=True))
    return 0


if __name__ == '__main__':
    sys.exit(main())
