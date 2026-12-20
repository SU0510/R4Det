#!/usr/bin/env python3
"""Common-vs-specific energy decomposition of the RSSM state and residual.

Read-only companion to ``probe_history_necessity.py``. For a fixed list of val
sequences it runs the deployed detector and records, at the current frame:

  raw     pre-fusion BEV feature (the exact tensor the RSSM consumes)
  premask RSSM output ``output_proj(z_t) + raw`` before the validity fallback
  h_t     deterministic RSSM state after the current frame, (C_h, H, W)
  z_t     stochastic RSSM state (posterior mean) after the frame, (C_z, H, W)
  residual premask - raw (fusion residual / temporal correction)

Each population is split into a sample-independent mean map ("common mode") and
the per-sample deviation ("specific mode"):

  common_frac  = ||mean_i x_i||^2 / mean_i ||x_i||^2
  specific_frac = mean_i ||x_i - mean||^2 / mean_i ||x_i||^2

This is the direct test of the stage-0 hypothesis "history is mostly a common
bias": a residual whose energy is dominated by its common mode cannot be an
object-specific temporal correction, no matter how large it is.

Usage:
  CUDA_VISIBLE_DEVICES=4 python me_rssm/sanity/probe_rssm_common_mode.py \
    --config configs/r4det/TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head_no2d_igdr.py \
    --checkpoint /data/lurui/work_dirs/fgfull_N4_no2d_igdr_2x4_24e_seed1/epoch_16.pth \
    --out /data/lurui/work_dirs/fgfull_N4_no2d_igdr_2x4_24e_seed1/rssm_common_mode_ep16.json \
    --num-samples 32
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
    fingerprint, sha256_file)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--num-samples', type=int, default=32)
    parser.add_argument(
        '--window', type=int, default=1,
        help='frames per seed; 1 = evenly spaced single frames (matches '
             'probe_history_necessity --store-samples)')
    parser.add_argument('--samples-per-gpu', type=int, default=4)
    parser.add_argument('--workers', type=int, default=4)
    return parser.parse_args()


class IndexSubset(torch.utils.data.Dataset):
    """Index remap that keeps the inner dataset's own history logic intact.

    Slicing ``dataset.data_infos`` directly would be simpler but WRONG: the
    dataset derives ``is_prev_frame_valid`` from image_idx continuity between
    *neighbouring* data_infos entries, so a sliced dataset silently marks every
    sampled frame as history-invalid (measured: h_t then collapses onto one
    sample-independent map).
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


def main():
    args = parse_args()
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if visible not in ('4', '5', '6', '7'):
        raise SystemExit(
            'set CUDA_VISIBLE_DEVICES to exactly one of 4,5,6,7 '
            '(4 = idle probe GPU)')

    import training_old_version
    training_old_version.use_old_version()
    import mmcv
    from mmcv import Config
    from mmcv.parallel import MMDataParallel
    from mmcv.runner import load_checkpoint
    from mmdet3d.datasets import build_dataset, build_dataloader
    from mmdet3d.models import build_model
    try:
        from mmdet.utils import compat_cfg, setup_multi_processes
    except ImportError:  # pragma: no cover
        from mmdet3d.utils import compat_cfg, setup_multi_processes

    raw_cfg = Config.fromfile(args.config)
    raw_workers = raw_cfg.data.get('val', {}).get(
        'workers_per_gpu', raw_cfg.data.get('workers_per_gpu', 2))
    cfg = compat_cfg(raw_cfg)
    setup_multi_processes(cfg)
    cfg.model.pretrained, cfg.model.train_cfg = None, None
    cfg.data.val.test_mode = True
    dataset = build_dataset(cfg.data.val)
    total = len(dataset)
    # Evenly spaced seeds (identical to probe_history_necessity.py
    # --store-samples) so the two probes describe the same 32 sequences, each
    # optionally extended to a window of `window` consecutive frames. The
    # IndexSubset wrapper keeps the dataset's own history-validity logic, so a
    # stride-63 seed still sees its *original* i-1, i-2, i-3 neighbours.
    window = max(1, args.window)
    step = max(1, total // args.num_samples)
    seeds = list(range(0, total, step))[:args.num_samples]
    keep_original = sorted(set(
        index for seed in seeds
        for index in range(seed, min(seed + window, total))))
    loader_dataset = IndexSubset(dataset, keep_original)
    keep = set(range(len(keep_original)))
    print('[subset] %d/%d val sequences, window=%d, seeds: %s' % (
        len(keep_original), total, window, seeds))

    cfg.model.meta_info = dict(project_name=Path(args.config).stem,
                               figures_path='/tmp/r4det_common_mode_figures')
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    load_checkpoint(model, args.checkpoint, map_location='cpu', strict=True)
    model.CLASSES = dataset.CLASSES
    model.eval()
    parallel = MMDataParallel(model, device_ids=[0])
    parallel.cuda(0).eval()

    fusion = model.temporal_fusion
    if type(fusion).__name__ != 'MotionAlignedRSSMFusion':
        raise ValueError('standard mainline MotionAlignedRSSMFusion expected')
    state_sha = fingerprint(model.state_dict())
    sources = {str(Path(p).resolve()): sha256_file(p) for p in (
        args.config, args.checkpoint, __file__,
        ROOT / 'mmdet3d/models/detectors/R4Det.py',
        ROOT / 'mmdet3d/models/fusion_layers/rssm_fusion.py')}

    records = {}
    book = dict(role=None, offset=0, raw=None)

    orig_forward = fusion.forward
    orig_extract = model.extract_feat
    import inspect
    extract_sig = inspect.signature(orig_extract)

    def extract_wrapped(*args, **kwargs):
        bound = extract_sig.bind(*args, **kwargs)
        bound.apply_defaults()
        book['role'] = 'current' if bound.arguments['feat_or_dict'] == 1 \
            else 'history'
        out = orig_extract(*args, **kwargs)
        book['role'] = None
        return out

    def forward_wrapped(feat, **kwargs):
        out = orig_forward(feat, **kwargs)
        if book['role'] == 'current':
            batch = feat.shape[0]
            for i in range(batch):
                index = book['offset'] + i
                if index not in keep:
                    continue
                records[index] = dict(
                    raw=feat[i].detach().to(torch.float16).cpu(),
                    premask=out[0][i].detach().to(torch.float16).cpu(),
                    h=fusion.h_state[i].detach().to(torch.float16).cpu(),
                    z=fusion.z_state[i].detach().to(torch.float16).cpu(),
                )
        return out

    model.extract_feat = extract_wrapped
    fusion.forward = forward_wrapped
    loader = build_dataloader(
        loader_dataset, samples_per_gpu=args.samples_per_gpu,
        workers_per_gpu=args.workers or raw_workers, dist=False,
        shuffle=False, seed=0)
    started = time.time()
    progress = mmcv.ProgressBar(total)
    batch_offset = 0
    try:
        for data in loader:
            book['offset'] = batch_offset
            with torch.no_grad():
                results = parallel(return_loss=False, rescale=True, **data)
            batch_offset += len(results)
            progress.update(len(results))
    finally:
        del fusion.__dict__['forward']
        del model.__dict__['extract_feat']

    used = sorted(records)
    if len(used) < 4:
        raise SystemExit('need at least 4 kept samples, got %d' % len(used))

    def stack_matched(name):
        return torch.stack([
            records[index][name].float().reshape(-1) for index in used])

    def decompose(name):
        matrix = stack_matched(name).double()
        energy = matrix.pow(2).mean(dim=1)                 # (N,)
        mean_map = matrix.mean(dim=0)
        common = mean_map.pow(2).mean().item()
        specific = (matrix - mean_map).pow(2).mean(dim=1).mean().item()
        total_energy = energy.mean().item()
        cos = torch.nn.functional.cosine_similarity(
            matrix, mean_map[None, :], dim=1)
        return dict(
            n=int(matrix.shape[0]), dim=int(matrix.shape[1]),
            energy_mean=total_energy,
            common_energy=common,
            specific_energy=specific,
            common_frac=common / total_energy if total_energy else None,
            specific_frac=specific / total_energy if total_energy else None,
            mean_cos_to_common=float(cos.mean()),
            min_cos_to_common=float(cos.min()),
            max_cos_to_common=float(cos.max()),
            rms_mean=float(mean_map.pow(2).mean().sqrt()),
            rms_per_sample_mean=float(energy.sqrt().mean()))

    # raw / premask share the fusion's (C, H, W) layout; no axis swap needed.
    residual = (stack_matched('premask').double() -
                stack_matched('raw').double())
    residual_mean = residual.mean(dim=0)
    residual_variance = residual.pow(2).mean()
    decomposition = dict(
        raw=decompose('raw'),
        premask=decompose('premask'),
        residual=dict(
            n=int(residual.shape[0]), dim=int(residual.shape[1]),
            rms=float(residual_variance.sqrt()),
            common_frac=float(residual_mean.pow(2).mean() / residual_variance),
            specific_frac=float(
                (residual - residual_mean).pow(2).mean() / residual_variance),
            mean_cos_to_common=float(torch.nn.functional.cosine_similarity(
                residual, residual_mean[None, :], dim=1).mean()),
        ),
        h=decompose('h'),
        z=decompose('z'),
    )

    payload = dict(
        config=str(Path(args.config).resolve()),
        checkpoint=str(Path(args.checkpoint).resolve()),
        cuda_visible_devices=visible,
        num_samples=len(used),
        kept_indices=[keep_original[i] for i in used],
        kept_indices_note='indices into the full %d-sequence val split' % total,
        window=window,
        state_sha=state_sha, sources=sources,
        seconds=time.time() - started,
        energy_split_note=(
            'common_frac = ||mean_i x_i||^2 / mean_i ||x_i||^2 over the kept '
            'validation samples; residual = premask - raw (fusion residual).'),
        decomposition=decomposition)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w') as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
    for name in ('raw', 'premask', 'residual', 'h', 'z'):
        row = decomposition[name]
        print('{:9s} common_frac={:.4f} specific_frac={:.4f} '
              'rms={:.4f}'.format(
                  name, row['common_frac'], row['specific_frac'],
                  row.get('rms', row.get('rms_per_sample_mean'))))
    print('[json] %s' % out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
