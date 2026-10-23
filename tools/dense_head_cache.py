"""Shared contracts for cached, re-initialised dense-head experiments.

The cache stores the frozen producer's current-frame detection feature, the
post-pipeline current-frame GT, and provenance.  It does not store or reuse
old head weights.  BEV values use per-channel affine uint8 quantisation; the
exact scale/minimum tensors are stored with every frame and dequantisation is
explicit and reversible up to the recorded error.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time

import numpy as np
import torch
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[1]
BEV_SHAPE = (256, 248, 216)
QUANT_SCHEME = 'per-channel-affine-uint8-v1'
QUANT_SCHEME_INT16 = 'per-channel-affine-uint16-v1'
QUANT_SCHEME_ROBUST_SPARSE = 'per-channel-affine-uint8-robust-sparse-v1'
QUANT_SCHEMES = {
    8: QUANT_SCHEME,
    16: QUANT_SCHEME_INT16,
}
QUANT_MODES = {
    'uint8': QUANT_SCHEME,
    'uint16': QUANT_SCHEME_INT16,
    'uint8_sparse': QUANT_SCHEME_ROBUST_SPARSE,
}
ROBUST_LOWER_QUANTILE = 0.001
ROBUST_UPPER_QUANTILE = 0.999
DATAFLOW_BASE_COMMIT = 'a502959a6b1169b0428ec7c4a7e20e139d49bd5c'
REPAIRED_DATAFLOW_FILES = (
    'mmdet3d/core/bbox/assigners/semantic_guided_assigner.py',
    'mmdet3d/datasets/TJ4D_dataset.py',
    'mmdet3d/datasets/kitti_dataset.py',
    'mmdet3d/datasets/pipelines/BEVAug3D.py',
    'mmdet3d/datasets/pipelines/ImageAug3D2.py',
    'mmdet3d/datasets/pipelines/gen2DMask.py',
    'mmdet3d/datasets/pipelines/lidar2depth.py',
    'mmdet3d/datasets/pipelines/loadSegmentation.py',
    'mmdet3d/datasets/pipelines/loading.py',
    'mmdet3d/datasets/pipelines/loading_custom.py',
    'mmdet3d/datasets/pipelines/radar2depth.py',
    'mmdet3d/datasets/vod_dataset.py',
    'mmdet3d/models/dense_heads/anchor3d_head.py',
    'mmdet3d/models/dense_heads/shape_aware_head.py',
    'mmdet3d/models/dense_heads/train_mixins.py',
    'mmdet3d/models/detectors/R4Det.py',
    'mmdet3d/models/fusion_layers/geometry_multiscale_fusion.py',
    'mmdet3d/models/fusion_layers/rssm_fusion.py',
    'mmdet3d/models/img2bev/forward_projection/BEV_FRPN.py',
    'mmdet3d/models/img2bev/forward_projection/GeometryDepth_Net.py',
    'mmdet3d/models/img2bev/forward_projection/ViewTransformerLSS.py',
    'mmdet3d/models/losses/relative_depth_loss.py',
    'mmdet3d/models/necks/MRF3Net.py',
    'mmdet3d/models/roi_heads/mask_heads/fcn_mask_head.py',
)


def utc_now():
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path, block_size=4 * 1024 * 1024):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(block_size), b''):
            digest.update(block)
    return digest.hexdigest()


def git_value(*args):
    return subprocess.check_output(
        ['git', '-C', str(ROOT), *args], text=True).strip()


def dataflow_file_hashes():
    """Hash every source file changed by the audited dataflow repair series."""
    result = {}
    for relative in REPAIRED_DATAFLOW_FILES:
        path = ROOT / relative
        if not path.is_file():
            raise FileNotFoundError(path)
        result[relative] = sha256_file(path)
    return result


def verify_dataflow_manifest(manifest):
    """Fail closed unless this tree is the repaired dataflow used by the cache."""
    if manifest.get('dataflow_base_commit') != DATAFLOW_BASE_COMMIT:
        raise RuntimeError('cache dataflow base is not the audited repair base')
    ancestor = subprocess.run(
        ['git', '-C', str(ROOT), 'merge-base', '--is-ancestor',
         DATAFLOW_BASE_COMMIT, 'HEAD'], check=False)
    if ancestor.returncode != 0:
        raise RuntimeError('audited dataflow repair base is not a HEAD ancestor')
    recorded = manifest.get('dataflow_file_sha256')
    if not isinstance(recorded, dict):
        raise RuntimeError('cache has no per-file dataflow provenance')
    current = dataflow_file_hashes()
    if set(recorded) != set(current):
        raise RuntimeError('cache dataflow file set differs from audited set')
    changed = [
        path for path in sorted(current)
        if recorded.get(path) != current[path]
    ]
    if changed:
        raise RuntimeError(
            'cache dataflow source changed since export: ' + ', '.join(changed))
    return current


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')
    os.replace(temporary, path)


def read_json(path):
    return json.loads(Path(path).read_text())


def set_deterministic_seed(seed):
    random.seed(int(seed))
    np.random.seed(int(seed) % (2 ** 32))
    torch.manual_seed(int(seed))
    torch.cuda.manual_seed_all(int(seed))
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def require_gpu(gpu):
    """Fail closed unless the requested card is the sole physical GPU used."""
    if int(gpu) != 4:
        raise RuntimeError('this experiment is restricted to physical GPU 4')
    text = subprocess.check_output([
        'nvidia-smi', '--id=4',
        '--query-gpu=memory.used,utilization.gpu',
        '--format=csv,noheader,nounits'], text=True).strip()
    memory, utilization = [int(part.strip()) for part in text.split(',')]
    if memory > 1024 or utilization > 5:
        raise RuntimeError(
            f'GPU 4 is occupied ({memory} MiB, {utilization}%); no job started')
    os.environ['CUDA_VISIBLE_DEVICES'] = '4'
    return dict(
        physical_gpu=4, before_memory_mib=memory,
        before_utilization=utilization)


def quantize_bev(bev, bits=8):
    """Quantise one ``[C,H,W]`` BEV tensor without clipping non-constants."""
    if bits not in QUANT_SCHEMES:
        raise ValueError(f'unsupported BEV quantisation bits: {bits}')
    if bev.ndim != 3 or tuple(bev.shape) != BEV_SHAPE:
        raise ValueError(f'BEV shape must be {BEV_SHAPE}, got {tuple(bev.shape)}')
    maximum_code = 2 ** bits - 1
    source = bev.detach().float()
    minimum = source.amin(dim=(1, 2))
    maximum = source.amax(dim=(1, 2))
    scale = (maximum - minimum).clamp_min(1e-12) / maximum_code
    quantized = ((source - minimum[:, None, None]) /
                 scale[:, None, None]).round().clamp(
                     0, maximum_code).to(torch.int32)
    replay = (quantized.float() * scale[:, None, None] +
              minimum[:, None, None])
    error = (replay - source).abs()
    metrics = dict(
        bits=int(bits),
        max_abs_error=float(error.max().item()),
        mean_abs_error=float(error.mean().item()),
        rmse=float(error.square().mean().sqrt().item()),
        max_half_step=float((scale * 0.5).max().item()),
        mean_half_step=float((scale * 0.5).mean().item()))
    numpy_dtype = np.uint8 if bits == 8 else np.uint16
    return (quantized.cpu().numpy().astype(numpy_dtype),
            scale.cpu().float().numpy(),
            minimum.cpu().float().numpy(), metrics)


def dequantize_bev(quantized, scale, minimum):
    if quantized.ndim != 3 or tuple(quantized.shape) != BEV_SHAPE:
        raise ValueError(
            f'cached BEV shape must be {BEV_SHAPE}, got {quantized.shape}')
    if scale.shape != (BEV_SHAPE[0],) or minimum.shape != (BEV_SHAPE[0],):
        raise ValueError('per-channel quantisation metadata shape mismatch')
    q = torch.from_numpy(np.asarray(quantized, dtype=np.float32))
    s = torch.from_numpy(np.asarray(scale)).float()[:, None, None]
    m = torch.from_numpy(np.asarray(minimum)).float()[:, None, None]
    return q * s + m


def quantize_bev_robust_sparse(
        bev, lower_quantile=ROBUST_LOWER_QUANTILE,
        upper_quantile=ROBUST_UPPER_QUANTILE):
    """Per-channel uint8 plus exact float32 values outside robust percentiles."""
    if bev.ndim != 3 or tuple(bev.shape) != BEV_SHAPE:
        raise ValueError(f'BEV shape must be {BEV_SHAPE}, got {tuple(bev.shape)}')
    if not (0.0 <= lower_quantile < upper_quantile <= 1.0):
        raise ValueError('invalid robust quantile interval')
    source = bev.detach().float()
    flat = source.flatten(1)
    lower = torch.quantile(flat, lower_quantile, dim=1)
    upper = torch.quantile(flat, upper_quantile, dim=1)
    scale = (upper - lower).clamp_min(1e-12) / 255.0
    quantized = ((source - lower[:, None, None]) /
                 scale[:, None, None]).round().clamp(
                     0, 255).to(torch.uint8)
    replay = (quantized.float() * scale[:, None, None] +
              lower[:, None, None])
    outlier_mask = (
        (source < lower[:, None, None]) |
        (source > upper[:, None, None])).flatten()
    outlier_index = outlier_mask.nonzero(as_tuple=False).flatten()
    outlier_value = flat.flatten()[outlier_index]
    replay_flat = replay.flatten()
    replay_flat[outlier_index] = outlier_value
    replay = replay_flat.view_as(source)
    error = (replay - source).abs()
    inlier = ~outlier_mask
    metrics = dict(
        bits=8,
        max_abs_error=float(error.max().item()),
        mean_abs_error=float(error.mean().item()),
        rmse=float(error.square().mean().sqrt().item()),
        inlier_max_abs_error=float(error.flatten()[inlier].max().item()),
        outlier_count=int(outlier_index.numel()),
        outlier_fraction=float(outlier_mask.float().mean().item()),
        lower_quantile=float(lower_quantile),
        upper_quantile=float(upper_quantile),
        max_half_step=float((scale * 0.5).max().item()),
        mean_half_step=float((scale * 0.5).mean().item()))
    return (quantized.cpu().numpy(), scale.cpu().float().numpy(),
            lower.cpu().float().numpy(),
            outlier_index.cpu().to(torch.int32).numpy(),
            outlier_value.cpu().float().numpy(), metrics)


def dequantize_bev_robust_sparse(quantized, scale, lower,
                                 outlier_index, outlier_value):
    if quantized.ndim != 3 or tuple(quantized.shape) != BEV_SHAPE:
        raise ValueError(
            f'cached BEV shape must be {BEV_SHAPE}, got {quantized.shape}')
    if scale.shape != (BEV_SHAPE[0],) or lower.shape != (BEV_SHAPE[0],):
        raise ValueError('per-channel quantisation metadata shape mismatch')
    index = np.asarray(outlier_index)
    values = np.asarray(outlier_value)
    if index.ndim != 1 or values.ndim != 1 or index.shape != values.shape:
        raise ValueError('sparse outlier index/value shape mismatch')
    total = int(np.prod(BEV_SHAPE))
    if index.size and (index.min() < 0 or index.max() >= total):
        raise ValueError('sparse outlier index is out of range')
    index_tensor = torch.from_numpy(index.astype(np.int64))
    if index_tensor.numel() != torch.unique(index_tensor).numel():
        raise ValueError('sparse outlier indices contain duplicates')
    replay = (
        torch.from_numpy(np.asarray(quantized, dtype=np.float32)) *
        torch.from_numpy(np.asarray(scale)).float()[:, None, None] +
        torch.from_numpy(np.asarray(lower)).float()[:, None, None])
    if index_tensor.numel():
        replay.flatten().scatter_(
            0, index_tensor,
            torch.from_numpy(values.astype(np.float32)))
    return replay


def head_state_digest(module):
    digest = hashlib.sha256()
    for name, value in module.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def tensor_state_digest(state):
    digest = hashlib.sha256()
    for name in sorted(state):
        value = state[name]
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def sum_detection_losses(losses):
    """Return a scalar total and finite scalar logs.

    ``loss_*`` values may be tensors or per-level lists.  ``stat_*`` keys are
    diagnostics and must never enter the optimiser objective.
    """
    total = None
    logs = {}
    for key, value in losses.items():
        if key.startswith('stat_'):
            if torch.is_tensor(value):
                logs[key] = float(value.detach().cpu())
            continue
        if isinstance(value, (list, tuple)):
            terms = [item for item in value if item is not None]
            if not terms:
                continue
            value = sum(terms)
        if not torch.is_tensor(value):
            continue
        if total is None:
            total = value
        else:
            total = total + value
        logs[key] = float(value.detach().cpu())
    if total is None:
        raise RuntimeError('detection loss dict produced no scalar objective')
    if not torch.isfinite(total):
        raise RuntimeError('detection objective is non-finite')
    return total, logs


class CachedHeadDataset(Dataset):
    """One dequantised frozen-producer feature and post-pipeline GT per item."""

    def __init__(self, cache_dir, verify_hashes=False, allow_partial=False,
                 verify_dataflow=False):
        self.cache_dir = Path(cache_dir)
        self.manifest_path = self.cache_dir / 'manifest.json'
        if not self.manifest_path.exists():
            raise FileNotFoundError(self.manifest_path)
        self.manifest = read_json(self.manifest_path)
        self._validate_manifest(allow_partial=allow_partial)
        if verify_dataflow:
            verify_dataflow_manifest(self.manifest)
        self.entries = sorted(
            self.manifest['files'], key=lambda item: int(item['index']))
        if verify_hashes:
            for entry in self.entries:
                path = self.cache_dir / entry['path']
                if not path.exists():
                    raise FileNotFoundError(path)
                actual = sha256_file(path)
                if actual != entry['sha256']:
                    raise RuntimeError(f'cache file hash changed: {path}')
        self.CLASSES = list(self.manifest['classes'])

    def _validate_manifest(self, allow_partial):
        manifest = self.manifest
        required = (
            'source_checkpoint_sha256', 'source_config_sha256',
            'source_parameter_sha256', 'dataset_ann_sha256',
            'quantization', 'classes', 'files', 'indices', 'count',
            'dataset_count', 'split', 'source_git_dirty')
        missing = [key for key in required if key not in manifest]
        if missing:
            raise RuntimeError(f'cache manifest missing keys: {missing}')
        if manifest['split'] != 'train':
            raise RuntimeError('formal head cache must contain train split only')
        if manifest['quantization'].get('scheme') not in set(
                QUANT_SCHEMES.values()) | {QUANT_SCHEME_ROBUST_SPARSE}:
            raise RuntimeError('unexpected BEV quantisation scheme')
        scheme = manifest['quantization']['scheme']
        expected_dtype = (
            'uint8' if scheme in (
                QUANT_SCHEME, QUANT_SCHEME_ROBUST_SPARSE) else 'uint16')
        if manifest['quantization'].get('stored_dtype') != expected_dtype:
            raise RuntimeError('cache stored dtype does not match quantisation')
        if scheme == QUANT_SCHEME_ROBUST_SPARSE:
            if manifest['quantization'].get('outlier_dtype') != 'float32':
                raise RuntimeError('robust cache has no float32 sparse outliers')
            if manifest['quantization'].get('outlier_index_dtype') != 'int32':
                raise RuntimeError('robust cache has wrong outlier index dtype')
        indices = [int(item) for item in manifest['indices']]
        if indices != sorted(set(indices)):
            raise RuntimeError('cache indices are not unique and ordered')
        if len(indices) != manifest['count']:
            raise RuntimeError('cache index/count mismatch')
        if len(manifest['files']) != manifest['count']:
            raise RuntimeError('cache file/count mismatch')
        if not allow_partial:
            if manifest.get('source_git_dirty') is not False:
                raise RuntimeError(
                    'formal cache must be exported from a clean git tree')
            if manifest.get('full_dataset') is not True:
                raise RuntimeError('pilot cache cannot enter the formal run')
            expected = list(range(int(manifest['dataset_count'])))
            if indices != expected:
                raise RuntimeError('formal cache does not cover the full train set')
        if manifest.get('legacy_box3d') is not True:
            raise RuntimeError('cache was not exported with legacy Box3D')
        if manifest.get('dataflow_base_commit') != DATAFLOW_BASE_COMMIT:
            raise RuntimeError('cache dataflow base is not the audited repair base')

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, item):
        entry = self.entries[item]
        path = self.cache_dir / entry['path']
        scheme = self.manifest['quantization']['scheme']
        with np.load(path, allow_pickle=False) as record:
            if scheme == QUANT_SCHEME_ROBUST_SPARSE:
                bev = dequantize_bev_robust_sparse(
                    record['bev_q'], record['bev_scale'],
                    record['bev_lower'], record['bev_outlier_index'],
                    record['bev_outlier_value'])
            else:
                bev = dequantize_bev(
                    record['bev_q'], record['bev_scale'],
                    record['bev_minimum'])
            gt_boxes = torch.from_numpy(record['gt_boxes']).float()
            gt_labels = torch.from_numpy(record['gt_labels']).long()
            index = int(record['index'])
            sample_id = int(record['sample_id'])
        if index != int(entry['index']) or sample_id != int(entry['sample_id']):
            raise RuntimeError(f'cache record identity mismatch: {path}')
        return dict(
            bev=bev, gt_boxes=gt_boxes, gt_labels=gt_labels,
            index=index, sample_id=sample_id)


def merge_head_checkpoint(source_checkpoint, head_state, output,
                          provenance=None):
    """Replace only the dense head in the immutable producer checkpoint."""
    source = torch.load(source_checkpoint, map_location='cpu')
    if 'state_dict' not in source or 'meta' not in source:
        raise ValueError('source checkpoint must contain state_dict and meta')
    state = {}
    for key, value in source['state_dict'].items():
        key = key[7:] if key.startswith('module.') else key
        if key.startswith('pts_bbox_head.'):
            continue
        state[key] = value
    for key, value in head_state.items():
        state['pts_bbox_head.' + key] = value.detach().cpu()
    payload = dict(
        meta=dict(source.get('meta', {})),
        state_dict=state,
        dense_head_provenance=dict(provenance or {}))
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + '.tmp')
    torch.save(payload, temporary)
    os.replace(temporary, output)
    return dict(
        path=str(output), sha256=sha256_file(output),
        head_parameter_sha256=tensor_state_digest(head_state))
