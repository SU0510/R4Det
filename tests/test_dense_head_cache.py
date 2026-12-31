"""Contracts for persistent cached-head training and fresh C0/G initialisation."""
from pathlib import Path
import json
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import training_old_version
training_old_version.use_old_version()

from tools import dense_head_cache as cache


@pytest.mark.parametrize('bits, dtype', [(8, np.uint8), (16, np.uint16)])
def test_bev_cache_replay_is_bounded_and_shape_safe(bits, dtype):
    torch.manual_seed(3)
    bev = torch.randn(cache.BEV_SHAPE).half().float()
    q, scale, minimum, metrics = cache.quantize_bev(bev, bits=bits)
    replay = cache.dequantize_bev(q, scale, minimum)
    assert q.dtype == dtype
    assert replay.shape == bev.shape
    assert metrics['bits'] == bits
    assert metrics['max_abs_error'] <= metrics['max_half_step'] + 1e-6
    assert metrics['rmse'] <= metrics['max_abs_error']
    with pytest.raises(ValueError):
        cache.quantize_bev(torch.zeros(2, 3, 4), bits=bits)
    with pytest.raises(ValueError):
        cache.quantize_bev(bev, bits=12)


def test_robust_sparse_bev_cache_preserves_outliers_and_bounds_inliers():
    torch.manual_seed(11)
    bev = torch.randn(cache.BEV_SHAPE).half().float()
    bev[0, 0, 0] = 100.0
    bev[1, 10, 10] = -100.0
    (q, scale, lower, outlier_index, outlier_value,
     metrics) = cache.quantize_bev_robust_sparse(bev)
    replay = cache.dequantize_bev_robust_sparse(
        q, scale, lower, outlier_index, outlier_value)
    assert q.dtype == np.uint8
    assert outlier_index.dtype == np.int32
    assert outlier_value.dtype == np.float32
    assert metrics['outlier_count'] == len(outlier_index)
    assert metrics['max_abs_error'] <= metrics['max_half_step'] + 1e-6
    assert replay[0, 0, 0] == pytest.approx(100.0)
    assert replay[1, 10, 10] == pytest.approx(-100.0)
    with pytest.raises(ValueError, match='duplicates'):
        cache.dequantize_bev_robust_sparse(
            q, scale, lower, np.array([0, 0], dtype=np.int32),
            np.array([1.0, 2.0], dtype=np.float32))


def _minimal_manifest(tmp_path, full, indices, files):
    return dict(
        source_checkpoint_sha256='a', source_config_sha256='b',
        source_parameter_sha256='c', dataset_ann_sha256='d',
        quantization=dict(
            scheme=cache.QUANT_SCHEME, stored_dtype='uint8'),
        classes=['Car'], count=len(files), dataset_count=3,
        full_dataset=full, indices=indices, split='train', files=files,
        legacy_box3d=True, source_git_dirty=False,
        dataflow_base_commit=cache.DATAFLOW_BASE_COMMIT)


def test_dataflow_provenance_rejects_changed_repair_file():
    manifest = dict(
        dataflow_base_commit=cache.DATAFLOW_BASE_COMMIT,
        dataflow_file_sha256=cache.dataflow_file_hashes())
    cache.verify_dataflow_manifest(manifest)
    changed = next(iter(manifest['dataflow_file_sha256']))
    manifest['dataflow_file_sha256'][changed] = '0' * 64
    with pytest.raises(RuntimeError, match='changed since export'):
        cache.verify_dataflow_manifest(manifest)


def test_only_validated_legacy_source_loss_constants_are_consumed():
    from tools.export_dense_head_cache import (
        LEGACY_SOURCE_LOSS_CONSTANTS, validate_legacy_source_loss_constants)

    state = {
        key: torch.tensor([value])
        for key, value in LEGACY_SOURCE_LOSS_CONSTANTS.items()
    }
    validate_legacy_source_loss_constants(state)
    assert state == {}

    bad = {
        key: torch.tensor([value])
        for key, value in LEGACY_SOURCE_LOSS_CONSTANTS.items()
    }
    first = next(iter(bad))
    bad[first] = torch.tensor([1.0])
    with pytest.raises(RuntimeError, match='constant changed'):
        validate_legacy_source_loss_constants(bad)


def test_partial_cache_cannot_enter_formal_training(tmp_path):
    manifest = _minimal_manifest(tmp_path, False, [0], [dict(index=0)])
    (tmp_path / 'manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(RuntimeError, match='pilot cache'):
        cache.CachedHeadDataset(tmp_path)
    dataset = cache.CachedHeadDataset(tmp_path, allow_partial=True)
    assert len(dataset) == 1


def test_formal_cache_rejects_dirty_export_tree(tmp_path):
    manifest = _minimal_manifest(tmp_path, True, [0, 1, 2], [
        dict(index=0), dict(index=1), dict(index=2)])
    manifest['source_git_dirty'] = True
    (tmp_path / 'manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(RuntimeError, match='clean git tree'):
        cache.CachedHeadDataset(tmp_path)


def test_full_cache_requires_exact_ordered_coverage(tmp_path):
    manifest = _minimal_manifest(tmp_path, True, [0, 2], [
        dict(index=0), dict(index=2)])
    (tmp_path / 'manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(RuntimeError, match='full train set'):
        cache.CachedHeadDataset(tmp_path)


def test_cached_record_dequantises_without_pickle(tmp_path):
    torch.manual_seed(7)
    bev = torch.randn(cache.BEV_SHAPE).half().float()
    q, scale, minimum, _ = cache.quantize_bev(bev)
    gt_boxes = torch.tensor([[1.0, 2.0, 0.0, 2.0, 4.0, 1.5, 0.2]])
    np.savez_compressed(
        tmp_path / '000000.npz', bev_q=q, bev_scale=scale,
        bev_minimum=minimum, gt_boxes=gt_boxes.numpy(),
        gt_labels=np.array([2]), index=np.array(0), sample_id=np.array(9))
    entry = dict(index=0, sample_id=9, path='000000.npz', sha256='unused')
    manifest = _minimal_manifest(tmp_path, False, [0], [entry])
    (tmp_path / 'manifest.json').write_text(json.dumps(manifest))
    sample = cache.CachedHeadDataset(
        tmp_path, allow_partial=True)[0]
    assert sample['bev'].shape == cache.BEV_SHAPE
    assert sample['gt_labels'].tolist() == [2]
    assert sample['sample_id'] == 9


def test_cached_record_dequantises_robust_sparse_without_pickle(tmp_path):
    torch.manual_seed(13)
    bev = torch.randn(cache.BEV_SHAPE).half().float()
    bev[0, 0, 0] = 50.0
    q, scale, lower, oi, ov, _ = cache.quantize_bev_robust_sparse(bev)
    gt_boxes = torch.tensor([[1.0, 2.0, 0.0, 2.0, 4.0, 1.5, 0.2]])
    np.savez_compressed(
        tmp_path / '000000.npz', bev_q=q, bev_scale=scale, bev_lower=lower,
        bev_outlier_index=oi, bev_outlier_value=ov,
        gt_boxes=gt_boxes.numpy(), gt_labels=np.array([2]),
        index=np.array(0), sample_id=np.array(9))
    entry = dict(index=0, sample_id=9, path='000000.npz', sha256='unused')
    manifest = _minimal_manifest(tmp_path, False, [0], [entry])
    manifest['quantization'] = dict(
        scheme=cache.QUANT_SCHEME_ROBUST_SPARSE, stored_dtype='uint8',
        outlier_dtype='float32', outlier_index_dtype='int32')
    (tmp_path / 'manifest.json').write_text(json.dumps(manifest))
    sample = cache.CachedHeadDataset(tmp_path, allow_partial=True)[0]
    assert sample['bev'][0, 0, 0] == pytest.approx(50.0)
    assert sample['gt_labels'].tolist() == [2]


def test_c0_and_g_fresh_heads_have_identical_initial_parameters():
    from mmcv import Config
    from mmdet3d.models.builder import build_head

    configs = [
        ROOT / 'configs/r4det/TJ4D-R4Det_dense_head_c0_control_20261020.py',
        ROOT / 'configs/r4det/TJ4D-R4Det_dense_head_g_legacy_geomfix_20261021.py',
    ]
    heads = []
    for path in configs:
        cfg = Config.fromfile(str(path))
        spec = dict(cfg.model.pts_bbox_head)
        spec['train_cfg'] = cfg.model.train_cfg.pts
        spec['test_cfg'] = cfg.model.test_cfg.pts
        head = build_head(spec)
        cache.set_deterministic_seed(19)
        head.init_weights()
        heads.append(head)
    assert cache.head_state_digest(heads[0]) == cache.head_state_digest(heads[1])


def test_loss_parser_sums_levels_but_excludes_diagnostics():
    objective = torch.tensor(2.0, requires_grad=True)
    losses = dict(
        loss_cls=[torch.tensor(1.0, requires_grad=True)],
        loss_bbox=[torch.tensor(2.0, requires_grad=True)],
        loss_dir=[None, torch.tensor(3.0, requires_grad=True)],
        stat_kl_mean=torch.tensor(99.0))
    total, logs = cache.sum_detection_losses(losses)
    assert total.item() == pytest.approx(6.0)
    assert logs['stat_kl_mean'] == pytest.approx(99.0)
    total.backward()
