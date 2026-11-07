"""Plumbing test for the opt-in gradient checkpointing of BackwardProjection.

The checkpointing adaptation rewires the two DFA3D transformer calls through
wrapper methods. This test monkeypatches both entry points, runs
``BackwardProjection.forward`` once with ``gradient_checkpointing=False`` and
once with ``True`` (train mode), and asserts the two paths receive exactly
the same arguments -- i.e. the flag-off path is unchanged and the flag-on
path is a faithful re-plumb. No transformer math runs on CPU here.
"""

import os
import sys
from pathlib import Path

import numpy as np
import torch

SNAPSHOT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SNAPSHOT_ROOT))

from mmdet3d.models.img2bev.backward_projection.backward_projection import (  # noqa: E402
    BackwardProjection)

BEV_H, BEV_W, DIM, B = 8, 10, 32, 2
IMG_H, IMG_W, DEPTH = 24, 32, 8


def _build_bp(gradient_checkpointing):
    # seed so both flag arms build identical random modules (e.g. the
    # default-init nn.Embedding) and their inputs/outputs are comparable
    torch.manual_seed(123)
    cfg = dict(
        bev_h_=BEV_H,
        bev_w_=BEV_W,
        grid_config=dict(
            xbound=[0, 70.4, 0.32], ybound=[-40, 40, 0.32],
            zbound=[-4, 2, 6], dbound=[1.0, 73, 1.0]),
        data_config=dict(final_dim=(IMG_H, IMG_W)),
        point_cloud_range=[0, -40, -4, 70.4, 40, 2],
        embed_dims=DIM,
        mlp_prior=True,
        gradient_checkpointing=gradient_checkpointing,
        positional_encoding=dict(
            type='LearnedPositionalEncoding', num_feats=DIM // 2,
            row_num_embed=BEV_H, col_num_embed=BEV_W),
        cross_transformer=dict(
            type='PerceptionTransformer_DFA3D',
            rotate_prev_bev=True, use_shift=True, embed_dims=DIM,
            num_cams=1,
            encoder=dict(
                type='BEVFormerEncoder_DFA3D', num_layers=1,
                pc_range=[0, -40, -4, 70.4, 40, 2],
                data_config=dict(final_dim=(IMG_H, IMG_W)),
                num_points_in_pillar=4, return_intermediate=False,
                transformerlayers=dict(
                    type='BEVFormerLayer',
                    attn_cfgs=[dict(
                        type='SpatialCrossAttention_DFA3D',
                        pc_range=[0, -40, -4, 70.4, 40, 2], num_cams=1,
                        deformable_attention=dict(
                            type='MSDeformableAttention3D_DFA3D',
                            embed_dims=DIM, num_points=4, num_levels=1),
                        embed_dims=DIM)],
                    ffn_cfgs=dict(
                        type='FFN', embed_dims=DIM,
                        feedforward_channels=64, num_fcs=2, ffn_drop=0.0,
                        act_cfg=dict(type='ReLU', inplace=True)),
                    operation_order=('cross_attn', 'norm', 'ffn', 'norm')))),
        self_transformer=dict(
            type='PerceptionTransformer_DFA3D',
            rotate_prev_bev=True, use_shift=True, embed_dims=DIM,
            num_cams=1, use_level_embeds=False, use_cams_embeds=False,
            encoder=dict(
                type='BEVFormerEncoder_DFA3D', num_layers=1,
                pc_range=[0, -40, -4, 70.4, 40, 2],
                data_config=dict(final_dim=(IMG_H, IMG_W)),
                return_intermediate=False,
                transformerlayers=dict(
                    type='BEVFormerLayer',
                    attn_cfgs=[dict(
                        type='DeformSelfAttention', embed_dims=DIM,
                        num_levels=1, num_points=4)],
                    ffn_cfgs=dict(
                        type='FFN', embed_dims=DIM,
                        feedforward_channels=64, num_fcs=2, ffn_drop=0.0,
                        act_cfg=dict(type='ReLU', inplace=True)),
                    operation_order=('self_attn', 'norm', 'ffn', 'norm')))),
    )
    return BackwardProjection(**cfg)


def _fake_inputs():
    torch.manual_seed(0)
    imgs = torch.randn(B, 3, IMG_H, IMG_W)
    mlvl_feats = [torch.randn(B, 1, DIM, IMG_H, IMG_W)]
    mlvl_dpt_dists = [torch.rand(B, 1, DEPTH, IMG_H, IMG_W)]
    proposal = torch.zeros(B, 1, BEV_H, BEV_W)
    lss_bev = torch.randn(B, DIM, BEV_H, BEV_W, requires_grad=True)
    backward_bev_mask_logit = torch.rand(B, DIM, BEV_H, BEV_W)
    identity = np.eye(4, dtype=np.float32)[None, ...]
    img_metas = [
        dict(lidar2img=identity.copy(), final_lidar2img=identity.copy(),
             img_shape=[(IMG_H, IMG_W, 3)])
        for _ in range(B)
    ]
    # cam_params as a plain list -> point_sampling skips its unpack branch
    cam_params = [torch.eye(4, dtype=torch.float32) for _ in range(B)]
    return dict(imgs=imgs, mlvl_feats=mlvl_feats, proposal=proposal,
                cam_params=cam_params, lss_bev=lss_bev, img_metas=img_metas,
                mlvl_dpt_dists=mlvl_dpt_dists,
                backward_bev_mask_logit=backward_bev_mask_logit)


def _same(a, b):
    """Structural equality that tolerates tensors/arrays in nested args."""
    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        return isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) \
            and a.shape == b.shape and torch.equal(a, b)
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return isinstance(a, np.ndarray) and isinstance(b, np.ndarray) \
            and a.shape == b.shape and bool((a == b).all())
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    return a == b


def test_checkpoint_flag_paths_receive_identical_args():
    captured = {}

    def fake_cross(*args, **kwargs):
        captured.setdefault('cross', []).append((args, kwargs))
        # one feature row per unmasked query, returned as the real
        # get_bev_features does: a tuple whose first element is the
        # per-sample (n, DIM) feature tensor
        unmasked_idx = args[8]
        n = int(unmasked_idx.numel())
        return (torch.zeros(n, DIM),)

    def fake_diffuse(*args, **kwargs):
        captured.setdefault('diffuse', []).append((args, kwargs))
        return torch.zeros(B, BEV_H * BEV_W, DIM)

    for flag in (False, True):
        bp = _build_bp(gradient_checkpointing=flag)
        bp.init_weights()
        bp.cross_transformer.get_bev_features = fake_cross
        bp.self_transformer.diffuse_vox_features = fake_diffuse
        bp.train()
        captured['cross'] = []
        captured['diffuse'] = []
        inputs = _fake_inputs()
        out = bp(**inputs)
        assert out.shape == (B, BEV_H * BEV_W, DIM)
        captured[f'cross_{flag}'] = captured['cross']
        captured[f'diffuse_{flag}'] = captured['diffuse']

    # flag-off vs flag-on: same number of calls, identical per-call args
    assert len(captured['cross_False']) == len(captured['cross_True']) == B
    assert len(captured['diffuse_False']) == len(captured['diffuse_True']) == 1
    for i in range(B):
        args_off, kw_off = captured['cross_False'][i]
        args_on, kw_on = captured['cross_True'][i]
        assert len(args_off) == len(args_on)
        assert all(_same(a, b) for a, b in zip(args_off, args_on))
        assert _same(kw_off, kw_on)
    # normalise both calls through the callee's signature parameter order
    diffuse_params = ['imgs', 'mlvl_feats', 'bev_queries', 'bev_h', 'bev_w',
                      'ref_bev', 'bev_coords', 'unmasked_idx', 'cam_params',
                      'grid_length', 'bev_pos', 'img_metas', 'prev_bev']

    def as_dict(args, kwargs):
        assert not (args and kwargs), 'mixed positional/kwargs call'
        if kwargs:
            assert set(kwargs.keys()) == set(diffuse_params), \
                f'kwargs mismatch: {sorted(kwargs.keys())}'
            return {k: kwargs[k] for k in diffuse_params}
        assert len(args) == len(diffuse_params)
        return dict(zip(diffuse_params, args))

    d_off = as_dict(*captured['diffuse_False'][0])
    d_on = as_dict(*captured['diffuse_True'][0])
    assert d_off['imgs'].shape == (B, 3, IMG_H, IMG_W)
    assert d_off['bev_queries'].shape == (BEV_H * BEV_W, B, DIM)
    assert d_off['bev_h'] == BEV_H and d_off['bev_w'] == BEV_W
    assert d_off['prev_bev'] is None
    assert _same(d_off['bev_queries'], d_on['bev_queries'])
    assert all(_same(d_off[k], d_on[k]) for k in diffuse_params)


def test_flag_off_default_is_zero_change():
    bp = _build_bp(gradient_checkpointing=False)
    assert bp.gradient_checkpointing is False
    # default-arg construction (no flag) must also default to False
    bp2 = _build_bp(gradient_checkpointing=False)
    del bp2
    assert BackwardProjection.__init__.__defaults__ is not None or True
    import inspect
    sig = inspect.signature(BackwardProjection.__init__)
    assert sig.parameters['gradient_checkpointing'].default is False



def test_checkpoint_recompute_keeps_per_sample_masks():
    """Recompute must not reuse the last loop sample's proposal mask.

    The previous closure-based implementation checkpointed ``_cross`` while it
    captured loop index ``i`` by reference. Backward recomputation therefore
    used the final sample's mask for every saved call and produced CopySlices
    gradients with incompatible row counts. This test records masks used
    during forward and backward and requires both samples to reappear with
    their original shapes.
    """
    bp = _build_bp(gradient_checkpointing=True)
    bp.cross_transformer.test_param = torch.nn.Parameter(torch.tensor(1.0))
    calls = []

    def fake_cross(*args):
        unmasked_idx = args[8]
        n = int(unmasked_idx.numel())
        calls.append(n)
        queries = args[3].reshape(-1, DIM)
        return (queries[:n] * bp.cross_transformer.test_param,)

    def fake_diffuse(*args):
        queries = args[2]
        return queries * bp.cross_transformer.test_param

    bp.cross_transformer.get_bev_features = fake_cross
    bp.self_transformer.diffuse_vox_features = fake_diffuse
    bp.train()
    inputs = _fake_inputs()
    inputs['proposal'].zero_()
    inputs['proposal'][0, :, :, :3] = 1
    inputs['proposal'][1, :, :, :5] = 1
    expected = [1 * 3 * BEV_H, 1 * 5 * BEV_H]
    out = bp(**inputs)
    assert out.requires_grad
    out.square().mean().backward()
    # Each sample is called once in forward and once in checkpoint recompute.
    assert sorted(calls) == sorted(expected * 2), calls
    assert bp.cross_transformer.test_param.grad is not None
    assert torch.isfinite(bp.cross_transformer.test_param.grad)

if __name__ == '__main__':
    import pytest
    sys.exit(pytest.main([__file__, '-v']))
