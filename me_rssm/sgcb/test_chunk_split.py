"""T11: ``sample_norecompute`` chunk-split bit equivalence.

The split moves the no-grad grid_sample pass out of the checkpointed
segment: sampling runs once and its output is kept (~25 MB per
4096-anchor chunk), while the checkpoint covers only the CBM scatter +
trunk/heads MLP. Because the sampling is deterministic, gradient-free
and BN-free, both paths must produce **bit-identical** outputs and
**bit-identical** gradients (parameters, bbox_pred input, and the CBM
cards edge).

Run from the worktree root:

    cd <worktree root>
    PYTHONPATH=$PWD python -m pytest me_rssm/sgcb/test_chunk_split.py -v \
        -p no:hydra_pytest
"""

import sys
from pathlib import Path

import pytest
import torch

SNAPSHOT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SNAPSHOT_ROOT))

import mmdet3d  # noqa: E402,F401
import me_rssm.sgcb  # noqa: E402,F401  (registers SGCBAnchor3DHead)

from me_rssm.cbm.test_cbm import (  # noqa: E402
    B,
    CBM_CFG,
    H,
    W,
    _build_head,
    _make_ctx,
)


def _flag_heads():
    """Two identically-initialised heads: (flag_off, flag_on)."""
    torch.manual_seed(11)
    head_off = _build_head(
        cbm=dict(CBM_CFG),
        sgcb_overrides={'sample_norecompute': False})
    torch.manual_seed(11)
    head_on = _build_head(
        cbm=dict(CBM_CFG),
        sgcb_overrides={'sample_norecompute': True})
    return head_off, head_on


def _run(head, cards, seed):
    """One training-mode refiner forward+backward on fixed inputs."""
    torch.manual_seed(seed)
    c_lvl = head.sgcb_refiner.in_channels_level
    level_feat = torch.randn(B, c_lvl, H, W) * 0.1
    bbox_pred = torch.randn(B, 8 * 7, H, W) * 0.05
    level_feat.requires_grad_(True)
    bbox_pred.requires_grad_(True)
    if cards is not None:
        cards = cards.detach().clone().requires_grad_(True)
    payload = None
    if cards is not None:
        # 5 matched anchors scattered across batch/chunk space
        flat_idx = torch.tensor([0, 37, 500, 1234, B * H * W - 1],
                                dtype=torch.long)
        payload = (flat_idx, cards)
    published, _ = _make_ctx(live=False)
    head.sgcb_ctx = published
    head.train()
    new_bbox_pred = head.sgcb_refiner(head, level_feat, 0, bbox_pred,
                                      cbm=payload)
    new_bbox_pred.sum().backward()
    param_grads = {
        k: (None if p.grad is None else p.grad.detach().clone())
        for k, p in head.sgcb_refiner.named_parameters()
    }
    return dict(
        out=new_bbox_pred.detach().clone(),
        bbox_grad=bbox_pred.grad.detach().clone(),
        cards_grad=(None if cards is None
                    else cards.grad.detach().clone()),
        param_grads=param_grads,
    )


@pytest.mark.parametrize('with_cards', [False, True],
                         ids=['cbm_zeros_branch', 'cbm_live_payload'])
def test_t11_split_bit_equivalence(with_cards):
    card_dim = 133
    head_off, head_on = _flag_heads()
    # identical slot-free memories are fine: the payload is fabricated,
    # the memory itself is not consulted inside the refiner forward.
    cards = (torch.randn(5, card_dim) if with_cards else None)

    out_off = _run(head_off, cards, seed=3)
    out_on = _run(head_on, cards, seed=3)

    for key in ('out', 'bbox_grad'):
        assert torch.equal(out_off[key], out_on[key]), \
            'forward/backward mismatch on %s (max abs diff %.3e)' % (
                key, (out_off[key] - out_on[key]).abs().max().item())
    if with_cards:
        assert torch.equal(out_off['cards_grad'], out_on['cards_grad']), \
            'CBM cards gradient mismatch across the split'
    for k in out_off['param_grads']:
        goff, gon = out_off['param_grads'][k], out_on['param_grads'][k]
        assert (goff is None) == (gon is None), \
            'grad presence mismatch on %s' % k
        if goff is not None:
            assert torch.equal(goff, gon), \
                'param grad mismatch on %s (max abs diff %.3e)' % (
                    k, (goff - gon).abs().max().item())
