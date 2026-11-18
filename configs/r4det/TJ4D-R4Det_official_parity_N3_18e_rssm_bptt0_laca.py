# LACA-only single-variable arm: the v1 stack (laca_sgcb) with SGCB removed.
#
# Purpose (2026-11-16, user-approved): §207.4's attribution declaration
# requires the LACA-only / SGCB-only single-variable arms. The SGCB-only
# 3-GPU point is §215 (3card); this file completes the other half:
# baseline + LACA ON, WITHOUT the SGCB head and WITHOUT its plumbing.
#
# Exact construction ("SGCB v1 那一版去掉 SGCB", protocol-identical to v1):
# base = TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0.py, then the LACA
# block of TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb.py
# VERBATIM (use_backward_projection=True, official 9418d1 backward_ablation,
# full BackwardProjection with gradient_checkpointing=True -- required to
# fit bs2 in 24 GB; RNG-preserving, bit-identical values, speed only).
# REMOVED relative to v1 (both are SGCB plumbing, zero output effect):
#   - pts_bbox_head type SGCBAnchor3DHead + sgcb dict  -> base Anchor3DHead
#   - temporal_fusion.publish_aligned_states=True      -> not set
#   - custom_imports 'me_rssm.sgcb'
# KEPT identical to v1: single-GPU protocol bs2 x GA6 = effective batch 12,
# workers_per_gpu=4, 18e cosine horizon (LR untouched), seed0, N3/BPTT0.
custom_imports = dict(imports=['mmdet3d', 'mmdet3d.kl_hook'])
_base_ = './TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0.py'

import os


def _official_config():
    from mmcv import Config
    return Config.fromfile(os.path.join(
        os.getcwd(), 'configs', 'r4det',
        'TJ4D-R4Det_det3d_2x4_12e_official_9418d1.py'))


_official = _official_config()

# Guard against hand-copy drift (same assertion as the v1 config).
assert _official.model.get('backward_projection', None) is not None, (
    'official 9418d1 config must define model.backward_projection')
assert _official.model.backward_projection['type'] == 'BackwardProjection', (
    'official backward_projection type changed; re-check the LACA arm')

# Activation checkpointing around the two DFA3D transformer stacks: bit-
# identical (RNG-preserving recompute), speed only -- required for bs2 on
# a 23.5 GB card (see the v1 config's memory note).
_backward_projection = dict(_official.model.backward_projection)
_backward_projection['gradient_checkpointing'] = True

model = dict(
    use_backward_projection=True,
    backward_ablation=dict(pv_logits=True, depth_prob=True, cross=3, self=2),
    backward_projection=_backward_projection,
)

data = dict(
    samples_per_gpu=2,
    workers_per_gpu=4,
)

# Single-GPU gradient accumulation: 2 x 6 = 12, matching the three-GPU
# bs2 x GA2 x 3 mainline effective batch AND the v1 protocol exactly.
# 2026-11-18: interval 1 + save-before-val (see gpu1sgcb.py note).
checkpoint_config = dict(interval=1)
optimizer_config = dict(cumulative_iters=6)

del _official
del _official_config


# ---------------------------------------------------------------------------
# Contract checks (prereg guards; loading the IMMEDIATE base re-executes the
# whole base chain and exposes the merged run contract).
# ---------------------------------------------------------------------------
def _contract_checks():
    from mmcv import Config

    base = Config.fromfile(os.path.join(
        os.getcwd(), 'configs', 'r4det',
        'TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0.py'))
    m = base.model
    assert m.pts_bbox_head.type == 'Anchor3DHead', (
        'LACA-only arm must keep the plain Anchor3DHead (no SGCB)')
    assert not m.get('use_backward_projection', False), (
        'base chain must NOT enable LACA; the LACA-on variable lives only '
        'in this file')
    assert m.get('rssm_bptt_steps', None) == 0, (
        f'v1 protocol is N3 / BPTT0; got {m.get("rssm_bptt_steps")}')
    assert m.seq_len == 3, f'v1 protocol is N3; got seq_len={m.seq_len}'
    assert base.data.samples_per_gpu == 2, (
        f'protocol bs2; got samples_per_gpu={base.data.samples_per_gpu}')
    # GA6 originates in THIS file (the v1 laca_sgcb config set it the same
    # way; the base carries no cumulative_iters override) -- the final
    # assert below pins the effective value.
    assert base.get('find_unused_parameters', None) is True, (
        'v1 ran find_unused_parameters=True (inherited from '
        'rssm_bptt0.py:49); base chain changed, re-audit')
    tf = m.get('temporal_fusion', {})
    assert not tf.get('publish_aligned_states', False), (
        'base chain enabled publish_aligned_states; that is SGCB plumbing '
        'and must be absent in the LACA-only arm')
    assert optimizer_config['cumulative_iters'] == 6, (
        'single-GPU protocol identical to v1: bs2 x GA6 = 12')


_contract_checks()
