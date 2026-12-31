# LACA + SGCB v1, THREE-GPU mainline protocol — the protocol-control arm.
#
# Purpose (2026-11-12, user-approved): v1 (§207) measured LACA+SGCB on a
# SINGLE GPU (bs2 x GA6); every CBM arm ran on 3 GPUs (bs2 x GA2 x 3). The
# cbmfix window mean (43.81, -2.59 vs v1) is therefore confounded by
# parallelism + init-RNG shift + CBM. This arm removes CBM and keeps
# everything else identical to v1, isolating the PROTOCOL effect:
#   - window ~= 46.40  -> the -2.59 is attributable to the CBM stack
#   - window ~= 44.0   -> v1's window is flattered by the 1-GPU protocol
#     and CBM contributes ~0 on 3 GPUs (then CBM's verdict resets)
# It also fills the ablation ladder gap: LACA+SGCB on the 3-GPU mainline
# protocol has never been measured ("LACA/SGCB 拆分仍缺", §213 memo).
#
# EXACT-CONTROL contract (user 2026-11-12: "检查一下各配置是和单卡完全对照"):
#   base = the v1 run's own config file, unmodified. Relative to v1 this
#   file changes ONLY optimizer_config.cumulative_iters 6 -> 2, because
#   effective batch = bs2 x GA2 x 3 GPUs = 12 = v1's bs2 x GA6 x 1 GPU.
#   Deliberately NOT inherited from the cbm config: no cbm key, no
#   freeze_roi_bbox, no find_unused_parameters override (stays at the
#   base chain's True, exactly what v1 ran), no sample_norecompute
#   (stays False). The zero-semantics speed package is EXCLUDED here so
#   the arm is clean against v1 bit-for-bit in semantics; its ~0.2 s/iter
#   cost is accepted (control purity over speed).
#
# Protocol trap guard: the base laca_sgcb config carries the single-GPU
# GA6 legacy value; inheriting it unchanged on 3 GPUs would make the
# effective batch 36 (protocol deviation vs every 3-GPU arm).
_base_ = './TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb.py'

optimizer_config = dict(cumulative_iters=2)


# ---------------------------------------------------------------------------
# Contract checks (same guards as the cbm config, minus the cbm keys).
# Loading the IMMEDIATE base re-executes the whole base chain and exposes
# the merged run contract.
# ---------------------------------------------------------------------------
def _contract_checks():
    import os

    from mmcv import Config

    base = Config.fromfile(os.path.join(
        os.getcwd(), 'configs', 'r4det',
        'TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb.py'))
    m = base.model
    assert m.pts_bbox_head.type == 'SGCBAnchor3DHead', (
        'this arm must keep the SGCBAnchor3DHead head type (SGCB on)')
    assert 'cbm' not in m.pts_bbox_head, (
        'the base chain grew its own cbm key; re-audit this contract block')
    # (this file defines no top-level model dict — no model overrides — so
    # the merged model equals the base model; the cbm check above covers it)
    sgcb = m.pts_bbox_head.get('sgcb', {})
    assert not sgcb.get('sample_norecompute', False), (
        'v1 ran WITHOUT sample_norecompute; the control arm must too')
    assert m.get('rssm_bptt_steps', None) == 0, (
        'v1 protocol is N3 / BPTT0; got '
        f'{m.get("rssm_bptt_steps")}')
    assert m.seq_len == 3, f'v1 protocol is N3; got seq_len={m.seq_len}'
    assert m.temporal_fusion.get('publish_aligned_states', False) is True, (
        'v1 ran publish_aligned_states=True')
    assert base.data.samples_per_gpu == 2, (
        f'protocol bs2; got samples_per_gpu={base.data.samples_per_gpu}')
    assert base.optimizer_config.get('cumulative_iters', None) == 6, (
        'expected the GA6 legacy in the base (the single-GPU accounting '
        'this file overrides); base chain changed, re-audit')
    assert optimizer_config['cumulative_iters'] == 2, (
        'three-GPU protocol: cumulative_iters must be 2 (bs2 x GA2 x 3 '
        '= 12 = v1 effective batch)')
    # the base chain's find_unused_parameters, exactly as v1 ran it
    assert base.get('find_unused_parameters', None) is True, (
        'v1 ran find_unused_parameters=True (inherited from '
        'rssm_bptt0.py:49); base chain changed, re-audit')


_contract_checks()
