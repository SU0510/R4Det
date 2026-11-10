# LACA + SGCB + CBM run: candidate-level probabilistic belief memory.
#
# Base: TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb.py (SGCB v1).
#
# Unique variable of this run (prereg draft
# docs/cbm_prereg_20261109_DRAFT.md; variable boundary vs the SGCB-v1 stack:
# CBM is the SINGLE variable):
#   CBM (CandidateBeliefMemory, me_rssm/cbm): one detached belief card per
#   top-K decoded candidate (position / velocity / uncertainty / pooled ctx
#   feature), predict -> correct across the frames of one sample, consumed
#   by the SGCB refiner trunk as zero-initialised detached context columns.
#   The ctx projection layers are zero-initialised, so the CBM-enabled head
#   is bit-identical to the SGCB-v1 head at init (T9) and the in-run
#   self-separation instrument is the cbm-off eval (set_cbm_active(False)).
#
# Mechanism constants (frozen in the prereg; module defaults restated):
#   K=256 slots, score tau=0.3, match gate 1.5 m, sigma_obs=0.3 m,
#   sigma growth 0.1/frame, shrink 0.8 (floor 0.15), vel EMA 0.7/0.3,
#   conf +0.2 / x0.95 / death <0.3, newborn 0.5, age cap 5.
#   probe_frames='last': the history-frame memory probe runs only on frame
#   N-2 (one no_grad head-conv pass per iter; the detection head itself
#   only runs on the scoring frame, so without the probe the memory would
#   be empty at consumption time). 'all' would probe every history frame.
#
# Protocol (frozen, three-GPU mainline): bs2 x GA2 x 3 GPUs = effective
# batch 12, 18e cosine, seed0. cumulative_iters is EXPLICITLY overridden to
# 2 here: the base laca_sgcb config carries the single-GPU GA6 legacy value
# (its header documents bs2 x GA6 single-GPU accounting), and inheriting it
# unchanged would make the effective batch 36 (protocol deviation vs
# mask_v2 / bufpred / canvas).
custom_imports = dict(
    imports=['mmdet3d', 'mmdet3d.kl_hook', 'me_rssm.sgcb', 'me_rssm.cbm'])
_base_ = './TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb.py'

# 2026-11-10 speed package: freeze the 2D ROI bbox head (8 params,
# grad-dead by 50-iter audit + structural isolation; zero semantics) +
# find_unused_parameters=False (top-level key). Saves the ~0.3-0.7 s/iter
# graph traversal tax. mask_head stays trainable (it IS alive — 25/50).
find_unused_parameters = False

model = dict(
    freeze_roi_bbox=True,
    pts_bbox_head=dict(
        sgcb=dict(
            # chunk-split speedup (2026-11-09): run the no-grad keypoint
            # sampling once outside the checkpoint and checkpoint only the
            # MLP — kills the gradient-free recompute in backward
            # (est. -0.15..-0.3 s/iter). Bit-exactness: T11
            # (me_rssm/sgcb/test_chunk_split.py), forward + all gradients
            # equal to the fused path. Default False keeps every frozen
            # prereg's behaviour untouched; this run opts in.
            sample_norecompute=True,
        ),
        cbm=dict(
            k_slots=256,
            emb_dim=128,
            # frozen mechanism constants (defaults restated for the record)
            score_tau=0.3,
            match_dist=1.5,
            sigma_obs=0.3,
            # history-frame probe schedule: 'last' (N-2 only) | 'all'
            probe_frames='last',
        ),
    ),
)

# Three-GPU protocol override (see header note): effective batch 12.
optimizer_config = dict(cumulative_iters=2)


# ---------------------------------------------------------------------------
# Contract checks (prereg hard gate; historical-drift guards). Loading the
# IMMEDIATE base (not this file -- a self-load would recurse through _base_)
# re-executes the whole base chain and exposes the merged run contract.
# ---------------------------------------------------------------------------
def _contract_checks():
    import os

    from mmcv import Config

    base = Config.fromfile(os.path.join(
        os.getcwd(), 'configs', 'r4det',
        'TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb.py'))
    m = base.model
    assert m.pts_bbox_head.type == 'SGCBAnchor3DHead', (
        'CBM run must keep the SGCBAnchor3DHead head type')
    assert 'sgcb' in m.pts_bbox_head, (
        'CBM run needs the sgcb (v1) key on pts_bbox_head')
    assert 'cbm' not in m.pts_bbox_head, (
        'the base chain grew its own cbm key; re-audit this contract block')
    assert 'cbm' in model['pts_bbox_head'], (
        'CBM run needs the cbm key on pts_bbox_head')
    assert m.get('rssm_bptt_steps', None) == 0, (
        'CBM prereg protocol is N3 / BPTT0; base chain must declare '
        f'rssm_bptt_steps=0 explicitly, got {m.get("rssm_bptt_steps")}')
    assert m.seq_len == 3, (
        f'CBM prereg protocol is N3; got seq_len={m.seq_len}')
    assert m.temporal_fusion.get('publish_aligned_states', False) is True, (
        'cbm=True requires publish_aligned_states=True (the memory pools '
        'the published aligned h/z states)')
    assert base.data.samples_per_gpu == 2, (
        f'three-GPU protocol bs2; got samples_per_gpu='
        f'{base.data.samples_per_gpu}')
    assert optimizer_config['cumulative_iters'] == 2, (
        'three-GPU protocol: cumulative_iters must be 2 (bs2 x GA2 x 3 '
        '= 12); inheriting the single-GPU GA6 from laca_sgcb would give '
        'effective batch 36')


_contract_checks()
