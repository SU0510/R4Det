# Single-GPU baseline cell of the 2x2 attribution factorial (2026-11-16).
#
# Factorial: {LACA on/off} x {SGCB on/off} on the single-GPU GA6 protocol.
#   baseline (THIS arm, GPU6) | +LACA (§224, GPU4) | +SGCB (gpu1sgcb, GPU7)
#   | +LACA+SGCB (v1 = §207)
# Config = the baseline chain VERBATIM (identical to what produced the
# three-GPU mask_v2 reference 44.2573 -- the merged dump in its work_dir
# differs only by inlined _base_ plumbing), with ONLY the single-GPU
# protocol overrides: bs2 x GA6 = effective batch 12 (v1 protocol),
# workers 4. No LACA, no SGCB, no speed package.
_base_ = './TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0.py'

data = dict(samples_per_gpu=2, workers_per_gpu=4)
# 2026-11-18: interval 1 + save-before-val (CheckpointHook registers before
# EvalHook) -- the RAM-pressure SIGKILLs at epoch-end val windows then cost
# ZERO epochs (each epoch is already on disk when its val starts).
checkpoint_config = dict(interval=1)
optimizer_config = dict(cumulative_iters=6)


def _contract_checks():
    from mmcv import Config
    base = Config.fromfile('configs/r4det/'
                           'TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0.py')
    m = base.model
    assert m.pts_bbox_head.type == 'Anchor3DHead'
    assert not m.get('use_backward_projection', False), 'LACA must stay off'
    assert not m.temporal_fusion.get('publish_aligned_states', False)
    assert base.data.samples_per_gpu == 2
    assert optimizer_config['cumulative_iters'] == 6


_contract_checks()
