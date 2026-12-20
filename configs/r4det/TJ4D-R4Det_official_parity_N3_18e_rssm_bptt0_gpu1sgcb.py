# Single-GPU SGCB-only cell of the 2x2 attribution factorial (2026-11-16).
#
# baseline + SGCB head, WITHOUT LACA. Together with the baseline cell
# (gpu1base, GPU6), the LACA-only cell (§224, GPU4) and v1 = LACA+SGCB
# (§207), this completes the {LACA}x{SGCB} factorial on the single-GPU
# GA6 protocol and splits v1's +2.14 into module shares.
# SGCB block copied VERBATIM from the v1 config (laca_sgcb); the LACA
# block (use_backward_projection / backward_ablation /
# backward_projection) is deliberately ABSENT -- base default off.
# 2026-11-18 NaN incident: me_rssm.nan_guard registers
# NaNGuardCumulativeOptimizerHook (infrastructure patch, disclosed).
# It only acts on non-finite loss/grad steps (skip + structured log); on
# every finite step it is bit-identical to GradientCumulativeOptimizerHook
# and is a no-op for any config that does not explicitly select it by type.
custom_imports = dict(imports=['mmdet3d', 'mmdet3d.kl_hook', 'me_rssm.sgcb',
                               'me_rssm.nan_guard'])
_base_ = './TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0.py'

model = dict(
    temporal_fusion=dict(publish_aligned_states=True),
    pts_bbox_head=dict(
        type='SGCBAnchor3DHead',
        sgcb=dict(
            keypoints='center_4corners_4mids',
            hidden_dims=256,
            max_delta_trans=2.0,
            max_delta_size=1.0,
            max_delta_yaw=0.5,
            loss_nll_weight=0.05,
            loss_gate_weight=0.01,
            detach_ctx=True,
            sample_chunk_anchors=4096,
        ),
    ),
)

data = dict(samples_per_gpu=2, workers_per_gpu=4)
# 2026-11-18: interval 1 + save-before-val (CheckpointHook registers before
# EvalHook) -- the RAM-pressure SIGKILLs at epoch-end val windows then cost
# ZERO epochs (each epoch is already on disk when its val starts).
checkpoint_config = dict(interval=1)
# 2026-11-18 NaN incident infrastructure patch (disclosed): NaNGuard skips
# backward+step only on non-finite loss/grad iters; normal steps are
# bit-identical to GradientCumulativeOptimizerHook (cumulative_iters=6
# preserved). Other arms/configs are untouched and the guard stays OFF by
# default -- it only activates because this config names it by type.
optimizer_config = dict(type='NaNGuardCumulativeOptimizerHook',
                        cumulative_iters=6)


def _contract_checks():
    from mmcv import Config
    base = Config.fromfile('configs/r4det/'
                           'TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0.py')
    m = base.model
    assert m.pts_bbox_head.type == 'Anchor3DHead'
    assert not m.get('use_backward_projection', False), (
        'LACA must stay OFF in the SGCB-only cell')
    assert base.data.samples_per_gpu == 2
    assert optimizer_config['cumulative_iters'] == 6


_contract_checks()
