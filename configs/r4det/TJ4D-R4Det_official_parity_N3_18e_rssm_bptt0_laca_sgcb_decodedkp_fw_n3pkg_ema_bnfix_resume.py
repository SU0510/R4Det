# EMA-BNfix resume arm (2026-12-14): continue the stopped EMA arm (§314/§316)
# from epoch_10 with the E3-verified BN semantics.
#
# Single variable vs the original EMA arm: validation/saved BN stats now match
# the EMA weights (EMABNFixHook recalibrates 300 forward_train batches under
# the EMA weights before each val), instead of the stock "EMA params + raw
# BN stats" mismatch that measured -4.5 AP (E1 41.6444 vs E3 46.198).
# Everything else (recipe, seed 0, deterministic, 18e schedule) inherited.
#
# Prereg (docs/ema_prereg_20261212.md amendment 2026-12-14):
#   resume = epoch_10.pth (top-level EMA params + ema_* raw params, stock
#   format -- mmcv EMAHook.before_run registers ema buffers then
#   runner.resume restores both sides; before_train_epoch's swap puts the
#   model back on the raw trajectory, consistent with the saved optimizer
#   state).  Segment judgment ep11-18 vs trunk same epochs.
_base_ = './TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_decodedkp_fw_n3pkg_ema.py'

# custom_imports REPLACES the base list too -- the n3pkg chain's effective
# value is ['mmdet3d', 'mmdet3d.kl_hook', 'me_rssm.sgcb', 'me_rssm.nan_guard']
# (mmdet3d = SGCB/fw module registration; me_rssm.sgcb = SGCBAnchor3DHead;
# me_rssm.nan_guard = NaN guard).  Append the new hook; dropping any of the
# four fails the model build ("SGCBAnchor3DHead is not in the models registry").
custom_imports = dict(imports=['mmdet3d', 'mmdet3d.kl_hook', 'me_rssm.sgcb',
                               'me_rssm.nan_guard', 'mmdet3d.ema_bnfix_hook'],
                      allow_failed_imports=False)

custom_hooks = [
    # KLScaleSchedulerHook re-declared verbatim (custom_hooks REPLACES the
    # base list); stateless and epoch-based, resume-safe (epoch>=8 -> 1.0).
    dict(
        type='KLScaleSchedulerHook',
        start_epoch=0,
        end_epoch=8,
        start_value=0.0,
        end_value=1.0,
    ),
    dict(
        type='EMABNFixHook',
        momentum=0.0002,
        interval=1,
        warm_up=100,
        priority='ABOVE_NORMAL',  # swap+recal before NORMAL-priority EvalHook
        recal_batches=300,
        recal_bs=2,
        resume_from='/data/lurui/work_dirs/ema_n3pkg_18e_seed0_gpu6_20261212/epoch_10.pth',
    ),
]

# disk margin: /data had 34G free at launch; keep the most recent 6
# checkpoints (ep13-18, ~9G) instead of all 8 (~12G).
checkpoint_config = dict(interval=1, max_keep_ckpts=6)

work_dir = '/data/lurui/work_dirs/emabnfix_n3pkg_18e_seed0_gpu6_20261214/'
