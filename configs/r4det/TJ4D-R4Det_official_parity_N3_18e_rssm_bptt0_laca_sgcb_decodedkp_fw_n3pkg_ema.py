# EMA arm (2026-12-12): trunk n3pkg recipe + mmcv EMAHook. The single variable
# is the hook; every other line of the recipe is inherited unchanged.
#
# Prereg: docs/ema_prereg_20261212.md. Paired design: EMA touches no RNG, so the
# raw training trajectory on the same GPU/config/seed must stay bit-identical to
# trunk n3pkg (45.9742 Peak-3); the logged val curve is the EMA curve, and the
# trunk run's recorded raw curve is the control side of the pair.
_base_ = './TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_decodedkp_fw_n3pkg.py'

# Defining custom_hooks here REPLACES the base list, so the KL scale scheduler is
# re-declared verbatim (base: TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0.py
# lines 106-113).
custom_hooks = [
    dict(
        type='KLScaleSchedulerHook',
        start_epoch=0,
        end_epoch=8,
        start_value=0.0,
        end_value=1.0,
    ),
    # mmcv 1.7.1 EMAHook: swaps EMA weights into the model at after_train_epoch
    # (i.e. before EvalHook validates) and swaps back at before_train_epoch, so
    # the logged val curve and the saved checkpoints are the EMA weights; the
    # raw weights ride along inside the ema_* buffers.  BN running stats are NOT
    # averaged (stock hook swaps parameters only).  ABOVE_NORMAL puts the swap
    # ahead of the NORMAL-priority EvalHook/CheckpointHook.
    dict(
        type='EMAHook',
        momentum=0.0002,
        interval=1,
        warm_up=100,
        priority='ABOVE_NORMAL',
    ),
]
