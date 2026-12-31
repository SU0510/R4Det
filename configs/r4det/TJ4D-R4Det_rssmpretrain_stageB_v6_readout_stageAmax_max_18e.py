# Stage B v6 readout + max consumer settings, initialized from StageA-Max.
#
# DRAFT / DO NOT LAUNCH until:
#   1. StageA-Max GPU5 3-epoch run completes and StageA acceptance passes
#      (run /data/lurui/work_dirs/stageA_v5d_balance8_max_h1feat_acceptance_20261225/
#       run_stageA_max_acceptance.sh).
#   2. A NEW StageB snapshot is built from main >= b1d77ccff3 (contains the
#      smooth soft logstd upper bound, StageB v6 LeakyReLU prior_readout,
#      P4 invalid-history masking, and the max/balance8 arch flags).
#      Do NOT run this config from the old GPU6/GPU7 snapshots: they still
#      hard-clamp logstd at 0 (prior_std pinned near 1, reliability ~0.5).
#   3. GPU is free; launch with the normal protective systemd unit on a
#      physical GPU UUID, --seed 0 --deterministic, and no allocator hacks.
#
# Inherits from balance8init_max_3e:
#   * prior_occ.use_logstd=True / use_prior_sample=True from v6 base
#   * forecast_occ.use_prev_z=True and prior_occ.separate_continuous_head=True
#     (matches StageA-Max / balance8 architecture)
#   * history_consumer.gate_scale=0.5 and max_abs_gate=0.999 (max config)
#   * v6 loss weights unchanged; detection-loss-based weight calibration is
#     intentionally deferred.
_base_ = './TJ4D-R4Det_rssmpretrain_stageB_v6_readout_balance8init_max_3e.py'

max_epochs = 18
runner = dict(type='EpochBasedRunner', max_epochs=18)

load_from = (
    '/data/lurui/work_dirs/'
    'predpretrain_stageA_v5d_balance8_max_h1feat_ckpt_seed0_gpu5_20261225/'
    'epoch_3.pth'
)

# Placeholder only; run_arm_systemd_nondist.sh receives the real WORK_DIR
# argument when the unit is created.
work_dir = (
    '/data/lurui/work_dirs/'
    'stageB_v6_readout_stageAmax_max_seed0_gpuTBD_20261225'
)
