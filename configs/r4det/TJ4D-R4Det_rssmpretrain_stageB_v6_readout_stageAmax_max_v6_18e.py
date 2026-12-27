# Stage B v6 readout StageA-Max Max v6.
#
# Follow-up after v5 showed detaching h_t made the strict one-sided
# calibration too weak (raw>target .77 at 500 iters): keep the v5 strict
# upper-tail hinge (zero gradient at/below target) but keep the shared h_t
# graph so calibration can actually move the prior upper tail. Other
# settings remain Max v5 / v4.
_base_ = './TJ4D-R4Det_rssmpretrain_stageB_v6_readout_stageAmax_max_v5_18e.py'

work_dir = (
    '/data/lurui/work_dirs/'
    'stageB_v6_readout_stageAmax_max_v6_seed0_gpu5_20261225'
)
