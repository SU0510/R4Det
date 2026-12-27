# Stage B v6 readout StageA-Max Max v7 (GPU6 fresh 18e).
#
# Inherits StageB Max v6 exactly; the only behavioral change is the aligned
# prior sgcb_readout gate bypass in rssm_fusion.py (verified by 8-batch
# gradient audit and 500-iter preflight on 2026-12-26). All other StageB Max
# settings and loss weights are unchanged.
_base_ = './TJ4D-R4Det_rssmpretrain_stageB_v6_readout_stageAmax_max_v6_18e.py'

work_dir = (
    '/data/lurui/work_dirs/'
    'stageB_v6_readout_stageAmax_max_v7_seed0_gpu6_20261226'
)
