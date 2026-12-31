# N3/BPTT0 post-fix matched baseline with a higher train/val dataloader
# worker count. All modeling, data, optimization and evaluation contracts are
# inherited from the frozen b403963 mainline config; only
# data.workers_per_gpu changes from 2 to 4 for the seed 3407/42 replicates.
_base_ = "/data/lurui/source/r4det_b403963_20261022/configs/r4det/TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0.py"

data = dict(
    workers_per_gpu=4,
)
