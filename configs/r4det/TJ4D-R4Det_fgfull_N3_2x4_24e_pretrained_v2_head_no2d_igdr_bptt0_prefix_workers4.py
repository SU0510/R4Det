# Pre-fix matched mainline replicate with four dataloader workers.
#
# The model/data/optimizer recipe and pre-fix dataflow are inherited from the
# frozen e6e147a snapshot. Only data.workers_per_gpu changes from 2 to 4 to
# match the seed 3407/42 post-fix replicate throughput setting.
_base_ = "/home/lurui/source/r4det_e6e147a_20261104/configs/r4det/TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0.py"

data = dict(
    workers_per_gpu=4,
)
