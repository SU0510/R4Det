# Shared bs4 / BPTT0 recipe. Historical bs2/BPTT1 recipes stay unchanged.
# DDP3: effective batch = 3 * 4 = 12; ordinary optimizer hook, no GA.
# BN microbatch changes from 2 to 4: this is a new research protocol.
_base_ = "./TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0.py"
data = dict(samples_per_gpu=4)
optimizer_config = dict(
    _delete_=True, type="OptimizerHook", grad_clip=dict(max_norm=35, norm_type=2))
