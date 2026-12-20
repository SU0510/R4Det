# Authorized direct continuation; NOT a passed bs4 paired S0 / AP experiment.
_base_ = "./TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head_no2d_igdr_gpmsf_activecells_bptt0.py"
data = dict(samples_per_gpu=4)
optimizer_config = dict(
    _delete_=True, type="OptimizerHook", grad_clip=dict(max_norm=35, norm_type=2))
