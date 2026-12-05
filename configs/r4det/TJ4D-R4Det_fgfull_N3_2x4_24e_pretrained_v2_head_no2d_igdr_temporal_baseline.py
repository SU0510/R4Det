# Matched corrected-dataflow control for the N=3 / BPTT0 RSSM mainline.
#
# The producer, dataflow, head, losses, optimizer, schedule, seed protocol,
# validation split and postprocessing are inherited unchanged from the N3/BPTT0
# baseline. The temporal module is replaced by the original one-step
# deformable GRU baseline, and the RSSM-only KL scheduler is removed with the
# RSSM module. No Q head, 2D branch or IGDR path is enabled here.
#
# rssm_bptt_steps=0 is retained so the full history forward remains outside
# the gradient graph, matching the mainline temporal credit-assignment scope.
#
# Launch with the b403963 dataflow snapshot and the same DDP3 protocol as the
# three matched RSSM seeds:
#   CUDA_VISIBLE_DEVICES=5,6,7 SEED=<seed> \
#     bash /data/lurui/source/r4det_b403963_20261022/tools/dist_train_runtime.sh \
#       /home/lurui/workspace/R4Det/configs/r4det/TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_temporal_baseline.py \
#       3 --detect-anomaly off --deterministic --work-dir <new_dir>
#
# find_unused_parameters=True is intentional: the inherited MRF3Net
# range-view foreground branch has parameters without a gradient on this loss
# path, as documented by the historical N4 temporal-baseline control.

_base_ = './TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0.py'

find_unused_parameters = True

model = dict(
    temporal_fusion=dict(
        _delete_=True,
        type='TemporalDeformableFusionBaseline',
        in_channels=256,
        out_channels=256,
        kernel_size=3,
        deform_groups=1,
        gate_kernel_size=1,
        norm_cfg=dict(type='BN', requires_grad=True),
        act_cfg=dict(type='ReLU', inplace=True),
    ),
    rssm_bptt_steps=0,
)

# KL scale warm-up belongs to the RSSM-only objective. The GRU control returns
# no KL/reconstruction loss, so keeping the hook would only write an unused
# attribute after every epoch.
custom_hooks = []
