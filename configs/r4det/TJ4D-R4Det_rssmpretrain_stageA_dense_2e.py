# Stage A of the RSSM native dense pretraining arm (docs/rssm_pretrain_arm_spec.md).
# = trunk n3pkg with box3d supervision OFF. Dense scaffold (depth / props BEV
# seg / msk2d rangeview) + RSSM objectives (recon/KL + future_write) keep
# training; the Anchor3DHead loss and the sgcb existence loss (both computed
# inside forward_pts_train) are skipped by the same gate (R4Det.py:2584).
#
# EVAL IS DISABLED: simple_test gates its pts branch on the same flag
# (R4Det.py:2028), so with use_box3d_supervision=False the val loop would
# produce empty pts_bbox and the KITTI evaluator would crash the run.
# Convergence readout = loss curves (recon/KL/fw + dense aux) only.
#
# Single variable vs trunk n3pkg: the dense pretraining stage itself.
# Base chain already provides load_from = checkpoints/pretrained_tj4d.pth
# (same warm-start account as trunk: RSSM fresh, official GRU unexpected).
_base_ = './TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_decodedkp_fw_n3pkg.py'

model = dict(use_box3d_supervision=False)

# 2-epoch dense pretrain (official layer-2 recipe = 1 epoch @ 8xA800; a
# single card gives the from-scratch RSSM 2 epochs to settle, ~7h).
runner = dict(type='EpochBasedRunner', max_epochs=2)

# Dense pretrain produces no scorable detections (see header); push the
# EvalHook interval beyond the run so no val pass is ever executed.
evaluation = dict(interval=1000000)

# work_dir is passed by the protective launcher (--work-dir), not baked here.
