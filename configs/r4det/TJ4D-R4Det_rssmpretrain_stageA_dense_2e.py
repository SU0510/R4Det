# Stage A of the RSSM native dense pretraining arm (docs/rssm_pretrain_arm_spec.md).
# = trunk n3pkg with THREE deltas, chosen by user ruling 2026-12-16 ("bptt 才是
# RSSM 厉害的地方，而不是用 fw 假装动力学监督"):
#   1. use_box3d_supervision=False  -- dense pretrain, box head loss skipped
#      (R4Det.py:2584). sgcb existence loss lives in the same gate -> off too
#      (expected deviation; RSSM carriers = recon/KL + rollout dense aux).
#   2. rssm_bptt_steps=2 + future_write=None -- the arm's mechanism core.
#      With fw OFF no folded frame carries a write target, so BOTH history
#      frames run fully in-graph (R4Det.py:2291-2317 folded-window semantics)
#      and recon/KL/props_latter gradients flow through the 2-step state
#      chain -> the transition/prior dynamics are actually trained by dense
#      supervision. (bptt2 WITH fw would give the opposite: same_target N=3
#      puts a write target on every history frame -> no_grad + fw-internal
#      checkpoint -> fw carries all cross-frame gradient, dense aux never
#      traverses the rollout.)
#   3. EVAL DISABLED: simple_test gates its pts branch on the same box flag
#      (R4Det.py:2028) -> val would emit empty pts_bbox and crash KITTI eval.
#      Convergence readout = loss curves (recon/KL + dense aux) only.
#
# Stage B remains trunk protocol verbatim (bptt0 + fw), so the comparison vs
# trunk (cold RSSM, no pretrain) keeps a single variable: the pretrain stage.
# Known risk: no fw checkpoint protection with 3 frames in-graph -> memory
# measured in Phase 1 smoke; fallback = samples_per_gpu 1 + cumulative iters x2.
#
# Base chain already provides load_from = checkpoints/pretrained_tj4d.pth
# (same warm-start account as trunk: RSSM fresh, official GRU unexpected).
_base_ = './TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_decodedkp_fw_n3pkg.py'

model = dict(
    use_box3d_supervision=False,
    rssm_bptt_steps=2,
    temporal_fusion=dict(
        future_write=None,
    ),
)

# 2-epoch dense pretrain (official layer-2 recipe = 1 epoch @ 8xA800; a
# single card gives the from-scratch RSSM 2 epochs to settle).
runner = dict(type='EpochBasedRunner', max_epochs=2)

# Dense pretrain produces no scorable detections (see header); push the
# EvalHook interval beyond the run so no val pass is ever executed.
evaluation = dict(interval=1000000)

# work_dir is passed by the protective launcher (--work-dir), not baked here.
