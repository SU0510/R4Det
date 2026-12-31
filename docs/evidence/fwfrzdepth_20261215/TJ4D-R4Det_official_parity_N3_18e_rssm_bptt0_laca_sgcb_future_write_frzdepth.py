# freeze-depths arm on the fwv1 base (2026-12-15, GPU5, overnight autonomous).
#
# Single variable vs fwv1 (future_write_v1_18e_20261129, same restored tree
# snapshot/disk-r4det_laca_sgcb_20261105 = fwv1's exact execution tree):
#   model.freeze_depths True  (depth_net 12.1M params frozen at pretrained
#   init; rationale = V4 functional intervention train asymmetry -15.97 vs
#   val -5.25 + depth-gap probe growth 0.022->0.040 = depth_net carries
#   train-specific content).
# Everything else (recipe, protocol nondist bs=2, seed 0, deterministic,
# lr 2e-4, 18e, load_from pretrained_tj4d.pth) inherited unchanged.
#
# Prereg: docs/fwfrzdepth_prereg_20261215.md (gates frozen before launch).
_base_ = './TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_future_write.py'

model = dict(freeze_depths=True)

# disk: /data ~29G free; keep the most recent 6 checkpoints (~13G).
checkpoint_config = dict(interval=1, max_keep_ckpts=6)

work_dir = '/data/lurui/work_dirs/fwfrzdepth_v1_18e_seed0_gpu5_20261215/'
