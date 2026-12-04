# GPU6 clean-control baseline (sec 255 prereg, 2026-11-28).
#
# Purpose: det=True fresh official_parity baseline ON PHYSICAL GPU6, to
# turn the two cross-protocol verdicts into clean single-variable ones:
#   DVC       Peak-3 44.5981 (det=True, fresh->resume, GPU6)  vs THIS
#   writeback Peak-3 43.2335 (det=True, fresh->resume, GPU6)  vs THIS
# gpu1base (43.6526 window) ran det=False with freshopt lineage — sec 239.3
# marked both comparisons as cross-protocol; this run is the missing same-
# card same-protocol control.
#
# Protocol fingerprint = sec 247 K06 exactly: world=1, spg=2 x GA6=12,
# N3/BPTT0, 18e, lr 2e-4 cosine, pretrained fresh, seed 0, deterministic.
# Base chain is official_parity mainline (mask_v2 family, det=True since
# 11-05). No dvc/eid keys: both hook families stay None (build-verified).
# Launch MUST use --deterministic and UUID-locked CUDA_VISIBLE_DEVICES.
_base_ = './TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0.py'

data = dict(workers_per_gpu=4)
optimizer_config = dict(cumulative_iters=6)
