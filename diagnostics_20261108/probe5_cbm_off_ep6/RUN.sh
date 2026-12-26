#!/bin/bash
# probe5 — ep6 cbm-on/cbm-off paired val eval on GPU4 (read-only, no training).
# One-line: repo-native tools/test_vod.py verbatim via probe5_eval_cbm_pair.py,
# differing ONLY in the env CBM_ACTIVE=1 (on) vs 0 (off) -> pts_bbox_head.set_cbm_active().
# Both arms: same harness, same config, same epoch_6.pth, full 2040-frame val,
# official TJ4D/KITTI evaluator (strict + loose), no repo-code semantic change.
set -u
SNAP=/data/lurui/source/r4det_laca_sgcb_20261105
PY=/home/lurui/envs/miniforge3/envs/r4det/bin/python
CFG=configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_cbm.py
CKPT=/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_laca_sgcb_cbm_seed0_20261109/epoch_6.pth
OUT=$SNAP/diagnostics_20261108/probe5_cbm_off_ep6
cd "$SNAP" || exit 1

run_arm () {  # $1 = CBM_ACTIVE (1|0), $2 = log suffix
  CBM_ACTIVE=$1 PYTHONPATH=$SNAP CUDA_VISIBLE_DEVICES=4 OMP_NUM_THREADS=4 \
    $PY diagnostics_20261108/probe5_cbm_off_ep6/probe5_eval_cbm_pair.py \
    --config "$CFG" --checkpoint "$CKPT" --eval bbox \
    --gpu-id 0 --launcher none \
    --out "$OUT/probe5_ep6_cbm_$2_results.pkl" \
    > "$OUT/probe5_ep6_cbm_$2_arm.log" 2>&1
}

run_arm 1 on
run_arm 0 off
$PY diagnostics_20261108/probe5_cbm_off_ep6/probe5_compare.py \
  "$OUT/probe5_ep6_cbm_on_arm.log" "$OUT/probe5_ep6_cbm_off_arm.log" \
  --trainer-log /data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_laca_sgcb_cbm_seed0_20261109/launch.log \
  --epoch 6 --out "$OUT/probe5_paired_table.json" | tee "$OUT/probe5_paired_table.txt"
