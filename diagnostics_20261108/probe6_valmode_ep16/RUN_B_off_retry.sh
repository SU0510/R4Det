#!/bin/bash
# probe6 retry: only the killed B-off arm (was SIGKILLed at 1498/2040) + tables.
# Same harness/commands as RUN.sh arms — no metric rewrite. A and B-on logs and
# pkls from the first pass are kept untouched.
set -u
SNAP=/data/lurui/source/r4det_laca_sgcb_20261105
PY=/home/lurui/envs/miniforge3/envs/r4det/bin/python
OUT=$SNAP/diagnostics_20261108/probe6_valmode_ep16
P5=$SNAP/diagnostics_20261108/probe5_cbm_off_ep6

CFGC=configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_cbm.py
CKPTC=/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_laca_sgcb_cbmfix_seed0_20261110/epoch_16.pth
LOGC=/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_laca_sgcb_cbmfix_seed0_20261110/launch.log
LOG3=/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_laca_sgcb_3card_seed0_20261112/launch.log

cd "$SNAP" || exit 1

gpu_snap () {
  date -u '+%Y-%m-%d %H:%M:%S UTC' >> "$OUT/gpu_timeline.csv"
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu \
    --format=csv,noheader >> "$OUT/gpu_timeline.csv"
  echo "tag,$1" >> "$OUT/gpu_timeline.csv"
}

gpu_snap retry_before_B_off
echo "[probe6] retry B-off START $(date -u '+%F %T UTC')" >> "$OUT/RUN.log"
CBM_ACTIVE=0 PYTHONPATH=$SNAP CUDA_VISIBLE_DEVICES=4 OMP_NUM_THREADS=4 \
  $PY diagnostics_20261108/probe5_cbm_off_ep6/probe5_eval_cbm_pair.py \
  --config "$CFGC" --checkpoint "$CKPTC" --eval bbox \
  --gpu-id 0 --launcher none \
  --out "$OUT/probe6_B_cbmfix_ep16_off_results.pkl" \
  > "$OUT/probe6_B_cbmfix_ep16_off_arm.log" 2>&1
echo "[probe6] arm B-off exit=$? $(date -u '+%F %T UTC')" >> "$OUT/RUN.log"
gpu_snap retry_after_B_off

$PY "$OUT/probe6_valmode_compare.py" \
  "$OUT/probe6_A_3card_ep16_standalone.log" "$LOG3" --epoch 16 \
  --out "$OUT/probe6_A_valmode_table.json" \
  | tee "$OUT/probe6_A_valmode_table.txt"

$PY "$P5/probe5_compare.py" \
  "$OUT/probe6_B_cbmfix_ep16_on_arm.log" "$OUT/probe6_B_cbmfix_ep16_off_arm.log" \
  --trainer-log "$LOGC" --epoch 16 \
  --out "$OUT/probe6_B_paired_table.json" \
  | tee "$OUT/probe6_B_paired_table.txt"

gpu_snap END
echo "[probe6] END $(date -u '+%F %T UTC')" >> "$OUT/RUN.log"
