#!/bin/bash
# probe6 — val-mode bias (A) + cbmfix ep16 cbm-on/off paired eval (B), GPU4 only.
# Read-only: no repo-code semantic change. Arm A runs the repo's own
# tools/test_vod.py verbatim on the 3-card run's epoch_16.pth (single-GPU
# standalone eval of the same ckpt whose DDP-merged trainer val = 44.0604).
# Arms B-on/B-off reuse probe5_eval_cbm_pair.py unchanged (runpy wrapper of
# tools/test_vod.py; the ONLY patch is pts_bbox_head.set_cbm_active(CBM_ACTIVE)),
# on the cbmfix run's epoch_16.pth (trainer val ep16 = 43.8464).
# One-line per arm:
#   A:   PYTHONPATH=$SNAP CUDA_VISIBLE_DEVICES=4 python tools/test_vod.py \
#          --config <3card cfg> --checkpoint <3card ep16> --eval bbox \
#          --gpu-id 0 --launcher none
#   B:   CBM_ACTIVE=1|0 PYTHONPATH=$SNAP CUDA_VISIBLE_DEVICES=4 python \
#          diagnostics_20261108/probe5_cbm_off_ep6/probe5_eval_cbm_pair.py \
#          --config <cbm cfg> --checkpoint <cbmfix ep16> --eval bbox \
#          --gpu-id 0 --launcher none
set -u
SNAP=/data/lurui/source/r4det_laca_sgcb_20261105
PY=/home/lurui/envs/miniforge3/envs/r4det/bin/python
OUT=$SNAP/diagnostics_20261108/probe6_valmode_ep16
P5=$SNAP/diagnostics_20261108/probe5_cbm_off_ep6

CFG3=configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_3card.py
CKPT3=/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_laca_sgcb_3card_seed0_20261112/epoch_16.pth
LOG3=/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_laca_sgcb_3card_seed0_20261112/launch.log

CFGC=configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_cbm.py
CKPTC=/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_laca_sgcb_cbmfix_seed0_20261110/epoch_16.pth
LOGC=/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_laca_sgcb_cbmfix_seed0_20261110/launch.log

cd "$SNAP" || exit 1
mkdir -p "$OUT"

gpu_snap () {  # $1 = tag
  date -u '+%Y-%m-%d %H:%M:%S UTC' >> "$OUT/gpu_timeline.csv"
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu \
    --format=csv,noheader >> "$OUT/gpu_timeline.csv"
  echo "tag,$1" >> "$OUT/gpu_timeline.csv"
}

gpu_snap START
echo "[probe6] START $(date -u '+%F %T UTC')" >> "$OUT/RUN.log"

# ---- Experiment A: 3card ep16 single-GPU standalone eval -------------------
gpu_snap before_A
PYTHONPATH=$SNAP CUDA_VISIBLE_DEVICES=4 OMP_NUM_THREADS=4 \
  $PY tools/test_vod.py \
  --config "$CFG3" --checkpoint "$CKPT3" --eval bbox \
  --gpu-id 0 --launcher none \
  --out "$OUT/probe6_A_3card_ep16_results.pkl" \
  > "$OUT/probe6_A_3card_ep16_standalone.log" 2>&1
echo "[probe6] arm A exit=$? $(date -u '+%F %T UTC')" >> "$OUT/RUN.log"
gpu_snap after_A

# ---- Experiment B: cbmfix ep16 cbm-on / cbm-off paired ---------------------
gpu_snap before_B_on
CBM_ACTIVE=1 PYTHONPATH=$SNAP CUDA_VISIBLE_DEVICES=4 OMP_NUM_THREADS=4 \
  $PY diagnostics_20261108/probe5_cbm_off_ep6/probe5_eval_cbm_pair.py \
  --config "$CFGC" --checkpoint "$CKPTC" --eval bbox \
  --gpu-id 0 --launcher none \
  --out "$OUT/probe6_B_cbmfix_ep16_on_results.pkl" \
  > "$OUT/probe6_B_cbmfix_ep16_on_arm.log" 2>&1
echo "[probe6] arm B-on exit=$? $(date -u '+%F %T UTC')" >> "$OUT/RUN.log"
gpu_snap after_B_on

gpu_snap before_B_off
CBM_ACTIVE=0 PYTHONPATH=$SNAP CUDA_VISIBLE_DEVICES=4 OMP_NUM_THREADS=4 \
  $PY diagnostics_20261108/probe5_cbm_off_ep6/probe5_eval_cbm_pair.py \
  --config "$CFGC" --checkpoint "$CKPTC" --eval bbox \
  --gpu-id 0 --launcher none \
  --out "$OUT/probe6_B_cbmfix_ep16_off_results.pkl" \
  > "$OUT/probe6_B_cbmfix_ep16_off_arm.log" 2>&1
echo "[probe6] arm B-off exit=$? $(date -u '+%F %T UTC')" >> "$OUT/RUN.log"
gpu_snap after_B_off

# ---- Tables ----------------------------------------------------------------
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
