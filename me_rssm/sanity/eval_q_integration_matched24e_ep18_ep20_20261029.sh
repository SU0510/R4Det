#!/usr/bin/env bash
# Diagnose the intentionally stopped Q-integration run at fixed ep18/ep20.
# Q-off/Q-on isolate deployment reranking at the same checkpoint.
set -euo pipefail

ROOT=/data/lurui/work_dirs/q_integration_matched24e_n3_bptt0_seed0_20261029_r2
SNAP=/data/lurui/source/r4det_q24e_guard_20261029
CFG=$SNAP/configs/r4det/TJ4D-R4Det_q_integration_matched24e_n3_bptt0_seed0_20261028.py
PY=/home/lurui/envs/miniforge3/envs/r4det/bin/python
echo $$ > "$ROOT/eval_launcher.pid"
cd "$SNAP"

run_eval() {
  name=$1
  gpu=$2
  checkpoint=$3
  fusion=$4
  out="$ROOT/$name"
  mkdir -p "$out"
  echo "START $name $(date -u +%FT%TZ) gpu=$gpu checkpoint=$checkpoint fusion=$fusion" | tee -a "$ROOT/eval_master.log"
  env CUDA_VISIBLE_DEVICES="$gpu" NATTEN_LOG_LEVEL=critical \
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 \
    "$PY" -u tools/test_vod.py \
      --config "$CFG" --checkpoint "$checkpoint" \
      --launcher none --gpu-id 0 --eval bbox --deterministic --seed 0 \
      --cfg-options model.pts_bbox_head.iou_score_fusion="$fusion" \
        data.test_dataloader.samples_per_gpu=4 \
        data.test_dataloader.workers_per_gpu=2 \
      --out "$out/predictions.pkl" --saveoutput "$out/result.json" \
      > "$out/eval.log" 2>&1
  test -s "$out/result.json"
  sha256sum "$out/result.json" "$out/predictions.pkl" > "$out/SHA256SUMS"
  echo "DONE $name $(date -u +%FT%TZ) result_sha256=$(awk '{print $1}' "$out/SHA256SUMS" | head -1)" | tee -a "$ROOT/eval_master.log"
}

EP18="$ROOT/epoch_18.pth"
EP20="$ROOT/epoch_20.pth"
[[ -s "$EP18" && -s "$EP20" ]] || { echo 'missing ep18/ep20 checkpoint' >&2; exit 1; }

run_eval q_ep18_qoff 5 "$EP18" False &
p18off=$!
run_eval q_ep18_qon 6 "$EP18" True &
p18on=$!
run_eval q_ep20_qoff 7 "$EP20" False &
p20off=$!

wait "$p18off"
run_eval q_ep20_qon 5 "$EP20" True &
p20on=$!

wait "$p18on"
wait "$p20off"
wait "$p20on"
echo "ALL_DONE $(date -u +%FT%TZ)" | tee -a "$ROOT/eval_master.log"
touch "$ROOT/EVAL_FINISHED"
