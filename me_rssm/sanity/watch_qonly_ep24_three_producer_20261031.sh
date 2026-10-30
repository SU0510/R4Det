#!/usr/bin/env bash
# Night watchdog: keep the three frozen-producer Q-only supervisors alive and
# record GPU/run state until every seed reaches training + Q-off/Q-on eval.
set -uo pipefail

ROOT=/home/lurui/workspace/R4Det
BASE=/data/lurui/work_dirs/qonly_ep24_threeproducer
SUP=$ROOT/me_rssm/sanity/supervise_qonly_ep24_three_producer_20261031.sh
LEDGER=$BASE_night_watch_20261031.md
mkdir -p "$(dirname "$LEDGER")"
exec 8>"$BASE_watch.lock"
flock -n 8 || exit 0
stamp() { date -u +%FT%TZ; }

for SEED in 0 1 2; do
  WD=${BASE}_seed${SEED}_20261031
  EVAL=${BASE}_seed${SEED}_eval_20261031
  mkdir -p "$WD" "$EVAL"
  if [[ -f "$EVAL/DONE" ]]; then
    state=done
  elif [[ -f "$WD/FAILED" || -f "$EVAL/FAILED" ]]; then
    state=failed
  elif pgrep -f "[s]upervise_qonly_ep24_three_producer_20261031.sh $SEED" >/dev/null 2>&1; then
    state=supervisor_alive
  else
    state=supervisor_relaunch
    setsid nohup "$SUP" "$SEED" >> "$WD/supervisor.console.log" 2>&1 < /dev/null &
    sleep 2
  fi
  latest=$(readlink "$WD/latest.pth" 2>/dev/null || true)
  step=$(grep -oE 'Epoch \[[0-9]+\]\[[0-9]+/5706\]' "$WD"/2026*.log 2>/dev/null | tail -1 || true)
  echo "- $(stamp) | seed${SEED} | ${state} | step=${step:-none} | latest=${latest:-none}" >> "$LEDGER"
done

gpu=$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader -i 5,6,7 | tr '\n' ';')
echo "- $(stamp) | GPUs | ${gpu}" >> "$LEDGER"
exit 0
