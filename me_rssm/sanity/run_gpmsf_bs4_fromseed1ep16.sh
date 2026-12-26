#!/usr/bin/env bash
# From-scratch bs4 / BPTT0 GP-MSF arm initialized from no2d_igdr seed1 ep16.
# Owns only its own child process group; never kills non-owned processes.
set -euo pipefail
cd /home/lurui/workspace/R4Det
source .envrc
set -u
export CUDA_VISIBLE_DEVICES=5,6,7
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export PYTHONWARNINGS=ignore
WD=${WD:-/data/lurui/work_dirs/fgfull_N4_no2d_igdr_seed1ep16_gpmsf_active_bptt0_bs4_fromscratch_seed0}
CFG=me_rssm/configs/TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head_no2d_igdr_gpmsf_activecells_bptt0_bs4_fromseed1ep16.py
INIT=/data/lurui/work_dirs/fgfull_N4_no2d_igdr_2x4_24e_seed1/epoch_16.pth
mkdir -p "$WD"
exec 9>"$WD/fromscratch.lock"
flock -n 9 || { echo "Already running"; exit 1; }

memory=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 5,6,7)
MEMORY="$memory" python -c "import os; x=[int(v.strip()) for v in os.environ[\"MEMORY\"].splitlines()]; assert len(x)==3 and min(x)>=0 and max(x)<1000, x"
test -s "$INIT"
python me_rssm/sanity/gpmsf_run_checks.py start --work-dir "$WD" --config "$CFG"
git rev-parse HEAD > "$WD/source_commit.txt"
sha256sum "$INIT" > "$WD/init_checkpoint.sha256"
sha256sum tools/train_vod_runtime.py tools/dist_train_runtime.sh "$CFG" > "$WD/runtime_source.sha256"

CHILD=0
cleanup(){
  code=$?
  trap - EXIT
  if [ "$CHILD" -gt 0 ]; then
    kill -TERM -- "-$CHILD" 2>/dev/null || true
    for _ in $(seq 1 20); do kill -0 -- "-$CHILD" 2>/dev/null || break; sleep 1; done
    kill -KILL -- "-$CHILD" 2>/dev/null || true
    wait "$CHILD" 2>/dev/null || true
  fi
  echo "$(date -u +%FT%TZ) exit=$code" >> "$WD/fromscratch.log"
  exit "$code"
}
trap cleanup EXIT
trap "exit 130" INT
trap "exit 143" TERM

setsid bash tools/dist_train_runtime.sh "$CFG" 3 --detect-anomaly off \
  --seed 0 --deterministic --work-dir "$WD" \
  < /dev/null > "$WD/train.log" 2>&1 &
CHILD=$!
echo "$(date -u +%FT%TZ) training_pid_pgid=$CHILD" >> "$WD/fromscratch.log"

while kill -0 "$CHILD" 2>/dev/null; do
  if grep -Eqi "CAUGHT AN EXCEPTION|Traceback \(most recent call last\)|CUDA out of memory" "$WD/train.log"; then
    echo "Training exception: stopping owned session only" >&2
    exit 1
  fi
  if python me_rssm/sanity/gpmsf_run_checks.py ready --work-dir "$WD" --expected-epochs 24 >> "$WD/health.log" 2>&1; then :
  else code=$?; [ "$code" -eq 3 ] || exit "$code"; fi
  nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu --format=csv,noheader -i 5,6,7 >> "$WD/gpu_telemetry.csv"
  sleep 30
done
wait "$CHILD"
if kill -0 -- "-$CHILD" 2>/dev/null; then echo "Orphaned ranks" >&2; exit 1; fi
CHILD=0
python me_rssm/sanity/gpmsf_run_checks.py ready --work-dir "$WD" --expected-epochs 24
[ -s "$WD/epoch_24.pth" ]
python me_rssm/sanity/gpmsf_run_checks.py curve --work-dir "$WD" --window 12-16 --out "$WD/fromscratch_curve_report.json"
python me_rssm/sanity/gpmsf_run_checks.py finish --work-dir "$WD"
sha256sum --check "$WD/init_checkpoint.sha256"
sha256sum --check "$WD/runtime_source.sha256"
echo "DONE: from-scratch bs4/BPTT0 GP-MSF seed0 initialized from no2d_igdr seed1 ep16" >> "$WD/fromscratch.log"
