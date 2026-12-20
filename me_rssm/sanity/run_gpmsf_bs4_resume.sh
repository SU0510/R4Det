#!/usr/bin/env bash
# Direct continuation explicitly authorized by user; paired bs4 S0 was waived.
# Never starts old queue, mutates old artifacts, or kills non-owned processes.
set -eo pipefail
cd /home/lurui/workspace/R4Det
source .envrc
set -u
export CUDA_VISIBLE_DEVICES=5,6,7
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export PYTHONWARNINGS=ignore
WD=${WD:-/data/lurui/work_dirs/fgfull_N4_no2d_igdr_24e_gpmsf_active_bptt0_bs4_resume_ep4_seed0}
CFG=me_rssm/configs/TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head_no2d_igdr_gpmsf_activecells_bptt0_bs4.py
SOURCE=/data/lurui/work_dirs/fgfull_N4_no2d_igdr_2x4_24e_gpmsf_seed0/epoch_4.pth
mkdir -p "$WD"
exec 9>"$WD/continuation.lock"
flock -n 9 || { echo "Already running"; exit 1; }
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
  echo "$(date -u +%FT%TZ) exit=$code" >> "$WD/continuation.log"
  exit "$code"
}
trap cleanup EXIT
trap "exit 130" INT
trap "exit 143" TERM
memory=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 5,6,7)
MEMORY="$memory" python -c "import os; x=[int(v.strip()) for v in os.environ[\"MEMORY\"].splitlines()]; assert len(x)==3 and min(x)>=0 and max(x)<1000, x"
python me_rssm/sanity/gpmsf_prepare_bs4_resume.py --config "$CFG" \
  --checkpoint "$SOURCE" --work-dir "$WD" > "$WD/preparation.log" 2>&1
python me_rssm/sanity/gpmsf_run_checks.py start --work-dir "$WD" --config "$CFG"
git rev-parse HEAD > "$WD/source_commit.txt"
sha256sum tools/train_vod_runtime.py tools/dist_train_runtime.sh > "$WD/runtime_source.sha256"
setsid bash tools/dist_train_runtime.sh "$CFG" 3 --detect-anomaly off \
  --seed 0 --deterministic --work-dir "$WD" \
  --resume-from "$WD/resume_epoch4_bs4.pth" < /dev/null > "$WD/train.log" 2>&1 &
CHILD=$!
echo "$(date -u +%FT%TZ) training_pid_pgid=$CHILD" >> "$WD/continuation.log"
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
python me_rssm/sanity/gpmsf_run_checks.py curve --work-dir "$WD" --window 12-16 --out "$WD/segment_b_curve_report.json"
python me_rssm/sanity/gpmsf_run_checks.py finish --work-dir "$WD"
sha256sum --check "$WD/runtime_source.sha256"
echo "DONE: segment B ep5-24; segment A ep1-4 stays in original directory" >> "$WD/continuation.log"
