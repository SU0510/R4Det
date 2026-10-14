#!/usr/bin/env bash
# Prepare a clean from-scratch no2d_igdr-architecture + GP-MSF run, stop the
# current owned bs4/BPTT0 continuation, and launch immediately.
#
# OLD_CONTROLLER_PGID and OLD_WD identify only the currently owned run; no
# unrelated process is ever signaled.
set -euo pipefail
cd /home/lurui/workspace/R4Det
source .envrc
set -u
export CUDA_VISIBLE_DEVICES=5,6,7
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export PYTHONWARNINGS=ignore

OLD_CONTROLLER_PGID=${OLD_CONTROLLER_PGID:-463910}
OLD_WD=${OLD_WD:-/data/lurui/work_dirs/fgfull_N4_no2d_igdr_seed1ep16_gpmsf_active_bptt0_bs4_fromscratch_seed0}
WD=${WD:-/data/lurui/work_dirs/fgfull_N4_no2d_igdr_arch_gpmsf_active_bptt0_bs4_fromscratch_seed0}
CFG=me_rssm/configs/TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head_no2d_igdr_gpmsf_activecells_bptt0_bs4_fromscratch.py
EXPECTED_OLD_CMD=run_gpmsf_bs4_fromseed1ep16.sh
EXPECTED_INIT=checkpoints/pretrained_tj4d.pth

mkdir -p "$WD"
exec 9>"$WD/handoff.lock"
flock -n 9 || { echo "New run already locked"; exit 1; }

# Preflight: old process identity, clean new work dir, and config contract.
old_cmd=$(ps -o cmd= -g "$OLD_CONTROLLER_PGID" 2>/dev/null || true)
printf '%s\n' "$old_cmd" | grep -q "$EXPECTED_OLD_CMD"
OLD_CHILD_PGID=$(awk -F= '/training_pid_pgid=/{v=$2} END{gsub(/[[:space:]]/,"",v); print v}' "$OLD_WD/fromscratch.log")
[[ -n "$OLD_CHILD_PGID" ]] || { echo "Cannot identify old child process group"; exit 1; }
ps -o cmd= -g "$OLD_CHILD_PGID" 2>/dev/null | grep -q 'train_vod_runtime.py'
if find "$WD" -maxdepth 1 \( -name "phase.json" -o -name "*.log.json" -o -name "epoch_*.pth" \) -print -quit | grep -q .; then
  echo "New work dir is not clean: $WD" >&2
  exit 1
fi
CONFIG="$CFG" python - <<'PY'
import os
from mmcv import Config
c = Config.fromfile(os.environ["CONFIG"])
assert c.load_from.endswith("checkpoints/pretrained_tj4d.pth"), c.load_from
assert c.data.samples_per_gpu == 4, c.data.samples_per_gpu
assert c.model.rssm_bptt_steps == 0, c.model.rssm_bptt_steps
assert c.optimizer_config.type == "OptimizerHook", c.optimizer_config
assert c.optimizer_config.get("cumulative_iters") is None, c.optimizer_config
assert c.model.RCFusion.type == "GeometryPairedMultiScaleFusion"
assert c.model.RCFusion.active_cells_only is True
assert c.checkpoint_config.interval == 1
print("contract PASS: no-best-checkpoint from-scratch bs4/BPTT0 GP-MSF")
PY
python me_rssm/sanity/gpmsf_run_checks.py start --work-dir "$WD" --config "$CFG"
git rev-parse HEAD > "$WD/source_commit.txt"
sha256sum tools/train_vod_runtime.py tools/dist_train_runtime.sh "$CFG" > "$WD/runtime_source.sha256"

# Stop only the identified old controller and its owned DDP process group.
kill -TERM -- "-$OLD_CHILD_PGID" 2>/dev/null || true
kill -TERM -- "-$OLD_CONTROLLER_PGID" 2>/dev/null || true
for _ in $(seq 1 50); do
  if ! kill -0 -- "-$OLD_CHILD_PGID" 2>/dev/null && ! kill -0 -- "-$OLD_CONTROLLER_PGID" 2>/dev/null; then
    break
  fi
  sleep 0.2
done
kill -KILL -- "-$OLD_CHILD_PGID" 2>/dev/null || true
kill -KILL -- "-$OLD_CONTROLLER_PGID" 2>/dev/null || true

# Do not start until the old job has actually released GPU 5/6/7.
for _ in $(seq 1 100); do
  memory=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 5,6,7)
  MEMORY="$memory" python -c "import os; x=[int(v.strip()) for v in os.environ[\"MEMORY\"].splitlines()]; raise SystemExit(0 if len(x)==3 and max(x)<1000 else 1)" || { sleep 0.2; continue; }
  break
  done
memory=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 5,6,7)
MEMORY="$memory" python -c "import os; x=[int(v.strip()) for v in os.environ[\"MEMORY\"].splitlines()]; assert len(x)==3 and max(x)<1000, x"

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
  echo "$(date -u +%FT%TZ) exit=$code" >> "$WD/handoff.log"
  exit "$code"
}
trap cleanup EXIT
trap "exit 130" INT
trap "exit 143" TERM

setsid bash tools/dist_train_runtime.sh "$CFG" 3 --detect-anomaly off \
  --seed 0 --deterministic --work-dir "$WD" \
  < /dev/null > "$WD/train.log" 2>&1 &
CHILD=$!
echo "$(date -u +%FT%TZ) old_controller_pgid=$OLD_CONTROLLER_PGID old_child_pgid=$OLD_CHILD_PGID new_training_pgid=$CHILD" >> "$WD/handoff.log"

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
sha256sum --check "$WD/runtime_source.sha256"
echo "DONE: from-scratch no2d_igdr architecture + GP-MSF bs4/BPTT0 seed0" >> "$WD/handoff.log"
