#!/usr/bin/env bash
# Explicitly invoked, fail-closed preparation -> fixed four-arm screening.
# Does not stop jobs, resume outputs, or launch full-data formal training.
set -euo pipefail
ROOT="$(rtk proxy dirname "$(rtk proxy dirname "$(rtk proxy realpath "$0")")")"
cd "$ROOT"
GPU="${1:-5}"
OUT="${2:-/data/lurui/work_dirs/box_query_v1_flow_20261018}"
AUX_GPU="${3:-$GPU}"
PY="${PYTHON:-/home/lurui/envs/miniforge3/envs/r4det/bin/python}"
rtk proxy "$PY" -c "import runpy; runpy.run_path('tools/box_query.py')['gpu_guard']($GPU)"
if [[ -e "$OUT" ]]; then
  printf '%s\n' "Refusing existing output: $OUT" >&2
  exit 2
fi
rtk proxy mkdir -p "$OUT"
export CUDA_VISIBLE_DEVICES="$GPU" PYTHONWARNINGS=ignore OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4 NUMBA_CUDA_FORCE_PTX_VERSION=82 WANDB_MODE=disabled
export PYTHONUNBUFFERED=1
STAGE=preparation
receipt() {
  rtk proxy "$PY" -c 'import datetime,json,sys; from pathlib import Path; p=Path(sys.argv[1]); p.write_text(json.dumps(dict(exit_code=int(sys.argv[2]),stage=sys.argv[3],controller_pid=int(sys.argv[4]),utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),formal_training_launched=False),indent=2)+"\n")' "$OUT/controller_exit.json" "$1" "$STAGE" "$$"
}
trap 'rc=$?; receipt "$rc"' EXIT
printf '%s\n' "controller_pid=$$ physical_gpu=$GPU" > "$OUT/controller.pid"
rtk proxy git rev-parse HEAD > "$OUT/start_commit.txt"
rtk proxy sha256sum me_rssm/box_query/experiment_v1.json tools/run_box_query_v1_screen.sh > "$OUT/launch.sha256"
printf '%s\n' "$STAGE" > "$OUT/stage.txt"
rtk proxy bash tools/prepare_box_query_v1.sh "$GPU" "$OUT/prepare" "$AUX_GPU" > "$OUT/prepare.log" 2>&1
STAGE=screen_cache
printf '%s\n' "$STAGE" > "$OUT/stage.txt"
rtk proxy "$PY" tools/box_query.py export --gpu "$GPU" --split train --kind features --screen-sample --out "$OUT/screen_cache" > "$OUT/screen_cache.log" 2>&1
STAGE=fit_screen
printf '%s\n' "$STAGE" > "$OUT/stage.txt"
rtk proxy "$PY" tools/box_query.py fit-screen --gpu "$GPU" --screen-cache "$OUT/screen_cache" --gate "$OUT/prepare/launch_gate.json" --out "$OUT/screen" > "$OUT/screen.log" 2>&1
STAGE=screen_finished
printf '%s\n' "$STAGE" > "$OUT/stage.txt"
