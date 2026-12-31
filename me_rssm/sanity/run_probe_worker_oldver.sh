#!/usr/bin/env bash
# CPU-only spawn-worker TRAINING_OLD_VERSION probe runner (docs/training_runs_full.md 104.20.6).
# Three entrypoints, same config/seed, launcher none (no dist, no CUDA context):
#   direct : python tools/train_vod.py                 (healthy entrypoint)
#   exec   : me_rssm/sanity/diag_entry_legacy_exec.py  (collapsing wrapper)
#   runpy  : tools/train_vod_runtime.py                (collapsing wrapper)
# GPUs 5/6/7 stay visible only because mmdet3d import asserts CUDA availability;
# the probe never allocates CUDA (nvidia-smi before/after is recorded as proof).
set -euo pipefail
cd /home/lurui/workspace/R4Det
source .envrc
set -u
CFG=${1:-me_rssm/configs/TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head_no2d_igdr_gpmsf_formal24e_dense_bptt1.py}
OUTDIR=${2:-/tmp/probe_worker_oldver}
mkdir -p "$OUTDIR"
export CUDA_VISIBLE_DEVICES=5,6,7
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export PYTHONWARNINGS=ignore
PROBE="me_rssm.sanity.probe_worker_oldver"
CUSTOM="['mmdet3d','mmdet3d.core.hook.kl_scale_scheduler','me_rssm','$PROBE']"

nvidia-smi --query-gpu=index,memory.used --format=csv,noheader -i 5,6,7 > "$OUTDIR/gpu_before.csv"

run_arm () {
  tag=$1; shift
  echo "=== $tag ==="
  R4DET_WORKER_OLDVER_OUT="$OUTDIR/$tag.json" \
    timeout 1800 "$@" > "$OUTDIR/$tag.log" 2>&1 \
    || echo "$tag exited rc=$? (SystemExit(0) is expected)"
  ls -l "$OUTDIR/$tag.json" 2>/dev/null || echo "$tag.json MISSING"
}

run_arm direct python tools/train_vod.py \
  --config "$CFG" --seed 0 --deterministic --launcher none --no-validate \
  --work-dir "$OUTDIR/wd_direct" \
  --cfg-options "custom_imports.imports=$CUSTOM"

run_arm exec python me_rssm/sanity/diag_entry_legacy_exec.py --anomaly off \
  --config "$CFG" --seed 0 --deterministic --launcher none --no-validate \
  --work-dir "$OUTDIR/wd_exec" \
  --cfg-options "custom_imports.imports=$CUSTOM"

run_arm runpy python tools/train_vod_runtime.py --detect-anomaly off \
  --config "$CFG" --seed 0 --deterministic --launcher none --no-validate \
  --work-dir "$OUTDIR/wd_runpy" \
  --cfg-options "custom_imports.imports=$CUSTOM"

nvidia-smi --query-gpu=index,memory.used --format=csv,noheader -i 5,6,7 > "$OUTDIR/gpu_after.csv"
echo "=== done ==="
