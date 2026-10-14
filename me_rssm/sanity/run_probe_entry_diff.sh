#!/usr/bin/env bash
# CPU-only entrypoint-difference probe runner (docs/training_runs_full.md 104.20).
# Runs the SAME real tools/train_vod.py main() twice -- once as the real script
# (healthy entrypoint), once through the exec diag entry (collapsing entrypoint)
# -- with me_rssm/sanity/probe_entry_diff.py injected via custom_imports, and
# compares dataset sample digests + post-init weight digests.
# GPUs 5/6/7 stay *visible* only because mmdet3d import asserts on
# torch.cuda.is_available(); nothing is ever moved to CUDA: the probe aborts
# before train_model_vod and uses plain CPU seeding (no torch.cuda.* calls),
# so it never initialises a CUDA context and cannot disturb running jobs.
# The runner records nvidia-smi memory before/after as proof.
set -euo pipefail
cd /home/lurui/workspace/R4Det
source .envrc
set -u
CFG=${1:-me_rssm/configs/TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head_no2d_igdr_gpmsf_formal24e_dense_bptt1.py}
OUTDIR=${2:-/tmp/probe_entry_diff}
mkdir -p "$OUTDIR"
export CUDA_VISIBLE_DEVICES=5,6,7
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export PYTHONWARNINGS=ignore
CUSTOM="['mmdet3d','mmdet3d.core.hook.kl_scale_scheduler','me_rssm','me_rssm.sanity.probe_entry_diff']"

nvidia-smi --query-gpu=index,memory.used --format=csv,noheader -i 5,6,7 > "$OUTDIR/gpu_before.csv"
echo "=== DIRECT entrypoint ==="
R4DET_ENTRY_PROBE_OUT="$OUTDIR/direct.json" timeout 2400 python tools/train_vod.py \
  --config "$CFG" --seed 0 --deterministic --launcher none --no-validate \
  --work-dir "$OUTDIR/wd_direct" \
  --cfg-options "custom_imports.imports=$CUSTOM" \
  > "$OUTDIR/direct.log" 2>&1 || echo "direct exited rc=$? (SystemExit(0) is expected)"
echo "direct.json: $(ls -l "$OUTDIR/direct.json" 2>/dev/null || echo MISSING)"

echo "=== EXEC entrypoint ==="
R4DET_ENTRY_PROBE_OUT="$OUTDIR/exec.json" timeout 2400 python me_rssm/sanity/diag_entry_legacy_exec.py \
  --anomaly off --config "$CFG" --seed 0 --deterministic --launcher none --no-validate \
  --work-dir "$OUTDIR/wd_exec" \
  --cfg-options "custom_imports.imports=$CUSTOM" \
  > "$OUTDIR/exec.log" 2>&1 || echo "exec exited rc=$? (SystemExit(0) is expected)"
echo "exec.json: $(ls -l "$OUTDIR/exec.json" 2>/dev/null || echo MISSING)"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader -i 5,6,7 > "$OUTDIR/gpu_after.csv"
echo "=== done ==="
