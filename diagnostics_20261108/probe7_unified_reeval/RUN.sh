#!/bin/bash
# probe7 — unified standalone re-eval ladder (test_vod.py, single-GPU).
#
# REVISION 2 (2026-11-15, coordinator decision D): originally planned as a
# 3-way parallel queue on GPU 5/6/7, but before launch (15:32:51 UTC) the
# writeback_concat_3card_seed0_20261113 18e training (user's other session)
# occupied GPU 5/6/7 at ~20.6-20.8 GiB each; all 12 eval attempts of
# revision 1 OOM-failed. Revision 2 runs ALL six evals SERIALLY on GPU 4,
# one at a time, GPU 5/6/7 untouched (the writeback_concat training must
# not be disturbed). Before every task the queue re-checks GPU 4: if it is
# no longer free (memory.used > 2048 MiB), the remaining tasks are SKIPPED,
# not queued.
#
# Purpose: one common yardstick for the whole training-family. Trainer-val
# (DDP, 3-GPU) vs test_vod.py standalone diverge inconsistently across arms
# (non-CBM arm ~ -0.2, CBM arm +0.73/+1.90); this probe re-evaluates the key
# checkpoints of all four arms through the identical standalone path.
#
# Actual ckpt availability (verified 2026-11-15):
#   v1      (sgcb_laca_sgcb_12e_gpu4_20261105):       epoch_14, epoch_16
#           -> requested ep12 missing; closest available is ep14 (already in
#              the requested set). Tested: ep14, ep16.
#   mask_v2 (official_parity_..._mask_v2_seed0_20261105): epoch_12, epoch_18
#           -> requested ep14 tie (12/18 both distance 2; chose 12, earlier
#              side of the window); requested ep16 -> closest ep18.
#           Tested: ep12, ep18.
#   3card   (official_parity_..._3card_seed0_20261112): epoch_18 ONLY
#           -> ep12/14/16 all missing; single closest point ep18. Tested: ep18.
#   cbmfix  (official_parity_..._cbmfix_seed0_20261110): epoch_16 ONLY
#           -> tested: ep16.
# mask_v2 config: no mask_v2 file exists in configs/r4det/; the run's own
# launch-time merged config dump in its work_dir is used instead (exact).
#
# CBM state: plain tools/test_vod.py on the cbm config leaves CBM at its
# constructor default (self._cbm_active = self.use_cbm = True), i.e. the
# cbm-on arm — same semantic as probe6 B on-arm. No wrapper needed.
#
# Read-only w.r.t. training semantics: no training file or ckpt is modified.
# (test_vod.py itself copies tools/eval_tools into mmdet3d/ at startup —
# in-repo, deterministic, same as probe5/probe6 precedent.)
set -u
SNAP=/data/lurui/source/r4det_laca_sgcb_20261105
PY=/home/lurui/envs/miniforge3/envs/r4det/bin/python
OUT=$SNAP/diagnostics_20261108/probe7_unified_reeval
cd "$SNAP" || exit 1
mkdir -p "$OUT"

EVAL_GPU=4   # coordinator decision D, 2026-11-15: serial queue on GPU 4

WD_V1=/data/lurui/work_dirs/sgcb_laca_sgcb_12e_gpu4_20261105
WD_MV2=/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_mask_v2_seed0_20261105
WD_3C=/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_laca_sgcb_3card_seed0_20261112
WD_CBM=/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_laca_sgcb_cbmfix_seed0_20261110

CFG_V1=configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb.py
CFG_MV2=$WD_MV2/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0.py
CFG_3C=configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_3card.py
CFG_CBM=configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_cbm.py

gpu_snap () {  # $1 = tag
  date -u '+%Y-%m-%d %H:%M:%S UTC' >> "$OUT/gpu_timeline.csv"
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu \
    --format=csv,noheader >> "$OUT/gpu_timeline.csv"
  echo "tag,$1" >> "$OUT/gpu_timeline.csv"
}

gpu4_free () {  # exit 0 if GPU4 memory.used <= 2048 MiB
  local used
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $EVAL_GPU)
  [ "$used" -le 2048 ]
}

run_task () {  # $1=tag  $2=config  $3=ckpt
  local tag=$1 cfg=$2 ckpt=$3
  local log="$OUT/probe7_${tag}.log"
  local pkl="$OUT/probe7_${tag}_results.pkl"
  local status="$OUT/probe7_${tag}.status"
  # resume guard: skip tasks already completed by a previous RUN.sh pass
  # (revision 2 pass 1 was externally interrupted mid v1_ep16 at 16:36 UTC;
  # rerunning this script resumes the remaining tasks)
  if [ -f "$status" ] && grep -q '^OK$' "$status"; then
    echo "[probe7] $tag SKIP (already OK) $(date -u '+%F %T UTC')" >> "$OUT/RUN.log"
    return 0
  fi
  if ! gpu4_free; then
    echo "SKIPPED gpu4 occupied at $(date -u '+%F %T UTC')" > "$status"
    echo "[probe7] $tag SKIPPED (gpu4 occupied) $(date -u '+%F %T UTC')" >> "$OUT/RUN.log"
    gpu_snap "skip_${tag}"
    return 1
  fi
  gpu_snap "before_${tag}"
  local rc=1 attempt
  for attempt in 1 2; do
    echo "[probe7] $tag attempt=$attempt START gpu=$EVAL_GPU $(date -u '+%F %T UTC')" >> "$OUT/RUN.log"
    PYTHONPATH=$SNAP CUDA_VISIBLE_DEVICES=$EVAL_GPU OMP_NUM_THREADS=4 timeout 5400 \
      $PY tools/test_vod.py \
      --config "$cfg" --checkpoint "$ckpt" --eval bbox \
      --gpu-id 0 --launcher none \
      --out "$pkl" \
      > "$log" 2>&1
    rc=$?
    echo "[probe7] $tag attempt=$attempt rc=$rc $(date -u '+%F %T UTC')" >> "$OUT/RUN.log"
    [ "$rc" -eq 0 ] && break
    mv "$log" "$log.attempt${attempt}.fail" 2>/dev/null || true
    if ! gpu4_free; then break; fi   # don't retry into a now-occupied GPU
  done
  if [ "$rc" -eq 0 ]; then
    echo "OK" > "$status"
  else
    echo "FAILED rc=$rc after 2 attempts" > "$status"
  fi
  gpu_snap "after_${tag}"
}

# Coordinator-specified order: the two verdict-critical arms first.
run_task cbmfix_ep16  "$CFG_CBM" "$WD_CBM/epoch_16.pth"
run_task 3card_ep18   "$CFG_3C"  "$WD_3C/epoch_18.pth"
run_task v1_ep16      "$CFG_V1"  "$WD_V1/epoch_16.pth"
run_task v1_ep14      "$CFG_V1"  "$WD_V1/epoch_14.pth"
run_task maskv2_ep12  "$CFG_MV2" "$WD_MV2/epoch_12.pth"
run_task maskv2_ep18  "$CFG_MV2" "$WD_MV2/epoch_18.pth"

gpu_snap END
echo "[probe7] RUN END $(date -u '+%F %T UTC')" >> "$OUT/RUN.log"
