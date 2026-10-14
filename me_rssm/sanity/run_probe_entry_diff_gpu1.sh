#!/usr/bin/env bash
# One-off, tightly time-boxed entrypoint diagnostic (docs/training_runs_full.md
# 104.20.6).  GPU 4 was verified IDLE (7 MiB used, 0 % util, no compute apps)
# before this ran; it is used for <10 minutes total because GPUs 5/6/7 are fully
# occupied by the live 24e run and the question -- why do runpy/exec entrypoints
# change the iteration-1 loss -- cannot be answered without a real forward pass.
#
# Protocol: same config, same seed, same pretrained start, single GPU, stop as
# soon as 4 iterations are logged.  Only the entrypoint differs.
set -u
cd /home/lurui/workspace/R4Det
source .envrc
CFG=${CFG:-me_rssm/configs/TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head_no2d_igdr_gpmsf_formal24e_dense_bptt1.py}
OUT=${OUT:-/data/lurui/work_dirs/entrydiff}
mkdir -p "$OUT"
export CUDA_VISIBLE_DEVICES=${PROBE_GPU:-4}
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export PYTHONWARNINGS=ignore
export NUMBA_CUDA_FORCE_PTX_VERSION=82 NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONFAULTHANDLER=1 NATTEN_LOG_LEVEL=critical

echo "PROBE_GPU=$CUDA_VISIBLE_DEVICES"
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader | sed 's/^/  other-proc: /'

run_arm () {
  tag=$1; shift
  echo "=== $tag ==="
  setsid "$@" > "$OUT/$tag.log" 2>&1 &
  pid=$!
  for _ in $(seq 1 150); do
    sleep 2
    n=$(grep -c 'Epoch \[1\]\[' "$OUT/$tag.log" 2>/dev/null || true)
    [ "${n:-0}" -ge 4 ] && break
    kill -0 $pid 2>/dev/null || break
  done
  kill -TERM -$pid 2>/dev/null || true
  sleep 4
  kill -KILL -$pid 2>/dev/null || true
  echo "$tag stopped after $(grep -c 'Epoch \[1\]\[' "$OUT/$tag.log" 2>/dev/null || echo 0) logged iters"
}

run_arm legacy_1gpu python -m torch.distributed.launch \
  --nnodes=1 --node_rank=0 --master_addr=127.0.0.1 --nproc_per_node=1 \
  --master_port=14631 tools/train_vod.py --config "$CFG" --seed 0 \
  --launcher pytorch --deterministic --work-dir "$OUT/legacy_1gpu"

run_arm exec_1gpu python -m torch.distributed.launch \
  --nnodes=1 --node_rank=0 --master_addr=127.0.0.1 --nproc_per_node=1 \
  --master_port=14632 me_rssm/sanity/diag_entry_legacy_exec.py --anomaly on \
  --config "$CFG" --seed 0 --launcher pytorch --deterministic \
  --work-dir "$OUT/exec_1gpu"

echo "=== done ==="
