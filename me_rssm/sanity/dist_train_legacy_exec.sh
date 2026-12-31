#!/usr/bin/env bash
# Legacy-semantics launcher with an explicit anomaly mode (section 104.20).
# Same env/port/launcher as tools/dist_train.sh, but the training entry is
# me_rssm/sanity/diag_entry_legacy_exec.py, which executes tools/train_vod.py
# with __name__ == "__main__" (legacy semantics) and only overrides the
# import-time torch.autograd.set_detect_anomaly.
# Usage: dist_train_legacy_exec.sh CONFIG GPUS --anomaly on|off [extra args...]
set -euo pipefail
CONFIG=$1
GPUS=$2
shift 2
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-5,6,7}
IFS=, read -ra DEVICES <<< "$CUDA_VISIBLE_DEVICES"
declare -A SEEN=()
for device in "${DEVICES[@]}"; do
    [[ $device =~ ^[567]$ ]] || { echo "Only GPUs 5/6/7 allowed" >&2; exit 2; }
    [[ -z ${SEEN[$device]+set} ]] || { echo "Duplicate GPU IDs" >&2; exit 2; }
    SEEN[$device]=1
done
[[ $GPUS =~ ^[1-3]$ && $GPUS -le ${#DEVICES[@]} ]] || { echo "Invalid GPUS" >&2; exit 2; }
NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-0}
SEED=${SEED:-0}
PORT=$((RANDOM + 10000))
MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"
NUMBA_CUDA_FORCE_PTX_VERSION=82 \
NCCL_P2P_DISABLE=1 \
NCCL_IB_DISABLE=1 \
OMP_NUM_THREADS=1 \
MKL_NUM_THREADS=1 \
PYTHONFAULTHANDLER=1 \
PYTHONPATH="$ROOT:${PYTHONPATH:-}" \
NATTEN_LOG_LEVEL="critical" python -m torch.distributed.launch \
    --nnodes="$NNODES" \
    --node_rank="$NODE_RANK" \
    --master_addr="$MASTER_ADDR" \
    --nproc_per_node="$GPUS" \
    --master_port="$PORT" \
    me_rssm/sanity/diag_entry_legacy_exec.py \
    --config "$CONFIG" \
    --seed "$SEED" \
    --launcher pytorch "$@"
