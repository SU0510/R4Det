#!/bin/bash
# Generalization-gap probe (2026-12-12): train-split AP vs paired val AP, 4-card sharded eval.
# Usage: run_ggap.sh smoke <name> <cfg> <ckpt> <ann_pkl> <nproc> <port>   (nproc=1 => single GPU launcher none)
set -euo pipefail
SNAP=/data/lurui/source/r4det_n3v4_20261206
OUT=/data/lurui/work_dirs/generalization_gap_20261212
PY=/home/lurui/envs/miniforge3/envs/r4det/bin/python
U0=GPU-8cf6856d-5bb8-c925-aff5-d958d84f7100; U1=GPU-b28f81eb-66f2-b5c2-8250-58f93a3da380
U2=GPU-cd0d2e3f-8511-a2a2-371d-035368a6c4cb; U3=GPU-c2e369ef-161e-9a60-9bda-eca345b2726e
UUIDS="$U0,$U1,$U2,$U3"
NAME=$2; CFG=$3; CKPT=$4; ANN=$5; NPROC=$6; PORT=$7
[ -f "$CFG" ] || { echo "ABORT: config missing $CFG"; exit 3; }
[ -f "$ANN" ] || { echo "ABORT: ann missing $ANN"; exit 3; }
SZ=$(stat -c %s "$CKPT"); [ "$SZ" -gt 500000000 ] || { echo "ABORT: ckpt too small $SZ"; exit 3; }
for u in $U0 $U1 $U2 $U3; do
  used=$(nvidia-smi --id="$u" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
  case "$u" in $U0) [ "$NPROC" -ge 1 ] && [ "$used" -lt 1000 ] || { echo "ABORT: GPU $u busy ($used MiB)"; exit 4; };; esac
  if [ "$NPROC" -ge 2 ]; then case "$u" in $U1) [ "$used" -lt 1000 ] || { echo "ABORT: GPU $u busy"; exit 4; };; esac; fi
  if [ "$NPROC" -ge 3 ]; then case "$u" in $U2) [ "$used" -lt 1000 ] || { echo "ABORT: GPU $u busy"; exit 4; };; esac; fi
  if [ "$NPROC" -ge 4 ]; then case "$u" in $U3) [ "$used" -lt 1000 ] || { echo "ABORT: GPU $u busy"; exit 4; };; esac; fi
done
cd "$SNAP"
export TMPDIR=/tmp OMP_NUM_THREADS=4 PYTHONPATH="$SNAP"
if [ "$NPROC" -eq 1 ]; then
  CUDA_VISIBLE_DEVICES="$U0" $PY tools/test_vod.py --config "$CFG" --checkpoint "$CKPT" \
    --out "$OUT/res_$NAME.pkl" --saveoutput "$OUT/metrics_$NAME.json" --eval bbox --deterministic \
    --cfg-options data.test.ann_file="$ANN" data.test_dataloader.samples_per_gpu=2 data.test_dataloader.workers_per_gpu=2 \
    > "$OUT/run_$NAME.log" 2>&1
else
  CUDA_VISIBLE_DEVICES="$UUIDS" $PY -m torch.distributed.launch --nnodes=1 --node_rank=0 --master_port="$PORT" --nproc_per_node="$NPROC" \
    tools/test_vod.py --config "$CFG" --checkpoint "$CKPT" \
    --out "$OUT/res_$NAME.pkl" --saveoutput "$OUT/metrics_$NAME.json" --eval bbox --launcher pytorch --deterministic \
    --tmpdir "/tmp/ggap_$NAME" \
    --cfg-options data.test.ann_file="$ANN" data.test_dataloader.samples_per_gpu=2 data.test_dataloader.workers_per_gpu=4 \
    > "$OUT/run_$NAME.log" 2>&1
fi
echo "DONE $NAME rc=0 $(TZ=Asia/Shanghai date '+%m-%d %H:%M' )"
