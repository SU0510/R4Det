#!/bin/bash
# usage: run_one.sh TAG REPO CONFIG ITERS [TASKSET_CPUS]
set -u
TAG=$1; REPO=$2; CFG=$3; ITERS=${4:-150}; CPUS=${5:-}
BASE=/data/lurui/tmp/speed_probe_20261218
WORK=$BASE/$TAG
rm -rf "$WORK"; mkdir -p "$WORK"
LOG=$WORK/stdout.log
GPU_LOG=$WORK/gpu.csv
PY=/home/lurui/envs/miniforge3/envs/r4det/bin/python
export CUDA_VISIBLE_DEVICES=GPU-a29849fe-add2-351c-878e-b6b103bb091e
export TMPDIR=/tmp
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
export PYTHONPATH="$REPO"
if [ -z "${PYTORCH_CUDA_ALLOC_CONF+x}" ]; then
  export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128,garbage_collection_threshold:0.6
fi

( while true; do
    ts=$(date -u +%H:%M:%S)
    g=$(nvidia-smi -i 7 --query-gpu=utilization.gpu,power.draw,clocks.sm,temperature.gpu,clocks_event_reasons.active --format=csv,noheader,nounits 2>/dev/null | tr '\n' ';')
    echo "$ts,$g" >> "$GPU_LOG"
    sleep 2
  done ) &
MON=$!

cd "$REPO"
if [ -n "$CPUS" ]; then
  setsid bash -c "exec taskset -c $CPUS env OMP_NUM_THREADS=$OMP_NUM_THREADS MKL_NUM_THREADS=$MKL_NUM_THREADS $PY tools/train_vod_runtime.py --config $CFG --seed 0 --deterministic --detect-anomaly off --work-dir $WORK" > "$LOG" 2>&1 &
else
  setsid bash -c "exec env OMP_NUM_THREADS=$OMP_NUM_THREADS MKL_NUM_THREADS=$MKL_NUM_THREADS '$PY' tools/train_vod_runtime.py --config '$CFG' --seed 0 --deterministic --detect-anomaly off --work-dir '$WORK'" > "$LOG" 2>&1 &
fi
PID=$!
echo "launched $TAG pid=$PID repo=$REPO cfg=$CFG iters=$ITERS cpus=${CPUS:-all} omp=$OMP_NUM_THREADS"
T0=$(date +%s)
STOPPED=0
while kill -0 "$PID" 2>/dev/null; do
  if grep -qE "Epoch \[1\]\[${ITERS}/" "$LOG" 2>/dev/null; then STOPPED=1; break; fi
  if [ $(( $(date +%s) - T0 )) -gt 1800 ]; then echo "TIMEOUT"; break; fi
  sleep 3
done
# capture thread snapshot before kill
if kill -0 "$PID" 2>/dev/null; then
  ps -L -p "$PID" -o tid,pcpu,psr,stat,comm > "$WORK/threads.txt" 2>&1 || true
  taskset -pc "$PID" > "$WORK/affinity.txt" 2>&1 || true
  kill -TERM -- -"$PID" 2>/dev/null || kill -TERM "$PID" 2>/dev/null
  sleep 8
  kill -KILL -- -"$PID" 2>/dev/null || kill -KILL "$PID" 2>/dev/null
fi
wait "$PID" 2>/dev/null
kill $MON 2>/dev/null
wait $MON 2>/dev/null
echo "done $TAG stopped_at_iter=$STOPPED elapsed=$(($(date +%s)-T0))s"
grep -E 'Epoch \[1\]\[' "$LOG" | sed -E 's/.*Epoch \[([0-9]+)\]\[([0-9]+)\/[0-9]+\].*time: ([0-9.]+), data_time: ([0-9.]+).*/epoch\1 iter\2 time=\3 data=\4/' | tail -6
