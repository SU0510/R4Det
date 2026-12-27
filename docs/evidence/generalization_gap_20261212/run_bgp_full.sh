#!/bin/bash
# Launch the 4 full background-perturbation runs as transient systemd user units.
# GPU0 train/zero, GPU1 val/zero, GPU2 train/swap, GPU3 val/swap.
set -euo pipefail
W=/data/lurui/work_dirs/generalization_gap_20261212
PY=/home/lurui/envs/miniforge3/envs/r4det/bin/python
U0=GPU-8cf6856d-5bb8-c925-aff5-d958d84f7100
U1=GPU-b28f81eb-66f2-b5c2-8250-58f93a3da380
U2=GPU-cd0d2e3f-8511-a2a2-371d-035368a6c4cb
U3=GPU-c2e369ef-161e-9a60-9bda-eca345b2726e

launch () {  # name uuid split mode
  local name=$1 uuid=$2 split=$3 mode=$4
  systemd-run --user --collect --unit="bgp-${name}" \
    --property=WorkingDirectory="$W" \
    --property=Environment="CUDA_VISIBLE_DEVICES=${uuid}" \
    --property=Environment="PYTHONPATH=/home/lurui/workspace/R4Det" \
    --property=Environment="TMPDIR=/data/lurui/tmp" \
    --property=Environment="OMP_NUM_THREADS=4" \
    /bin/bash -c "exec $PY $W/bgp_probe_20261212.py --split $split --mode $mode --out-prefix bgp_${name} > $W/bgp_${name}.log 2>&1"
  echo "launched bgp-${name}"
}

launch train0 "$U0" train zero
launch val1    "$U1" val   zero
launch train2  "$U2" train swap
launch val3    "$U3" val   swap
