#!/bin/bash
# A1+A4 ep10 BEV background-perturbation probe, GPU5, 2026-12-17.
# Runs the three arms sequentially, all on the same snapshot/ckpt/caliber:
#   none (clean reference) -> parity gate vs training-log ep10 val 37.1170
#   zero (background cells zeroed)
#   swap (background cells swapped with a previously seen val frame, seed 0)
# Aborts before zero/swap if the clean single-card bs2 probe disagrees with
# the training-log val by more than 0.60 AP (pipeline/caliber sanity gate).
set -euo pipefail
SNAP=/data/lurui/source/r4det_a1a4_20261215
W=/data/lurui/work_dirs/bgp_a1a4_20261217
PY=/home/lurui/envs/miniforge3/envs/r4det/bin/python
CFG=$SNAP/configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_decodedkp_a1a4_18e.py
CKPT=/data/lurui/work_dirs/a1a4_dkpdet_18e_seed0_gpu7_20261215/epoch_10.pth
REF=37.1170
cd "$SNAP"
export PYTHONPATH="$SNAP"
export TMPDIR=/data/lurui/tmp
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128,garbage_collection_threshold:0.6
exec >> "$W/run_all.log" 2>&1
echo "=== start $(date -u '+%F %T UTC') CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset} ==="

run_mode () {
  local prefix=$1 mode=$2
  echo "=== mode=$mode prefix=$prefix start $(date -u '+%F %T UTC') ==="
  "$PY" "$W/bgp_probe_a1a4.py" \
    --config "$CFG" --ckpt "$CKPT" \
    --split val --mode "$mode" --out-prefix "$prefix"
  echo "=== mode=$mode done $(date -u '+%F %T UTC') ==="
}

run_mode bgp_a1a4_ep10_none none

"$PY" - "$W/bgp_a1a4_ep10_none_meta.json" "$REF" <<'EOF'
import json, sys
path, ref = sys.argv[1], float(sys.argv[2])
d = json.load(open(path))
v = float(d['metrics']['Overall_3D_moderate'])
diff = v - ref
print(f'[parity-gate] clean Overall={v:.4f} train-log ref={ref:.4f} diff={diff:+.4f} tol=0.60')
if abs(diff) > 0.60:
    print('[parity-gate] FAIL -> abort before zero/swap')
    sys.exit(2)
print('[parity-gate] PASS')
EOF

run_mode bgp_a1a4_ep10_zero zero
run_mode bgp_a1a4_ep10_swap swap
date -u '+%F %T UTC' > "$W/DONE"
echo "=== all done $(date -u '+%F %T UTC') ==="
