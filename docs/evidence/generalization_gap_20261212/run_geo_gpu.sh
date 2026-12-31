#!/bin/bash
# After the eval chain releases the GPUs: (1) CUDA-vs-CPU IoU engine diagnostic, (2) attribute-wise
# geometry oracle with the official CUDA IoU kernel, on GPU0 (UUID form).
set -uo pipefail
O=/data/lurui/work_dirs/generalization_gap_20261212; S=/data/lurui/source/r4det_n3v4_20261206
PY=/home/lurui/envs/miniforge3/envs/r4det/bin/python
U0=GPU-8cf6856d-5bb8-c925-aff5-d958d84f7100
while systemctl --user is-active --quiet ggap-20261212.service; do sleep 15; done
used=$(nvidia-smi --id="$U0" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
[ "$used" -lt 1000 ] || { echo "ABORT: GPU0 busy ($used MiB)"; exit 4; }
cd "$S" || exit 2
export OMP_NUM_THREADS=4 PYTHONPATH="$S" TMPDIR=/tmp
CUDA_VISIBLE_DEVICES="$U0" $PY -W ignore "$O/iou_engine_diag.py" "$S" "$O" 300 > "$O/iou_engine_diag.log" 2>&1
echo "DIAG rc=$? $(TZ=Asia/Shanghai date '+%H:%M:%S')"
CUDA_VISIBLE_DEVICES="$U0" $PY -W ignore "$O/geo_attr_oracle_20261212.py" --allow-gpu-iou \
  --results "$O/res_trunk_ep13_val.pkl" \
  --config "$S/configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_decodedkp_fw_n3pkg.py" \
  --gpu-metrics "$O/metrics_trunk_ep13_val.json" --tools-dir "$S/tools" \
  --out-dir "$O/geo_trunk_ep13_val_cuda" > "$O/geo_trunk_ep13_val_cuda.log" 2>&1
echo "GEO_CUDA rc=$? $(TZ=Asia/Shanghai date '+%H:%M:%S')"
grep -E '^\[(eval|parity|done)' "$O/geo_trunk_ep13_val_cuda.log" | cut -c1-330
