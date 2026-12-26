#!/bin/bash
# Trajectory-smoothing prototype on the trunk ep13 val dump, official CUDA IoU kernel (GPU0 by UUID).
set -uo pipefail
O=/data/lurui/work_dirs/generalization_gap_20261212; S=/data/lurui/source/r4det_n3v4_20261206
PY=/home/lurui/envs/miniforge3/envs/r4det/bin/python
U0=GPU-8cf6856d-5bb8-c925-aff5-d958d84f7100
cd "$S" || exit 2
used=$(nvidia-smi --query-gpu=uuid,memory.used --format=csv,noheader,nounits | awk -F', ' -v u="$U0" '$1==u{print $2}')
[ "${used:-9999}" -lt 1000 ] || { echo "GPU $U0 busy (${used} MiB) - abort"; exit 3; }
export CUDA_VISIBLE_DEVICES="$U0" OMP_NUM_THREADS=4 PYTHONPATH="$S" TMPDIR=/tmp PYTHONDONTWRITEBYTECODE=1
$PY -W ignore "$O/trajectory_smooth_eval_20261212.py" \
  --results "$O/res_trunk_ep13_val.pkl" \
  --config "$S/configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_decodedkp_fw_n3pkg.py" \
  --gpu-metrics "$O/metrics_trunk_ep13_val.json" --tools-dir "$S/tools" \
  --out-dir "$O/tsm_trunk_ep13_val_v2" > "$O/trajectory_smooth_trunk_ep13_val_v2.log" 2>&1
rc=$?
echo "TSM DONE rc=$rc $(TZ=Asia/Shanghai date '+%m-%d %H:%M:%S')"
exit $rc
