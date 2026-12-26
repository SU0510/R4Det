#!/bin/bash
# Attribute-wise geometry oracle on trunk ep13 val dump (CPU only). Environment fixed here, not on the command line.
set -uo pipefail
O=/data/lurui/work_dirs/generalization_gap_20261212; S=/data/lurui/source/r4det_n3v4_20261206
PY=/home/lurui/envs/miniforge3/envs/r4det/bin/python
cd "$S" || exit 2
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 PYTHONPATH="$S" TMPDIR=/tmp
$PY -W ignore "$O/geo_attr_oracle_20261212.py" \
  --results "$O/res_trunk_ep13_val.pkl" \
  --config "$S/configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_decodedkp_fw_n3pkg.py" \
  --gpu-metrics "$O/metrics_trunk_ep13_val.json" --tools-dir "$S/tools" \
  --out-dir "$O/geo_trunk_ep13_val" > "$O/geo_trunk_ep13_val.log" 2>&1
rc=$?
echo "GEO DONE rc=$rc $(TZ=Asia/Shanghai date '+%m-%d %H:%M:%S')"
exit $rc
