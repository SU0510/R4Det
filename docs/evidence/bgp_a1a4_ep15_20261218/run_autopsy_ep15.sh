#!/bin/bash
# a1a4 ep15 mechanism autopsy on GPU7 (2026-12-18).
# Stage 1: BGP probe ep15 (smoke 40f zero -> none parity gate vs train-log ep15 val -> zero -> swap)
# Stage 2: train-AP ep15 pairing (smoke 40f train40.pkl -> full 5706f train split, vs dkpdet ep15 79.32)
set -euo pipefail
SNAP=/data/lurui/source/r4det_a1a4_20261215
A_W=/data/lurui/work_dirs/a1a4_dkpdet_18e_seed0_gpu7_20261215
BGP_W=/data/lurui/work_dirs/bgp_a1a4_ep15_20261218
AP_W=/data/lurui/work_dirs/train_ap_signature_20261217
PY=/home/lurui/envs/miniforge3/envs/r4det/bin/python
CFG_SNAP=$SNAP/configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_decodedkp_a1a4_18e.py
CFG_DUMP=$A_W/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_decodedkp_a1a4_18e.py
CKPT=$A_W/epoch_15.pth
REF=39.9796
cd "$SNAP"
export PYTHONPATH="$SNAP"
export TMPDIR=/data/lurui/tmp
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128,garbage_collection_threshold:0.6
echo "=== autopsy start $(date -u '+%F %T UTC') CVD=${CUDA_VISIBLE_DEVICES:-unset} ==="

# --- Stage 1: BGP ep15 ---
echo "=== [1] BGP smoke 40f zero $(date -u '+%F %T UTC') ==="
"$PY" "$BGP_W/bgp_probe_a1a4.py" \
  --config "$CFG_SNAP" --ckpt "$CKPT" \
  --split val --mode zero --max-frames 40 --out-prefix "smoke_ep15_zero"

echo "=== [2] BGP none $(date -u '+%F %T UTC') ==="
"$PY" "$BGP_W/bgp_probe_a1a4.py" \
  --config "$CFG_SNAP" --ckpt "$CKPT" \
  --split val --mode none --out-prefix "bgp_a1a4_ep15_none"

"$PY" - "$BGP_W/bgp_a1a4_ep15_none_meta.json" "$REF" <<'EOF'
import json, sys
path, ref = sys.argv[1], float(sys.argv[2])
d = json.load(open(path))
v = float(d['metrics']['Overall_3D_moderate'])
diff = v - ref
print(f'[parity-gate] clean Overall={v:.4f} train-log ep15 ref={ref:.4f} diff={diff:+.4f} tol=0.60')
if abs(diff) > 0.60:
    print('[parity-gate] FAIL -> abort before zero/swap')
    sys.exit(2)
print('[parity-gate] PASS')
EOF

echo "=== [3] BGP zero $(date -u '+%F %T UTC') ==="
"$PY" "$BGP_W/bgp_probe_a1a4.py" \
  --config "$CFG_SNAP" --ckpt "$CKPT" \
  --split val --mode zero --out-prefix "bgp_a1a4_ep15_zero"

echo "=== [4] BGP swap $(date -u '+%F %T UTC') ==="
"$PY" "$BGP_W/bgp_probe_a1a4.py" \
  --config "$CFG_SNAP" --ckpt "$CKPT" \
  --split val --mode swap --out-prefix "bgp_a1a4_ep15_swap"

# --- Stage 2: train-AP ep15 ---
sleep 15
echo "=== [5] train-AP smoke 40f $(date -u '+%F %T UTC') ==="
CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" "$PY" tools/test_vod.py \
  --config "$CFG_DUMP" --checkpoint "$CKPT" \
  --out "$AP_W/res_smk_a15.pkl" --saveoutput "$AP_W/metrics_smk_a15.json" --eval bbox \
  --deterministic \
  --cfg-options data.test.ann_file="$AP_W/train40.pkl" \
                data.test_dataloader.samples_per_gpu=1 \
                data.test_dataloader.workers_per_gpu=4 \
  > "$AP_W/run_smk_a15.log" 2>&1
echo "smoke-a15 rc=0"

echo "=== [6] train-AP full 5706f $(date -u '+%F %T UTC') ==="
bash /home/lurui/workspace/R4Det/tools/train_ap_signature_20261217.sh \
  a15 "$SNAP" "$CFG_DUMP" "$CKPT" /data/TJ4D/TJ4D_infos_train.pkl "$CUDA_VISIBLE_DEVICES"

date -u '+%F %T UTC' > /data/lurui/work_dirs/a1a4_ep15_autopsy_20261218/DONE
echo "=== all done $(date -u '+%F %T UTC') ==="
