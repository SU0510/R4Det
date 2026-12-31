#!/bin/bash
# Deployable-mask conversion probe, trunk ep13, val 2040, GPU5, 2026-12-17.
# Arms (same code/config/ckpt/caliber):
#   none    clean reference (also produces the predicted boxes used by predbox)
#   radar   raw radar-return occupancy mask, dilate 1.0 m, zeros background
#   predbox clean predicted boxes (score>=0.10), dilate 1.0 m, zeros background
# Oracle reference from §315 (same ckpt/config/caliber):
#   clean 46.8579 (single-card bs2) / GT-oracle zero 49.5580 -> oracle gain +2.7001
set -euo pipefail
W=/data/lurui/work_dirs/bgp_deploy_20261217
PY=/home/lurui/envs/miniforge3/envs/r4det/bin/python
REPO=/home/lurui/workspace/R4Det
CFG=$REPO/configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_decodedkp_fw_n3pkg.py
CKPT=/data/lurui/work_dirs/trunk_laca_sgcb_dkp_fwn3pkg_18e_seed0_20261209/epoch_13.pth
REF_CLEAN=46.8579
cd "$REPO"
export PYTHONPATH="$REPO"
export TMPDIR=/data/lurui/tmp
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128,garbage_collection_threshold:0.6
exec >> "$W/run_all.log" 2>&1
echo "=== start $(date -u '+%F %T UTC') CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset} ==="

run_probe () {
  local mode=$1 prefix=$2; shift 2
  echo "=== mode=$mode prefix=$prefix start $(date -u '+%F %T UTC') ==="
  "$PY" "$W/bgp_deploy_probe.py" --config "$CFG" --ckpt "$CKPT" \
    --split val --mode "$mode" --out-prefix "$prefix" "$@"
  echo "=== mode=$mode done $(date -u '+%F %T UTC') ==="
}

run_probe none bgp_trunk_ep13_none

"$PY" - "$W/bgp_trunk_ep13_none_meta.json" "$REF_CLEAN" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1])); ref = float(sys.argv[2])
v = float(d['metrics']['Overall_3D_moderate']); diff = v - ref
print(f'[parity-gate] clean Overall={v:.4f} §315 ref={ref:.4f} diff={diff:+.4f} tol=0.60')
if abs(diff) > 0.60:
    print('[parity-gate] FAIL -> abort before deployable masks')
    sys.exit(2)
print('[parity-gate] PASS')
EOF

run_probe radar bgp_trunk_ep13_radar_m100

run_probe predbox bgp_trunk_ep13_predbox_t010 \
  --pred-source "$W/bgp_trunk_ep13_none_res.pkl" --score-thr 0.1

"$PY" - "$W" <<'EOF'
import json, os, sys
W = sys.argv[1]
def g(prefix):
    return json.load(open(os.path.join(W, prefix + '_meta.json')))
none = g('bgp_trunk_ep13_none')
radar = g('bgp_trunk_ep13_radar_m100')
pred = g('bgp_trunk_ep13_predbox_t010')
c = float(none['metrics']['Overall_3D_moderate'])
r = float(radar['metrics']['Overall_3D_moderate'])
p = float(pred['metrics']['Overall_3D_moderate'])
oracle = 49.5580
o_gain = oracle - float(none.get('ref_clean', 46.8579))
# paired clean is our own clean; use §315 clean-oracle gain +2.7001 as reference
o_gain_315 = 49.5580 - 46.8579
summary = dict(
    clean=c, radar=r, radar_delta=round(r - c, 4),
    predbox=p, predbox_delta=round(p - c, 4),
    oracle_ref=oracle, oracle_gain_315=round(o_gain_315, 4),
    radar_conversion=round((r - c) / o_gain_315, 3),
    predbox_conversion=round((p - c) / o_gain_315, 3),
    mask_keep=dict(radar=radar.get('mask_keep_frac'),
                   predbox=pred.get('mask_keep_frac')),
    fallback=dict(radar=radar.get('mask_fallback_no_box_frames'),
                  predbox=pred.get('mask_fallback_no_box_frames')),
)
print('[SUMMARY]', json.dumps(summary))
json.dump(summary, open(os.path.join(W, 'SUMMARY.json'), 'w'), indent=2)
EOF
date -u '+%F %T UTC' > "$W/DONE"
echo "=== all done $(date -u '+%F %T UTC') ==="
