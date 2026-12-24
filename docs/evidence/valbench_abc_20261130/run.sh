#!/bin/bash
set -u
SNAP=/data/lurui/source/r4det_laca_sgcb_20261105
OUT=/data/lurui/work_dirs/valbench_20261130
PY=/home/lurui/envs/miniforge3/envs/r4det/bin/python
CFG=$SNAP/configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_hz64_speed18e.py
CKPT=/data/lurui/work_dirs/sgcbv1_hz64_speed18e_gpu6_seed0_20261125/epoch_18.pth
UUIDS="GPU-8cf6856d-5bb8-c925-aff5-d958d84f7100,GPU-b28f81eb-66f2-b5c2-8250-58f93a3da380,GPU-cd0d2e3f-8511-a2a2-371d-035368a6c4cb,GPU-c2e369ef-161e-9a60-9bda-eca345b2726e"
cd "$SNAP"
cp mmdet3d/models/detectors/R4Det.py "$OUT/R4Det.py.bak_bench"
restore() { cp "$OUT/R4Det.py.bak_bench" "$SNAP/mmdet3d/models/detectors/R4Det.py"; echo "[bench] R4Det.py restored"; }
trap restore EXIT
set_ec() {  # $1 = on|off
  $PY - "$1" << 'PYEOF'
import sys
p = '/data/lurui/source/r4det_laca_sgcb_20261105/mmdet3d/models/detectors/R4Det.py'
s = open(p).read()
on = sys.argv[1] == 'on'
act = "        torch.cuda.empty_cache()\n"
com = "        # torch.cuda.empty_cache()  # bench-disabled\n"
if on:
    assert s.count(com) == 1, f'expect 1 commented, got {s.count(com)}'
    open(p, 'w').write(s.replace(com, act))
else:
    assert s.count(act) == 1, f'expect 1 active, got {s.count(act)}'
    open(p, 'w').write(s.replace(act, com))
PYEOF
}
run_group() {  # $1=name $2=bs $3=ec $4=port
  set_ec "$3"
  echo "[bench] group $1 bs=$2 ec=$3 start $(date +%s.%N)"
  t0=$(date +%s.%N)
  CUDA_VISIBLE_DEVICES="$UUIDS" TMPDIR=/tmp PYTHONPATH="$SNAP" \
    $PY -m torch.distributed.launch --nnodes=1 --node_rank=0 --nproc_per_node=4 --master_port=$4 \
    tools/test_vod.py --config "$CFG" --checkpoint "$CKPT" \
    --out "$OUT/res_$1.pkl" --saveoutput "$OUT/metrics_$1.json" --eval bbox \
    --launcher pytorch --deterministic --tmpdir "/tmp/valbench_collect_$1" \
    --cfg-options data.test_dataloader.samples_per_gpu=$2 data.test_dataloader.workers_per_gpu=4 \
    > "$OUT/run_$1.log" 2>&1
  rc=$?
  t1=$(date +%s.%N)
  echo "$1 bs=$2 ec=$3 rc=$rc wall=$(echo "$t1 $t0" | awk '{printf "%.1f", $1-$2}')s" >> "$OUT/timing.txt"
  echo "[bench] group $1 rc=$rc wall done"
}
run_group A 2 on  27730
run_group B 2 off 27731
run_group C 4 off 27732
restore
$PY "$OUT/compare.py" > "$OUT/compare_result.txt" 2>&1
echo "[bench] ALL DONE $(date +%s.%N)"
