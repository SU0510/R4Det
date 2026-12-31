#!/usr/bin/env bash
# Idempotent supervisor for one candidate-local RSSM-residual run: restart
# training, verify frozen tensors, then run Q-off/Q-on evaluation on the same GPU.
set -uo pipefail

SEED=${1:?usage: supervise_rssm_quality_candidate_local_ep24_three_producer_20261031.sh <0|1|2>}
case "$SEED" in
  0) GPU=5; PORT=38741; QONLY=/data/lurui/work_dirs/qonly_ep24_threeproducer_seed0_20261031/epoch_4.pth ;;
  1) GPU=6; PORT=38742; QONLY=/data/lurui/work_dirs/qonly_ep24_threeproducer_seed1_20261031/epoch_4.pth ;;
  2) GPU=7; PORT=38743; QONLY=/data/lurui/work_dirs/qonly_ep24_threeproducer_seed2_20261031/epoch_4.pth ;;
  *) echo "invalid producer seed: $SEED" >&2; exit 2 ;;
esac

ROOT=/home/lurui/workspace/R4Det
SNAP=/data/lurui/source/r4det_rssm_quality_candidate_local_ep24_three_20261031
BASE=/data/lurui/work_dirs/rssm_quality_candidate_local_ep24_threeproducer
WD=${BASE}_seed${SEED}_20261031
EVAL=${BASE}_seed${SEED}_eval_20261031
RUN=$ROOT/me_rssm/sanity/run_rssm_quality_candidate_local_ep24_three_producer_20261031.sh
QONLY_EVAL=/data/lurui/work_dirs/qonly_ep24_threeproducer_seed${SEED}_eval_20261031/${SEED}_qon/result.json
CFG_REL=configs/r4det/TJ4D-R4Det_rssm_quality_candidate_local_n3_bptt0_ep24_producer_seed${SEED}_4e_20261031.py
CFG=$SNAP/$CFG_REL
PY=/home/lurui/envs/miniforge3/envs/r4det/bin/python
LOG=$WD/supervisor.log
MAX_ATTEMPTS=4

mkdir -p "$WD" "$EVAL"
exec 9>"$WD/.supervisor_v2.lock"
flock -n 9 || exit 0
printf '%s\n' $$ > "$WD/supervisor.pid"
stamp() { date -u +%FT%TZ; }
log() { echo "$(stamp) $*" | tee -a "$LOG"; }

training_alive() {
  pgrep -f "[t]ools/train_vod_runtime.py.*--work-dir $WD" >/dev/null 2>&1
}

runtime_completed() {
  "$PY" - "$WD" <<'PY'
import glob, json, os, sys
wd = sys.argv[1]
if not os.path.isfile(os.path.join(wd, 'epoch_4.pth')):
    raise SystemExit(1)
receipts = sorted(glob.glob(os.path.join(wd, 'runtime_receipts', 'rank_0_pid_*.json')), key=os.path.getmtime, reverse=True)
for path in receipts:
    try:
        data = json.load(open(path))
    except Exception:
        continue
    if data.get('status') == 'completed' and int(data.get('exit_code', -1)) == 0:
        print(path)
        raise SystemExit(0)
raise SystemExit(1)
PY
}

latest_checkpoint() {
  local latest=$WD/latest.pth
  if [[ -e $latest ]]; then
    readlink -f "$latest"
    return
  fi
  ls -1 "$WD"/epoch_*.pth 2>/dev/null | sort -V | tail -1 || true
}

launch_training() {
  local attempt ckpt args
  attempt=$(cat "$WD/.attempts" 2>/dev/null || echo 0)
  attempt=$((attempt + 1))
  printf '%s\n' "$attempt" > "$WD/.attempts"
  if (( attempt > MAX_ATTEMPTS )); then
    log "FAILED training attempts=$((attempt - 1)) exceeded max=$MAX_ATTEMPTS"
    touch "$WD/FAILED"
    return 1
  fi
  ckpt=$(latest_checkpoint)
  args=()
  [[ -z ${ckpt:-} ]] || args=(--resume-from "$ckpt")
  log "TRAIN_LAUNCH attempt=$attempt/$MAX_ATTEMPTS gpu=$GPU resume=${ckpt:-scratch}"
  setsid nohup "$RUN" "$SEED" "$GPU" "$PORT" "${args[@]}" \
    >> "$WD/train.console.log" 2>&1 < /dev/null 9>&- &
  sleep 45
  if training_alive; then
    log "TRAIN_ALIVE attempt=$attempt pid=$(pgrep -f "[t]ools/train_vod_runtime.py.*--work-dir $WD" | head -1)"
    return 0
  fi
  log "TRAIN_EXITED_EARLY attempt=$attempt"
  return 0
}

while true; do
  if [[ -f "$WD/TRAIN_DONE" ]]; then
    break
  fi
  if training_alive; then
    step=$(grep -oE 'Epoch \[[0-9]+\]\[[0-9]+/5706\]' "$WD"/2026*.log 2>/dev/null | tail -1 || true)
    latest=$(readlink "$WD/latest.pth" 2>/dev/null || true)
    log "TRAIN_RUNNING step=${step:-starting} latest=${latest:-none} gpu=$GPU"
    sleep 300
    continue
  fi
  if runtime_completed >/dev/null 2>&1; then
    log "TRAIN_COMPLETED receipt=$(runtime_completed)"
    break
  fi
  launch_training || exit 1
done

if [[ ! -f "$WD/TRAIN_DONE" ]]; then
  Q=$WD/epoch_4.pth
  [[ -s $Q ]] || { log "FAILED missing epoch_4.pth"; touch "$WD/FAILED"; exit 1; }
  if ! "$PY" - "$QONLY" "$Q" "$WD/checkpoint_equivalence.json" <<'PY'
import json, sys, torch
src, q, out = sys.argv[1:]
a = torch.load(src, map_location='cpu')['state_dict']
b = torch.load(q, map_location='cpu')['state_dict']
residual_keys = {'pts_bbox_head._iou3d_supervised_batches', 'pts_bbox_head.rssm_quality_proj.0.weight', 'pts_bbox_head.rssm_quality_proj.2.weight'}
ac = {k: v for k, v in a.items() if k not in residual_keys}
bc = {k: v for k, v in b.items() if k not in residual_keys}
assert ac.keys() == bc.keys(), (len(ac), len(bc), sorted(ac.keys() ^ bc.keys())[:10])
bad = [k for k in ac if ac[k].shape != bc[k].shape or not torch.equal(ac[k], bc[k])]
result = {
    'source_qonly': src,
    'additive_epoch4': q,
    'common_frozen_tensors': len(ac),
    'common_frozen_tensors_bit_equal': not bad,
    'frozen_tensors_changed': len(bad),
    'changed_keys': bad,
    'residual_keys': sorted(residual_keys),
    'conv_iou_preserved': (
        torch.equal(a['pts_bbox_head.conv_iou.weight'], b['pts_bbox_head.conv_iou.weight'])
        and torch.equal(a['pts_bbox_head.conv_iou.bias'], b['pts_bbox_head.conv_iou.bias'])),
}
with open(out, 'w') as f:
    json.dump(result, f, indent=2)
    f.write('\n')
print('CHECKPOINT_OK', len(ac), len(bad))
raise SystemExit(1 if bad else 0)
PY
  then
    log "FAILED frozen tensor equivalence"
    touch "$WD/FAILED"
    exit 1
  fi
  log "TRAIN_DONE checkpoint_equivalence=$(cat "$WD/checkpoint_equivalence.json" | tr -d '\n')"
  touch "$WD/TRAIN_DONE"
fi

result_valid() {
  "$PY" - "$1" <<'PY'
import json, math, sys
try:
    data = json.load(open(sys.argv[1]))
except Exception:
    raise SystemExit(1)
keys = [k for k in data if k.startswith('pts_bbox/KITTI/')]
raise SystemExit(0 if len(keys) == 81 and all(
    math.isfinite(data[k]) for k in keys) else 1)
PY
}

run_eval() {
  local name=$1 fusion=$2 context_mode=${3:-real} out=$EVAL/$1 ckpt=$WD/epoch_4.pth
  if [[ -s $out/result.json && -s $out/predictions.pkl ]] && result_valid "$out/result.json"; then
    log "EVAL_SKIP name=$name existing_valid=true"
    return 0
  fi
  mkdir -p "$out"
  log "EVAL_START name=$name gpu=$GPU fusion=$fusion context_mode=$context_mode"
  env CUDA_VISIBLE_DEVICES="$GPU" NATTEN_LOG_LEVEL=critical \
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 \
    "$PY" -u tools/test_vod.py \
      --config "$CFG" --checkpoint "$ckpt" \
      --launcher none --gpu-id 0 --eval bbox --deterministic --seed 0 \
      --cfg-options model.pts_bbox_head.iou_score_fusion="$fusion" \
        model.pts_bbox_head.rssm_quality_context_mode="$context_mode" \
        data.test_dataloader.samples_per_gpu=4 data.test_dataloader.workers_per_gpu=2 \
      --out "$out/predictions.pkl" --saveoutput "$out/result.json" \
      >> "$out/eval.log" 2>&1
  result_valid "$out/result.json" || { log "FAILED eval invalid name=$name"; touch "$EVAL/FAILED"; return 1; }
  sha256sum "$out/result.json" "$out/predictions.pkl" > "$out/SHA256SUMS"
  log "EVAL_DONE name=$name result_sha256=$(awk 'NR==1{print $1}' "$out/SHA256SUMS")"
}

cd "$SNAP"
result_valid "$QONLY_EVAL" || {
  log "FAILED missing/invalid Q-only reference: $QONLY_EVAL"
  touch "$EVAL/FAILED"
  exit 1
}
run_eval "${SEED}_qoff" False real || exit 1
run_eval "${SEED}_zero" True zero || exit 1
run_eval "${SEED}_shift" True shift || exit 1
run_eval "${SEED}_real" True real || exit 1
"$PY" - "$EVAL/${SEED}_qoff/result.json" "$EVAL/${SEED}_zero/result.json" "$EVAL/${SEED}_shift/result.json" "$EVAL/${SEED}_real/result.json" "$QONLY_EVAL" "$EVAL/summary.json" <<'PY'
import json, statistics, sys
qoff_path, zero_path, shift_path, real_path, qonly_path, out = sys.argv[1:]
raw = {
    'qoff': json.load(open(qoff_path)),
    'zero': json.load(open(zero_path)),
    'shift': json.load(open(shift_path)),
    'real': json.load(open(real_path)),
    'qonly': json.load(open(qonly_path)),
}
keys = [k for k in raw['qoff'] if k.startswith('pts_bbox/KITTI/')]
assert len(keys) == 81
assert all(len([k for k in raw[name] if k.startswith('pts_bbox/KITTI/')]) == 81
           for name in raw)
comparisons = {
    'real_vs_qoff': ('qoff', 'real'),
    'real_vs_zero': ('zero', 'real'),
    'real_vs_shift': ('shift', 'real'),
    'zero_vs_qoff': ('qoff', 'zero'),
    'zero_vs_qonly': ('qonly', 'zero'),
}
headline_keys = {
    'overall_3d_moderate': 'pts_bbox/KITTI/Overall_3D_moderate',
    'overall_bev_moderate': 'pts_bbox/KITTI/Overall_BEV_moderate',
    'overall_2d_moderate': 'pts_bbox/KITTI/Overall_2D_moderate',
    'car_3d_moderate_strict': 'pts_bbox/KITTI/Car_3D_moderate_strict',
    'truck_3d_moderate_strict': 'pts_bbox/KITTI/Truck_3D_moderate_strict',
    'pedestrian_3d_moderate_strict': 'pts_bbox/KITTI/Pedestrian_3D_moderate_strict',
    'cyclist_3d_moderate_strict': 'pts_bbox/KITTI/Cyclist_3D_moderate_strict',
}
summary = {
    'primary_comparison': 'real_vs_zero',
    'qonly_reference': qonly_path,
    'comparisons': {},
}
for comp, (base_name, new_name) in comparisons.items():
    a, b = raw[base_name], raw[new_name]
    rows = {k: {'base': a[k], 'new': b[k], 'delta': b[k] - a[k]}
            for k in keys}
    ds = [rows[k]['delta'] for k in keys]
    summary['comparisons'][comp] = {
        'headline': {name: rows[key] for name, key in headline_keys.items()},
        'all_81_ap': rows,
        'n': len(ds),
        'positive': sum(x > 0 for x in ds),
        'negative': sum(x < 0 for x in ds),
        'mean_delta': round(statistics.mean(ds), 4),
        'median_delta': round(statistics.median(ds), 4),
    }
with open(out, 'w') as f:
    json.dump(summary, f, indent=2, sort_keys=True)
    f.write('\n')
print(json.dumps({name: summary['comparisons'][name]['headline'][
    'overall_3d_moderate'] for name in comparisons}, indent=2))
PY
rc=$?
if (( rc != 0 )); then
  log "FAILED summary rc=$rc"
  touch "$EVAL/FAILED"
  exit 1
fi
log "ALL_DONE gpu=$GPU qoff=$EVAL/${SEED}_qoff zero=$EVAL/${SEED}_zero shift=$EVAL/${SEED}_shift real=$EVAL/${SEED}_real"
touch "$EVAL/DONE" "$WD/DONE"
