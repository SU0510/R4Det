#!/usr/bin/env bash
# Serial, fail-closed controller for the preregistered matched GRU control.
#
# One DDP3 process occupies GPU 5,6,7 at a time.  A seed is accepted only after
# all three runtime receipts, the epoch-24 checkpoint and every validation
# record pass.  Any failure stops the chain; work directories are never
# overwritten and completed runs are never resumed as if they were unfinished.
set -uo pipefail

ROOT=/home/lurui/workspace/R4Det
SNAP=/data/lurui/source/r4det_b403963_20261022
CONFIG=$ROOT/configs/r4det/TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_temporal_baseline.py
BASE=/data/lurui/work_dirs/phase1_gru_3seed_serial_20261101
PREFLIGHT=$BASE/preflight_gpu5.json
CONTROLLER_LOG=$BASE/controller.log
STATUS=$BASE/status.json
PIDFILE=$BASE/controller.pid
LOCKFILE=$BASE/controller.lock
EXPECTED_COMMIT=b403963099c1f092c95182bc72bbdde9c85e83f1
EXPECTED_TREE=a6ae2f0bce276ddda119e01865105180d72e7d44
BASE_CONFIG_SHA=0c6b1799a6f4eebfcbc4a0585e92f458938e9399895177c1508406ad24ae9330
INIT_SHA=5e158ff5108bf120e9352a0918190e568c9bad9ae791e9eef598f3395754a09b
EXPECTED_CONFIG_SHA=2d92fdff412fa7b70b27af84c5d917b90c52fb82f8424ff21eebbae364a4e133
PYTHON=/home/lurui/envs/miniforge3/envs/r4det/bin/python

mkdir -p "$BASE"
exec 9>"$LOCKFILE"
if ! flock -n 9; then
  echo "controller already active: $LOCKFILE" >&2
  exit 0
fi
printf '%s\n' $$ > "$PIDFILE"

stamp() { date -u +%FT%TZ; }
log() { echo "$(stamp) $*" | tee -a "$CONTROLLER_LOG"; }
fail() {
  log "FAILED: $*"
  "$PYTHON" - "$STATUS" "$*" <<'PY' || true
import json, sys
json.dump({'status': 'FAILED', 'reason': sys.argv[2]}, open(sys.argv[1], 'w'), indent=2)
open(sys.argv[1], 'a').write('\n')
PY
  exit 1
}
trap 'rc=$?; if (( rc != 0 )); then log "CONTROLLER_EXIT rc=$rc"; fi' EXIT

export PATH=/home/lurui/envs/miniforge3/envs/r4det/bin:$PATH
export PYTHONWARNINGS=ignore
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$ROOT" || fail "cannot cd to $ROOT"

log "CONTROLLER_START pid=$$ source=$SNAP"
[[ "$(git -C "$SNAP" rev-parse HEAD)" == "$EXPECTED_COMMIT" ]] \
  || fail "source commit mismatch"
[[ "$(git -C "$SNAP" rev-parse 'HEAD^{tree}')" == "$EXPECTED_TREE" ]] \
  || fail "source tree mismatch"
git -C "$SNAP" diff --quiet && git -C "$SNAP" diff --cached --quiet \
  || fail "source tracked tree dirty"
[[ "$(sha256sum "$ROOT/configs/r4det/TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0.py" | cut -d' ' -f1)" == "$BASE_CONFIG_SHA" ]] \
  || fail "inherited corrected RSSM config hash mismatch"
[[ "$(sha256sum "$ROOT/checkpoints/pretrained_tj4d.pth" | cut -d' ' -f1)" == "$INIT_SHA" ]] \
  || fail "initialization hash mismatch"
[[ "$(sha256sum "$CONFIG" | cut -d' ' -f1)" == "$EXPECTED_CONFIG_SHA" ]] \
  || fail "GRU config hash mismatch"

"$PYTHON" - <<'PY' || fail "stage-0 closure evidence invalid"
import json
path = '/home/lurui/workspace/R4Det/docs/evidence/phase0_stage0_completion_20261101.json'
data = json.load(open(path))
decision = data.get('decision', '')
assert decision.startswith('STAGE0_CLOSED.'), decision
assert 'matched GRU/deterministic latent' in decision
PY
log "STAGE0_CLOSED confirmed"

# Reuse the already executed preflight only if every provenance and forward
# check is present.  Otherwise rerun it on GPU 5 before any training starts.
preflight_valid() {
  "$PYTHON" - "$PREFLIGHT" "$EXPECTED_CONFIG_SHA" "$EXPECTED_COMMIT" \
    "$EXPECTED_TREE" "$BASE_CONFIG_SHA" "$INIT_SHA" <<'PY'
import json, sys
path, cfg_sha, commit, tree, base_sha, init_sha = sys.argv[1:]
try:
    d = json.load(open(path))
except Exception:
    raise SystemExit(1)
checks = [
    d.get('status') == 'PREFLIGHT_OK',
    d.get('config_sha256') == cfg_sha,
    d.get('base_config_sha256') == base_sha,
    d.get('source_commit') == commit,
    d.get('source_tree') == tree,
    d.get('source_tracked_clean') is True,
    d.get('checkpoint_sha256') == init_sha,
    d.get('config_diff_paths_outside_treatment_and_hooks') == [],
    d.get('temporal_fusion_type') == 'TemporalDeformableFusionBaseline',
    d.get('seq_len') == 3,
    d.get('rssm_bptt_steps') == 0,
    d.get('custom_hooks') == [],
    set(('loss_cls', 'loss_bbox')).issubset(d.get('loss_keys', [])),
    d.get('finite_grad_tensors', 0) > 0,
    d.get('nonzero_grad_tensors', 0) > 0,
    d.get('val_samples') == 2040,
    len(d.get('val_boxes_per_sample', [])) >= 2,
    all(x > 0 for x in d.get('val_boxes_per_sample', [])),
]
raise SystemExit(0 if all(checks) else 1)
PY
}

if ! preflight_valid; then
  log "PREFLIGHT_RUN gpu=5"
  R4DET_SOURCE_ROOT="$SNAP" CUDA_VISIBLE_DEVICES=5 \
    "$PYTHON" "$ROOT/me_rssm/sanity/preflight_matched_gru_phase1.py" \
      --config "$CONFIG" --out "$PREFLIGHT" \
      >> "$BASE/preflight_gpu5.log" 2>&1 || fail "GPU-5 preflight failed"
  preflight_valid || fail "preflight did not record the frozen contract"
fi
log "PREFLIGHT_OK config_sha=$EXPECTED_CONFIG_SHA"

free_gpus() {
  local values max
  values=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits \
    -i 5,6,7 2>/dev/null | tr -d ' ') || return 1
  [[ $(wc -l <<<"$values") -eq 3 ]] || return 1
  max=$(sort -nr <<<"$values" | head -1)
  (( max < 1000 ))
}

wait_for_gpus() {
  local i
  for i in $(seq 1 60); do
    free_gpus && return 0
    log "GPU_WAIT used_mib=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 5,6,7 | paste -sd, -)"
    sleep 30
  done
  return 1
}

validate_run() {
  local seed=$1 wd=$2
  "$PYTHON" - "$seed" "$wd" "$EXPECTED_CONFIG_SHA" <<'PY'
import glob, json, os, sys
seed, wd, config_sha = int(sys.argv[1]), sys.argv[2], sys.argv[3]
ckpt = os.path.join(wd, 'epoch_24.pth')
assert os.path.isfile(ckpt) and os.path.getsize(ckpt) > 100 * 1024 * 1024, ckpt
receipts = sorted(glob.glob(os.path.join(wd, 'runtime_receipts', 'rank_*_pid_*.json')))
assert len(receipts) == 3, receipts
ranks = set()
for path in receipts:
    data = json.load(open(path))
    ranks.add(str(data.get('rank')))
    assert data.get('status') == 'completed', (path, data.get('status'))
    assert int(data.get('exit_code', -1)) == 0, (path, data.get('exit_code'))
    assert data.get('detect_anomaly_effective') is False, path
    assert data.get('detect_anomaly_requested') == 'off', path
    assert data.get('work_dir') == wd, path
    assert data.get('config_sha256') == config_sha, (path, data.get('config_sha256'))
assert ranks == {'0', '1', '2'}, ranks
records = {}
for path in glob.glob(os.path.join(wd, '*.log.json')):
    with open(path) as handle:
        for line in handle:
            try:
                record = json.loads(line)
            except Exception:
                continue
            if record.get('mode') == 'val' and 'epoch' in record:
                records[int(record['epoch'])] = record
missing = [epoch for epoch in range(1, 25) if epoch not in records]
assert not missing, missing
metric = 'pts_bbox/KITTI/Overall_3D_moderate'
missing = [epoch for epoch in range(12, 17)
           if metric not in records[epoch]]
assert not missing, missing
manifest = json.load(open(os.path.join(wd, 'run_manifest.json')))
assert manifest.get('seed') == seed
assert manifest.get('config_sha256') == config_sha
assert manifest.get('source_commit') == 'b403963099c1f092c95182bc72bbdde9c85e83f1'
assert manifest.get('source_tree') == 'a6ae2f0bce276ddda119e01865105180d72e7d44'
assert manifest.get('gpus') == [5, 6, 7]
print('RUN_VALID seed={} receipts=3 val_epochs=24 ckpt_epoch=24'.format(seed))
PY
}

make_manifest() {
  local seed=$1 wd=$2
  "$PYTHON" - "$seed" "$wd" "$CONFIG" "$EXPECTED_CONFIG_SHA" <<'PY'
import json, os, sys, time
seed, wd, config, config_sha = int(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
manifest = {
    'created_at_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
    'purpose': 'preregistered corrected-dataflow matched GRU control',
    'pair_id': 'n3_bptt0_matched_gru_seed{}_20261101'.format(seed),
    'arm': 'temporal_deformable_gru',
    'unique_variable': 'MotionAlignedRSSMFusion vs TemporalDeformableFusionBaseline; RSSM KL hook removed',
    'source_commit': 'b403963099c1f092c95182bc72bbdde9c85e83f1',
    'source_tree': 'a6ae2f0bce276ddda119e01865105180d72e7d44',
    'config': config,
    'config_sha256': config_sha,
    'source_checkpoint': 'checkpoints/pretrained_tj4d.pth',
    'source_checkpoint_sha256': '5e158ff5108bf120e9352a0918190e568c9bad9ae791e9eef598f3395754a09b',
    'gpus': [5, 6, 7],
    'ranks': 3,
    'seed': seed,
    'deterministic': True,
    'detect_anomaly': False,
    'model': 'N3 no2d noIGDR BPTT0 matched GRU',
    'max_epochs': 24,
    'checkpoint_interval': 2,
    'validation_interval': 1,
    'validation_frames_per_epoch': 2040,
}
with open(os.path.join(wd, 'run_manifest.json'), 'w') as handle:
    json.dump(manifest, handle, indent=2, sort_keys=True)
    handle.write('\n')
PY
}

PORTS=(39105 39106 39107)
for seed in 0 1 2; do
  wd="/data/lurui/work_dirs/fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_gru_seed${seed}_20261101"
  [[ ! -e "$wd" ]] || fail "refusing dirty/existing work dir: $wd"
  wait_for_gpus || fail "GPU 5/6/7 did not become free before seed $seed"
  mkdir -p "$wd"
  make_manifest "$seed" "$wd"
  log "TRAIN_START seed=$seed gpus=5,6,7 port=${PORTS[$seed]} wd=$wd"
  CUDA_VISIBLE_DEVICES=5,6,7 SEED="$seed" PORT="${PORTS[$seed]}" \
    bash "$SNAP/tools/dist_train_runtime.sh" "$CONFIG" 3 \
      --detect-anomaly off --deterministic --work-dir "$wd" \
      >> "$wd/driver.log" 2>&1
  rc=$?
  if (( rc != 0 )); then
    fail "seed $seed training exited rc=$rc"
  fi
  validate_run "$seed" "$wd" || fail "seed $seed artifact validation failed"
  log "TRAIN_DONE seed=$seed validated receipts=3 epochs=24"
done

ANALYSIS=$BASE/matched_gru_3seed_analysis.json
"$PYTHON" "$ROOT/tools/analyze_matched_gru_3seed.py" --out "$ANALYSIS" \
  >> "$BASE/analysis.log" 2>&1 || fail "preregistered analysis failed"
"$PYTHON" - "$STATUS" "$ANALYSIS" <<'PY'
import json, sys, time
analysis = json.load(open(sys.argv[2]))
status = {
    'status': 'DONE',
    'completed_at_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
    'analysis': sys.argv[2],
    'verdict': analysis.get('verdict'),
    'delta_mean': analysis.get('primary', {}).get('delta_mean'),
    'guard_ok': analysis.get('guard_ok'),
}
with open(sys.argv[1], 'w') as handle:
    json.dump(status, handle, indent=2, sort_keys=True)
    handle.write('\n')
PY
log "ALL_DONE verdict=$(grep -o '"verdict": "[^"]*"' "$ANALYSIS" | head -1)"
trap - EXIT
exit 0
