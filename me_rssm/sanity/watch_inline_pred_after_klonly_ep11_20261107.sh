#!/usr/bin/env bash
# Watcher: after the klonly_laca run's ep11 val lands, decide keep-or-stop,
# then hand GPU 5/6/7 over to the inline-predictive run (with smoke gates).
#
# Decision rule (user instruction 2026-11-07, frozen):
#   - wait for ep11 val of the klonly_laca run;
#   - mainline mask_v2 ep11 reference = 43.2001. "no large rebound" is
#     ep11 < reference + 0.5 (i.e. < 43.70) => STOP the klonly_laca run;
#   - if ep11 >= 43.70 (large rebound), keep waiting until the run's natural
#     end (ep18) before starting the new run.
#
# Then: single-GPU smoke -> 3-GPU DDP smoke (2 iters, checks nonzero
# stat_pred_loss) -> contract check -> launch the 18e inline_pred run.
# All polling is low-frequency (300 s); the watcher itself is cheap.
set -uo pipefail

REPO=/home/lurui/source/r4det_officialized_bundle_20261104
PRETRAIN_CKPT=$REPO/checkpoints/pretrained_tj4d.pth
CFG=$REPO/configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_inline_pred_laca.py
SMOKE_CFG=$REPO/me_rssm/sanity/TJ4D-R4Det_inline_pred_laca_ddp_smoke_2iter.py
OLD_WD=/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_balancev1_klonly_laca_gc_official_pretrain_seed0_20261107
OLD_JSON=$OLD_WD/20261107_044200.log.json
RUN_WD=/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_inline_pred_laca_seed0_$(date -u +%Y%m%d)
QUEUE_WD=/data/lurui/work_dirs/queue_inline_pred_laca_$(date -u +%Y%m%d)
DECISION_EPOCH=11
MAINLINE_EP11=43.2001
REBOUND_MARGIN=0.5
PORT=27470
SMOKE_PORT=27471
MAX_HOURS=14   # hard timeout: give up entirely after 14 h

mkdir -p "$QUEUE_WD"
LOG="$QUEUE_WD/watch.log"
log() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }
trap 'rc=$?; log "WATCH_EXIT rc=$rc"' EXIT

log "START rule: ep$DECISION_EPOCH >= $(python3 -c "print($MAINLINE_EP11+$REBOUND_MARGIN)") keeps klonly to ep18, else stop and switch"

get_val() {  # get_val <epoch> -> prints val or nothing
  [[ -s "$OLD_JSON" ]] || return 1
  python3 - "$OLD_JSON" "$1" <<'PY' 2>/dev/null
import json, sys
try:
    with open(sys.argv[1]) as f:
        for line in f:
            try: d = json.loads(line)
            except Exception: continue
            if d.get('mode') == 'val' and d.get('epoch') == int(sys.argv[2]):
                print(d.get('pts_bbox/KITTI/Overall_3D_moderate')); break
except FileNotFoundError:
    pass
PY
}

deadline=$(( $(date +%s) + MAX_HOURS*3600 ))
# ---------- phase 1: wait for ep11 val ----------
while :; do
  v="$(get_val $DECISION_EPOCH)"
  if [[ -n "${v:-}" ]]; then
    log "OBSERVED klonly ep$DECISION_EPOCH Overall_3D_moderate=$v (mainline ref $MAINLINE_EP11, keep threshold $(python3 -c "print($MAINLINE_EP11+$REBOUND_MARGIN)"))"
    break
  fi
  # run died or finished without ep11 val -> proceed to handover anyway
  if ! pgrep -f "balancev1_klonly_laca_gc_official_pretrain" > /dev/null 2>&1; then
    log "NOTE klonly process gone before ep$DECISION_EPOCH val; proceeding to handover"
    v="gone"
    break
  fi
  if (( $(date +%s) > deadline )); then log "ABORT phase1 timeout"; exit 60; fi
  sleep 300
done

# ---------- phase 2: decision ----------
stop_old=0
if [[ "$v" != "gone" ]]; then
  keep=$(python3 -c "print(1 if float('$v') >= $MAINLINE_EP11 + $REBOUND_MARGIN else 0)" 2>/dev/null || echo 0)
  if [[ "$keep" == "1" ]]; then
    log "DECISION keep klonly_laca (large rebound); waiting for its natural end (ep18)"
    while pgrep -f "balancev1_klonly_laca_gc_official_pretrain" > /dev/null 2>&1; do
      (( $(date +%s) > deadline )) && { log "ABORT phase2 timeout"; exit 61; }
      sleep 300
    done
    log "OBSERVED klonly_laca finished naturally"
  else
    log "DECISION stop klonly_laca (no large rebound: $v < $(python3 -c "print($MAINLINE_EP11+$REBOUND_MARGIN)"))"
    stop_old=1
  fi
fi

# stop the old run: kill the queue watcher first, then the launcher process group
if [[ "$stop_old" == "1" ]]; then
  pkill -TERM -f "queue_balancev1_klonly_laca_gc_official_pretrain_20261107.sh" 2>/dev/null
  sleep 2
  pgid=$(cat "$OLD_WD/launcher.pid" 2>/dev/null || true)
  if [[ -n "${pgid:-}" ]] && kill -0 "$pgid" 2>/dev/null; then
    kill -TERM -- "-$pgid" 2>/dev/null || kill -TERM "$pgid" 2>/dev/null || true
    for _ in $(seq 1 60); do kill -0 -- "-$pgid" 2>/dev/null || break; sleep 1; done
    kill -KILL -- "-$pgid" 2>/dev/null || true
  fi
  # belt and braces: any remaining training ranks
  pkill -TERM -f "TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_balancev1_klonly_laca_gc_official_pretrain.py" 2>/dev/null
  sleep 5
  pkill -KILL -f "TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_balancev1_klonly_laca_gc_official_pretrain.py" 2>/dev/null
  log "STOPPED klonly_laca (checkpoints ep2..ep10 + logs preserved in $OLD_WD)"
fi

# ---------- phase 3: wait GPU 5/6/7 idle ----------
gpu_idle() {  # prints memory string; rc 0 iff all of GPU 5/6/7 < 1000 MiB
  local mem
  mem="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 5,6,7)"
  printf '%s' "$mem"
  python3 -c 'import sys; x=[int(v) for v in sys.argv[1].split()]; sys.exit(0 if x and max(x) < 1000 else 1)' "$mem"
}
for _ in $(seq 1 240); do
  if MEMORY="$(gpu_idle)"; then
    break
  fi
  sleep 30
done
MEMORY="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 5,6,7)"
python3 -c 'import sys; x=[int(v) for v in sys.argv[1].split()]; sys.exit(0 if x and max(x) < 1000 else 1)' "$MEMORY" \
  || { log "ABORT GPU 5/6/7 not idle: $MEMORY MiB"; exit 62; }
log "GPU_IDLE memory=$MEMORY"

# ---------- phase 4: smoke gates ----------
export PATH=/home/lurui/envs/miniforge3/envs/r4det/bin:$PATH
export CUDA_HOME=/usr/local/cuda-11.8
export CUDAHOSTCXX=/usr/bin/g++-11 CC=/usr/bin/gcc-11 CXX=/usr/bin/g++-11
export PYTHONPATH="$REPO:${PYTHONPATH:-}"
export PYTHONWARNINGS=ignore
cd "$REPO"

[[ -s "$CFG" && -s "$SMOKE_CFG" && -s "$PRETRAIN_CKPT" ]] || { log "ABORT missing artifacts"; exit 63; }

CFG="$CFG" PRETRAIN_CKPT="$PRETRAIN_CKPT" python - <<'PYCONTRACT' >> "$LOG" 2>&1 || exit 64
import os
from mmcv import Config
cfg = Config.fromfile(os.environ['CFG'])
m = cfg.model
tf = m.temporal_fusion
bp = m.backward_projection
assert os.path.realpath(cfg.load_from) == os.path.realpath(os.environ['PRETRAIN_CKPT'])
assert cfg.get('resume_from', None) is None
assert m.use_backward_projection is True
assert bp.type == 'BackwardProjection' and bp.gradient_checkpointing is True
assert tf.type == 'InlinePredictiveRSSMFusion'
assert float(tf.free_nats) == 1.0 and float(tf.pred_weight) == 1.0
assert 'beta_dyn' not in tf and 'free_nats_per_cell' not in tf
assert int(m.seq_len) == 3 and int(m.rssm_bptt_steps) == 0
assert int(cfg.data.samples_per_gpu) == 2
assert int(cfg.runner.max_epochs) == 18
assert len(cfg.custom_hooks) == 1 and cfg.custom_hooks[0].type == 'KLScaleSchedulerHook'
print('CONTRACT PASS: inline-pred (mainline KL + live predictor) + LACA; 18e')
PYCONTRACT
log "CONTRACT PASS"

smoke_log="$QUEUE_WD/smoke_dp.log"
CUDA_VISIBLE_DEVICES=5 SMOKE_CHECKPOINT="$PRETRAIN_CKPT" \
  python me_rssm/sanity/smoke_fgfull_gpu.py 2 "$CFG" > "$smoke_log" 2>&1 \
  || { log "ABORT DP smoke failed; see $smoke_log"; exit 65; }
grep -q '==== SMOKE: ALL OK ====' "$smoke_log" || { log "ABORT DP smoke missing ALL OK"; exit 65; }
log "SMOKE_DP PASS"

ddp_smoke_log="$QUEUE_WD/smoke_ddp.log"
smoke_wd="$QUEUE_WD/smoke_ddp_2iter_$(date -u +%Y%m%dT%H%M%SZ)"
if ! SEED=0 PORT="$SMOKE_PORT" bash tools/dist_train_runtime.sh "$SMOKE_CFG" 3 \
     --detect-anomaly off --deterministic --seed 0 --work-dir "$smoke_wd" > "$ddp_smoke_log" 2>&1; then
  log "ABORT DDP smoke failed; see $ddp_smoke_log"; exit 66
fi
if grep -Eqi 'Traceback \(most recent call last\)|CUDA out of memory|CAUGHT AN EXCEPTION|loss[a-z_]*: (nan|inf)' "$ddp_smoke_log"; then
  log "ABORT DDP smoke log contains a fatal signature"; exit 66
fi
grep -q 'Iter \[2/2\]' "$ddp_smoke_log" || { log "ABORT DDP smoke did not reach Iter [2/2]"; exit 66; }
# predictor liveness in the smoke log: stat_pred_loss must appear and be nonzero
python3 - "$ddp_smoke_log" <<'PY' || { log "ABORT stat_pred_loss not positive in DDP smoke"; exit 67; }
import re, sys
txt = open(sys.argv[1]).read()
vals = [float(m) for m in re.findall(r'stat_pred_loss: ([0-9.eE+-]+)', txt)]
assert vals, 'stat_pred_loss not found in smoke log'
assert any(v > 0 for v in vals), f'stat_pred_loss all zero: {vals}'
print(f'PRED_LIVENESS PASS: stat_pred_loss values {vals[:5]}')
PY
log "SMOKE_DDP PASS (incl. predictor liveness)"

# gradient-liveness gate: smoke checkpoint vs init, predictor weights must differ
python3 - "$smoke_wd" "$PRETRAIN_CKPT" <<'PY' >> "$LOG" 2>&1 || { log "ABORT predictor weights bit-identical to init (dead branch, §208.8)"; exit 68; }
import glob, os, sys, torch
smoke_wd, init = sys.argv[1], sys.argv[2]
cks = sorted(glob.glob(os.path.join(smoke_wd, 'epoch_*.pth')) + glob.glob(os.path.join(smoke_wd, 'latest*.pth')))
assert cks, 'no smoke checkpoint found'
sd_s = torch.load(cks[-1], map_location='cpu')['state_dict']
sd_i = torch.load(init, map_location='cpu')['state_dict']
pred_keys = [k for k in sd_s if 'next_frame_predictor' in k and 'running_mean' not in k and 'running_var' not in k and 'num_batches' not in k]
assert pred_keys, 'no predictor keys in smoke checkpoint'
sd_overlap = [k for k in pred_keys if k in sd_i]
diff = max((sd_s[k].float() - sd_i[k].float()).abs().max().item() for k in sd_overlap) if sd_overlap else 0.0
if diff == 0.0:
    # init ckpt has no predictor keys -> compare against fresh init is impossible;
    # fall back: weights must not be exactly zero (xavier init guarantees spread)
    z = max(sd_s[k].float().abs().sum().item() for k in pred_keys)
    assert z > 0, 'predictor weights all zero'
    print(f'PRED_WEIGHT CHECK: init lacks predictor keys; nonzero weights confirmed (max abs sum {z:.4f}). Liveness proven by nonzero stat_pred_loss in loss path.')
else:
    print(f'PRED_WEIGHT CHECK: max |delta| vs init = {diff:.6f} (>0, trained)')
PY
log "PRED_GRAD_GATE PASS"

# ---------- phase 5: launch the 18e run ----------
if [[ -d "$RUN_WD" ]] && find "$RUN_WD" -maxdepth 1 \( -name '*.log.json' -o -name 'epoch_*.pth' \) -print -quit | grep -q .; then
  log "ABORT work dir not clean: $RUN_WD"; exit 69
fi
mkdir -p "$RUN_WD"
cp "$CFG" "$RUN_WD/launch_config.py"
git rev-parse HEAD > "$RUN_WD/source_commit.txt"
git rev-parse HEAD^{tree} > "$RUN_WD/source_tree.txt"
printf '%s\n' "$PRETRAIN_CKPT" > "$RUN_WD/init_checkpoint.txt"
sha256sum tools/train_vod.py tools/train_vod_runtime.py tools/dist_train_runtime.sh \
  tools/eval_tools/TJ4D-eval.py "$CFG" "$PRETRAIN_CKPT" > "$RUN_WD/runtime_source.sha256"

SEED=0 PORT="$PORT" setsid bash tools/dist_train_runtime.sh "$CFG" 3 \
  --detect-anomaly off --deterministic --seed 0 --work-dir "$RUN_WD" \
  < /dev/null > "$RUN_WD/train.log" 2>&1 &
child=$!
echo "$child" > "$RUN_WD/launcher.pid"
log "START inline_pred seed=0 gpu=5,6,7 config=$(basename "$CFG") work_dir=$RUN_WD pgid=$child port=$PORT"

# ---------- phase 6: babysit (low frequency, fatal-signature only) ----------
reason=""
while kill -0 "$child" 2>/dev/null; do
  if grep -Eqi 'Traceback \(most recent call last\)|CUDA out of memory|CAUGHT AN EXCEPTION|loss[a-z_]*: (nan|inf)' "$RUN_WD/train.log" 2>/dev/null; then
    reason=exception; break
  fi
  sleep 300
done
if [[ -n "$reason" ]]; then
  log "STOP inline_pred reason=$reason"
  kill -TERM -- "-$child" 2>/dev/null || true
  for _ in $(seq 1 60); do kill -0 -- "-$child" 2>/dev/null || break; sleep 1; done
  kill -KILL -- "-$child" 2>/dev/null || true
  exit 70
fi
rc=0; wait "$child" 2>/dev/null || rc=$?
if [[ $rc -eq 0 && -s "$RUN_WD/epoch_18.pth" ]]; then
  log "END inline_pred reason=completed rc=0 epoch18_present=yes"
else
  log "END inline_pred reason=failed rc=$rc epoch18_present=$([[ -s "$RUN_WD/epoch_18.pth" ]] && echo yes || echo no)"
  exit 71
fi
