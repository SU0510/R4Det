#!/usr/bin/env bash
# Watcher: after the inline_pred 18e run finishes on GPU 5/6/7, hand the
# GPUs over to the SGCB+LACA+BufferedPredictive run (with smoke gates).
#
# Handover rule (user instruction 2026-11-08): inline_pred runs to ep18
# (negative verdict already recorded); when it exits, start the new run.
# All polling is low-frequency (300 s).
set -uo pipefail

REPO=/data/lurui/source/r4det_laca_sgcb_20261105
INIT_CKPT=$REPO/checkpoints/pretrained_tj4d.pth
CFG=$REPO/configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_bufpred.py
SMOKE_CFG=$REPO/me_rssm/sanity/TJ4D-R4Det_laca_sgcb_bufpred_ddp_smoke_2iter.py
OLD_RUN_TAG="official_parity_N3_18e_rssm_bptt0_inline_pred_laca_seed0_20261107"
OLD_WD=/data/lurui/work_dirs/$OLD_RUN_TAG
RUN_WD=/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_laca_sgcb_bufpred_seed0_$(date -u +%Y%m%d)
QUEUE_WD=/data/lurui/work_dirs/queue_laca_sgcb_bufpred_$(date -u +%Y%m%d)
PORT=27473
SMOKE_PORT=27474
MAX_HOURS=12   # hard timeout for the HANDOVER phases only (not the babysit)

mkdir -p "$QUEUE_WD"
LOG="$QUEUE_WD/watch.log"
log() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }
trap 'rc=$?; log "WATCH_EXIT rc=$rc"' EXIT

log "START waiting for inline_pred (ep18) to finish; will hand GPU 5/6/7 to laca_sgcb_bufpred 18e"

deadline=$(( $(date +%s) + MAX_HOURS*3600 ))

# ---------- phase 1: wait for inline_pred to end ----------
while :; do
  if [[ -s "$OLD_WD/epoch_18.pth" ]]; then
    log "OBSERVED inline_pred completed (epoch_18.pth present)"
    break
  fi
  if ! pgrep -f "$OLD_RUN_TAG" > /dev/null 2>&1; then
    log "NOTE inline_pred process gone; epoch_18=$([[ -s "$OLD_WD/epoch_18.pth" ]] && echo present || echo MISSING); proceeding to handover anyway"
    break
  fi
  if (( $(date +%s) > deadline )); then log "ABORT phase1 timeout"; exit 60; fi
  sleep 300
done

# ---------- phase 2: wait GPU 5/6/7 idle ----------
for _ in $(seq 1 240); do
  MEM=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 5,6,7 2>/dev/null || echo "99999 99999 99999")
  if python3 - "$MEM" <<'PY' 2>/dev/null
import sys
x = [int(v) for v in sys.argv[1].split()]
sys.exit(0 if max(x) < 1000 else 1)
PY
  then break; fi
  sleep 30
done
MEM=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 5,6,7 2>/dev/null || echo "?")
python3 - "$MEM" <<'PY' || { log "ABORT GPU 5/6/7 not idle: $MEM MiB"; exit 62; }
import sys
x = [int(v) for v in sys.argv[1].split()]
sys.exit(0 if max(x) < 1000 else 1)
PY
log "GPU_IDLE memory=$MEM"

# ---------- phase 3: smoke gates ----------
export PATH=/home/lurui/envs/miniforge3/envs/r4det/bin:$PATH
export CUDA_HOME=/usr/local/cuda-11.8
export CUDAHOSTCXX=/usr/bin/g++-11 CC=/usr/bin/gcc-11 CXX=/usr/bin/g++-11
export PYTHONPATH="$REPO:${PYTHONPATH:-}"
export PYTHONWARNINGS=ignore
# OOM rescue (2026-11-08): first real run died in backward at 21.47GB
# allocated + 210MB request with 22.89GB reserved (1.42GB fragmentation
# gap). Cap the allocator's split threshold to reduce fragmentation and
# let the allocator proactively reclaim cached blocks before they
# fragment (gc threshold), keeping bs2 x GA2 (bs1 hits a hard BN1d
# batch-1 error in the depth net's mlp_input).
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128,garbage_collection_threshold:0.6
cd "$REPO"

[[ -s "$CFG" && -s "$SMOKE_CFG" && -e "$INIT_CKPT" ]] || { log "ABORT missing artifacts"; exit 63; }

CFG="$CFG" INIT_CKPT="$INIT_CKPT" python - <<'PYCONTRACT' >> "$LOG" 2>&1 || exit 64
import os
from mmcv import Config
cfg = Config.fromfile(os.environ['CFG'])
m = cfg.model
tf = m.temporal_fusion
bp = m.backward_projection
assert os.path.realpath(cfg.load_from) == os.path.realpath(os.environ['INIT_CKPT'])
assert cfg.get('resume_from', None) is None
assert m.use_backward_projection is True
assert bp.type == 'BackwardProjection' and bp.gradient_checkpointing is True
assert tf.type == 'BufferedPredictiveRSSMFusion'
assert float(tf.free_nats) == 1.0 and float(tf.pred_weight) == 1.0
assert tf.publish_aligned_states is True
assert 'beta_dyn' not in tf and 'free_nats_per_cell' not in tf
assert m.pts_bbox_head.type == 'SGCBAnchor3DHead'
assert int(m.seq_len) == 3 and int(m.rssm_bptt_steps) == 0
assert int(cfg.data.samples_per_gpu) == 2
assert int(cfg.optimizer_config.cumulative_iters) == 2
assert int(cfg.runner.max_epochs) == 18
assert len(cfg.custom_hooks) == 1 and cfg.custom_hooks[0].type == 'KLScaleSchedulerHook'
print('CONTRACT PASS: SGCB+LACA+BufferedPredictive (cross-frame residual, keep_pred_grad); 18e 3-GPU')
PYCONTRACT
log "CONTRACT PASS"

smoke_log="$QUEUE_WD/smoke_dp.log"
CUDA_VISIBLE_DEVICES=5 SMOKE_CHECKPOINT="$INIT_CKPT" \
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
# memory bound (2026-11-08 OOM lesson): the smoke peak guards against a
# regression vs the measured 21884 MiB (post transient-cut). The binding
# constraint after the allocator fixes is fragmentation, not allocated
# headroom (old fatal point ~22200 MiB allocated was inside 2.4 GiB
# physically free), so the bound sits just above the expected peak.
python3 - "$ddp_smoke_log" <<'PY' || { log "ABORT smoke memory above 22100 MiB bound"; exit 66; }
import re, sys
vals = [int(v) for v in re.findall(r'memory: (\d+)', open(sys.argv[1]).read())]
assert vals, 'no memory field in smoke log'
peak = max(vals)
print(f'SMOKE_MEMORY peak={peak} MiB (bound 22100)')
assert peak <= 22100
PY
# predictor liveness: stat_pred_loss must appear and be nonzero (cross-frame
# graph path live from iteration 1: frame1 keep_pred_grad -> frame2 scoring)
python3 - "$ddp_smoke_log" <<'PY' || { log "ABORT stat_pred_loss not positive in DDP smoke"; exit 67; }
import re, sys
txt = open(sys.argv[1]).read()
vals = [float(m) for m in re.findall(r'stat_pred_loss: ([0-9.eE+-]+)', txt)]
assert vals, 'stat_pred_loss not found in smoke log'
assert any(v > 0 for v in vals), f'stat_pred_loss all zero: {vals}'
print(f'PRED_LIVENESS PASS: stat_pred_loss values {vals[:5]}')
PY
log "SMOKE_DDP PASS (incl. cross-frame predictor liveness)"

# gradient-liveness gate: smoke checkpoint predictor weights nonzero
python3 - "$smoke_wd" <<'PY' >> "$LOG" 2>&1 || { log "ABORT predictor weights zero (dead branch)"; exit 68; }
import glob, os, sys, torch
smoke_wd = sys.argv[1]
cks = sorted(glob.glob(os.path.join(smoke_wd, 'epoch_*.pth')) + glob.glob(os.path.join(smoke_wd, 'latest*.pth')))
assert cks, 'no smoke checkpoint found'
sd = torch.load(cks[-1], map_location='cpu')['state_dict']
pred_keys = [k for k in sd if 'next_frame_predictor' in k and 'running_' not in k and 'num_batches' not in k]
assert pred_keys, 'no predictor keys in smoke checkpoint'
z = max(sd[k].float().abs().sum().item() for k in pred_keys)
assert z > 0, 'predictor weights all zero'
print(f'PRED_WEIGHT CHECK: {len(pred_keys)} predictor keys, max abs sum {z:.4f}')
PY
log "PRED_GRAD_GATE PASS"

# ---------- phase 4: launch the 18e run ----------
if [[ -d "$RUN_WD" ]] && find "$RUN_WD" -maxdepth 1 \( -name '*.log.json' -o -name 'epoch_*.pth' \) -print -quit | grep -q .; then
  log "ABORT work dir not clean: $RUN_WD"; exit 69
fi
mkdir -p "$RUN_WD"
cp "$CFG" "$RUN_WD/launch_config.py"
git rev-parse HEAD > "$RUN_WD/source_commit.txt"
printf '%s\n' "$INIT_CKPT" > "$RUN_WD/init_checkpoint.txt"
sha256sum tools/train_vod.py tools/train_vod_runtime.py tools/dist_train_runtime.sh \
  "$CFG" "$INIT_CKPT" > "$RUN_WD/runtime_source.sha256" 2>/dev/null || true

SEED=0 PORT="$PORT" setsid bash tools/dist_train_runtime.sh "$CFG" 3 \
  --detect-anomaly off --deterministic --seed 0 --work-dir "$RUN_WD" \
  < /dev/null > "$RUN_WD/train.log" 2>&1 &
child=$!
echo "$child" > "$RUN_WD/launcher.pid"
log "START laca_sgcb_bufpred seed=0 gpu=5,6,7 config=$(basename "$CFG") work_dir=$RUN_WD pgid=$child port=$PORT"

# ---------- phase 5: babysit (low frequency, fatal-signature only) ----------
reason=""
while kill -0 "$child" 2>/dev/null; do
  if grep -Eqi 'Traceback \(most recent call last\)|CUDA out of memory|CAUGHT AN EXCEPTION|loss[a-z_]*: (nan|inf)' "$RUN_WD/train.log" 2>/dev/null; then
    reason=exception; break
  fi
  sleep 300
done
if [[ -n "$reason" ]]; then
  log "STOP laca_sgcb_bufpred reason=$reason"
  kill -TERM -- "-$child" 2>/dev/null || true
  for _ in $(seq 1 60); do kill -0 -- "-$child" 2>/dev/null || break; sleep 1; done
  kill -KILL -- "-$child" 2>/dev/null || true
  exit 70
fi
rc=0; wait "$child" 2>/dev/null || rc=$?
if [[ $rc -eq 0 && -s "$RUN_WD/epoch_18.pth" ]]; then
  log "END laca_sgcb_bufpred reason=completed rc=0 epoch18_present=yes"
else
  log "END laca_sgcb_bufpred reason=failed rc=$rc epoch18_present=$([[ -s "$RUN_WD/epoch_18.pth" ]] && echo yes || echo no)"
  exit 71
fi
