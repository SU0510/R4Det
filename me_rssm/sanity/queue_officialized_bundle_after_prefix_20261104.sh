#!/usr/bin/env bash
# Run the Officialized stack without PDF/IGDR/mask, using the initial head,
# on GPU 5/6/7 after the active training releases the devices. The canceled
# prefix-replicate queue is not a dependency (SKIP_PREFIX_WAIT=1).
set -euo pipefail

REPO=${REPO:-/home/lurui/source/r4det_officialized_bundle_20261104}
CFG=${CFG:-$REPO/configs/r4det/TJ4D-R4Det_fgfull_N3_2x4_18e_pretrained_v2_head_officialized_minus_pdf_igdr_bptt0.py}
BASE_CFG=${BASE_CFG:-$REPO/configs/r4det/TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0.py}
CURRENT_QUEUE_PID=${CURRENT_QUEUE_PID:-3617520}
SKIP_PREFIX_WAIT=${SKIP_PREFIX_WAIT:-0}
GPU_IDLE_WAIT_TRIES=${GPU_IDLE_WAIT_TRIES:-900}
PREFIX_SUPERVISOR_LOG=${PREFIX_SUPERVISOR_LOG:-/home/lurui/work_dirs/n3_prefix_serial_seed3407_42_workers4_20261104/supervisor.log}
QUEUE_WD=${QUEUE_WD:-/home/lurui/work_dirs/queue_officialized_minus_pdf_igdr_initial_head_after_prefix_20261104}
RUN_WD=${RUN_WD:-/data/lurui/work_dirs/fgfull_N3_officialized_minus_pdf_igdr_2dbbox_initialhead_depth_18e_seed0_20261104}
SOURCE_BASE_COMMIT=${SOURCE_BASE_COMMIT:-b403963099c1f092c95182bc72bbdde9c85e83f1}
PORT=${PORT:-27461}

mkdir -p "$QUEUE_WD"
LOG="$QUEUE_WD/queue.log"
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
trap 'rc=$?; log "QUEUE_EXIT rc=$rc"; exit $rc' EXIT

[[ -d "$REPO" ]] || { log "ABORT missing source snapshot: $REPO"; exit 1; }
[[ -s "$CFG" ]] || { log "ABORT missing config: $CFG"; exit 1; }
[[ -s "$BASE_CFG" ]] || { log "ABORT missing base config: $BASE_CFG"; exit 1; }
[[ -s "$REPO/checkpoints/pretrained_tj4d.pth" ]] || { log "ABORT missing pretrained checkpoint"; exit 1; }
[[ -s "$REPO/data/TJ4D/TJ4D_infos_train.pkl" ]] || { log "ABORT missing TJ4D train infos"; exit 1; }

if [[ "$SKIP_PREFIX_WAIT" == "1" ]]; then
  log "SKIP_PREFIX_WAIT canceled prefix queue is not a dependency"
else
  log "WAIT current_queue_pid=$CURRENT_QUEUE_PID prefix_supervisor_log=$PREFIX_SUPERVISOR_LOG"
  while kill -0 "$CURRENT_QUEUE_PID" 2>/dev/null; do
    sleep 60
  done
  sleep 30

  [[ -s "$PREFIX_SUPERVISOR_LOG" ]] || { log "ABORT prefix supervisor log missing"; exit 64; }
  tail -n 20 "$PREFIX_SUPERVISOR_LOG" | grep -q 'ALL_DONE seeds=3407 42' \
    || { log "ABORT prefix queue did not finish both seeds cleanly"; exit 64; }
  log "PREFIX_QUEUE_COMPLETE"
fi

export PATH=/home/lurui/envs/miniforge3/envs/r4det/bin:$PATH
export CUDA_HOME=/usr/local/cuda-11.8
export CUDAHOSTCXX=/usr/bin/g++-11 CC=/usr/bin/gcc-11 CXX=/usr/bin/g++-11
export CUDA_VISIBLE_DEVICES=5,6,7
export PYTHONPATH="$REPO:${PYTHONPATH:-}"
export PYTHONWARNINGS=ignore
cd "$REPO"

# Refuse to mix with any other live GPU workload.
for _ in $(seq 1 "$GPU_IDLE_WAIT_TRIES"); do
  if MEMORY="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 5,6,7)" \
     python -c 'import os,sys; x=[int(v) for v in os.environ["MEMORY"].split()]; sys.exit(0 if max(x) < 1000 else 1)' 2>/dev/null; then
    break
  fi
  sleep 2
done
MEMORY="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 5,6,7)"
MEMORY="$MEMORY" python -c 'import os,sys; x=[int(v) for v in os.environ["MEMORY"].split()]; sys.exit(0 if max(x) < 1000 else 1)' \
  || { log "ABORT GPU 5/6/7 not idle: $MEMORY MiB"; exit 65; }
log "GPU_IDLE memory=$MEMORY"

CFG="$CFG" BASE_CFG="$BASE_CFG" python - <<'PYCONTRACT'
import os
from mmcv import Config
cfg = Config.fromfile(os.environ["CFG"])
base_cfg = Config.fromfile(os.environ["BASE_CFG"])
m = cfg.model
base = base_cfg.model
assert m.RCFusion.type == "ConcatConvFusion", m.RCFusion.type
assert int(m.seq_len) == 3 and int(m.rssm_bptt_steps) == 0
# The defining exclusions are the two R4Det-specific modules.
assert m.use_backward_projection is False
assert m.get("backward_projection") is None
assert m.use_igdr is False
# Restore the shared SGDet3D-style paths and supervision.
assert m.use_sa_radarnet is True
assert m.depth_net.use_radar_depth is True
assert base.depth_net.use_radar_depth is False
for key in (
        "use_depth_supervision", "use_props_supervision",
        "use_msk2d_supervision"):
    assert getattr(m, key) is True, (key, getattr(m, key))
    assert getattr(m, key) == getattr(base, key), key
assert float(m.depth_net.loss_prob_weight) == 0.1
assert float(m.depth_net.loss_abs_weight) == 0.01
assert float(m.depth_net.loss_sam2_weight) == 0.02
assert float(m.depth_net.relative_loss_weight) == 0.04
assert m.proposal_layer is not None
assert m.rangeview_foreground is not None
assert m.img_rpn_head is not None and m.img_roi_head is not None
assert m.img_roi_head.bbox_head is not None
assert m.img_roi_head.mask_head is None
assert m.img_roi_head.mask_roi_extractor is None
assert int(m.pts_voxel_encoder.in_channels) == 6
# PDF removes its latter FRPN branch by design.
assert m.get("proposal_layer_latter") is None
# Restore the initial R4Det four-size / eight-anchor Anchor3DHead.
assert m.pts_bbox_head.get("anchor_class_mapping") is None
assert m.pts_bbox_head.get("ignore_dir_classes") == []
assert m.pts_bbox_head.get("use_iou_branch") is False
assert m.pts_bbox_head.get("shared_stem") is False
assert len(m.pts_bbox_head.anchor_generator.sizes) == 4
assert len(m.pts_bbox_head.anchor_generator.rotations) == 2
assert len(m.train_cfg.pts.assigner) == 4
assert all(
    step["type"] != "LoadVLSAMAnnotations"
    for step in cfg.data.train.dataset.pipeline)
for step in cfg.data.train.dataset.pipeline:
    if step["type"] == "CustomCollect3D2":
        assert "gt_masks" not in step["keys"]
assert int(cfg.data.train.dataset.seq_len) == 3
assert int(cfg.data.val.seq_len) == 3 and int(cfg.data.test.seq_len) == 3
assert int(cfg.data.samples_per_gpu) == 2
assert int(cfg.data.workers_per_gpu) == 2
assert cfg.optimizer_config.type == "GradientCumulativeOptimizerHook"
assert int(cfg.optimizer_config.cumulative_iters) == 2
assert int(cfg.checkpoint_config.interval) == 2
assert int(cfg.runner.max_epochs) == 18
compile(cfg.pretty_text, "<officialized-18e-pretty-text>", "exec")
assert cfg.optimizer.type == "AdamW"
assert float(cfg.optimizer.lr) == 2e-4
assert tuple(float(x) for x in cfg.optimizer.betas) == (0.95, 0.99)
assert float(cfg.optimizer.weight_decay) == 0.01
assert cfg.lr_config.policy == "CosineAnnealing"
assert cfg.lr_config.warmup is None
assert float(cfg.lr_config.min_lr_ratio) == 1e-5
assert int(cfg.custom_hooks[0].end_epoch) == 8
assert float(cfg.custom_hooks[0].end_value) == 1.0
print("CONTRACT PASS: GDC+SRP+2D bbox+full depth+initial head; no PDF/IGDR/mask; N3/BPTT0; workers2; official-lr; 18e; kl-ramp8")
PYCONTRACT

grep -q 'training_old_version.use_old_version()' tools/train_vod_runtime.py \
  || { log "ABORT runtime entrypoint lacks legacy flag fix"; exit 1; }
grep -q '@numba.jit(nopython=True)' tools/eval_tools/TJ4D-eval.py \
  || { log "ABORT numba-jit evaluator missing"; exit 1; }
git rev-parse --verify "$SOURCE_BASE_COMMIT" >/dev/null
printf '%s\n' "$(git rev-parse HEAD)" > "$QUEUE_WD/source_commit.txt"
printf '%s\n' "$(git rev-parse HEAD^{tree})" > "$QUEUE_WD/source_tree.txt"
sha256sum "$CFG" > "$QUEUE_WD/launch_config.sha256"

# Real-data smoke on one GPU before DDP. This exercises history-frame SRP,
# GDC, the 2D bbox branch, all depth losses, the initial 8-anchor head, and
# two real val forwards.
smoke_log="$QUEUE_WD/smoke.log"
if [[ ! -s "$QUEUE_WD/smoke.pass" ]]; then
  log "SMOKE start gpu=5 config=$(basename "$CFG")"
  CUDA_VISIBLE_DEVICES=5 python me_rssm/sanity/smoke_fgfull_gpu.py 2 "$CFG" \
    > "$smoke_log" 2>&1 || { log "ABORT smoke failed; see $smoke_log"; exit 66; }
  grep -q '==== SMOKE: ALL OK ====' "$smoke_log" \
    || { log "ABORT smoke missing ALL OK"; exit 66; }
  date -u +%FT%TZ > "$QUEUE_WD/smoke.pass"
  log "SMOKE PASS"
fi

if [[ -s "$RUN_WD/epoch_18.pth" ]]; then
  log "SKIP completed epoch18 already present: $RUN_WD"
  exit 0
fi
if [[ -d "$RUN_WD" ]] && find "$RUN_WD" -maxdepth 1 \( -name '*.log.json' -o -name 'epoch_*.pth' \) -print -quit | grep -q .; then
  log "ABORT work dir is not clean: $RUN_WD"
  exit 67
fi
mkdir -p "$RUN_WD"
cp "$CFG" "$RUN_WD/launch_config.py"
printf '%s\n' "$(git rev-parse HEAD)" > "$RUN_WD/source_commit.txt"
printf '%s\n' "$(git rev-parse HEAD^{tree})" > "$RUN_WD/source_tree.txt"
sha256sum tools/train_vod.py tools/train_vod_runtime.py tools/dist_train_runtime.sh tools/eval_tools/TJ4D-eval.py "$CFG" > "$RUN_WD/runtime_source.sha256"

SEED=0 PORT="$PORT" setsid bash tools/dist_train_runtime.sh "$CFG" 3 \
  --detect-anomaly off --deterministic --seed 0 --work-dir "$RUN_WD" \
  < /dev/null > "$RUN_WD/train.log" 2>&1 &
child=$!
echo "$child" > "$RUN_WD/launcher.pid"
echo "$child" > "$QUEUE_WD/current_launcher.pid"
log "START seed=0 gpu=5,6,7 config=$(basename "$CFG") work_dir=$RUN_WD pgid=$child port=$PORT"
: > "$RUN_WD/gpu_telemetry.csv"

reason=""
while kill -0 "$child" 2>/dev/null; do
  if grep -Eqi 'Traceback \(most recent call last\)|CUDA out of memory|CAUGHT AN EXCEPTION|loss[a-z_]*: (nan|inf)' "$RUN_WD/train.log"; then
    reason=exception
    break
  fi
  nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu \
    --format=csv,noheader -i 5,6,7 >> "$RUN_WD/gpu_telemetry.csv"
  sleep 30
done

if [[ -n "$reason" ]]; then
  log "STOP reason=$reason own_process_group_only=true"
  kill -TERM -- "-$child" 2>/dev/null || true
  for _ in $(seq 1 60); do
    kill -0 -- "-$child" 2>/dev/null || break
    sleep 0.5
  done
  kill -KILL -- "-$child" 2>/dev/null || true
fi

rc=0
wait "$child" 2>/dev/null || rc=$?
[[ -z "$reason" ]] || rc=1
if [[ $rc -eq 0 && -s "$RUN_WD/epoch_18.pth" ]]; then
  log "END reason=completed rc=0 epoch18_present=yes"
else
  log "END reason=failed rc=$rc epoch18_present=$([[ -s "$RUN_WD/epoch_18.pth" ]] && echo yes || echo no)"
  exit 68
fi
