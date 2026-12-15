#!/usr/bin/env bash
# Launch one frozen-producer detached-RSSM quality replication on an isolated GPU.
set -euo pipefail

SEED=${1:?usage: run_rssm_quality_ep24_three_producer_20261031.sh <0|1|2> <gpu> <port> [--resume-from CKPT]}
GPU=${2:?}
PORT=${3:?}
shift 3
ROOT=/home/lurui/workspace/R4Det
SNAP=/data/lurui/source/r4det_rssm_quality_ep24_three_20261031
BASE=/data/lurui/work_dirs/rssm_quality_ep24_threeproducer
WD=${BASE}_seed${SEED}_20261031

case "$SEED" in
  0) PRODUCER=/data/lurui/work_dirs/fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed0_20261022/epoch_24.pth ;;
  1) PRODUCER=/data/lurui/work_dirs/fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed1_20261027/epoch_24.pth ;;
  2) PRODUCER=/data/lurui/work_dirs/fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed2_20261028/epoch_24.pth ;;
  *) echo "invalid producer seed: $SEED" >&2; exit 2 ;;
esac
CFG_REL=configs/r4det/TJ4D-R4Det_rssm_quality_n3_bptt0_ep24_producer_seed${SEED}_4e_20261031.py
CFG=$SNAP/$CFG_REL

[[ -d "$SNAP" ]] || { echo "missing source snapshot: $SNAP" >&2; exit 1; }
if [[ ! -e "$SNAP/data" ]]; then
  ln -s "$ROOT/data" "$SNAP/data"
  echo "created data symlink: $SNAP/data -> $ROOT/data"
fi
[[ -s "$PRODUCER" ]] || { echo "missing producer: $PRODUCER" >&2; exit 1; }
[[ -s "$CFG" ]] || { echo "missing config: $CFG" >&2; exit 1; }
mkdir -p "$WD"
printf '%s\n' $$ > "$WD/launcher.pid"
cp "$CFG" "$WD/$(basename "$CFG")"

if [[ ! -s "$WD/launch_manifest.json" ]]; then
  /home/lurui/envs/miniforge3/envs/r4det/bin/python - "$SEED" "$GPU" "$PORT" "$PRODUCER" "$CFG_REL" "$CFG" "$WD" <<'PY'
import datetime, hashlib, json, os, subprocess, sys
seed, gpu, port, producer, cfg_rel, cfg, wd = sys.argv[1:]
def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()
snap = '/data/lurui/source/r4det_rssm_quality_ep24_three_20261031'
data = {
    'created_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
    'purpose': 'three frozen-producer detached-RSSM quality 4e replication',
    'producer_seed': int(seed),
    'gpu': int(gpu),
    'master_port': int(port),
    'producer_checkpoint': producer,
    'producer_checkpoint_sha256': sha(producer),
    'config': cfg_rel,
    'config_sha256': sha(cfg),
    'source_snapshot': snap,
    'source_commit': subprocess.check_output(['git', '-C', snap, 'rev-parse', 'HEAD'], text=True).strip(),
    'source_tree': subprocess.check_output(['git', '-C', snap, 'rev-parse', 'HEAD^{tree}'], text=True).strip(),
    'quality_training_seed': 0,
    'max_epochs': 4,
    'trainable_parameters': ['pts_bbox_head.conv_iou.weight', 'pts_bbox_head.conv_iou.bias', 'pts_bbox_head.rssm_quality_proj.0.weight', 'pts_bbox_head.rssm_quality_proj.2.weight', 'pts_bbox_head.rssm_quality_proj.2.bias'],
}
with open(os.path.join(wd, 'launch_manifest.json'), 'w') as f:
    json.dump(data, f, indent=2, sort_keys=True)
    f.write('\n')
PY
fi

RESUME_ARGS=()
if [[ ${1:-} == --resume-from ]]; then
  [[ -s ${2:-} ]] || { echo "resume checkpoint missing: ${2:-}" >&2; exit 1; }
  RESUME_ARGS=(--resume-from "$2")
fi

cd "$SNAP"
exec env \
  CUDA_VISIBLE_DEVICES="$GPU" NATTEN_LOG_LEVEL=critical \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 \
  /home/lurui/envs/miniforge3/envs/r4det/bin/python -u -m torch.distributed.launch \
    --nnodes=1 --node_rank=0 --master_addr=127.0.0.1 \
    --nproc_per_node=1 --master_port="$PORT" \
    tools/train_vod_runtime.py \
    --config "$CFG" \
    --seed 0 --launcher pytorch --detect-anomaly off --deterministic \
    --work-dir "$WD" "${RESUME_ARGS[@]}"
