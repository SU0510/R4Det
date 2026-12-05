#!/usr/bin/env bash
# Pedestrian-only aligned-IoU quality head on a frozen corrected N3/BPTT0 producer.
set -euo pipefail
GPU=${1:-4}
PORT=${2:-29531}
[[ "$GPU" == "4" ]] || { echo "this experiment is GPU4-only" >&2; exit 2; }
ROOT=/home/lurui/workspace/R4Det
SNAP=/data/lurui/source/r4det_qonly_ep24_three_20261031
CFG_REL=configs/r4det/TJ4D-R4Det_ped_quality_qonly_n3_bptt0_ep24_producer_seed0_4e_20261103.py
PRODUCER=/data/lurui/work_dirs/fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed0_20261022/epoch_24.pth
WD=/data/lurui/work_dirs/ped_quality_qonly_ep24_seed0_20261103
CFG_SNAP=$SNAP/$CFG_REL
[[ -d "$SNAP" ]] || { echo "missing source snapshot: $SNAP" >&2; exit 1; }
[[ -s "$PRODUCER" ]] || { echo "missing producer: $PRODUCER" >&2; exit 1; }
if [[ ! -e "$SNAP/data" ]]; then ln -s "$ROOT/data" "$SNAP/data"; fi
mkdir -p "$SNAP/configs/r4det" "$WD"
cp "$ROOT/$CFG_REL" "$CFG_SNAP"
printf '%s\n' $$ > "$WD/launcher.pid"
cp "$CFG_SNAP" "$WD/$(basename "$CFG_SNAP")"
/home/lurui/envs/miniforge3/envs/r4det/bin/python - "$CFG_SNAP" "$PRODUCER" "$WD" "$SNAP" <<'MANIFEST'
import datetime, hashlib, json, os, subprocess, sys
cfg, producer, wd, snap = sys.argv[1:]
def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()
data = dict(
    created_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    purpose='Pedestrian-only aligned-IoU quality head on frozen N3/BPTT0 ep24 producer',
    gpu=4,
    producer_checkpoint=producer,
    producer_checkpoint_sha256=sha(producer),
    config=cfg,
    config_sha256=sha(cfg),
    source_snapshot=snap,
    source_commit=subprocess.check_output(['git', '-C', snap, 'rev-parse', 'HEAD'], text=True).strip(),
    source_tree=subprocess.check_output(['git', '-C', snap, 'rev-parse', 'HEAD^{tree}'], text=True).strip(),
    quality_training_seed=0,
    max_epochs=4,
    iou_score_classes=[0],
    trainable_parameters=['pts_bbox_head.conv_iou.weight', 'pts_bbox_head.conv_iou.bias'],
)
with open(os.path.join(wd, 'launch_manifest.json'), 'w') as f:
    json.dump(data, f, indent=2, sort_keys=True)
    f.write('\n')
MANIFEST
cd "$SNAP"
exec env CUDA_VISIBLE_DEVICES="$GPU" NATTEN_LOG_LEVEL=critical \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 \
  /home/lurui/envs/miniforge3/envs/r4det/bin/python -u -m torch.distributed.launch \
    --nnodes=1 --node_rank=0 --master_addr=127.0.0.1 \
    --nproc_per_node=1 --master_port="$PORT" \
    tools/train_vod_runtime.py \
    --config "$CFG_SNAP" --seed 0 --launcher pytorch --detect-anomaly off \
    --deterministic --work-dir "$WD"
