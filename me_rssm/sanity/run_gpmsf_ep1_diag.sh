#!/usr/bin/env bash
# Short ep1-from-pretrained diagnostic arms for the section 104.20 question:
# "is the Oct-14 collapse flag-caused, or shared by every arm that runs on the
# current code / current entrypoint?"
#
# Usage: run_gpmsf_ep1_diag.sh <tag> <iters> <config> <mode>
#   mode = off | on | std | exec_off | exec_on
#     off  runtime entrypoint, --detect-anomaly off   (the Oct-14 protocol)
#     on   runtime entrypoint, --detect-anomaly on    (anomaly on, same wrapper)
#     std  tools/dist_train.sh (original entrypoint; train_vod.py enables
#          anomaly at import time)
#
# Runs the REAL training entrypoint (DDP3 on GPU 5/6/7, seed 0, deterministic,
# 24e schedule untouched, per-iteration logging) and stops its own process group
# once <iters> has been logged.  Nothing is validated, no checkpoint is
# expected, nothing is restarted.  Output: <wd>/iters.json + <wd>/train.log.
set -euo pipefail
cd /home/lurui/workspace/R4Det
source .envrc >/dev/null 2>&1
set -u
export CUDA_VISIBLE_DEVICES=5,6,7
TAG=${1:?tag}; ITERS=${2:?iters}; CFG=${3:?config}; MODE=${4:?off|on|std}
WD=/data/lurui/work_dirs/gpmsf_ep1_diag/$TAG
if [ -e "$WD" ]; then echo "ABORT: $WD exists" >&2; exit 1; fi
mkdir -p "$WD"
LOG="$WD/controller.log"
log() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }

for _ in $(seq 1 150); do
  if MEMORY="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 5,6,7)" \
     python -c 'import os,sys; x=[int(v) for v in os.environ["MEMORY"].split()]; sys.exit(0 if max(x) < 1000 else 1)' 2>/dev/null; then
    break
  fi
  sleep 2
done
git rev-parse HEAD > "$WD/source_commit.txt"

case "$MODE" in
  off)
    setsid bash tools/dist_train_runtime.sh "$CFG" 3 --detect-anomaly off --seed 0 \
      --deterministic --work-dir "$WD" --cfg-options log_config.interval=1 \
      < /dev/null > "$WD/train.log" 2>&1 &
    ;;
  on)
    setsid bash tools/dist_train_runtime.sh "$CFG" 3 --detect-anomaly on --seed 0 \
      --deterministic --work-dir "$WD" --cfg-options log_config.interval=1 \
      < /dev/null > "$WD/train.log" 2>&1 &
    ;;
  std)
    setsid bash tools/dist_train.sh "$CFG" 3 --seed 0 \
      --deterministic --work-dir "$WD" --cfg-options log_config.interval=1 \
      < /dev/null > "$WD/train.log" 2>&1 &
    ;;
  exec_off|exec_on)
    # Legacy exec semantics (__name__ == "__main__") with an explicit anomaly
    # mode: isolates "runpy wrapper" from "anomaly mode" (section 104.20).
    setsid bash me_rssm/sanity/dist_train_legacy_exec.sh "$CFG" 3 \
      --anomaly "${MODE#exec_}" --seed 0 \
      --deterministic --work-dir "$WD" --cfg-options log_config.interval=1 \
      < /dev/null > "$WD/train.log" 2>&1 &
    ;;
  *) echo "bad mode $MODE" >&2; exit 2;;
esac
CHILD=$!
log "START tag=$TAG mode=$MODE config=$CFG iters=$ITERS pgid=$CHILD"
reason=timeout
last=""
for _ in $(seq 1 $(( ITERS * 30 + 600 ))); do
  if ! kill -0 "$CHILD" 2>/dev/null; then reason=died; break; fi
  if grep -qE "Traceback \(most recent call last\)|CUDA out of memory|CAUGHT AN EXCEPTION" "$WD/train.log" 2>/dev/null; then
    reason=exception; break
  fi
  last=$(grep -oE "Epoch \[1\]\[[0-9]+/[0-9]+\]" "$WD/train.log" 2>/dev/null | tail -1 | sed -E 's/.*\[([0-9]+)\/.*/\1/' || true)
  if [ -n "${last:-}" ] && [ "$last" -ge "$ITERS" ]; then reason=reached_iters; break; fi
  sleep 1
done
log "STOP tag=$TAG mode=$MODE reason=$reason last_iter=${last:-none}"
kill -TERM -- "-$CHILD" 2>/dev/null || true
for _ in $(seq 1 40); do kill -0 -- "-$CHILD" 2>/dev/null || break; sleep 0.5; done
kill -KILL -- "-$CHILD" 2>/dev/null || true
wait "$CHILD" 2>/dev/null || true
python - "$WD" "$TAG" "$MODE" "$CFG" <<'PY'
import json, re, sys
from pathlib import Path
wd, tag, mode, cfg = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
rows = []
pat = re.compile(r'Epoch \[(\d+)\]\[(\d+)/(\d+)\]\s+(.*)')
for line in (wd / 'train.log').read_text(errors='ignore').splitlines():
    m = pat.search(line)
    if not m or 'INFO' not in line:
        continue
    row = dict(epoch=int(m.group(1)), iter=int(m.group(2)))
    for key, val in re.findall(r'([a-zA-Z_0-9]+): (-?[0-9.eE+]+)', m.group(4)):
        try:
            row[key] = float(val)
        except ValueError:
            pass
    rows.append(row)
out = dict(tag=tag, mode=mode, config=cfg, work_dir=str(wd), n_rows=len(rows), rows=rows)
(wd / 'iters.json').write_text(json.dumps(out, indent=1, sort_keys=True) + '\n')
print(f'{tag}: {len(rows)} iters logged, mode={mode}')
PY
log "SUMMARY written"
