#!/usr/bin/env bash
# Short A/B harness for the GP-MSF dense-vs-compact question (record 104.19).
#
# Usage: run_gpmsf_ab_short.sh <tag> <iters> <config> [extra dist_train args...]
#
# Runs the REAL training entrypoint (DDP3 on GPU 5/6/7, bs2, cum2, seed0,
# deterministic, 24e schedule untouched) with per-iteration logging and stops
# its own process group once iteration <iters> has been logged.  Nothing is
# validated, nothing is restarted, no checkpoint is expected.
#
# Purpose: establish whether the compacted route differs from the dense route
# in the first logged iterations (real forward/backward difference) or only
# after many steps (floating-point-order divergence).
set -euo pipefail
cd /home/lurui/workspace/R4Det
source .envrc >/dev/null 2>&1
set -u
export CUDA_VISIBLE_DEVICES=5,6,7
TAG=${1:?tag}; ITERS=${2:?iters}; CFG=${3:?config}; shift 3
WD=/data/lurui/work_dirs/gpmsf_ab_short/$TAG
if [ -e "$WD" ]; then echo "ABORT: $WD exists" >&2; exit 1; fi
mkdir -p "$WD"
LOG="$WD/controller.log"
log() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }
# extra cfg-options come in via AB_CFG_OPTIONS so the single --cfg-options list
# always carries the per-iteration logging override as well
read -ra EXTRA_CFG <<< "${AB_CFG_OPTIONS:-}"
setsid bash tools/dist_train_runtime.sh "$CFG" 3 --detect-anomaly off --seed 0 \
  --deterministic --work-dir "$WD" --cfg-options log_config.interval=1 "${EXTRA_CFG[@]}" "$@" \
  < /dev/null > "$WD/train.log" 2>&1 &
CHILD=$!
log "START tag=$TAG config=$CFG iters=$ITERS pgid=$CHILD extra_cfg=${AB_CFG_OPTIONS:-none} extra=$*"
reason=timeout
while kill -0 "$CHILD" 2>/dev/null; do
  if grep -qE "Traceback \(most recent call last\)|CUDA out of memory|CAUGHT AN EXCEPTION" "$WD/train.log"; then
    reason=exception; break
  fi
  last=$(grep -oE "Epoch \[1\]\[[0-9]+/[0-9]+\]" "$WD/train.log" | tail -1 | sed -E 's/.*\[([0-9]+)\/.*/\1/' || true)
  if [ -n "${last:-}" ] && [ "$last" -ge "$ITERS" ]; then reason=reached_iters; break; fi
  sleep 5
done
log "STOP tag=$TAG reason=$reason last_iter=${last:-none}"
kill -TERM -- "-$CHILD" 2>/dev/null || true
for _ in $(seq 1 40); do kill -0 -- "-$CHILD" 2>/dev/null || break; sleep 0.5; done
kill -KILL -- "-$CHILD" 2>/dev/null || true
wait "$CHILD" 2>/dev/null || true
python - "$WD" "$TAG" "$CFG" <<'PY'
import json, re, sys
from pathlib import Path
wd, tag, cfg = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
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
out = dict(tag=tag, config=cfg, work_dir=str(wd), n_rows=len(rows), rows=rows)
(wd / 'iters.json').write_text(json.dumps(out, indent=1, sort_keys=True) + '\n')
print(f'{tag}: {len(rows)} logged iterations; keys={sorted(k for k in rows[-1] if k not in ("epoch","iter"))[:8]}' if rows else f'{tag}: no rows')
PY
log "SUMMARY written"
