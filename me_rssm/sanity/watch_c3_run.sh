#!/usr/bin/env bash
# Overnight watchdog for the C3 24e formal run (docs/c3_height_binning_prereg_20261026.md).
#
# Every 10 minutes from cron, independent of the desktop client:
#   * run alive            -> append one status/budget line via c3height_watch.py
#   * ep24 reached         -> write DONE once and stop
#   * died before ep24     -> resume from the newest checkpoint (max 4 attempts),
#                             then record whether the relaunch stayed alive
#
# Resume uses --resume-from (optimizer + epoch counter), never load_from, so the
# LR schedule continues where it stopped instead of restarting at epoch 0.
set -uo pipefail
export PATH=/home/lurui/envs/miniforge3/envs/r4det/bin:$PATH

ROOT=/home/lurui/workspace/R4Det
# Overridable so the restart path can be exercised in tests without touching
# the live GPUs or the real ledger.
WD=${R4DET_C3_WD:-/data/lurui/work_dirs/fgfull_N3_no2d_igdr_bptt0_c3height24e_seed0_20261026}
LEDGER=$WD/night_watch_20261026.md
PROC=c3height_20261026.py
MAX_RESTARTS=4
PGREP=${R4DET_C3_PGREP:-pgrep}
LAUNCHER=${R4DET_C3_LAUNCHER:-$ROOT/me_rssm/sanity/launch_c3height_24e.sh}
RESTART_SLEEP=${R4DET_C3_RESTART_SLEEP:-25}

cd "$ROOT" || exit 0
mkdir -p "$WD"

stamp() { date -u +%H:%MZ; }

is_alive() {
    "$PGREP" -af "$PROC" | grep -v -e c3height_watch.py -e watch_c3_run.sh -e pgrep \
        | grep -q .
}

last_val_epoch() {
    python - "$WD" <<'PY'
import glob, json, os, sys
files = glob.glob(os.path.join(sys.argv[1], '*.log.json'))
last = 0
if files:
    with open(max(files, key=os.path.getsize)) as handle:
        for line in handle:
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if str(rec.get('mode', '')).startswith('val'):
                last = max(last, int(rec['epoch']))
print(last)
PY
}

if is_alive; then
    python me_rssm/sanity/c3height_watch.py --run-dir "$WD" --ledger "$LEDGER"
    exit 0
fi

# Not alive.  Finished runs and never-launched runs are not crashes.
if [[ -f $WD/epoch_24.pth ]]; then
    grep -q '| DONE |' "$LEDGER" 2>/dev/null \
        || echo "- $(stamp) | DONE | epoch_24.pth present, watchdog stops" >> "$LEDGER"
    exit 0
fi
val=$(last_val_epoch)
if (( val >= 24 )); then
    grep -q '| DONE |' "$LEDGER" 2>/dev/null \
        || echo "- $(stamp) | DONE | val ep24 present, watchdog stops" >> "$LEDGER"
    exit 0
fi
if [[ ! -f $WD/LAUNCHED ]]; then
    exit 0   # smoke/manual launch has not happened yet
fi

count=$(cat "$WD/.restarts" 2>/dev/null || echo 0)
count=${count//[^0-9]/}
count=${count:-0}
if (( count >= MAX_RESTARTS )); then
    grep -q 'GAVE UP' "$LEDGER" 2>/dev/null \
        || echo "- $(stamp) | GAVE UP | already restarted $count times, val<=ep$val> — needs a human decision, not another restart" >> "$LEDGER"
    exit 0
fi

ckpt=$WD/latest.pth
if [[ ! -e $ckpt ]]; then
    ckpt=$(ls -1 "$WD"/epoch_*.pth 2>/dev/null | sort -V | tail -1)
fi
if [[ -z ${ckpt:-} ]]; then
    grep -q 'RESTART-FAILED' "$LEDGER" 2>/dev/null \
        || echo "- $(stamp) | RESTART-FAILED | died at val<=ep$val> with no checkpoint to resume from" >> "$LEDGER"
    exit 0
fi

echo $(( count + 1 )) > "$WD/.restarts"
echo "- $(stamp) | RESTART #$((count + 1)) | died at val<=ep$val>, resuming from $(basename "$ckpt")" >> "$LEDGER"
setsid nohup "$LAUNCHER" --resume-from "$ckpt" \
    >> "$WD/watch_restart.log" 2>&1 < /dev/null &
sleep "$RESTART_SLEEP"
if is_alive; then
    echo "- $(stamp) | RESTART #$((count + 1)) | alive after relaunch" >> "$LEDGER"
else
    echo "- $(stamp) | RESTART #$((count + 1)) | relaunch did not stay alive; see watch_restart.log" >> "$LEDGER"
fi
exit 0
