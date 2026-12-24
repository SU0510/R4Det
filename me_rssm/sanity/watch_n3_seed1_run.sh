#!/usr/bin/env bash
# Watchdog for the N3/BPTT0 seed-1 replicate (docs/n3_seed_replicate_prereg_20261027.md).
#
# Every 10 minutes from cron, independent of the desktop client:
#   * run alive        -> append one status/budget line to the ledger
#   * ep24 reached     -> write DONE once and stop
#   * died before ep24 -> resume from the newest checkpoint (max 4 attempts)
#
# Resume uses --resume-from (optimizer + epoch counter), never load_from, so the
# LR schedule continues instead of restarting at epoch 0.  Restart output goes
# to train_resume.log so the original train.log stays intact.
set -uo pipefail
export PATH=/home/lurui/envs/miniforge3/envs/r4det/bin:$PATH

ROOT=/home/lurui/workspace/R4Det
WD=${R4DET_SEED1_WD:-/data/lurui/work_dirs/fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed1_20261027}
LEDGER=${R4DET_WATCH_LEDGER:-$WD/night_watch_20261027.md}
PROC=${R4DET_SEED1_PROC:-seed1_20261027}
MAX_RESTARTS=4
PGREP=${R4DET_SEED1_PGREP:-pgrep}
LAUNCHER=${R4DET_SEED1_LAUNCHER:-$ROOT/me_rssm/sanity/run_n3_bptt0_seed1_24e_20261027.sh}
RESTART_SLEEP=${R4DET_SEED1_RESTART_SLEEP:-25}

cd "$ROOT" || exit 0
mkdir -p "$WD"

stamp() { date -u +%H:%MZ; }

if [[ -f "$WD/STOPPED_INTENTIONALLY" ]]; then
    grep -q 'INTENTIONALLY STOPPED' "$LEDGER" 2>/dev/null \
        || echo "- $(stamp) | INTENTIONALLY STOPPED | watcher exits" >> "$LEDGER"
    exit 0
fi

is_alive() {
    "$PGREP" -af "$PROC" | grep -v -e watch_n3_seed1_run.sh -e pgrep \
        | grep -q .
}

last_val() {
    python - "$WD" <<'PY'
import glob, json, os, re, sys
best = (0, '')
for path in glob.glob(os.path.join(sys.argv[1], '*.log.json')):
    with open(path) as handle:
        for line in handle:
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if str(rec.get('mode', '')).startswith('val'):
                ep = int(rec.get('epoch', 0))
                m = rec.get('pts_bbox/KITTI/Overall_3D_moderate')
                if isinstance(m, (int, float)) and (ep > best[0] or (ep == best[0] and m > best[1])):
                    best = (ep, round(float(m), 4))
print(best[0], best[1])
PY
}

if is_alive; then
    read -r ep m <<<"$(last_val)"
    prog=$(grep -o "Epoch \[[0-9]*\]\[[0-9]*/[0-9]*\]" "$WD/train.log" 2>/dev/null | tail -1)
    echo "- $(stamp) | alive | last val ep${ep:-0} ${m:-na} | ${prog:-starting}" >> "$LEDGER"
    exit 0
fi

if [[ -f $WD/epoch_24.pth ]]; then
    grep -q '| DONE |' "$LEDGER" 2>/dev/null \
        || echo "- $(stamp) | DONE | epoch_24.pth present, watchdog stops" >> "$LEDGER"
    exit 0
fi

read -r val vmetric <<<"$(last_val)"
if (( ${val:-0} >= 24 )); then
    grep -q '| DONE |' "$LEDGER" 2>/dev/null \
        || echo "- $(stamp) | DONE | val ep24 present, watchdog stops" >> "$LEDGER"
    exit 0
fi
if [[ ! -f $WD/LAUNCHED ]]; then
    exit 0
fi

count=$(cat "$WD/.restarts" 2>/dev/null || echo 0)
count=${count//[^0-9]/}
count=${count:-0}
if (( count >= MAX_RESTARTS )); then
    grep -q 'GAVE UP' "$LEDGER" 2>/dev/null \
        || echo "- $(stamp) | GAVE UP | restarted $count times, val<=ep${val:-0}> — needs a human decision" >> "$LEDGER"
    exit 0
fi

ckpt=$WD/latest.pth
if [[ ! -e $ckpt ]]; then
    ckpt=$(ls -1 "$WD"/epoch_*.pth 2>/dev/null | sort -V | tail -1)
fi
if [[ -z ${ckpt:-} ]]; then
    grep -q 'RESTART-FAILED' "$LEDGER" 2>/dev/null \
        || echo "- $(stamp) | RESTART-FAILED | died at val<=ep${val:-0}> with no checkpoint" >> "$LEDGER"
    exit 0
fi

echo $(( count + 1 )) > "$WD/.restarts"
echo "- $(stamp) | RESTART #$((count + 1)) | died at val<=ep${val:-0}>, resuming from $(basename "$ckpt")" >> "$LEDGER"
RESUME_LOG="$WD/train_resume.log" setsid nohup "$LAUNCHER" --resume-from "$ckpt" \
    >> "$WD/watch_restart.log" 2>&1 < /dev/null &
sleep "$RESTART_SLEEP"
if is_alive; then
    echo "- $(stamp) | RESTART #$((count + 1)) | alive after relaunch" >> "$LEDGER"
else
    echo "- $(stamp) | RESTART #$((count + 1)) | relaunch did not stay alive; see watch_restart.log" >> "$LEDGER"
fi
exit 0
