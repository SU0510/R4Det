#!/usr/bin/env bash
# Watch the Doppler action gate and stop the owned training PGID after a
# completed ep6 validation + epoch_6.pth. Resume from latest.pth on early death.
set -uo pipefail
export PATH=/home/lurui/envs/miniforge3/envs/r4det/bin:$PATH

ROOT=/home/lurui/workspace/R4Det
WD=${R4DET_DOPPLER_WD:-/data/lurui/work_dirs/motion_doppler_action_6e_gate_20261030}
PROC=${R4DET_DOPPLER_PROC:-motion_doppler_action_6e_gate_20261030}
LAUNCHER=${R4DET_DOPPLER_LAUNCHER:-$ROOT/me_rssm/sanity/run_doppler_action_6e_seed0_20261030.sh}
LEDGER=${R4DET_DOPPLER_LEDGER:-$WD/watch_20261030.md}
MAX_RESTARTS=${R4DET_DOPPLER_MAX_RESTARTS:-4}
RESTART_SLEEP=${R4DET_DOPPLER_RESTART_SLEEP:-25}

cd "$ROOT" || exit 0
mkdir -p "$WD"
stamp() { date -u +%H:%MZ; }

if [[ -f "$WD/EP6_GATE_READY" ]]; then
  grep -q 'EP6 GATE READY' "$LEDGER" 2>/dev/null \
    || echo "- $(stamp) | EP6 GATE READY | watchdog exits" >> "$LEDGER"
  exit 0
fi
if [[ -f "$WD/STOPPED_INTENTIONALLY" ]]; then
  grep -q 'INTENTIONALLY STOPPED' "$LEDGER" 2>/dev/null \
    || echo "- $(stamp) | INTENTIONALLY STOPPED | watcher exits" >> "$LEDGER"
  exit 0
fi

is_alive() {
  pgrep -af "$PROC" | grep -v -e watch_doppler_action_ep6.sh -e pgrep | grep -q .
}

last_val_epoch() {
  python - "$WD" <<'PY'
import glob, json, os, sys
last = 0
for path in glob.glob(os.path.join(sys.argv[1], '*.log.json')):
    with open(path) as handle:
        for line in handle:
            try:
                record = json.loads(line)
            except Exception:
                continue
            if str(record.get('mode', '')).startswith('val'):
                last = max(last, int(record.get('epoch', 0)))
print(last)
PY
}

val_ep=$(last_val_epoch)
if (( val_ep >= 6 )) && [[ -s "$WD/epoch_6.pth" ]]; then
  launcher_pid=$(pgrep -f "torch.distributed.launch.*$WD" | head -1 || true)
  if [[ -n ${launcher_pid:-} ]]; then
    pgid=$(ps -o pgid= -p "$launcher_pid" | tr -d ' ')
    if [[ -n ${pgid:-} ]]; then
      echo "- $(stamp) | EP6 GATE READY | val=$val_ep epoch_6.pth present; TERM pgid=$pgid" >> "$LEDGER"
      printf 'stopped_at_utc=%s\nval_epoch=%s\nlauncher_pid=%s\npgid=%s\ncheckpoint=%s\n' \
        "$(date -u +%FT%TZ)" "$val_ep" "$launcher_pid" "$pgid" "$WD/epoch_6.pth" \
        > "$WD/EP6_GATE_READY"
      kill -TERM -- "-$pgid" 2>/dev/null || true
      exit 0
    fi
  fi
  echo "- $(stamp) | EP6 READY BUT LAUNCHER PID MISSING | val=$val_ep" >> "$LEDGER"
  exit 0
fi

if is_alive; then
  prog=$(grep -o "Epoch \[[0-9]*\]\[[0-9]*/[0-9]*\]" "$WD/train.log" 2>/dev/null | tail -1)
  echo "- $(stamp) | alive | last val ep${val_ep} | ${prog:-starting}" >> "$LEDGER"
  exit 0
fi

if [[ ! -f "$WD/LAUNCHED" ]]; then
  exit 0
fi

count=$(cat "$WD/.restarts" 2>/dev/null || echo 0)
count=${count//[^0-9]/}
count=${count:-0}
if (( count >= MAX_RESTARTS )); then
  grep -q 'GAVE UP' "$LEDGER" 2>/dev/null \
    || echo "- $(stamp) | GAVE UP | restarted $count times before ep6; val=ep$val_ep" >> "$LEDGER"
  exit 0
fi

ckpt=$WD/latest.pth
if [[ ! -e $ckpt ]]; then
  ckpt=$(ls -1 "$WD"/epoch_*.pth 2>/dev/null | sort -V | tail -1)
fi
if [[ -z ${ckpt:-} ]]; then
  grep -q 'RESTART-FAILED' "$LEDGER" 2>/dev/null \
    || echo "- $(stamp) | RESTART-FAILED | died before ep1 checkpoint" >> "$LEDGER"
  exit 0
fi

echo $(( count + 1 )) > "$WD/.restarts"
echo "- $(stamp) | RESTART #$((count + 1)) | val=ep$val_ep; resume $(basename "$ckpt")" >> "$LEDGER"
RESUME_LOG="$WD/train_resume.log" setsid nohup "$LAUNCHER" --resume-from "$ckpt" \
  >> "$WD/watch_restart.log" 2>&1 < /dev/null &
sleep "$RESTART_SLEEP"
if is_alive; then
  echo "- $(stamp) | RESTART #$((count + 1)) | alive after relaunch" >> "$LEDGER"
else
  echo "- $(stamp) | RESTART #$((count + 1)) | relaunch did not stay alive" >> "$LEDGER"
fi
exit 0
