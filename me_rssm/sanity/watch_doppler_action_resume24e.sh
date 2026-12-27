#!/usr/bin/env bash
# Watch the Doppler ep6 -> 24e continuation. Stop at ep18 on preregistered FAIL.
set -uo pipefail
export PATH=/home/lurui/envs/miniforge3/envs/r4det/bin:$PATH

ROOT=/home/lurui/workspace/R4Det
WD=${R4DET_DOPPLER_WD:-/data/lurui/work_dirs/motion_doppler_action_6e_gate_20261030}
PROC=${R4DET_DOPPLER_PROC:-motion_doppler_action_6e_gate_20261030}
LAUNCHER=${R4DET_DOPPLER_LAUNCHER:-$ROOT/me_rssm/sanity/run_doppler_action_6e_seed0_20261030.sh}
LEDGER=${R4DET_DOPPLER_LEDGER:-$WD/watch_resume_ep6_to24_20261030.md}
TRAIN_LOG=${R4DET_DOPPLER_TRAIN_LOG:-$WD/train_resume_ep6_to24.log}
MAX_RESTARTS=${R4DET_DOPPLER_MAX_RESTARTS:-4}
RESTART_SLEEP=${R4DET_DOPPLER_RESTART_SLEEP:-25}

cd "$ROOT" || exit 0
mkdir -p "$WD"
stamp() { date -u +%H:%MZ; }

if [[ -f "$WD/EP18_FAIL_STOP" ]]; then
  grep -q 'EP18 FAIL STOP' "$LEDGER" 2>/dev/null \
    || echo "- $(stamp) | EP18 FAIL STOP | watchdog exits" >> "$LEDGER"
  exit 0
fi
if [[ -s "$WD/epoch_24.pth" ]]; then
  grep -q '| DONE |' "$LEDGER" 2>/dev/null \
    || echo "- $(stamp) | DONE | epoch_24.pth present" >> "$LEDGER"
  exit 0
fi

is_alive() {
  pgrep -af "$PROC" | grep -v -e watch_doppler_action_resume24e.sh -e pgrep | grep -q .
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

gate_at_ep18() {
  python - "$WD" "$TRAIN_LOG" <<'PY'
import glob, json, os, re, sys
wd, train_log = sys.argv[1], sys.argv[2]
base = '/data/lurui/work_dirs/fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed0_20261022'
def load(path):
    out = {}
    for name in glob.glob(os.path.join(path, '*.log.json')):
        with open(name) as handle:
            for line in handle:
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                if str(rec.get('mode', '')).startswith('val'):
                    out[int(rec['epoch'])] = rec
    return out
arm, ref = load(wd), load(base)
if not all(e in arm for e in range(12, 19)):
    print('WAIT')
    raise SystemExit(0)
keys = {
    'overall': 'pts_bbox/KITTI/Overall_3D_moderate',
    'cyc': 'pts_bbox/KITTI/Cyclist_3D_moderate_loose',
    'ped': 'pts_bbox/KITTI/Pedestrian_3D_moderate_loose',
    'truck': 'pts_bbox/KITTI/Truck_3D_moderate_strict',
}
def delta(key, start, end):
    a = sum(float(arm[e][key]) for e in range(start, end + 1)) / (end - start + 1)
    b = sum(float(ref[e][key]) for e in range(start, end + 1)) / (end - start + 1)
    return a - b
d = {name: (delta(key, 12, 16), delta(key, 12, 18)) for name, key in keys.items()}
action_ok = False
text = ''
if os.path.exists(train_log):
    text = open(train_log, errors='replace').read()
available = [float(x) for x in re.findall(r'stat_doppler_available: ([0-9.]+)', text)]
action_max = [float(x) for x in re.findall(r'stat_doppler_action_abs_max: ([0-9.]+)', text)]
finite_ok = not re.search(r'loss(?:_[^:]*)?: (?:nan|inf)|grad_norm: (?:nan|inf)', text, re.I)
crash_ok = not re.search(r'CUDA out of memory|non-?finite', text, re.I)
action_ok = bool(available and action_max) and min(available) >= 0.95 \
    and max(action_max) > 0.0 and finite_ok and crash_ok
o5, o7 = d['overall']
c5, c7 = d['cyc']
p5, p7 = d['ped']
t5, t7 = d['truck']
fail = (o5 < 1.0 or o7 < 1.0 or c5 < -2.0 or c7 < -2.0 or not action_ok)
conditional = any(x < -1.0 for x in (c5, c7, p5, p7, t5, t7))
print('FAIL' if fail else ('CONTINUE_CONDITIONAL' if conditional else 'CONTINUE'))
print('overall16={:.6f} overall18={:.6f} cyc16={:.6f} cyc18={:.6f} '
      'ped16={:.6f} ped18={:.6f} truck16={:.6f} truck18={:.6f} action_ok={}'.format(
          o5, o7, c5, c7, p5, p7, t5, t7, action_ok))
PY
}

val_ep=$(last_val_epoch)
if (( val_ep >= 18 )); then
  gate_out=$(gate_at_ep18)
  verdict=$(printf '%s\n' "$gate_out" | head -1)
  detail=$(printf '%s\n' "$gate_out" | tail -1)
  if [[ "$verdict" == FAIL ]]; then
    echo "- $(stamp) | EP18 FAIL STOP | $detail" >> "$LEDGER"
    printf '%s\n' "$detail" > "$WD/EP18_FAIL_STOP"
    launcher_pid=$(pgrep -f "torch.distributed.launch.*$WD" | head -1 || true)
    if [[ -n ${launcher_pid:-} ]]; then
      pgid=$(ps -o pgid= -p "$launcher_pid" | tr -d ' ')
      [[ -z ${pgid:-} ]] || kill -TERM -- "-$pgid" 2>/dev/null || true
    fi
    exit 0
  fi
  echo "- $(stamp) | EP18 gate CONTINUE | $detail" >> "$LEDGER"
fi

if is_alive; then
  prog=$(grep -o "Epoch \[[0-9]*\]\[[0-9]*/[0-9]*\]" "$TRAIN_LOG" 2>/dev/null | tail -1)
  echo "- $(stamp) | alive | last val ep${val_ep} | ${prog:-starting}" >> "$LEDGER"
  exit 0
fi

if [[ ! -f "$WD/LAUNCHED" ]]; then
  exit 0
fi
count=$(cat "$WD/.resume_restarts" 2>/dev/null || echo 0)
count=${count//[^0-9]/}; count=${count:-0}
if (( count >= MAX_RESTARTS )); then
  grep -q 'RESUME GAVE UP' "$LEDGER" 2>/dev/null \
    || echo "- $(stamp) | RESUME GAVE UP | $count restarts before ep24" >> "$LEDGER"
  exit 0
fi
ckpt=$WD/latest.pth
[[ -e $ckpt ]] || ckpt=$(ls -1 "$WD"/epoch_*.pth 2>/dev/null | sort -V | tail -1)
if [[ -z ${ckpt:-} ]]; then
  echo "- $(stamp) | RESUME-FAILED | no checkpoint" >> "$LEDGER"
  exit 0
fi
echo $((count + 1)) > "$WD/.resume_restarts"
echo "- $(stamp) | RESUME #$((count + 1)) | last val ep$val_ep | $(basename "$ckpt")" >> "$LEDGER"
RESUME_LOG="$WD/train_resume_after_failure.log" setsid nohup "$LAUNCHER" --resume-from "$ckpt" \
  >> "$WD/watch_resume_restart.log" 2>&1 < /dev/null &
sleep "$RESTART_SLEEP"
if is_alive; then
  echo "- $(stamp) | RESUME #$((count + 1)) | alive" >> "$LEDGER"
else
  echo "- $(stamp) | RESUME #$((count + 1)) | did not stay alive" >> "$LEDGER"
fi
exit 0
