#!/bin/bash
# One-shot watcher: after Stage B epoch-3 validation completes, restart the unit
# so it resumes at epoch 4 with the fixed PYTORCH_CUDA_ALLOC_CONF (no max_split_size_mb).
set -u
UNIT=predpretrainB-gpu6.service
WD=/data/lurui/work_dirs/predpretrain_stageB_n3pkg_18e_seed0_gpu6_20261217
WLOG=/data/lurui/tmp/speed_probe_20261218/stageB_restart_watcher.log
export XDG_RUNTIME_DIR=/run/user/1001
exec >> "$WLOG" 2>&1
echo "=== watcher start $(date -u '+%F %T UTC') ==="
deadline=$(( $(date +%s) + 28800 ))
triggered=0
while [ "$(date +%s)" -lt "$deadline" ]; do
  if grep -q -E 'Epoch\(val\) \[3\]\[2040\]' "$WD"/2026*.log 2>/dev/null; then triggered=1; break; fi
  if grep -q -E 'Epoch \[4\]\[50/5706\]' "$WD"/2026*.log 2>/dev/null; then triggered=1; break; fi
  sleep 20
done
if [ "$triggered" != "1" ]; then
  echo "no trigger before deadline $(date -u '+%F %T UTC'); exit"
  exit 0
fi
echo "trigger detected $(date -u '+%F %T UTC')"
sleep 15
MP=$(systemctl --user show -p MainPID --value "$UNIT")
echo "mainpid=$MP active=$(systemctl --user is-active "$UNIT")"
if [ -z "$MP" ] || [ "$MP" = "0" ]; then
  echo "unit not running; skip"
  exit 0
fi
ENVL=$(tr '\0' '\n' < "/proc/$MP/environ" | grep '^PYTORCH_CUDA_ALLOC_CONF=' || true)
echo "current env: $ENVL"
if ! echo "$ENVL" | grep -q 'max_split_size_mb'; then
  echo "env already fixed; skip restart"
  exit 0
fi
ls -l "$WD/latest.pth"
systemctl --user restart "$UNIT"
echo "restart issued $(date -u '+%F %T UTC')"
sleep 25
MP2=$(systemctl --user show -p MainPID --value "$UNIT")
echo "new mainpid=$MP2 active=$(systemctl --user is-active "$UNIT")"
if [ -n "$MP2" ] && [ "$MP2" != "0" ]; then
  tr '\0' '\n' < "/proc/$MP2/environ" | grep '^PYTORCH_CUDA_ALLOC_CONF=' || true
  cat "/proc/$MP2/cgroup"
fi
for i in $(seq 1 40); do
  NEW=$(ls -t "$WD"/2026*.log 2>/dev/null | head -1)
  if grep -q -E 'Epoch \[4\]\[50/5706\]' "$NEW" 2>/dev/null; then
    echo "new log: $NEW"
    grep -E 'Epoch \[4\]\[50/5706\]' "$NEW" | tail -1 | cut -c1-240
    echo "=== verified $(date -u '+%F %T UTC') ==="
    exit 0
  fi
  sleep 15
done
echo "warning: no iter50 seen within wait window"
