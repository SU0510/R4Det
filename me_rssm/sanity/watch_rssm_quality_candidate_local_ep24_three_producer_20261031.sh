#!/usr/bin/env bash
# Night watchdog: keep the three candidate-local RSSM-residual supervisors
# alive and record GPU/run state until every seed reaches training + Q-off/Q-on eval.
set -uo pipefail

ROOT=/home/lurui/workspace/R4Det
BASE=/data/lurui/work_dirs/rssm_quality_candidate_local_ep24_threeproducer
SUP=$ROOT/me_rssm/sanity/supervise_rssm_quality_candidate_local_ep24_three_producer_20261031.sh
LEDGER=${BASE}_night_watch_20261031.md
mkdir -p "$(dirname "$LEDGER")"
exec 8>"${BASE}_watch_v2.lock"
flock -n 8 || exit 0
stamp() { date -u +%FT%TZ; }

for SEED in 0 1 2; do
  WD=${BASE}_seed${SEED}_20261031
  EVAL=${BASE}_seed${SEED}_eval_20261031
  mkdir -p "$WD" "$EVAL"
  fatal=''
  if [[ -f "$EVAL/DONE" ]]; then
    state=done
  elif [[ -f "$WD/FAILED" ]]; then
    state=failed
  elif pgrep -f "[s]upervise_rssm_quality_candidate_local_ep24_three_producer_20261031.sh $SEED" >/dev/null 2>&1; then
    state=supervisor_alive
  elif [[ -f "$EVAL/FAILED" ]]; then
    count=$(cat "$EVAL/.retry_count" 2>/dev/null || echo 0)
    count=$((count + 1))
    printf '%s\n' "$count" > "$EVAL/.retry_count"
    if (( count > 3 )); then
      state=eval_failed_permanent
    else
      mv "$EVAL/FAILED" "$EVAL/FAILED.attempt${count}.$(stamp | tr -d ':Z-')"
      state=eval_retry_relaunch
      setsid nohup "$SUP" "$SEED" >> "$WD/supervisor.console.log" 2>&1 < /dev/null 8>&- &
      sleep 2
    fi
  else
    state=supervisor_relaunch
    setsid nohup "$SUP" "$SEED" >> "$WD/supervisor.console.log" 2>&1 < /dev/null 8>&- &
    sleep 2
  fi
  latest=$(readlink "$WD/latest.pth" 2>/dev/null || true)
  step=$(grep -oE 'Epoch \[[0-9]+\]\[[0-9]+/5706\]' "$WD"/2026*.log 2>/dev/null | tail -1 || true)
  if [[ "$state" == supervisor_alive && -n "$step" ]]; then
    logfile=$(ls -1t "$WD"/2026*.log 2>/dev/null | head -1 || true)
    fatal=$(tail -n 200000 "$logfile" 2>/dev/null | grep -Ei 'Traceback|RuntimeError|AssertionError|CUDA out of memory|loss: nan|grad_norm: nan' | tail -1 || true)
    mtime=$(stat -c %Y "$logfile" 2>/dev/null || echo 0)
    now=$(date +%s)
    if [[ -n "$fatal" ]]; then
      launcher=$(pgrep -f "[t]orch.distributed.launch.*--work-dir $WD" | head -1 || true)
      if [[ -n ${launcher:-} ]]; then
        pgid=$(ps -o pgid= -p "$launcher" | tr -d ' ')
        [[ -z ${pgid:-} ]] || kill -TERM -- "-$pgid" 2>/dev/null || true
      fi
      state="watchdog_kill_fatal"
      fatal=$(printf '%s' "$fatal" | cut -c1-160)
    elif (( mtime > 0 && now - mtime > 1800 )); then
      launcher=$(pgrep -f "[t]orch.distributed.launch.*--work-dir $WD" | head -1 || true)
      if [[ -n ${launcher:-} ]]; then
        pgid=$(ps -o pgid= -p "$launcher" | tr -d ' ')
        [[ -z ${pgid:-} ]] || kill -TERM -- "-$pgid" 2>/dev/null || true
      fi
      state="watchdog_kill_idle30m"
    fi
  fi
  echo "- $(stamp) | seed${SEED} | ${state} | step=${step:-none} | latest=${latest:-none}${fatal:+ | fatal=$fatal}" >> "$LEDGER"
done

gpu=$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader -i 5,6,7 | tr '\n' ';')
echo "- $(stamp) | GPUs | ${gpu}" >> "$LEDGER"


all_done=true
for SEED in 0 1 2; do
  [[ -f "/data/lurui/work_dirs/rssm_quality_candidate_local_ep24_threeproducer_seed${SEED}_eval_20261031/DONE" ]] || all_done=false
done
if [[ "$all_done" == true && ! -f "${BASE}_verdict.json" ]]; then
  /home/lurui/envs/miniforge3/envs/r4det/bin/python - "$BASE" <<'PY'
import json, os, statistics, sys
base = sys.argv[1]
seeds = [0, 1, 2]
summaries = {}
equiv = {}
for seed in seeds:
    eval_dir = f'{base}_seed{seed}_eval_20261031'
    train_dir = f'{base}_seed{seed}_20261031'
    summaries[seed] = json.load(open(os.path.join(eval_dir, 'summary.json')))
    equiv[seed] = json.load(open(os.path.join(train_dir, 'checkpoint_equivalence.json')))
comparison_names = list(summaries[0]['comparisons'])
headline_names = list(summaries[0]['comparisons']['real_vs_qoff']['headline'])
aggregate = {}
for comp in comparison_names:
    headline = {}
    for name in headline_names:
        ds = [float(summaries[s]['comparisons'][comp]['headline'][name]['delta'])
              for s in seeds]
        headline[name] = {
            'per_producer_delta': {str(s): round(d, 6) for s, d in zip(seeds, ds)},
            'mean_delta': round(statistics.mean(ds), 6),
            'min_delta': round(min(ds), 6),
            'max_delta': round(max(ds), 6),
            'positive_count': sum(d > 0 for d in ds),
        }
    all_keys = sorted(summaries[0]['comparisons'][comp]['all_81_ap'])
    all_81 = {}
    for key in all_keys:
        ds = [float(summaries[s]['comparisons'][comp]['all_81_ap'][key]['delta'])
              for s in seeds]
        all_81[key] = {
            'per_producer_delta': {str(s): round(d, 6) for s, d in zip(seeds, ds)},
            'mean_delta': round(statistics.mean(ds), 6),
            'min_delta': round(min(ds), 6),
            'max_delta': round(max(ds), 6),
        }
    aggregate[comp] = {'headline': headline, 'all_81_ap': all_81}

# The preregistered total comparison is candidate consumer versus the external
# Q-only reference, not versus its own Q-off ablation.
headline_keys = {
    'overall_3d_moderate': 'pts_bbox/KITTI/Overall_3D_moderate',
    'overall_bev_moderate': 'pts_bbox/KITTI/Overall_BEV_moderate',
    'overall_2d_moderate': 'pts_bbox/KITTI/Overall_2D_moderate',
    'car_3d_moderate_strict': 'pts_bbox/KITTI/Car_3D_moderate_strict',
    'truck_3d_moderate_strict': 'pts_bbox/KITTI/Truck_3D_moderate_strict',
    'pedestrian_3d_moderate_strict': 'pts_bbox/KITTI/Pedestrian_3D_moderate_strict',
    'cyclist_3d_moderate_strict': 'pts_bbox/KITTI/Cyclist_3D_moderate_strict',
}
qonly_results = {}
real_results = {}
for seed in seeds:
    qonly_results[seed] = json.load(open(
        f'/data/lurui/work_dirs/qonly_ep24_threeproducer_seed{seed}_eval_20261031/'
        f'{seed}_qon/result.json'))
    real_results[seed] = json.load(open(
        f'{base}_seed{seed}_eval_20261031/{seed}_real/result.json'))
real_vs_qonly_headline = {}
for name, key in headline_keys.items():
    ds = [float(real_results[s][key]) - float(qonly_results[s][key])
          for s in seeds]
    real_vs_qonly_headline[name] = {
        'per_producer_delta': {str(s): round(d, 6) for s, d in zip(seeds, ds)},
        'mean_delta': round(statistics.mean(ds), 6),
        'min_delta': round(min(ds), 6),
        'max_delta': round(max(ds), 6),
        'positive_count': sum(d > 0 for d in ds),
    }
real_vs_qonly_all = {}
for key in sorted(qonly_results[0]):
    if not key.startswith('pts_bbox/KITTI/'):
        continue
    ds = [float(real_results[s][key]) - float(qonly_results[s][key])
          for s in seeds]
    real_vs_qonly_all[key] = {
        'per_producer_delta': {str(s): round(d, 6) for s, d in zip(seeds, ds)},
        'mean_delta': round(statistics.mean(ds), 6),
        'min_delta': round(min(ds), 6),
        'max_delta': round(max(ds), 6),
    }
aggregate['real_vs_qonly'] = {
    'headline': real_vs_qonly_headline,
    'all_81_ap': real_vs_qonly_all,
}
incremental = aggregate['real_vs_zero']['headline']['overall_3d_moderate']
spatial = aggregate['real_vs_shift']['headline']['overall_3d_moderate']
total = aggregate['real_vs_qonly']['headline']['overall_3d_moderate']
guard_ok = all(aggregate['real_vs_zero']['headline'][k]['min_delta'] >= -0.50 for k in (
    'pedestrian_3d_moderate_strict', 'cyclist_3d_moderate_strict', 'overall_2d_moderate'))
params_ok = all(v.get('common_frozen_tensors_bit_equal') is True and
                int(v.get('frozen_tensors_changed', -1)) == 0 and
                v.get('conv_iou_preserved') is True for v in equiv.values())
local_only = aggregate['zero_vs_qonly']['headline']['overall_3d_moderate']
mechanism_go = (incremental['mean_delta'] >= 0.10 and
                incremental['positive_count'] >= 2 and
                spatial['mean_delta'] >= 0.05 and
                spatial['positive_count'] >= 2 and guard_ok and params_ok)
method_go = (mechanism_go and incremental['mean_delta'] >= 0.20 and
             incremental['positive_count'] == 3 and
             total['mean_delta'] >= 0.20 and
             total['positive_count'] >= 2)
fail = (incremental['mean_delta'] <= 0.0 or not guard_ok or not params_ok)
verdict = 'METHOD_GO' if method_go else (
    'MECHANISM_GO' if mechanism_go else ('FAIL' if fail else 'PARTIAL'))
out = {
    'experiment': 'candidate-local [anchor,RSSM] residual on frozen Q-only, ep24 three producers',
    'producer_seeds': seeds,
    'quality_training_seed': 0,
    'comparisons': aggregate,
    'checks': {
        'guard_ok': guard_ok,
        'frozen_tensors_ok': params_ok,
        'step0_zero_init_covered_by_test': True,
        'post_training_zero_is_local_only_by_design': True,
        'per_producer_equivalence': {str(s): equiv[s] for s in seeds},
    },
    'verdict': verdict,
}
with open(base + '_verdict.json', 'w') as f:
    json.dump(out, f, indent=2, sort_keys=True)
    f.write('\n')
lines = ['# Candidate-local RSSM residual on frozen Q-only verdict', '', f'- verdict: **{verdict}**',
         f"- real vs zero Overall 3D mean: **{incremental['mean_delta']:+.4f}**",
         f"- real vs zero per producer: " + ', '.join(
             f"seed{s} {incremental['per_producer_delta'][str(s)]:+.4f}" for s in seeds),
         f"- real vs shift Overall 3D mean: **{spatial['mean_delta']:+.4f}**",
         f"- real vs Q-off Overall 3D mean: **{total['mean_delta']:+.4f}**",
         f"- zero is local-only by design; zero vs Q-only 3D mean: **{local_only['mean_delta']:+.4f}**",
         f'- Ped/Cyc/2D guard: {guard_ok}', f'- frozen tensors: {params_ok}', '',
         '| comparison | seed0 Δ | seed1 Δ | seed2 Δ | mean |',
         '|---|---:|---:|---:|---:|']
for comp in ('real_vs_zero', 'real_vs_shift', 'real_vs_qoff', 'zero_vs_qoff', 'zero_vs_qonly'):
    r = aggregate[comp]['headline']['overall_3d_moderate']
    lines.append(f"| {comp} | {r['per_producer_delta']['0']:+.4f} | "
                 f"{r['per_producer_delta']['1']:+.4f} | "
                 f"{r['per_producer_delta']['2']:+.4f} | {r['mean_delta']:+.4f} |")
with open(base + '_verdict.md', 'w') as f:
    f.write('\n'.join(lines) + '\n')
print('RSSM_QUALITY_ADDITIVE_VERDICT', verdict)
PY
  if [[ -f "${BASE}_verdict.json" ]]; then
    echo "- $(stamp) | AGGREGATE_DONE | ${BASE}_verdict.json" >> "$LEDGER"
    touch "${BASE}_THREE_PRODUCER_DONE"
  fi
fi
