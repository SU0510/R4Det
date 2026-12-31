#!/bin/bash
# tools/fw_interpret_gpu7_20261208.sh
#
# GPU7 触发式解读探针管线（h2 写入供给臂 AUC + n3v4 BN 闭合臂 h 振幅）。
# 交付时不得自行挂后台等待器：由主线程显式执行本脚本（阻塞式），脚本内部
# 先等待 GPU7 空闲（三连检 + unit 双确认），再按依赖顺序执行探针。
#
# 触发条件（全部满足连续 3 次、间隔 5 分钟）：
#   1) nvidia-smi -i <GPU7 UUID> memory.used < 1000 MiB（UUID 形式查询）
#   2) systemctl --user is-active c3-gpu7.service != active（双确认）
# 触发后顺序：
#   preflight → wait_gpu7 → ckpt 选择 → GPU 单批 smoke（两探针各一）
#   → 全量：h2 AUC（最新偶数 ckpt）+ n3v4 振幅（ep14 与存在的更大 epoch，
#   各对照 det 同 epoch；det 目前盘上仅 ep18 → 仅 ep18 成对，逐 epoch 记录）
# FailFast：每步在 `set -e` 子壳内执行；任一步失败不静默（status/summary
# 标 failed），后续【独立】步骤继续；有依赖的步骤标 skipped。结束写
# summary.json（schema 版本化），存在失败时脚本退出码非 0。
#
# 纪律对账（AGENTS.md）：
#   * 全程 OMP_NUM_THREADS=4；TMPDIR=/data/lurui/tmp（不依赖 agent 临时目录）；
#   * 目标卡只用 GPU7 UUID 形式 CUDA_VISIBLE_DEVICES；
#   * 探针进程内先 smoke 后全量（本脚本 GPU smoke 步即全量前置门）；
#   * capture .pt（>10MB）落 /data/lurui/work_dirs/fw_interpret_20261208，
#     绝不入 git；logs + readings JSON 落 docs/evidence/fw_interpret_20261208；
#   * 快照目录 git 只读：脚本不执行任何 git 写操作；
#   * 时间戳一律 UTC+8（TZ=Asia/Shanghai）。

set -uo pipefail

PYTHON=/home/lurui/envs/miniforge3/envs/r4det/bin/python
GPU7_UUID=GPU-a29849fe-add2-351c-878e-b6b103bb091e
C3_UNIT=c3-gpu7.service

WS=/home/lurui/workspace/R4Det
EVID=$WS/docs/evidence/fw_interpret_20261208
LOGD=$EVID/logs
WORK=/data/lurui/work_dirs/fw_interpret_20261208
STATUS=$WORK/status

H2_SNAP=/data/lurui/source/r4det_h2_20261206
H2_CFG=$H2_SNAP/configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_future_write_h2.py
H2_WD=/data/lurui/work_dirs/horizon_h2_18e_seed0_20261206
H2_PROBE=$WS/tools/probe_h2_auc_20261208.py

N3V4_SNAP=/data/lurui/source/r4det_n3v4_20261206
N3V4_FW_CFG=$N3V4_SNAP/configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_gpu6base_det_future_write_n3v3.py
N3V4_DET_CFG=$N3V4_SNAP/configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_gpu6base_det.py
N3V4_WD=/data/lurui/work_dirs/n3v4_bnclosure_18e_seed0_20261206
DET_WD=/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_gpu6base_det_seed0_20261128
BEV_PROBE=$N3V4_SNAP/tools/probe_bev_state_readout_20261206.py

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export TMPDIR=/data/lurui/tmp

mkdir -p "$LOGD" "$WORK" "$STATUS"

now8() { TZ=Asia/Shanghai date '+%F %T %z'; }
log() { echo "[$(now8)] $*" | tee -a "$LOGD/pipeline.log"; }
mark() { # mark <step> <status>
    echo "$2 $(now8)" >> "$STATUS/$1.txt"
}
step_status() { # last recorded status of a step, default none
    [ -f "$STATUS/$1.txt" ] && awk '{print $1}' "$STATUS/$1.txt" | tail -1
}

# ---------------------------------------------------------------------------
# steps (each runs in a set -e subshell; failures are caught, not fatal)
# ---------------------------------------------------------------------------

s_preflight() (
    set -e
    for f in "$H2_SNAP" "$N3V4_SNAP" "$H2_PROBE" "$BEV_PROBE" \
             "$H2_CFG" "$N3V4_FW_CFG" "$N3V4_DET_CFG"; do
        [ -e "$f" ] || { echo "preflight missing: $f"; exit 1; }
    done
    if [ -d "$H2_SNAP/.git" ]; then echo "h2 snapshot has .git"; exit 1; fi
    if [ -d "$N3V4_SNAP/.git" ]; then echo "n3v4 snapshot has .git"; exit 1; fi
    "$PYTHON" - "$EVID/preflight.json" <<'PYEOF'
import json, os, sys, time
out = sys.argv[1]
def ckpts(wd):
    eps = []
    for n in os.listdir(wd) if os.path.isdir(wd) else []:
        if n.startswith('epoch_') and n.endswith('.pth'):
            try: eps.append(int(n[6:-4]))
            except ValueError: pass
    return sorted(eps)
inv = dict(
    generated=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
    h2_ckpts=ckpts('/data/lurui/work_dirs/horizon_h2_18e_seed0_20261206'),
    n3v4_ckpts=ckpts('/data/lurui/work_dirs/n3v4_bnclosure_18e_seed0_20261206'),
    det_ckpts=ckpts('/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_gpu6base_det_seed0_20261128'),
)
json.dump(inv, open(out, 'w'), indent=2, sort_keys=True)
print(json.dumps(inv))
PYEOF
)

s_wait_gpu7() (
    set -e
    consecutive=0
    while true; do
        mem=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits \
              -i "$GPU7_UUID" | tr -d ' ') || mem=999999
        unit=$(systemctl --user is-active "$C3_UNIT" 2>/dev/null || true)
        if [ "${mem:-999999}" -lt 1000 ] && [ "$unit" != active ] \
                && [ "$unit" != activating ]; then
            consecutive=$((consecutive + 1))
        else
            consecutive=0
        fi
        log "gpu7 check: mem=${mem:-unreadable}MiB unit=$unit consecutive_ok=$consecutive/3"
        if [ "$consecutive" -ge 3 ]; then return 0; fi
        sleep 300
    done
)

select_ckpts() {  # MAIN shell (results persist via files in $WORK)
    local ep f
    # h2: largest existing even epoch; ep18 preferred if landed
    # 2026-12-08 patch: size>500MB gate — a 0-byte/truncated ckpt from a
    # crash mid-write must never be selected (incident §289; §291 risk ①)
    H2_CKPT=""
    for ep in 18 16 14 12 10 8 6 4 2; do
        f=$H2_WD/epoch_${ep}.pth
        if [ -f "$f" ] && [ "$(stat -c%s "$f" 2>/dev/null || echo 0)" -gt 500000000 ]; then H2_CKPT=$f; break; fi
    done
    [ -n "$H2_CKPT" ] || { log "FATAL: no valid (>500MB) h2 ckpt found in $H2_WD"; return 1; }
    echo "$H2_CKPT" > "$WORK/h2_ckpt.txt"
    # n3v4: every existing epoch of {14,16,18}; run ep14 (if present) + max
    : > "$WORK/n3v4_epochs.txt"
    for ep in 14 16 18; do
        f=$N3V4_WD/epoch_${ep}.pth
        [ -f "$f" ] && [ "$(stat -c%s "$f" 2>/dev/null || echo 0)" -gt 500000000 ] && echo "$ep" >> "$WORK/n3v4_epochs.txt"
    done
    [ -s "$WORK/n3v4_epochs.txt" ] || { log "FATAL: no n3v4 ckpt of {14,16,18}"; return 1; }
    # det pairing: only epochs where the det ckpt exists on disk
    : > "$WORK/det_epochs.txt"
    for ep in 14 16 18; do
        [ -f "$DET_WD/epoch_${ep}.pth" ] && echo "$ep" >> "$WORK/det_epochs.txt"
    done
    log "selected: h2_ckpt=$(cat "$WORK/h2_ckpt.txt") n3v4_eps=[$(paste -sd, "$WORK/n3v4_epochs.txt")] det_eps=[$(paste -sd, "$WORK/det_epochs.txt")]"
    return 0
}

s_h2_gpu_smoke() (
    set -e
    ckpt=$(cat "$WORK/h2_ckpt.txt")
    cd "$H2_SNAP"
    CUDA_VISIBLE_DEVICES="$GPU7_UUID" "$PYTHON" "$H2_PROBE" \
        --mode capture --device cuda --ckpt "$ckpt" --batches 1 \
        --batch-size 2 --workers 2 \
        --work-dir "$WORK" \
        --out "$WORK/h2_gpusmoke_capture.pt"
    "$PYTHON" "$H2_PROBE" --mode analyze \
        --capture "$WORK/h2_gpusmoke_capture.pt" \
        --readings-out "$EVID/h2_gpusmoke_readings.json"
    "$PYTHON" - "$EVID/h2_gpusmoke_readings.json" <<'PYEOF'
import json, sys
r = json.load(open(sys.argv[1]))
pe = r.get('per_edge', {})
assert r.get('n_batches', 0) >= 1, 'gpu smoke captured no batch'
# OOM-trap gate: no graph may be retained across batches.  Backward ran on
# every graph-carrying batch, OR every skipped batch was genuinely
# graph-free (single-class batch -> joint = sum(p.sum()...)*0.0 computed
# under external no_grad -> requires_grad False; documented in the probe).
nb = r.get('n_backward', 0)
skipped = r.get('backward_skipped', [])
assert nb >= 1 or all(not s.get('total_requires_grad', True)
                      for s in skipped), \
    'graph retained without backward (OOM-trap violation)'
# per-edge KEY presence is the gate (an edge may legitimately capture 0
# candidates on a rare empty batch); zero candidates on BOTH edges is fatal
assert 'e1' in pe, 'e1 key missing in gpu smoke'
assert 'e2' in pe, 'e2 key missing in gpu smoke'
assert pe['e1']['n'] + pe['e2']['n'] > 0, 'gpu smoke captured 0 candidates'
assert r.get('dtypes') == ['float32'], f"dtype drift: {r.get('dtypes')}"
if pe['e1']['n'] == 0 or pe['e2']['n'] == 0:
    print('[gpu-smoke-gate] WARNING: an edge captured 0 candidates on this '
          'single batch (key presence verified):',
          {k: pe[k]['n'] for k in pe})
print('[gpu-smoke-gate] h2 hooks OK:', {k: pe[k]['n'] for k in pe})
PYEOF
)

s_n3v4_gpu_smoke() (
    set -e
    ep=$(tail -1 "$WORK/n3v4_epochs.txt")
    cd "$N3V4_SNAP"
    CUDA_VISIBLE_DEVICES="$GPU7_UUID" "$PYTHON" "$BEV_PROBE" \
        --snapshot-root "$N3V4_SNAP" --config "$N3V4_FW_CFG" \
        --checkpoint "$N3V4_WD/epoch_${ep}.pth" \
        --out "$EVID/n3v4_bevreadout_gpusmoke_ep${ep}.json" \
        --smoke 2
    "$PYTHON" - "$EVID/n3v4_bevreadout_gpusmoke_ep${ep}.json" <<'PYEOF'
import json, sys
r = json.load(open(sys.argv[1]))
assert r.get('smoke') is True, 'smoke flag not recorded'
assert r.get('n_frames', 0) > 0, 'smoke ran zero frames'
print('[gpu-smoke-gate] n3v4 bev readout OK, frames =', r.get('n_frames'))
PYEOF
)

s_h2_full() (
    set -e
    ckpt=$(cat "$WORK/h2_ckpt.txt")
    ep=$(basename "$ckpt" .pth)
    cd "$H2_SNAP"
    CUDA_VISIBLE_DEVICES="$GPU7_UUID" "$PYTHON" "$H2_PROBE" \
        --mode capture --device cuda --ckpt "$ckpt" \
        --batch-size 2 --workers 4 \
        --work-dir "$WORK" \
        --out "$WORK/h2_auc_${ep}_capture.pt"
    "$PYTHON" "$H2_PROBE" --mode analyze \
        --capture "$WORK/h2_auc_${ep}_capture.pt" \
        --readings-out "$EVID/h2_auc_${ep}_readings.json"
)

s_n3v4_full() (
    set -e
    cd "$N3V4_SNAP"
    while read -r ep; do
        CUDA_VISIBLE_DEVICES="$GPU7_UUID" "$PYTHON" "$BEV_PROBE" \
            --snapshot-root "$N3V4_SNAP" --config "$N3V4_FW_CFG" \
            --checkpoint "$N3V4_WD/epoch_${ep}.pth" \
            --out "$EVID/n3v4_bevreadout_ep${ep}.json" \
            --frames 300
    done < "$WORK/n3v4_epochs.txt"
    # det control, paired ONLY at epochs where the det ckpt exists
    while read -r ep; do
        if grep -qx "$ep" "$WORK/n3v4_epochs.txt"; then
            CUDA_VISIBLE_DEVICES="$GPU7_UUID" "$PYTHON" "$BEV_PROBE" \
                --snapshot-root "$N3V4_SNAP" --config "$N3V4_DET_CFG" \
                --checkpoint "$DET_WD/epoch_${ep}.pth" \
                --out "$EVID/det_bevreadout_ep${ep}.json" \
                --frames 300
        else
            log "det ep${ep}: no same-epoch n3v4 run -- pairing skipped (recorded)"
        fi
    done < "$WORK/det_epochs.txt"
)

s_summary() (
    set -e
    "$PYTHON" - "$EVID" "$WORK" <<'PYEOF'
import glob, json, os, sys, time
evid, work = sys.argv[1], sys.argv[2]
status_dir = os.path.join(work, 'status')
steps = ['preflight', 'wait_gpu7', 'h2_gpu_smoke', 'n3v4_gpu_smoke',
         'h2_full', 'n3v4_full']
step_status = {}
for s in steps:
    p = os.path.join(status_dir, s + '.txt')
    step_status[s] = (open(p).read().strip().splitlines()[-1]
                      if os.path.exists(p) else 'not_run')
h2 = {}
hp = sorted(glob.glob(os.path.join(evid, 'h2_auc_ep*_readings.json')))
if hp:
    r = json.load(open(hp[-1]))
    pe = r.get('per_edge', {})
    h2 = dict(readings=os.path.basename(hp[-1]), ckpt=r.get('ckpt'),
              e1_auc=pe.get('e1', {}).get('auc'),
              e1_gate_pass=pe.get('e1', {}).get('gate_pass'),
              e1_n=pe.get('e1', {}).get('n'),
              e2_auc=pe.get('e2', {}).get('auc'),
              e2_delta_vs_bound=pe.get('e2', {}).get('delta_vs_bound'),
              e2_near_bound_shortcut_warning=pe.get('e2', {}).get(
                  'near_bound_shortcut_warning'),
              pooled_auc=r.get('pooled_auc'),
              e1_gate=0.70, e2_geom_bound=0.884,
              bn_train_fallback=r.get('bn_train_fallback'),
              backward_skipped=r.get('backward_skipped'))
n3v4 = []
for ep in ('14', '16', '18'):
    p = os.path.join(evid, f'n3v4_bevreadout_ep{ep}.json')
    if os.path.exists(p):
        r = json.load(open(p))
        d = os.path.join(evid, f'det_bevreadout_ep{ep}.json')
        rd = json.load(open(d)) if os.path.exists(d) else None
        n3v4.append(dict(
            epoch=int(ep), readings=os.path.basename(p),
            h_amp_total=r.get('h_amp_total'),
            h_chan_rms_mean=r.get('h_chan_rms_mean'),
            z_amp_total=r.get('z_amp_total'),
            det_paired=bool(rd),
            det_readings=os.path.basename(d) if rd else None,
            det_h_amp_total=(rd or {}).get('h_amp_total'),
            det_h_delta=(None if not rd or r.get('h_amp_total') is None
                         else r.get('h_amp_total')
                         - rd.get('h_amp_total', 0.0))))
failures = [s for s, v in step_status.items() if v.startswith('failed')]
summary = dict(
    schema='fw_interpret_gpu7_summary_v1',
    generated=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
    gpu7_uuid='GPU-a29849fe-add2-351c-878e-b6b103bb091e',
    step_status=step_status, failures=failures,
    ok=not failures,
    h2=h2, n3v4=n3v4,
    notes=['det control pairing exists ONLY at epochs with a det ckpt on '
           'disk (2026-12-08: ep18 only); unpaired n3v4 epochs are '
           'trend points, not paired contrasts',
           'h2 per-edge AUC readings follow docs/fw_h2_prereg_20261206.md '
           'section 5: E1 gate >= 0.70, E2 reported vs geometry bound '
           '0.884 (near-bound = shortcut warning, not a stop gate)',
           'big capture .pt files live under /data/lurui/work_dirs/'
           'fw_interpret_20261208 and are NOT committed to git'],
)
out = os.path.join(evid, 'summary.json')
json.dump(summary, open(out, 'w'), indent=2, sort_keys=True)
print(json.dumps(summary, indent=2, sort_keys=True))
PYEOF
)

# ---------------------------------------------------------------------------
# orchestration
# ---------------------------------------------------------------------------

run_step() { # run_step <name> <fn>
    local name=$1 fn=$2
    log "step $name: start"
    if ( set -e; "$fn" ) 2>&1 | tee -a "$LOGD/$name.log"; then
        mark "$name" succeeded
        log "step $name: succeeded"
        return 0
    fi
    mark "$name" failed
    log "step $name: FAILED (see $LOGD/$name.log)"
    return 1
}

fail=0
run_step preflight s_preflight || fail=1

run_step wait_gpu7 s_wait_gpu7 || { fail=1; log "FATAL: GPU7 wait failed; cannot proceed"; }

if [ "$(step_status wait_gpu7)" = succeeded ]; then
    if select_ckpts; then
        mark select_ckpts succeeded
    else
        mark select_ckpts failed
        fail=1
    fi
else
    mark select_ckpts skipped
fi

if [ "$(step_status select_ckpts)" = succeeded ]; then
    run_step h2_gpu_smoke s_h2_gpu_smoke || fail=1
    run_step n3v4_gpu_smoke s_n3v4_gpu_smoke || fail=1
else
    for s in h2_gpu_smoke n3v4_gpu_smoke; do mark "$s" skipped; done
fi

if [ "$(step_status h2_gpu_smoke)" = succeeded ]; then
    run_step h2_full s_h2_full || fail=1
else
    mark h2_full skipped
    log "h2_full skipped (gpu smoke not succeeded)"
fi

if [ "$(step_status n3v4_gpu_smoke)" = succeeded ]; then
    run_step n3v4_full s_n3v4_full || fail=1
else
    mark n3v4_full skipped
    log "n3v4_full skipped (gpu smoke not succeeded)"
fi

if run_step summary s_summary; then
    log "summary written: $EVID/summary.json"
else
    fail=1
    log "FATAL: summary step failed"
fi

log "pipeline done: fail=$fail"
exit "$fail"
