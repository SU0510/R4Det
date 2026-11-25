#!/usr/bin/env python3
"""新口径（2026-11-25 v2）排名工具：Peak-3 Mean（主判据）/ Best Val / 窗口 mean+median。

用法: python3 tools/rank_arms_peak3.py
口径定义见 docs/training_runs_full.md 顶部"统一记录口径"；清理规范：
本工具只读日志，不修改任何文件（日志是唯一原始来源，禁止删除）。
"""
import glob, os, re, statistics

ARMS = {
 'v1原版(GPU4)':         '/data/lurui/work_dirs/sgcb_laca_sgcb_12e_gpu4_20261105',
 'v1-repro(GPU5)':       '/data/lurui/work_dirs/sgcbv1_repro18e_gpu5_20261116',
 'seed3407(GPU5)':       '/data/lurui/work_dirs/sgcbv1_repro18e_gpu5_seed3407_20261119',
 'base(GPU6)':           '/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_gpu1base_seed0_20261116',
 'DVC(GPU6)':            '/data/lurui/work_dirs/dvc_gpu1_seed0_20261120',
 'EID(GPU4)':            '/data/lurui/work_dirs/eid_gpu1_seed0_20261120',
 'LACA(GPU4)':           '/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_laca_gpu4_seed0_20261116',
 'SGCB-only(GPU7)':      '/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_gpu1sgcb_seed0_20261116',
 'dkp(GPU7,在跑)':       '/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_laca_sgcb_dkp18e_seed0_20261122',
 'writeback(GPU6,在跑)': '/data/lurui/work_dirs/writeback_gpu1_seed0_20261122',
 'existence(GPU5,在跑)': '/data/lurui/work_dirs/sgcb_laca_sgcb_existence_curhz_detachcls_18e_gpu5_20261124',
}

def curve(d):
    vals = {}
    for f in sorted(glob.glob(os.path.join(d, '2026*.log'))):
        for line in open(f, errors='ignore'):
            if 'Overall_3D_moderate' not in line:
                continue
            m = re.search(r'Epoch\(val\) \[(\d+)\].*?Overall_3D_moderate: ([0-9.]+)', line)
            if m:
                vals[int(m.group(1))] = float(m.group(2))  # 断盘重评时后写覆盖
    return dict(sorted(vals.items()))

def metrics(c):
    eps = sorted(c)
    items = sorted(((v, e) for e, v in c.items()),
                   key=lambda t: (t[0], -t[1]), reverse=False)
    # 按值降序、同值并列取 epoch 靠后者
    items = sorted(((v, e) for e, v in c.items()), key=lambda t: (-t[0], -t[1]))
    top3 = items[:3]
    peak3 = statistics.mean(v for v, _ in top3)
    best_v, best_e = items[0]
    win_eps = [e for e in eps if 12 <= e <= 16]
    win = [c[e] for e in win_eps]
    win_txt = (f'{statistics.mean(win):.4f} / {statistics.median(win):.4f}'
               if len(win) == 5 else
               (f'{statistics.mean(win):.4f} / {statistics.median(win):.4f} (仅ep{win_eps[0]}-{win_eps[-1]})' if win else '未到ep12'))
    return peak3, top3, best_v, best_e, win_txt, len(eps)

rows = []
for name, d in ARMS.items():
    c = curve(d)
    if c:
        rows.append((metrics(c), name))
rows.sort(key=lambda r: -r[0][0])
print(f"{'#':<3}{'臂':<18}{'Peak3':>9}  {'top3':<18}{'BestVal':>9}  {'窗口mean/med':<30}{'n'}")
for i, ((p3, top3, bv, be, wt, n), name) in enumerate(rows, 1):
    e3 = ','.join(f'ep{e}' for _, e in top3)
    print(f"{i:<3}{name:<18}{p3:>9.4f}  {e3:<18}{bv:>8.4f}@{be:<3}{wt:<30}{n}")
