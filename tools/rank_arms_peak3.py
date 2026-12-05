#!/usr/bin/env python3
"""新口径（2026-11-25 v2）排名工具：Peak-3 Mean（主判据）/ Best Val / 窗口 mean+median。

用法:
  python3 tools/rank_arms_peak3.py --family 1card
  python3 tools/rank_arms_peak3.py --family 3card
  python3 tools/rank_arms_peak3.py --family 3card-ext
  python3 tools/rank_arms_peak3.py --family matched24
口径定义见 docs/training_runs_full.md 顶部"统一记录口径"；清理规范：
本工具只读日志，不修改任何文件（日志是唯一原始来源，禁止删除）。
"""
import argparse
import glob, os, re, statistics

ARMS_1CARD = {
 'v1原版(GPU4)':         '/data/lurui/work_dirs/sgcb_laca_sgcb_12e_gpu4_20261105',
 'v1-repro(GPU5)':       '/data/lurui/work_dirs/sgcbv1_repro18e_gpu5_20261116',
 'seed3407(GPU5)':       '/data/lurui/work_dirs/sgcbv1_repro18e_gpu5_seed3407_20261119',
 'base(GPU6)':           '/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_gpu1base_seed0_20261116',
 'DVC(GPU6)':            '/data/lurui/work_dirs/dvc_gpu1_seed0_20261120',
 'EID(GPU4)':            '/data/lurui/work_dirs/eid_gpu1_seed0_20261120',
 'LACA(GPU4)':           '/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_laca_gpu4_seed0_20261116',
 'SGCB-only(GPU7)':      '/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_gpu1sgcb_seed0_20261116',
 'dkp(GPU7,截断)':       '/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_laca_sgcb_dkp18e_seed0_20261122',
 'writeback(GPU6,截断)': '/data/lurui/work_dirs/writeback_gpu1_seed0_20261122',
 'existence(GPU5,在跑)': '/data/lurui/work_dirs/sgcb_laca_sgcb_existence_curhz_detachcls_18e_gpu5_20261124',
}

ARMS_3CARD = {
 'mask_v2(GPU5/6/7)':         '/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_mask_v2_seed0_20261105',
 'LACA+SGCB(GPU5/6/7)':       '/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_laca_sgcb_3card_seed0_20261112',
 'CBM-fix(GPU5/6/7,ep17停)':  '/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_laca_sgcb_cbmfix_seed0_20261110',
 'writeback(GPU5/6/7)':       '/data/lurui/work_dirs/writeback_concat_3card_seed0_20261113',
}

ARMS_3CARD_EXT = {
 'writeback(GPU5/6/7)':       '/data/lurui/work_dirs/writeback_concat_3card_seed0_20261113',
 'mask_v2(GPU5/6/7)':         '/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_mask_v2_seed0_20261105',
 'LACA+SGCB(GPU5/6/7)':       '/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_laca_sgcb_3card_seed0_20261112',
 'BalanceV1(GPU5/6/7)':       '/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_balancev1_nolaca_official_pretrain_18e_seed0_20261106',
 'CBM-fix(GPU5/6/7,ep17停)':  '/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_laca_sgcb_cbmfix_seed0_20261110',
 'bufpred(GPU5/6/7,ep11停)':  '/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_laca_sgcb_bufpred_seed0_20261108',
 'inline(GPU5/6/7,ep15停)':   '/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_inline_pred_laca_seed0_20261107',
 'klonly(GPU5/6/7,ep11停)':   '/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_balancev1_klonly_laca_gc_official_pretrain_seed0_20261107',
}

ARMS_MATCHED24 = {
 'matched24-seed0': '/data/lurui/work_dirs/fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed0_20261022',
 'matched24-seed1': '/data/lurui/work_dirs/fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed1_20261027',
 'matched24-seed2': '/data/lurui/work_dirs/fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed2_20261028',
}

PROTOCOL_LAYERS = {
 '/data/lurui/work_dirs/sgcb_laca_sgcb_12e_gpu4_20261105': 'GPU4 | det=True | pretrained_fresh',
 '/data/lurui/work_dirs/sgcbv1_repro18e_gpu5_20261116': 'GPU5 | det=True | pretrained_fresh',
 '/data/lurui/work_dirs/sgcbv1_repro18e_gpu5_seed3407_20261119': 'GPU5 | det=False | fresh_then_resume',
 '/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_gpu1base_seed0_20261116': 'GPU6 | det=False | fresh_then_resume',
 '/data/lurui/work_dirs/dvc_gpu1_seed0_20261120': 'GPU6 | det=True | fresh_then_resume',
 '/data/lurui/work_dirs/eid_gpu1_seed0_20261120': 'GPU4 | det=True | pretrained_fresh',
 '/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_laca_gpu4_seed0_20261116': 'GPU4 | det=False | fresh_then_resume',
 '/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_gpu1sgcb_seed0_20261116': 'GPU7 | det=False | fresh_then_resume',
 '/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_laca_sgcb_dkp18e_seed0_20261122': 'GPU7 | det=True | fresh_then_resume',
 '/data/lurui/work_dirs/writeback_gpu1_seed0_20261122': 'GPU6 | det=True | fresh_then_resume',
 '/data/lurui/work_dirs/sgcb_laca_sgcb_existence_curhz_detachcls_18e_gpu5_20261124': 'GPU5 | det=True | pretrained_fresh',
 '/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_mask_v2_seed0_20261105': 'GPU5/6/7 | det=True | pretrained_fresh',
 '/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_laca_sgcb_3card_seed0_20261112': 'GPU5/6/7 | det=False | fresh_then_resume',
 '/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_laca_sgcb_cbmfix_seed0_20261110': 'GPU5/6/7 | det=False | fresh_then_resume',
 '/data/lurui/work_dirs/writeback_concat_3card_seed0_20261113': 'GPU5/6/7 | det=True | pretrained_fresh',
 '/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_balancev1_nolaca_official_pretrain_18e_seed0_20261106': 'GPU5/6/7 | det=True | pretrained_fresh',
 '/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_laca_sgcb_bufpred_seed0_20261108': 'GPU5/6/7 | det=True | pretrained_fresh',
 '/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_inline_pred_laca_seed0_20261107': 'GPU5/6/7 | det=True | pretrained_fresh',
 '/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_balancev1_klonly_laca_gc_official_pretrain_seed0_20261107': 'GPU5/6/7 | det=True | pretrained_fresh',
 '/data/lurui/work_dirs/fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed0_20261022': 'GPU5/6/7 | det=True | pretrained_fresh',
 '/data/lurui/work_dirs/fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed1_20261027': 'GPU5/6/7 | det=True | pretrained_fresh',
 '/data/lurui/work_dirs/fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed2_20261028': 'GPU5/6/7 | det=True | pretrained_fresh',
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

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--family', choices=['1card', '3card', '3card-ext', 'matched24'], default='1card')
    args = parser.parse_args()
    arms = {
        '1card': ARMS_1CARD,
        '3card': ARMS_3CARD,
        '3card-ext': ARMS_3CARD_EXT,
        'matched24': ARMS_MATCHED24,
    }[args.family]
    groups = {}
    for name, d in arms.items():
        c = curve(d)
        if c:
            layer = PROTOCOL_LAYERS.get(d, '协议层未核实')
            groups.setdefault(layer, []).append((metrics(c), name))
    print('按物理卡与 deterministic/lineage 协议层分组；跨组不排名。')
    for layer in sorted(groups):
        rows = sorted(groups[layer], key=lambda r: -r[0][0])
        print(f'\n[{layer}]')
        if len(rows) == 1:
            print('单 run，仅登记，不产生组内名次结论。')
        print(f"{'#':<3}{'臂':<24}{'Peak3':>9}  {'top3':<18}{'BestVal':>9}  {'窗口mean/med':<30}{'n'}")
        for i, ((p3, top3, bv, be, wt, n), name) in enumerate(rows, 1):
            e3 = ','.join(f'ep{e}' for _, e in top3)
            print(f"{i:<3}{name:<24}{p3:>9.4f}  {e3:<18}{bv:>8.4f}@{be:<3}{wt:<30}{n}")


if __name__ == '__main__':
    main()
