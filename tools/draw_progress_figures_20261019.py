#!/usr/bin/env python3
"""Generate the 2026-10-19 progress report figure pack.

All result figures are rebuilt from on-disk `*.log.json` val records; no GPU,
no new evaluation. Architecture figures are schematic and use the current
mainline (GP-MSF + RSSM + optional complementary readout).

Usage:
    /home/lurui/envs/miniforge3/envs/r4det/bin/python \
        tools/draw_progress_figures_20261019.py
"""
import glob
import json
import os
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Rectangle

warnings.filterwarnings("ignore")

# ------------------------------------------------------------------ fonts
CJK = [
    "/home/lurui/.local/share/fonts/NotoSansCJKsc-Regular.otf",
    "/home/lurui/.local/share/fonts/NotoSansCJKsc-Bold.otf",
]
for f in CJK:
    if os.path.exists(f):
        font_manager.fontManager.addfont(f)
plt.rcParams["font.family"] = "Noto Sans CJK SC"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["svg.fonttype"] = "none"

# ------------------------------------------------------------------ style
C = {
    "base": "#6C8EBF",
    "base_dark": "#3D6491",
    "bptt0": "#2A9D8F",
    "armA": "#E76F51",
    "mci": "#8E7CC3",
    "c1": "#6A994E",
    "readout": "#F4A261",
    "bal_v1": "#B08968",
    "bal_v2": "#C62828",
    "pos": "#2E7D32",
    "neg": "#C62828",
    "gray": "#777777",
    "grid": "#DDDDDD",
    "band": "#F4F6F9",
    "window": "#FFF3CD",
    "txt": "#1A1A1A",
    "sub": "#666666",
}
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "assets", "progress_20261019")
os.makedirs(OUT, exist_ok=True)

RUNS = {
    "base_s0": "/data/lurui/work_dirs/fgfull_N4_no2d_igdr_2x4_24e_seed0",
    "base_s1": "/data/lurui/work_dirs/fgfull_N4_no2d_igdr_2x4_24e_seed1",
    "base_s2": "/data/lurui/work_dirs/fgfull_N4_no2d_igdr_2x4_24e_seed2",
    "bptt0": "/data/lurui/work_dirs/gpmsf_formal24e_dense_bptt0_seed0",
    "armA": "/data/lurui/work_dirs/gpmsf_formal24e_armA_dense_bptt1_seed0",
    "mci_v2_s0": "/data/lurui/work_dirs/fgfull_N4_no2d_igdr_mci_v2_2x4_24e_seed0",
    "c1": "/data/lurui/work_dirs/fgfull_N4_no2d_igdr_2x4_24e_c1valid_seed0",
    "bal_v1": "/data/lurui/work_dirs/balanced_pred_12e_screen_seed0",
    "bal_v2": "/data/lurui/work_dirs/balanced_pred_v2_12e_screen_seed0",
}


def load_curve(run_dir):
    """Return {epoch: {'overall':..., 'car':...}} from all val log records."""
    rec = {}
    for f in sorted(glob.glob(os.path.join(run_dir, "*.log.json"))):
        for line in open(f, encoding="utf-8"):
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("mode") != "val":
                continue
            if "pts_bbox/KITTI/Overall_3D_moderate" not in r:
                continue
            rec[r["epoch"]] = {
                "overall": r["pts_bbox/KITTI/Overall_3D_moderate"],
                "car": r.get("pts_bbox/KITTI/Car_3D_moderate_strict", np.nan),
                "bev": r.get("pts_bbox/KITTI/Overall_BEV_moderate", np.nan),
            }
    return dict(sorted(rec.items()))


CURVES = {k: load_curve(v) for k, v in RUNS.items()}


def window_mean(rec, lo=12, hi=16):
    vals = [rec[e]["overall"] for e in rec if lo <= e <= hi]
    return float(np.mean(vals)) if vals else float("nan")


def peak(rec):
    e = max(rec, key=lambda x: rec[x]["overall"])
    return rec[e]["overall"], e


def save(fig, name):
    for ext in ("png", "pdf", "svg"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=220,
                    bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", os.path.join(OUT, name + ".png"))


# ==================================================================
# Fig 1: main result dumbbell
# ==================================================================
def fig_main_results():
    # (label, window, peak, color, note, hatch)
    rows = [
        ("三 seed 基线\nno2d_igdr", 40.4400, 41.8296, C["base"], "mean ± sd (n=3)", False),
        ("GP-MSF + BPTT0\nseed0", 40.6101, 41.8270, C["bptt0"], "单 seed", False),
        ("GP-MSF + BPTT1\narm A, seed0", 41.2327, 42.1124, C["armA"], "单 seed", False),
        ("MCI-v2\nseed0", 39.3786, 42.9447, C["mci"], "ep7 峰值无权重", False),
        ("C1 有效性门控\nseed0", 39.8303, 40.6389, C["c1"], "已止损", False),
        ("互补 readout\narm A ep16 后处理", 43.2705, 43.5257, C["readout"],
         "同 source / 已看 val", True),
    ]
    fig, ax = plt.subplots(figsize=(11.8, 6.2))
    ys = np.arange(len(rows))[::-1]
    # baseline band
    ax.axvspan(40.4400 - 1.3475, 40.4400 + 1.3475, color="#E8EEF7", zorder=0)
    ax.axvline(40.4400, color=C["base"], lw=1.2, ls="--", zorder=1)

    for y, (lab, w, p, col, note, hatch) in zip(ys, rows):
        ax.plot([w, p], [y, y], color=col, lw=2.6, alpha=0.55, zorder=2)
        ax.scatter([w], [y], s=115, marker="o", facecolor="white" if hatch else col,
                   edgecolor=col, linewidth=2.4, zorder=3)
        ax.scatter([p], [y], s=135, marker="^", facecolor=col, edgecolor=col, zorder=3)
        delta = w - 40.4400
        ax.annotate(f"{w:.2f}", (w, y), xytext=(0, -17), textcoords="offset points",
                    ha="center", fontsize=9, color=col, fontweight="bold")
        # readout window/peak are only 0.26 apart: put peak above
        peak_off = (0, 11) if lab.startswith("互补") else (0, -17)
        ax.annotate(f"{p:.2f}", (p, y), xytext=peak_off, textcoords="offset points",
                    ha="center", fontsize=9, color=col)
        ax.annotate(note, (44.45, y), ha="right", va="center", fontsize=8,
                    color=C["sub"])
        if not np.isnan(delta) and lab.startswith(("GP-MSF", "MCI", "C1")):
            ax.annotate(f"Δ {delta:+.2f}", (w, y), xytext=(0, 11),
                        textcoords="offset points", ha="center", fontsize=8,
                        color=col)

    # baseline error bars on the baseline row itself
    y0 = ys[0]
    ax.errorbar([40.4400], [y0], xerr=[1.3475], fmt="none",
                ecolor=C["base"], elinewidth=2, capsize=4, zorder=1)
    ax.errorbar([41.8296], [y0], xerr=[1.3843], fmt="none",
                ecolor=C["base"], elinewidth=2, capsize=4, zorder=1)

    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows], fontsize=10)
    ax.set_xlim(37.6, 44.6)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_xlabel("Overall 3D moderate（ep12–16 窗口均值 / 全轮峰值）", fontsize=11)
    ax.set_title("主结果：窗口均值与全轮峰值（口径：Ped/Cyc@0.25, Car/Truck@0.5）",
                 fontsize=13, pad=12)
    ax.grid(axis="x", color=C["grid"], lw=0.8, alpha=0.7)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    handles = [
        Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor=C["txt"],
               markeredgewidth=2, label="窗口均值 ep12–16"),
        Line2D([], [], marker="^", ls="", color=C["txt"], label="全轮峰值"),
        Patch(facecolor="#E8EEF7", edgecolor="none", label="基线 ±1 sd"),
        Line2D([], [], color=C["base"], ls="--", lw=1.2, label="基线均值 40.44"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.16),
              ncol=4, frameon=False, fontsize=8.6)
    fig.subplots_adjust(left=0.23, right=0.98, top=0.90, bottom=0.23)
    fig.text(0.01, 0.01, "数据：work_dirs/*.log.json；基线 sd 为三 seed 窗口均值/峰值 sd。"
             "readout 不是新检测器，且同一 val 已被查看。", fontsize=8, color=C["sub"])
    save(fig, "fig03_main_results")


# ==================================================================
# Fig 2: training curves
# ==================================================================
def fig_curves():
    fig, axes = plt.subplots(1, 2, figsize=(14.6, 5.4), sharey=True,
                             gridspec_kw={"wspace": 0.06})
    ax = axes[0]
    for key, col, lw, alpha, lab in [
        ("base_s0", C["base"], 1.5, 0.65, "基线 seed0"),
        ("base_s1", C["base"], 1.5, 0.65, "基线 seed1"),
        ("base_s2", C["base"], 1.5, 0.65, "基线 seed2"),
        ("bptt0", C["bptt0"], 2.8, 1.0, "GP-MSF + BPTT0 (s0)"),
        ("armA", C["armA"], 2.8, 1.0, "GP-MSF + BPTT1 arm A (s0)"),
    ]:
        rec = CURVES[key]
        xs = list(rec)
        ys = [rec[e]["overall"] for e in xs]
        ax.plot(xs, ys, color=col, lw=lw, alpha=alpha, marker="o", ms=2.8,
                label=lab if key in ("base_s0", "bptt0", "armA") else None)
    # peaks: stagger annotations so the 42-43 cluster stays readable
    peak_ann = {
        "base_s1": ((7, 6), "43.14@15"),
        "armA": ((7, -15), "42.11@16"),
        "bptt0": ((-48, -15), "41.83@15"),
        "base_s0": ((-34, -14), "40.39@14"),
    }
    for key, col in [("bptt0", C["bptt0"]), ("armA", C["armA"]),
                     ("base_s1", C["base"]), ("base_s0", C["base"])]:
        rec = CURVES[key]
        p, e = peak(rec)
        ax.scatter([e], [p], marker="*", s=150, color=col, edgecolor="white",
                   linewidth=0.8, zorder=5)
        off, txt = peak_ann[key]
        ax.annotate(txt, (e, p), xytext=off, textcoords="offset points",
                    fontsize=8, color=col,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
    ax.axvspan(11.5, 16.5, color=C["window"], alpha=0.55, zorder=0)
    ax.set_title("(a) 主线：基线三 seed vs GP-MSF 两臂", fontsize=12)
    ax.set_xlabel("epoch")
    ax.set_ylabel("Overall 3D moderate")
    ax.set_xlim(0.5, 24.5)
    ax.set_ylim(14, 45)
    ax.grid(color=C["grid"], lw=0.7, alpha=0.6)
    ax.legend(fontsize=8.5, frameon=False, loc="upper center",
              bbox_to_anchor=(0.5, -0.14), ncol=2)
    ax.text(14, 15.0, "主口径窗口\nep12–16", ha="center", fontsize=8, color="#8A6D3B")

    ax = axes[1]
    # baseline mean curve
    all_ep = sorted(set(CURVES["base_s0"]) | set(CURVES["base_s1"]) | set(CURVES["base_s2"]))
    mean_ys = []
    for e in all_ep:
        vals = [CURVES[k][e]["overall"] for k in ("base_s0", "base_s1", "base_s2")
                if e in CURVES[k]]
        mean_ys.append(np.mean(vals) if vals else np.nan)
    ax.plot(all_ep, mean_ys, color=C["gray"], lw=1.2, ls="--", label="基线三 seed 均值")
    for key, col, lab, ls in [
        ("mci_v2_s0", C["mci"], "MCI-v2 seed0", "-"),
        ("c1", C["c1"], "C1 有效性门控 seed0", "-"),
        ("bal_v1", C["bal_v1"], "BalancedPredictive v1 (12e, 单卡)", "-"),
        ("bal_v2", C["bal_v2"], "BalancedPredictive v2 (运行中, 单卡)", "--"),
    ]:
        rec = CURVES[key]
        xs = list(rec)
        ys = [rec[e]["overall"] for e in xs]
        ax.plot(xs, ys, color=col, lw=2.2, ls=ls, marker="o", ms=2.8, label=lab)
        p, e = peak(rec)
        ax.scatter([e], [p], marker="*", s=130, color=col, edgecolor="white",
                   linewidth=0.8, zorder=5)
        off = {
            "mci_v2_s0": (-30, 8),
            "c1": (7, 7),
            "bal_v1": (9, 7),
            "bal_v2": (-6, -16),
        }[key]
        ax.annotate(f"{p:.2f}@{e}", (e, p), xytext=off, textcoords="offset points",
                    fontsize=8, color=col,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
    ax.axvspan(11.5, 16.5, color=C["window"], alpha=0.55, zorder=0)
    ax.set_title("(b) 探索臂与当前单卡筛选（不可与三卡主线直接横比）", fontsize=12)
    ax.set_xlabel("epoch")
    ax.set_xlim(0.5, 24.5)
    ax.grid(color=C["grid"], lw=0.7, alpha=0.6)
    ax.legend(fontsize=8.3, frameon=False, loc="upper center",
              bbox_to_anchor=(0.5, -0.14), ncol=2)
    fig.subplots_adjust(bottom=0.26, top=0.90)
    fig.suptitle("逐 epoch 训练曲线：Overall 3D moderate", fontsize=14, y=1.02)
    fig.text(0.01, -0.02, "数据：work_dirs/*.log.json；★ 为各 run 全轮峰值。"
             "MCI/C1 未跑满 24e；balanced 为单卡 12e，BN/有效 batch 不同。",
             fontsize=8, color=C["sub"])
    save(fig, "fig04_training_curves")


# ==================================================================
# Fig 3: GP-MSF class decomposition
# ==================================================================
def fig_decomposition():
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.8), sharey=True,
                             gridspec_kw={"wspace": 0.08})
    panels = [
        ("BPTT0 − 同 seed 基线", [("Ped", -0.322), ("Cyc", +0.101),
                                  ("Car", +1.460), ("Truck", +0.089)], 1.3293),
        ("arm A − 三 seed 均值", [("Ped", +0.433), ("Cyc", +0.162),
                                  ("Car", +0.136), ("Truck", +0.062)], 0.7927),
    ]
    for ax, (title, items, total) in zip(axes, panels):
        names = [x[0] for x in items] + ["合计"]
        vals = [x[1] for x in items] + [total]
        colors = [C["pos"] if v >= 0 else C["neg"] for v in vals[:-1]] + ["#333333"]
        bars = ax.bar(names, vals, color=colors, width=0.62, edgecolor="white",
                      linewidth=1.2)
        ax.axhline(0, color="#333333", lw=1)
        for b, v in zip(bars, vals):
            ax.annotate(f"{v:+.3f}", (b.get_x() + b.get_width() / 2, v),
                        xytext=(0, 5 if v >= 0 else -14), textcoords="offset points",
                        ha="center", fontsize=9.5,
                        color="#333333" if b is bars[-1] else (C["pos"] if v >= 0 else C["neg"]),
                        fontweight="bold" if b is bars[-1] else "normal")
        ax.set_title(title, fontsize=12)
        ax.grid(axis="y", color=C["grid"], lw=0.7, alpha=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("对 Overall 的贡献 = 类 AP Δ / 4", fontsize=10)
    axes[0].set_ylim(-0.55, 1.75)
    axes[0].text(0.02, 0.96, "Car 贡献 +1.460 = 净增益的 110%\n（Ped 反向抵消 −0.322）",
                 transform=axes[0].transAxes, fontsize=9, va="top",
                 bbox=dict(boxstyle="round,pad=0.35", fc="#FFF8E1", ec="#E8A33D"))
    axes[1].text(0.02, 0.96, "三 seed 尺度上四类均为非负\n但整体只有 +0.79，仍在 seed 噪声内",
                 transform=axes[1].transAxes, fontsize=9, va="top",
                 bbox=dict(boxstyle="round,pad=0.35", fc="#E8F5E9", ec="#6A994E"))
    fig.suptitle("GP-MSF 的增益拆解：它是 Car 3D 紧框专家，不是全局融合增益",
                 fontsize=13.5, y=1.03)
    fig.text(0.01, -0.03, "数据：docs/training_runs_full.md §108.2 表 2；"
             "分量口径 Ped/Cyc@0.25, Car/Truck@0.5。", fontsize=8, color=C["sub"])
    save(fig, "fig05_gpmsf_decomposition")


# ==================================================================
# Fig 4: seed noise vs module effect
# ==================================================================
def fig_seed_noise():
    # window means
    base_w = {k: window_mean(CURVES[k]) for k in ("base_s0", "base_s1", "base_s2")}
    base_c = {k: np.mean([CURVES[k][e]["car"] for e in CURVES[k] if 12 <= e <= 16])
              for k in ("base_s0", "base_s1", "base_s2")}
    seed_shift_overall = [base_w["base_s1"] - base_w["base_s0"],
                          base_w["base_s2"] - base_w["base_s0"],
                          base_w["base_s2"] - base_w["base_s1"]]
    seed_shift_car = [base_c["base_s1"] - base_c["base_s0"],
                      base_c["base_s2"] - base_c["base_s0"],
                      base_c["base_s2"] - base_c["base_s1"]]
    # module effects: Overall window mean minus three-seed mean
    base_mean = np.mean(list(base_w.values()))
    base_c_mean = np.mean(list(base_c.values()))
    mod_overall = [("BPTT0", window_mean(CURVES["bptt0"]) - base_mean, C["bptt0"]),
                   ("arm A", window_mean(CURVES["armA"]) - base_mean, C["armA"]),
                   ("readout", 43.27048 - 42.1288, C["readout"])]
    mod_car = [("BPTT0", 53.6801 - base_c_mean, C["bptt0"]),
               ("arm A", 51.4512 - base_c_mean, C["armA"])]

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.6),
                             gridspec_kw={"width_ratios": [1.22, 1.0], "wspace": 0.34})
    ax = axes[0]
    y = [1, 0]
    for yi, shifts, tag in zip(y, (seed_shift_overall, seed_shift_car),
                               ("Overall", "Car")):
        lo, hi = min(shifts), max(shifts)
        ax.add_patch(Rectangle((lo, yi - 0.30), hi - lo, 0.60,
                               facecolor="#E8EEF7", edgecolor="none", zorder=0))
        ax.scatter(shifts, [yi] * len(shifts), marker="o", s=70, color=C["gray"],
                   zorder=3)
        ax.annotate(f"{tag} seed 范围 {lo:+.2f} … {hi:+.2f}", (4.95, yi + 0.34),
                    ha="right", va="bottom", fontsize=8, color=C["sub"])
    for name, val, col in mod_overall:
        ax.scatter([val], [1], marker="D", s=88, color=col, zorder=4)
    for name, val, col in mod_car:
        ax.scatter([val], [0], marker="D", s=88, color=col, zorder=4)
    # stagger the three Overall labels and two Car labels
    ax.annotate(f"BPTT0 {mod_overall[0][1]:+.2f}", (mod_overall[0][1], 1),
                xytext=(-32, -18), textcoords="offset points", ha="right",
                fontsize=8.3, color=C["bptt0"], fontweight="bold")
    ax.annotate(f"arm A {mod_overall[1][1]:+.2f}", (mod_overall[1][1], 1),
                xytext=(0, -20), textcoords="offset points", ha="center",
                fontsize=8.3, color=C["armA"], fontweight="bold")
    ax.annotate(f"readout {mod_overall[2][1]:+.2f}", (mod_overall[2][1], 1),
                xytext=(0, 13), textcoords="offset points", ha="center",
                fontsize=8.3, color=C["readout"], fontweight="bold")
    ax.annotate(f"BPTT0 {mod_car[0][1]:+.2f}", (mod_car[0][1], 0),
                xytext=(0, 13), textcoords="offset points", ha="center",
                fontsize=8.3, color=C["bptt0"], fontweight="bold")
    ax.annotate(f"arm A {mod_car[1][1]:+.2f}", (mod_car[1][1], 0),
                xytext=(0, -18), textcoords="offset points", ha="center",
                fontsize=8.3, color=C["armA"], fontweight="bold")
    ax.axvline(0, color="#333333", lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels(["Overall 3D", "Car 3D strict"], fontsize=10)
    ax.set_xlim(-5.2, 5.2)
    ax.set_ylim(-0.65, 1.75)
    ax.set_xlabel("Δ AP（窗口均值）", fontsize=10)
    ax.set_title("(a) 模块效应 vs 纯 seed 变化", fontsize=12)
    ax.grid(axis="x", color=C["grid"], lw=0.7, alpha=0.6)
    ax.set_axisbelow(True)
    handles = [
        Line2D([], [], marker="o", ls="", color=C["gray"], label="纯 seed 变化"),
        Line2D([], [], marker="D", ls="", color=C["bptt0"], label="BPTT0"),
        Line2D([], [], marker="D", ls="", color=C["armA"], label="arm A"),
        Line2D([], [], marker="D", ls="", color=C["readout"], label="readout"),
    ]
    ax.legend(handles=handles, fontsize=8, frameon=False, ncol=2,
              loc="upper center", bbox_to_anchor=(0.5, 1.0))

    ax = axes[1]
    groups = ["Overall 3D", "Car 3D strict"]
    seed_sd = [np.std(list(base_w.values())), np.std(list(base_c.values()))]
    seed_range = [max(seed_shift_overall) - min(seed_shift_overall),
                  max(seed_shift_car) - min(seed_shift_car)]
    module_max = [max(abs(v[1]) for v in mod_overall),
                  max(abs(v[1]) for v in mod_car)]
    x = np.arange(len(groups))
    w = 0.25
    bars1 = ax.bar(x - w, seed_sd, w, color="#9FB3D1", label="seed sd")
    bars2 = ax.bar(x, seed_range, w, color="#6C8EBF", label="seed range")
    bars3 = ax.bar(x + w, module_max, w, color=C["armA"], label="module max")
    for bars in (bars1, bars2, bars3):
        for b in bars:
            ax.annotate(f"{b.get_height():.2f}",
                        (b.get_x() + b.get_width() / 2, b.get_height()),
                        xytext=(0, 4), textcoords="offset points", ha="center",
                        fontsize=8.6)
    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=9)
    ax.set_ylabel("AP", fontsize=10)
    ax.set_ylim(0, 10.2)
    ax.set_title("(b) 分辨率对比：效应小于 seed 噪声", fontsize=12)
    ax.grid(axis="y", color=C["grid"], lw=0.7, alpha=0.6)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8.2, frameon=False, ncol=3, loc="upper center")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.suptitle("为什么不能把 +0.2 / +0.8 写成“有效”：seed 零假设的分辨力", fontsize=13.5, y=1.04)
    fig.text(0.01, -0.05, "数据：三 seed 基线与 GP-MSF 两臂的 work_dirs 日志；"
             "readout 用 §123 的两 reader seed 均值。seed 范围是已观测零假设，不是通用显著性阈值。",
             fontsize=8, color=C["sub"])
    save(fig, "fig06_seed_noise")


# ==================================================================
# Fig 5: pre-NMS coverage funnel
# ==================================================================
def fig_pre_nms():
    stages = ["raw", "topK", "score", "NMS", "final"]
    data = {
        "Pedestrian": [99.5996, 63.0631, 63.0631, 61.7618, 60.6607],
        "Cyclist": [99.2569, 76.7301, 76.7301, 76.3121, 76.0334],
        "Car": [85.4850, 71.8872, 71.8872, 66.4756, 64.8017],
        "Truck": [51.4957, 43.8034, 43.8034, 38.5328, 38.1054],
    }
    micro = [85.0398, 67.6461, 67.6461, 63.9228, 62.8462]
    colors = {"Pedestrian": "#E76F51", "Cyclist": "#8E7CC3",
              "Car": "#2A9D8F", "Truck": "#3D6491"}
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 4.8),
                             gridspec_kw={"width_ratios": [1.35, 1.0], "wspace": 0.28})
    ax = axes[0]
    x = np.arange(len(stages))
    for name, ys in data.items():
        ax.plot(x, ys, marker="o", lw=2.2, ms=5, color=colors[name], label=name)
    ax.plot(x, micro, marker="s", lw=1.4, ls="--", color="#333333", label="micro")
    ax.set_xticks(x)
    ax.set_xticklabels(stages)
    ax.set_ylim(30, 103)
    ax.set_ylabel("GT 几何覆盖率 (%)", fontsize=10)
    ax.set_title("(a) 候选覆盖漏斗：损失主要集中在 raw→topK", fontsize=12)
    ax.grid(color=C["grid"], lw=0.7, alpha=0.6)
    ax.legend(fontsize=8.5, frameon=True, framealpha=0.92, edgecolor="none",
              ncol=2, loc="upper right")
    ax.annotate("Truck raw 仅 51.5%\n681 GT 无 IoU≥0.5 框", (0, 51.5),
                xytext=(0.35, 38), textcoords="data", fontsize=8.5,
                color=colors["Truck"],
                arrowprops=dict(arrowstyle="->", color=colors["Truck"], lw=1.2))
    ax.annotate("topK −17.39 pt\n1551 GT", (1, 67.6), xytext=(1.2, 84),
                textcoords="data", fontsize=8.5, color=C["neg"],
                arrowprops=dict(arrowstyle="->", color=C["neg"], lw=1.2))

    ax = axes[1]
    loss = {
        "Pedestrian": [365, 0, 13, 11],
        "Cyclist": [485, 0, 9, 6],
        "Car": [593, 0, 236, 73],
        "Truck": [108, 0, 74, 6],
    }
    x = np.arange(4)
    bottom = np.zeros(4)
    for name in ["Pedestrian", "Cyclist", "Car", "Truck"]:
        vals = np.array(loss[name], dtype=float)
        ax.bar(x, vals, bottom=bottom, color=colors[name], width=0.62, label=name,
               edgecolor="white", linewidth=0.8)
        bottom += vals
    for xi, tot in zip(x, bottom):
        ax.annotate(f"{int(tot)} GT", (xi, tot), xytext=(0, 4),
                    textcoords="offset points", ha="center", fontsize=9,
                    fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(["raw→topK", "topK→score", "score→NMS", "NMS→final"],
                       fontsize=9)
    ax.set_ylabel("丢失 GT 数", fontsize=10)
    ax.set_title("(b) 各阶段丢失 GT（按类别）", fontsize=12)
    ax.grid(axis="y", color=C["grid"], lw=0.7, alpha=0.6)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8.5, frameon=False)
    fig.suptitle("pre-NMS 审计：AP 的主要损失不在后处理，而在候选筛选与 Truck 几何缺口",
                 fontsize=13.5, y=1.04)
    fig.text(0.01, -0.05, "数据：docs/training_runs_full.md §128（arm A ep16, 2040 帧, 8917 GT, Other 已排除）；"
             "覆盖为“存在达到阈值的框”，非一对一匹配，也不是官方 moderate recall。",
             fontsize=8, color=C["sub"])
    save(fig, "fig07_pre_nms_funnel")


# ==================================================================
# Fig 6: z / prior mechanism
# ==================================================================
def fig_mechanism():
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.6),
                             gridspec_kw={"width_ratios": [0.9, 1.25], "wspace": 0.3})
    ax = axes[0]
    names = ["zero_z", "prior_only", "shuffle_z"]
    vals = [0.3802, 0.0587, 0.0467]
    cols = ["#B85450", "#8E7CC3", "#6C8EBF"]
    bars = ax.bar(names, vals, color=cols, width=0.58, edgecolor="white")
    for b, v in zip(bars, vals):
        ax.annotate(f"{v:.3f}", (b.get_x() + b.get_width() / 2, v),
                    xytext=(0, 4), textcoords="offset points", ha="center",
                    fontsize=10, fontweight="bold")
    ax.set_ylabel("head 相对变化", fontsize=10)
    ax.set_ylim(0, 0.46)
    ax.set_title("(a) z 干预：强因果通道，弱样本特异信息", fontsize=12)
    ax.grid(axis="y", color=C["grid"], lw=0.7, alpha=0.6)
    ax.set_axisbelow(True)
    ax.text(0.02, 0.95, "zero_z 0.38 vs shuffle_z 0.047\n→ z 被使用，但换样本后信息几乎消失",
            transform=ax.transAxes, fontsize=8.8, va="top",
            bbox=dict(boxstyle="round,pad=0.3", fc="#FCE4EC", ec="#B85450"))

    ax = axes[1]
    models = ["mainline\nep16", "arm A\nep18", "balanced v1\nep12", "balanced v2\nep8"]
    prior = [0.4917, 0.5134, 0.7392, 0.7937]
    rival = [0.5553, 0.5925, 0.7745, 0.8343]
    win = [0.439, 0.437, 0.423, 0.392]
    x = np.arange(len(models))
    w = 0.34
    ax.bar(x - w / 2, prior, w, color="#8E7CC3", label="prior")
    ax.bar(x + w / 2, rival, w, color="#BDBDBD", label="posterior_now (persistence)")
    for xi, (a, b, c) in enumerate(zip(prior, rival, win)):
        ax.annotate(f"gap {a - b:+.3f}\nwin {c:.3f}", (xi, max(a, b)),
                    xytext=(0, 4), textcoords="offset points", ha="center",
                    fontsize=8.2, color=C["sub"])
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=8.6)
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("next-frame calibrated $R^2$ (h=1)", fontsize=10)
    ax.axhline(1.0, color=C["grid"], lw=0.8)
    ax.set_title("(b) prior 仍追不上自己的 persistence（win<0.5 即未过门）", fontsize=12)
    ax.grid(axis="y", color=C["grid"], lw=0.7, alpha=0.6)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8.5, frameon=False, loc="upper left")
    fig.suptitle("机制诊断：RSSM 的随机 latent 目前不是“预测器”，而是 h_t 的有损副本",
                 fontsize=13.5, y=1.04)
    fig.text(0.01, -0.05, "数据：docs/training_runs_full.md §49（z 干预）、§107.8/§107.9（三视界预测探针）；"
             "balanced v2 为 ep8 初步读数，run 仍在进行。", fontsize=8, color=C["sub"])
    save(fig, "fig08_mechanism_z_prior")


# ==================================================================
# Fig 7: timeline
# ==================================================================
def fig_timeline():
    events = [
        ("9/22", "三 seed 基线\nno2d_igdr", "40.44 ± 1.35", C["base"]),
        ("9/25", "z_t 因果诊断\nlow-dim latent", "有通道/无判别", C["mci"]),
        ("9/27", "路线 A/B/C\nInnovation / Object-centric", "机制过、AP 止损", C["neg"]),
        ("9/29", "MAI\n三 seed", "39.85 ± 0.42", C["mci"]),
        ("10/03", "MCI / MCI-v2\nA2 / C1", "尖峰不可用", C["neg"]),
        ("10/13", "GP-MSF\n几何多尺度融合", "40.61 / 41.23", C["bptt0"]),
        ("10/17", "评测自审\nG1–G4 门", "seed 噪声 ±2.2", "#333333"),
        ("10/18", "OCGR / box-query\n互补 readout", "几何止损 / +1.1", C["readout"]),
        ("10/19", "pre-NMS 审计\n候选预算反事实", "topK −17.4 pt", C["armA"]),
    ]
    fig, ax = plt.subplots(figsize=(14.2, 3.6))
    ax.set_xlim(-0.6, len(events) - 0.4)
    ax.set_ylim(-1.3, 1.8)
    ax.axis("off")
    ax.plot([0, len(events) - 1], [0, 0], color="#CCCCCC", lw=3, zorder=0)
    for i, (date, title, note, col) in enumerate(events):
        ax.scatter([i], [0], s=160, color=col, edgecolor="white", linewidth=2, zorder=3)
        up = i % 2 == 0
        y_text = 0.42 if up else -0.42
        ax.plot([i, i], [0, 0.22 if up else -0.22], color=col, lw=1.5, zorder=2)
        ax.text(i, y_text + (0.08 if up else -0.08), date, ha="center",
                va="bottom" if up else "top", fontsize=9, color=col, fontweight="bold")
        ax.text(i, y_text + (0.32 if up else -0.32), title, ha="center",
                va="bottom" if up else "top", fontsize=8.2, color=C["txt"])
        ax.text(i, y_text + (0.78 if up else -0.78), note, ha="center",
                va="bottom" if up else "top", fontsize=7.6, color=C["sub"])
    ax.set_title("9.22 → 10.19 网络研究时间线：从“加模块”到“机制可证伪 + 找真瓶颈”",
                 fontsize=13, pad=12)
    save(fig, "fig09_timeline")


# ==================================================================
# Fig 8: current pipeline schematic
# ==================================================================
def _box(ax, x, y, w, h, text, fc, ec, fs=9, lw=1.6, ls="-", tc=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35,rounding_size=0.8",
                                facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            color=tc or C["txt"], linespacing=1.25)


def _arrow(ax, xy1, xy2, color="#333333", lw=1.6, ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch(xy1, xy2, arrowstyle="-|>", mutation_scale=12,
                                 color=color, linewidth=lw, linestyle=ls,
                                 connectionstyle=f"arc3,rad={rad}"))


def fig_pipeline():
    fig, ax = plt.subplots(figsize=(15.2, 7.4))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 58)
    ax.axis("off")
    ax.set_title("当前主线网络：R4Det + GP-MSF + RSSM（可选互补 readout）",
                 fontsize=14, pad=10)

    # column headers
    ax.text(16, 55.5, "输入 / 单帧编码", ha="center", fontsize=10, color=C["sub"])
    ax.text(46, 55.5, "跨模态融合", ha="center", fontsize=10, color=C["sub"])
    ax.text(70, 55.5, "时序状态", ha="center", fontsize=10, color=C["sub"])
    ax.text(90, 55.5, "检测 / 读出", ha="center", fontsize=10, color=C["sub"])

    # radar branch
    _box(ax, 2, 40, 11, 6, "4D Radar\npoints", "#DAE8FC", "#6C8EBF")
    _box(ax, 16, 40, 15, 6, "Radar encoder\nSECOND + FPN", "#DAE8FC", "#6C8EBF")
    _box(ax, 34, 40, 15, 6, "R0 / R1 / R2\n原生多尺度", "#DAE8FC", "#6C8EBF")
    _arrow(ax, (13.2, 43), (15.8, 43))
    _arrow(ax, (31.2, 43), (33.8, 43))

    # camera branch
    _box(ax, 2, 28, 11, 6, "Multi-view\nimages", "#FDEBC8", "#E8A33D")
    _box(ax, 16, 28, 15, 6, "ResNet-50 + FPN\nP2 / P3 / P4", "#FDEBC8", "#E8A33D")
    _box(ax, 34, 28, 15, 6, "Depth + LSS\n→ Camera BEV", "#FDEBC8", "#E8A33D")
    _arrow(ax, (13.2, 31), (15.8, 31))
    _arrow(ax, (31.2, 31), (33.8, 31))

    # fusion
    _box(ax, 52, 33, 11, 7, "ConcatConv\nfusion", "#F5F5F5", "#999999")
    _box(ax, 66, 33, 13, 7, "GP-MSF\n几何配对多尺度", "#D8F3EE", "#2A9D8F", fs=9.5, lw=2.2)
    _box(ax, 82, 33, 10, 7, "RSSM\nh_t, z_t (BPTT)", "#FCE4D6", "#B85450", fs=9.5, lw=2.2)
    _box(ax, 82, 20, 10, 6, "Anchor3D\nhead", "#F5F5F5", "#999999")
    _box(ax, 93.5, 26.5, 5.5, 6, "3D\nboxes", "#F5F5F5", "#999999")
    _arrow(ax, (41.5, 43), (51.8, 37.5))
    _arrow(ax, (49.5, 31), (51.8, 35.5))
    _arrow(ax, (63.2, 36.5), (65.8, 36.5))
    _arrow(ax, (79.2, 36.5), (81.8, 36.5))
    _arrow(ax, (89.5, 33), (89.5, 26.2))
    _arrow(ax, (92.5, 23), (93.2, 26.3))

    # GP-MSF inputs (native multi-scale): bracket both branches into GP-MSF top
    ax.plot([49.2, 51.0], [43.0, 43.0], color="#2A9D8F", lw=1.3, ls="--")
    ax.plot([49.2, 51.0], [31.0, 31.0], color="#E8A33D", lw=1.3, ls="--")
    ax.plot([51.0, 51.0], [31.0, 49.0], color="#777777", lw=1.3, ls="--")
    ax.plot([51.0, 66.0], [49.0, 49.0], color="#777777", lw=1.3, ls="--")
    _arrow(ax, (66.0, 49.0), (66.0, 40.4), color="#777777", ls="--", lw=1.3)
    ax.text(58.5, 49.8, "image FPN P2–P4 + radar R0–R2\n+ depth / calib / xyz",
            fontsize=7.6, color=C["sub"], ha="center", va="bottom")

    # RSSM recurrence
    _arrow(ax, (94.8, 36.8), (89.8, 39.8), color="#B85450", lw=1.4, rad=-0.45)
    ax.text(96.0, 39.6, "h_t, z_t\nrecurrent", fontsize=7.4, color="#B85450", ha="center")

    # readout (dashed)
    _box(ax, 65, 9, 22, 7, "互补 readout（冻结后处理）\n类几何 + 3D 质量", "#FFF3CD", "#E8A33D",
         fs=8.8, ls="--")
    _box(ax, 93.5, 9, 5.5, 7, "final\nboxes", "#FFF3CD", "#E8A33D", fs=8.5, ls="--")
    ax.plot([96.25, 96.25], [26.5, 17.6], color="#E8A33D", ls="--", lw=1.4)
    ax.plot([96.25, 88.5], [17.6, 17.6], color="#E8A33D", ls="--", lw=1.4)
    _arrow(ax, (88.5, 17.6), (88.5, 16.3), color="#E8A33D", ls="--", lw=1.4)
    _arrow(ax, (87.2, 12.5), (93.2, 12.5), color="#E8A33D", ls="--", lw=1.4)
    ax.text(78, 7.3, "同一 source / 已查看 val；非新检测器，未过 +2 门",
            fontsize=7.4, color="#8A6D3B", ha="center")

    # note
    ax.text(2, 3.0, "实线：训练主线；虚线：冻结 / 可选后处理。\n"
            "GP-MSF 只在当前帧取证，不读 GT / 未来帧；RSSM 支持 BPTT0/1 与不同融合变体。",
            fontsize=8.2, color=C["sub"], va="bottom")
    save(fig, "fig01_pipeline")


# ==================================================================
# Fig 9: GP-MSF module detail
# ==================================================================
def fig_gpmsf():
    fig, ax = plt.subplots(figsize=(13.8, 6.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 60)
    ax.axis("off")
    ax.set_title("GP-MSF：在共享米制地址上重新取原生多尺度证据，再双向配对",
                 fontsize=13.5, pad=8)

    # left inputs
    for i, t in enumerate(["Image P2\n(120×160)", "Image P3\n(60×80)", "Image P4\n(30×40)"]):
        _box(ax, 2, 42 - i * 7, 17, 5.2, t, "#FDEBC8", "#E8A33D", fs=8.5)
    for i, t in enumerate(["Radar R0\n(248×216)", "Radar R1\n(124×108)", "Radar R2\n(62×54)"]):
        _box(ax, 2, 18 - i * 7, 17, 5.2, t, "#DAE8FC", "#6C8EBF", fs=8.5)

    # center
    _box(ax, 26, 31, 19, 9, "共享米制地址\nK=4 heads\n径向 / 切向有限支持",
         "#EDE6F7", "#8E7CC3", fs=8.6, lw=2.0)
    _box(ax, 26, 17, 19, 9, "双向采样\nimage ↔ radar\n同一物理地址",
         "#D8F3EE", "#2A9D8F", fs=8.6, lw=2.0)
    _box(ax, 51, 31, 19, 9, "内容匹配 + 层级选择\nmasked softmax\n不做全 level 笛卡尔积",
         "#EDE6F7", "#8E7CC3", fs=8.4, lw=2.0)
    _box(ax, 51, 17, 19, 9, "input xyz 局部支持\n5×5 邻域 → 有效性\n无回波 → null",
         "#DAE8FC", "#6C8EBF", fs=8.4, lw=2.0)

    # right outputs
    _box(ax, 76, 38, 20, 7, "M_R：radar → camera\n（配对内容帮助拒绝邻车回波）",
         "#D8F3EE", "#2A9D8F", fs=8.2)
    _box(ax, 76, 27, 20, 7, "M_I：image → radar\n（无雷达支持时仍可取证）",
         "#FDEBC8", "#E8A33D", fs=8.2)
    _box(ax, 76, 15, 20, 7, "零初始化投影\n+ 残差回 ConcatConv",
         "#F5F5F5", "#999999", fs=8.4, lw=2.0)

    # arrows
    for y in (44.5, 37.5, 30.5):
        _arrow(ax, (19.3, y), (25.7, 36.5), color="#E8A33D", lw=1.2)
    for y in (20.5, 13.5, 6.5):
        _arrow(ax, (19.3, y), (25.7, 21.5), color="#6C8EBF", lw=1.2)
    _arrow(ax, (45.2, 35.5), (50.7, 35.5))
    _arrow(ax, (45.2, 21.5), (50.7, 21.5))
    _arrow(ax, (70.2, 35.5), (75.7, 40.5), color="#2A9D8F")
    _arrow(ax, (70.2, 21.5), (75.7, 30.0), color="#E8A33D")
    _arrow(ax, (70.2, 28), (75.7, 18.8), color="#777777")
    _arrow(ax, (26, 26), (26, 30.7), color="#8E7CC3", lw=1.3)
    _arrow(ax, (60.5, 30.7), (60.5, 26.3), color="#8E7CC3", lw=1.3)

    # annotations
    ax.text(26, 54, "① 先把 BEV 地址映射到各原生层", fontsize=8.8, color="#8E7CC3")
    ax.text(51, 12.5, "② 内容匹配决定“用哪种分辨率解释此处”", fontsize=8.8, color="#8E7CC3")
    ax.text(76, 9.5, "③ 输出恒等起步：step0 与基线逐位相同", fontsize=8.4, color=C["sub"])
    ax.text(76, 50, "无雷达支持：M_R = 0\nimage 仍可走 fallback", fontsize=7.8,
            color=C["sub"], ha="center")
    ax.text(2, 2, "输入：当前帧 img_feats / SECOND outputs / predicted depth / calib / input radar xyz；"
            "不读 GT、未来帧或分割。", fontsize=8, color=C["sub"])
    save(fig, "fig02_gpmsf_module")


if __name__ == "__main__":
    fig_main_results()
    fig_curves()
    fig_decomposition()
    fig_seed_noise()
    fig_pre_nms()
    fig_mechanism()
    fig_timeline()
    fig_pipeline()
    fig_gpmsf()
    print("done ->", OUT)
