#!/usr/bin/env python3
"""Group-meeting figure 2: KL revival evidence — state motion content grows.

Panel A (cross-arm, state AUC probe E2 combined AUC, docs/evidence/
state_auc_probe_fwbptt2_20261214/d1_readings_*.json):
    fwnats01 ep6 = 0.5877 (no detection-side gradient)
    bptt2   ep6 = 0.5908
    bptt2   ep16 = 0.6082  (grows with training only when gradient flows)

Panel B (fw v2 write-head per-epoch AUC, docs/evidence/
fwv2abd2_mechgates_20261214/v2_auc_ep{12,14,18,24}_readings.json):
    E1 (t-1 -> t) = 0.8825 / 0.8896 / 0.8696 / 0.8746  (gate 0.70 always pass)
    E2 (t-2 -> t) = 0.7699 / 0.8056 / 0.8239 / 0.8292  (monotone rise, no
    erosion, stays below the 0.884 pure-geometry bound -> real learned motion
    content, not a geometry shortcut)

Outputs:
  assets/progress_20261019/fig_kl_revival_auc_20261222.{svg,png,pdf}
  slides/gm_assets/fig_kl_revival_auc.{svg,png,pdf}
"""
import json
import os
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)

for p in ["/home/lurui/.local/share/fonts/NotoSansCJKsc-Regular.otf",
          "/home/lurui/.local/share/fonts/NotoSansCJKsc-Bold.otf"]:
    fm.fontManager.addfont(p)
plt.rcParams["font.family"] = "Noto Sans CJK SC"
plt.rcParams["axes.unicode_minus"] = False

INK = "#222222"
GRAY = "#888888"
GREEN = "#3E7A5E"
GREEN_L = "#6AAE8B"
BLUE = "#3F6AA6"
RED = "#D64545"
GOLD = "#C9793A"

EV = os.path.join(_REPO, "docs", "evidence")

# ---------------- data ----------------
E1 = [0.8825, 0.8896, 0.8696, 0.8746]
E2 = [0.7699, 0.8056, 0.8239, 0.8292]
EPS = [12, 14, 18, 24]

# sanity: re-read from evidence JSONs, keep plotted constants in sync
for ep, e1v, e2v in zip(EPS, E1, E2):
    d = json.load(open(os.path.join(
        EV, f"fwv2abd2_mechgates_20261214/v2_auc_ep{ep}_readings.json")))
    assert abs(d["per_edge"]["e1"]["auc"] - e1v) < 5e-4, (ep, "e1")
    assert abs(d["per_edge"]["e2"]["auc"] - e2v) < 5e-4, (ep, "e2")

BARS = [("fwnats01\nep6", 0.5877, GRAY), ("BPTT k=2\nep6", 0.5908, GREEN_L),
        ("BPTT k=2\nep16", 0.6082, GREEN)]
d = json.load(open(os.path.join(
    EV, "state_auc_probe_fwbptt2_20261214/d1_readings_bptt2_ep16.json")))
assert abs(d["edges"]["e2"]["auc_combined"] - BARS[-1][1]) < 5e-4

# ---------------- figure ----------------
fig, (a1, a2) = plt.subplots(
    1, 2, figsize=(13.6, 5.2), gridspec_kw={"width_ratios": [1, 1.55]})
fig.suptitle("救活证据：接上检测侧梯度后，状态里的运动内容随训练单调增长",
             fontsize=16, fontweight="bold", color=INK, y=0.98)


def style(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=10, colors=INK)
    ax.grid(True, axis="y", lw=0.5, color="#DDDDDD")
    ax.set_axisbelow(True)


# ---- Panel A: cross-arm bars ----
xs = range(len(BARS))
a1.bar(xs, [v for _, v, _ in BARS], width=0.58,
       color=[c for _, _, c in BARS], edgecolor="white")
a1.axhline(0.5, color=GRAY, lw=1.2, ls=":", zorder=0)
a1.text(2.45, 0.502, "随机水平 0.5", fontsize=9.5, color=GRAY, ha="right",
        va="bottom")
for x, (_, v, _) in zip(xs, BARS):
    a1.text(x, v + 0.004, f"{v:.3f}", ha="center", fontsize=11,
            fontweight="bold", color=INK)
# growth bracket on the bptt2 pair
a1.annotate("", xy=(2.28, 0.6082), xytext=(2.28, 0.5908),
            arrowprops=dict(arrowstyle="<->", color=GOLD, lw=1.6))
a1.text(2.36, 0.5995, "+0.017\nep6→ep16", fontsize=9.5, color=GOLD,
        va="center")
a1.text(0.5, 0.633, "无梯度对照：停在 0.588", fontsize=9.5, color=GRAY, ha="center")
a1.set_xticks(list(xs), [n for n, _, _ in BARS])
a1.set_ylim(0.45, 0.65)
a1.set_ylabel("状态 AUC 探针 · E2 运动内容读数", fontsize=11)
a1.set_title("跨臂对照：只有梯度流通时内容才增长", fontsize=12.5,
             fontweight="bold", color=INK, pad=10)
style(a1)

# ---- Panel B: fw v2 per-epoch AUC ----
a2.plot(EPS, E1, lw=1.8, color=BLUE, marker="o", ms=5, label="E1（t−1 → t）")
a2.plot(EPS, E2, lw=3.0, color=GREEN, marker="o", ms=7, label="E2（t−2 → t）")
for x, v in zip(EPS, E2):
    a2.text(x, v - 0.014, f"{v:.3f}", ha="center", va="top", fontsize=10.5,
            fontweight="bold", color=GREEN)
a2.axhline(0.5, color=GRAY, lw=1.2, ls=":")
a2.text(10.8, 0.506, "随机 0.5", fontsize=9.5, color=GRAY, ha="left")
a2.axhline(0.70, color=BLUE, lw=1.1, ls="--", alpha=0.55)
a2.text(23.8, 0.706, "E1 门 0.70", fontsize=9.5, color=BLUE, ha="right")
a2.axhline(0.884, color=RED, lw=1.4, ls=":")
a2.text(23.8, 0.892, "纯几何上界 0.884（≥0.87 = 捷径警告）", fontsize=9.5,
        color=RED, ha="right", va="bottom")
a2.annotate("单调上行 +0.059，无侵蚀\n且未触几何上界 → 学到的是真运动内容",
            xy=(22.5, 0.829), xytext=(15.2, 0.62), fontsize=10.5, color=INK,
            arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.6))
a2.set_xlabel("epoch", fontsize=11)
a2.set_ylabel("fw v2 写头逐 epoch AUC（600 val 场景）", fontsize=11)
a2.set_xlim(10.5, 25.5)
a2.set_ylim(0.5, 0.96)
a2.set_title("fw v2 主线：写头预测质量单调提升、无捷径化", fontsize=12.5,
             fontweight="bold", color=INK, pad=10)
a2.legend(fontsize=10.5, frameon=False, loc="lower right")
style(a2)

fig.tight_layout(rect=(0, 0.03, 1, 0.94))
fig.text(0.01, 0.01,
         "数据：docs/evidence/fwv2abd2_mechgates_20261214/ · "
         "docs/evidence/state_auc_probe_fwbptt2_20261214/（脚本内断言与 JSON 原值核对）",
         fontsize=8.5, color=GRAY)

out = os.path.join(_REPO, "assets", "progress_20261019")
name = "fig_kl_revival_auc_20261222"
os.makedirs(out, exist_ok=True)
for ext in ("svg", "png", "pdf"):
    fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=200)

slides = os.path.join(_REPO, "slides", "gm_assets")
os.makedirs(slides, exist_ok=True)
for ext in ("svg", "png", "pdf"):
    shutil.copyfile(os.path.join(out, f"{name}.{ext}"),
                    os.path.join(slides, f"fig_kl_revival_auc.{ext}"))
print("saved", os.path.join(out, name + ".{svg,png,pdf}"))
