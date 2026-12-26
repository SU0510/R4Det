#!/usr/bin/env python3
"""Group-meeting figure 2 (v2): Stage B PathC v5c vs PathB v5b val curves.

Data from training logs (bs=1, Overall_3D_moderate):
  PathC v5c (GPU7, history+aligned-prior+prior_occ consumers, still running):
    ep1-11 = 26.2309 37.4470 41.8263 39.9235 43.4143 40.8854 44.0830
             46.6313 47.0271 45.3214 45.4762
  PathB v5b (GPU6, posterior-only consumer, stopped at ep12):
    ep1-11 = 31.8015 34.5266 40.3568 37.4245 39.9935 40.7608 41.5411
             45.2337 46.2019 45.0906 43.8766
  References: trunk n3pkg Peak-3 45.9742 (GPU6, cross-card note);
              fwv1 Peak-3 46.6240 (GPU5); dkpdet GPU7 anchor 45.07;
              old unreproduced spike 47.52@ep9 (12e-truncated, §207).

Outputs:
  assets/progress_20261019/fig_pathc_val_curve_20261222.{svg,png,pdf}
  slides/gm_assets/fig_pathc_val_curve.{svg,png,pdf}
"""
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
BLUE = "#3F6AA6"
RED = "#D64545"
GOLD = "#C9793A"

PATHC = [26.2309, 37.4470, 41.8263, 39.9235, 43.4143, 40.8854, 44.0830,
         46.6313, 47.0271, 45.3214, 45.4762]
PATHB = [31.8015, 34.5266, 40.3568, 37.4245, 39.9935, 40.7608, 41.5411,
         45.2337, 46.2019, 45.0906, 43.8766]

fig, ax = plt.subplots(figsize=(11.5, 5.6))
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.tick_params(labelsize=10, colors=INK)
ax.grid(True, axis="y", lw=0.5, color="#DDDDDD")
ax.set_axisbelow(True)

eps = list(range(1, len(PATHC) + 1))
ax.plot(eps, PATHC, lw=3.0, color=GREEN, marker="o", ms=6.5, zorder=5,
        label="PathC v5c（三消费者全开，GPU7，仍在跑）")
ax.plot(eps, PATHB, lw=2.0, color=BLUE, marker="s", ms=5, alpha=0.9,
        label="PathB v5b（仅 posterior 消费者，GPU6，ep12 止损）")

# reference lines
ax.axhline(45.07, color=GRAY, lw=1.2, ls=":")
ax.text(1.05, 44.45, "同卡 dkpdet 基线 Peak-3 45.07", fontsize=9.5, color=GRAY,
        ha="left", bbox=dict(fc="white", ec="none", alpha=0.85), zorder=6)
ax.axhline(45.9742, color=GOLD, lw=1.3, ls="--", alpha=0.8)
ax.text(1.05, 46.12, "trunk n3pkg Peak-3 45.97（GPU6 · 跨卡参照）", fontsize=9.5,
        color=GOLD, ha="left", bbox=dict(fc="white", ec="none", alpha=0.9), zorder=7)
ax.axhline(46.624, color=RED, lw=1.3, ls="--", alpha=0.65)
ax.text(1.05, 47.45, "fwv1 家族最强 Peak-3 46.62（GPU5）", fontsize=9.5, color=RED,
        ha="left", bbox=dict(fc="white", ec="none", alpha=0.85), zorder=6)

# PathC ep8/ep9 highlight
ax.annotate("47.03  家族完整 run 最高单点\n（今早 05:12+8 出数）", xy=(9, 47.0271),
            xytext=(5.0, 48.3), fontsize=11.5, fontweight="bold", color=GREEN,
            arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.8))
ax.text(9, 47.45, "46.63", ha="center", fontsize=10, color=GREEN,
        fontweight="bold")
# PathB peak marker
ax.text(9, 45.55, "46.20", ha="center", fontsize=9.5, color=BLUE)

# PathB stop marker
ax.axvline(11.5, color=BLUE, lw=1.0, ls=":", alpha=0.6)
ax.text(11.42, 30.0, "PathB\nep12 止损", fontsize=9, color=BLUE, ha="right")

# ongoing arrow
ax.annotate("", xy=(12.1, 42.0), xytext=(11.1, 42.0),
            arrowprops=dict(arrowstyle="->", color=GREEN, lw=2.0))
ax.text(11.55, 42.6, "继续跑\n剩 7ep", fontsize=9, color=GREEN, ha="center")

# Peak-3 summary box
peak3c = (47.0271 + 46.6313 + 45.4762) / 3
ax.text(0.985, 0.04,
        f"当前 Peak-3：PathC {peak3c:.3f}（ep9/8/11） vs PathB 45.509\n"
        "ep10–11 回落：尖峰还是平台，ep12+ 判读",
        transform=ax.transAxes, fontsize=10, color=INK, ha="right", va="bottom",
        bbox=dict(boxstyle="round,pad=0.45", fc="#F6F7F9", ec="#CCCCCC"))

ax.set_xlim(0.5, 12.3)
ax.set_ylim(24, 50)
ax.set_xticks(range(1, 13))
ax.set_xlabel("epoch", fontsize=11)
ax.set_ylabel("Overall 3D moderate (AP)", fontsize=11)
ax.set_title("Stage B 预训练消费者接回：PathC ep9 = 47.03，家族最高单点",
             fontsize=15, fontweight="bold", color=INK, pad=12)
ax.legend(fontsize=10.5, frameon=False, loc="lower left")

fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.text(0.01, 0.008,
         "数据：stageB_pathC_v5c_seed0_gpu7_20261220 / stageB_pathB_v5b_seed0_gpu6_20261220 训练日志（bs=1 官方口径）",
         fontsize=8.5, color=GRAY)

out = os.path.join(_REPO, "assets", "progress_20261019")
name = "fig_pathc_val_curve_20261222"
os.makedirs(out, exist_ok=True)
for ext in ("svg", "png", "pdf"):
    fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=200)

slides = os.path.join(_REPO, "slides", "gm_assets")
os.makedirs(slides, exist_ok=True)
for ext in ("svg", "png", "pdf"):
    shutil.copyfile(os.path.join(out, f"{name}.{ext}"),
                    os.path.join(slides, f"fig_pathc_val_curve.{ext}"))
print("saved", os.path.join(out, name + ".{svg,png,pdf}"))
