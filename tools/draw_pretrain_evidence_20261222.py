#!/usr/bin/env python3
"""Stage A v5c pretraining evidence as a clean matplotlib multi-panel figure.

Data source: /data/lurui/work_dirs/stageA_v5c_valdiag_20261220/
v5c_epoch{1,2,3}_val3.json (2028 scored validation frames).
"""
import os
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)

_FONT_REG = fm.FontProperties(
    fname='/home/lurui/.local/share/fonts/NotoSansCJKsc-Regular.otf')
_FONT_BOLD = fm.FontProperties(
    fname='/home/lurui/.local/share/fonts/NotoSansCJKsc-Bold.otf')

TXT = '#2E3440'
MUTED = '#5F6B7A'
GRID = '#D9DEE6'
G = '#4C8C6A'
G_L = '#7FB08F'
B = '#3F6AA6'
B_L = '#6C9BD9'
R = '#B65C63'
AMBER = '#B7791F'

EP = [1, 2, 3]
# Forecast (panel a)
FC_BCE = [0.150007, 0.154005, 0.131405]
FC_STATIC = 0.428293
ENTER_RECALL = [37.395, 45.105, 40.049]  # percent; static-copy = 0
# Posterior occupancy (panel b)
POST_IOU = [0.7870, 0.8988, 0.9376]
POST_F1 = [0.8804, 0.9464, 0.9676]
# Velocity (panel c)
VEL_R2 = [0.7148, 0.8040, 0.8874]
VEL_MAE = [1.4412, 1.2483, 0.9069]
# KL / prior-posterior (panel d)
PRIOR_STD = [0.9670, 0.9871, 0.9826]
POST_STD = [0.9332, 0.9580, 0.9557]
KL_RAW = [0.0752, 0.0734, 0.0565]


def style_axis(ax, xlabel='预训练 epoch'):
    ax.set_xticks(EP)
    ax.set_xticklabels([f'ep{e}' for e in EP], fontproperties=_FONT_REG)
    ax.set_xlim(0.75, 3.25)
    ax.set_xlabel(xlabel, fontproperties=_FONT_REG, color=TXT)
    ax.grid(True, color=GRID, linestyle='--', linewidth=0.65, alpha=0.8)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color('#8A94A6')
        ax.spines[side].set_linewidth(0.9)
    ax.tick_params(colors=TXT, labelsize=10.5)
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_fontproperties(_FONT_REG)


def style_twin(ax2, color):
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_color(color)
    ax2.spines['right'].set_linewidth(1.4)
    ax2.tick_params(axis='y', colors=color, labelsize=10.5)
    for lab in ax2.get_yticklabels():
        lab.set_fontproperties(_FONT_REG)


def set_title(ax, title):
    ax.set_title(title, loc='left', fontproperties=_FONT_BOLD,
                 fontsize=12.8, color=TXT, pad=10)


def save_figure(fig, out_name='pretrain_evidence_20261222'):
    out = os.path.join(_REPO, 'assets', 'progress_20261019')
    os.makedirs(out, exist_ok=True)
    png = os.path.join(out, out_name + '.png')
    pdf = os.path.join(out, out_name + '.pdf')
    svg = os.path.join(out, out_name + '.svg')
    fig.savefig(png, dpi=200, facecolor='white', bbox_inches='tight')
    fig.savefig(pdf, facecolor='white', bbox_inches='tight')
    fig.savefig(svg, facecolor='white', bbox_inches='tight')
    plt.close(fig)

    slides = os.path.join(_REPO, 'slides', 'gm_assets')
    os.makedirs(slides, exist_ok=True)
    for ext in ('png', 'pdf', 'svg'):
        shutil.copyfile(os.path.join(out, f'{out_name}.{ext}'),
                        os.path.join(slides, f'fig_pretrain_evidence.{ext}'))
    shutil.copyfile(png, '/tmp/pretrain_evidence_preview.png')
    print('saved', png, pdf, svg)


def main():
    plt.rcParams.update({
        'axes.unicode_minus': False,
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
        'axes.edgecolor': '#8A94A6',
        'axes.labelcolor': TXT,
        'text.color': TXT,
        'legend.frameon': False,
        'legend.fontsize': 9.2,
    })
    fig, axes = plt.subplots(2, 2, figsize=(13.4, 8.7))
    fig.subplots_adjust(left=0.075, right=0.935, top=0.875, bottom=0.09,
                        hspace=0.38, wspace=0.42)

    # ---------------- (a) forecast next-frame radar ----------------
    ax = axes[0, 0]
    style_axis(ax)
    set_title(ax, '(a) 下一帧雷达占据预测')
    ax.plot(EP, FC_BCE, '-o', color=G, lw=2.2, ms=6.5,
            label='模型预测 BCE', zorder=4)
    ax.axhline(FC_STATIC, color='#8A94A6', ls='--', lw=1.5,
               label='照抄上一帧 BCE')
    ax.set_ylim(0.10, 0.46)
    ax.set_ylabel('占据预测 BCE（越低越好）', fontproperties=_FONT_REG)
    for lab in ax.get_yticklabels():
        lab.set_fontproperties(_FONT_REG)
    ax.annotate('0.131\n(比照抄少 69%)',
                xy=(3, FC_BCE[-1]), xytext=(2.10, 0.185),
                fontproperties=_FONT_REG, fontsize=9.8, color=G,
                arrowprops=dict(arrowstyle='->', color=G, lw=1.2))
    ax.text(0.02, 0.95, '照抄上一帧：0.428', transform=ax.transAxes,
            fontproperties=_FONT_REG, fontsize=9.5, color='#667085',
            va='top')

    ax2 = ax.twinx()
    ax2.plot(EP, ENTER_RECALL, 's--', color=AMBER, lw=1.8, ms=5.8,
             label='新出现点 recall (%)')
    ax2.axhline(0, color=AMBER, ls=':', lw=1.2, alpha=0.7,
                label='照抄上一帧 recall = 0%')
    ax2.set_ylim(0, 55)
    ax2.set_ylabel('新出现点 recall (%)', fontproperties=_FONT_REG, color=AMBER)
    for lab in ax2.get_yticklabels():
        lab.set_fontproperties(_FONT_REG)
    style_twin(ax2, AMBER)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc='center right',
              bbox_to_anchor=(1.0, 0.55), fontsize=8.4,
              prop=_FONT_REG)

    # ---------------- (b) posterior occupancy reconstruction ----------------
    ax = axes[0, 1]
    style_axis(ax)
    set_title(ax, '(b) 当前帧雷达占据重建（后验）')
    ax.plot(EP, POST_IOU, '-o', color=B, lw=2.2, ms=6.5, label='占据 IoU')
    ax.plot(EP, POST_F1, '-s', color=B_L, lw=2.0, ms=6.0, label='占据 F1')
    ax.set_ylim(0.75, 1.00)
    ax.set_ylabel('重建准确率（越高越好）', fontproperties=_FONT_REG)
    for lab in ax.get_yticklabels():
        lab.set_fontproperties(_FONT_REG)
    ax.annotate('0.938', xy=(3, POST_IOU[-1]), xytext=(2.72, 0.918),
                fontproperties=_FONT_REG, fontsize=10.2, color=B,
                arrowprops=dict(arrowstyle='->', color=B, lw=1.1))
    ax.annotate('0.968', xy=(3, POST_F1[-1]), xytext=(2.76, 0.985),
                fontproperties=_FONT_REG, fontsize=10.2, color=B_L,
                arrowprops=dict(arrowstyle='->', color=B_L, lw=1.1))
    ax.legend(prop=_FONT_REG, loc='lower right')

    # ---------------- (c) velocity reconstruction ----------------
    ax = axes[1, 0]
    style_axis(ax)
    set_title(ax, '(c) 径向速度重建')
    ln1, = ax.plot(EP, VEL_R2, '-o', color=B, lw=2.2, ms=6.5,
                   label='速度 R²')
    ax.set_ylim(0.65, 1.00)
    ax.set_ylabel('R²（越高越好）', fontproperties=_FONT_REG)
    for lab in ax.get_yticklabels():
        lab.set_fontproperties(_FONT_REG)
    ax.annotate('0.887', xy=(3, VEL_R2[-1]), xytext=(2.68, 0.925),
                fontproperties=_FONT_REG, fontsize=10.2, color=B,
                arrowprops=dict(arrowstyle='->', color=B, lw=1.1))

    ax2 = ax.twinx()
    ln2, = ax2.plot(EP, VEL_MAE, 's--', color=R, lw=1.9, ms=6.0,
                    label='速度 MAE (m/s)')
    ax2.set_ylim(0.75, 1.65)
    ax2.set_ylabel('MAE (m/s，越低越好)', fontproperties=_FONT_REG, color=R)
    for lab in ax2.get_yticklabels():
        lab.set_fontproperties(_FONT_REG)
    style_twin(ax2, R)
    ax2.annotate('0.91 m/s', xy=(3, VEL_MAE[-1]), xytext=(2.55, 1.05),
                 fontproperties=_FONT_REG, fontsize=10.2, color=R,
                 arrowprops=dict(arrowstyle='->', color=R, lw=1.1))
    ax.legend([ln1, ln2], ['速度 R²', '速度 MAE (m/s)'],
              prop=_FONT_REG, loc='lower left')

    # ---------------- (d) KL / prior-posterior health ----------------
    ax = axes[1, 1]
    style_axis(ax)
    set_title(ax, '(d) KL 与先验/后验健康度（clamp = 0）')
    ax.plot(EP, PRIOR_STD, '-o', color=B, lw=2.2, ms=6.5,
            label='先验 std')
    ax.plot(EP, POST_STD, '-s', color=G, lw=2.0, ms=6.0,
            label='后验 std')
    ax.axhline(1.0, color='#8A94A6', ls=':', lw=1.2,
               label='标准正态 std = 1')
    ax.set_ylim(0.90, 1.02)
    ax.set_ylabel('std（越接近 1 越健康）', fontproperties=_FONT_REG)
    for lab in ax.get_yticklabels():
        lab.set_fontproperties(_FONT_REG)
    ax.annotate('0.98', xy=(3, PRIOR_STD[-1]), xytext=(2.70, 0.998),
                fontproperties=_FONT_REG, fontsize=10.2, color=B)
    ax.annotate('0.96', xy=(3, POST_STD[-1]), xytext=(2.70, 0.940),
                fontproperties=_FONT_REG, fontsize=10.2, color=G)

    ax2 = ax.twinx()
    ax2.plot(EP, KL_RAW, '^--', color=AMBER, lw=1.9, ms=6.2,
             label='KL raw')
    ax2.set_ylim(0.04, 0.085)
    ax2.set_ylabel('KL raw', fontproperties=_FONT_REG, color=AMBER)
    for lab in ax2.get_yticklabels():
        lab.set_fontproperties(_FONT_REG)
    style_twin(ax2, AMBER)
    ax2.annotate('0.056', xy=(3, KL_RAW[-1]), xytext=(2.68, 0.047),
                 fontproperties=_FONT_REG, fontsize=10.2, color=AMBER)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc='lower left',
              bbox_to_anchor=(0.0, 0.02), prop=_FONT_REG, ncol=2,
              fontsize=8.5)

    fig.suptitle('预训练验证曲线（3 个 epoch，验证集 2028 帧）',
                 x=0.075, y=0.965, ha='left', fontproperties=_FONT_BOLD,
                 fontsize=15.5, color=TXT)
    save_figure(fig)


if __name__ == '__main__':
    main()
