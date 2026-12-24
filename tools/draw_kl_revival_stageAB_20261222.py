#!/usr/bin/env python3
"""Group-meeting figure 1 (v2): how KL was revived — Stage A predictive
pretraining + Stage B PathC consumers (2026-12-22 evening).

All numbers are probe-measured / from training logs:
  * old form: free-bits floor inert (M1), consumers bankrupt (recon ~0.002,
    pred ~0, detection-side gradient 0);
  * Stage A (3ep, detector frozen, aux forecast/posterior_occ/prior_occ):
    aligned prior future-occ IoU .935 ~= posterior .933; corr(mu_q,mu_p)=.898,
    dead=0, sample corr .976; KL raw .042 with free-bits clamp = 0 throughout;
  * Stage B PathC (18e, history_consumer + aligned_prior_consumer +
    prior_occ): detection gradient reaches RSSM (8-seed shares transition
    15.8% / encoder 9.2% / posterior_mu 8.3% / prior_mu 1.4%); branch-off
    counterfactual raises L_det_box (1.417->1.435, 1.333->1.424); clamp = 0;
  * payoff: PathC ep9 = 47.03, family-best single point in a full run.

Outputs:
  assets/progress_20261019/fig_kl_revival_stageAB_20261222.{svg,png,pdf}
  slides/gm_assets/fig_kl_revival_stageAB.{svg,png,pdf}
"""
import os
import shutil
import sys

import cairosvg

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)

from draw_rssm_variants_adapted_20261020 import Fig  # noqa: E402

W, H = 2000, 1150

TXT = '#1A1A1A'
SUB = '#666666'
RED = '#D64545'
RED_F = '#FDECEC'
GREEN = '#3E7A5E'
GREEN_F = '#ECF6F1'
BLUE = '#3F6AA6'
BLUE_F = '#EDF3FC'
GOLD = '#C9793A'


def panel(f, x, y, w, h, fill, stroke, step, title):
    f.rr(x, y, w, h, fill, stroke, rx=16, sw=3.5)
    f.tx(x + 46, y + 52, step, 30, 'bold', stroke, anchor='start')
    f.tx(x + 92, y + 52, title, 25, 'bold', TXT, anchor='start')


def bullets(f, x, y, lines, gap=44, size=21.5, color=TXT):
    for i, s in enumerate(lines):
        f.tx(x, y + i * gap, s, size, 'normal', color, anchor='start')


def result_bar(f, x, y, w, text, stroke, fill):
    f.rr(x, y, w, 74, fill, stroke, rx=12, sw=2.5)
    f.tx(x + w / 2, y + 32, text.split('\n')[0], 22, 'bold', stroke)
    if '\n' in text:
        f.tx(x + w / 2, y + 60, text.split('\n')[1], 19, 'normal', TXT)


def main():
    f = Fig(W=W, H=H)
    f.tx(W / 2, 46, 'KL 是怎么救活的：预测式预训练（Stage A）＋ 消费者接回（Stage B PathC）', 30)
    f.tx(W / 2, 76, '全部数字为只读探针 / 训练日志实测（2026-12-19 ~ 12-22）', 17, 'normal', SUB)

    # ---------------- panel 1: old form ----------------
    panel(f, 100, 130, 520, 700, RED_F, RED, '①', '旧形态：KL 惰死')
    bullets(f, 140, 230, [
        'free-bits 地板压死 KL：',
        '  M1 臂放开地板，KL 反而塌得更深',
        '',
        '消费者全破产：',
        '  recon ≈ 0.002 · pred_loss ≈ 0',
        '  检测侧梯度 = 0（完全旁路）',
        '',
        '状态不被任何下游拉动，',
        'KL 没有内容可对齐 —— 怎么调权重都没用',
    ], gap=40)
    result_bar(f, 140, 680, 440,
               '教训：问题不在 KL 权重\n在没人给 RSSM 分配正经工作', RED, 'white')
    f.tx(360, 880, '↓  不是调权重，是给工作', 23, 'bold', GOLD)

    # ---------------- panel 2: Stage A ----------------
    panel(f, 700, 130, 600, 700, GREEN_F, GREEN, '②', 'Stage A：预测式预训练（3ep，检测器冻结）')
    bullets(f, 740, 226, [
        '辅助监督教 RSSM 预测未来占据：',
        '  forecast_occ · posterior_occ · prior_occ(v5c 防泄漏)',
        '',
        '探针实测（v4/v5 valdiag）：',
        '  aligned prior 未来 occ IoU .935 ≈ posterior .933',
        '  corr(μ_q, μ_p) = .898 · dead = 0 · 样本相关 .976',
        '  prior / transition 梯度非零',
        '  KL raw .042 · free-bits clamp 全程 = 0',
    ], gap=40)
    result_bar(f, 740, 610, 520,
               'KL 被真预测内容养活：prior 学会了只有 posterior\n才会的预测 —— 地板不再需要，clamp 全程 0',
               GREEN, 'white')
    f.tx(1000, 880, '↓  把养好的状态接入检测', 23, 'bold', GOLD)

    # ---------------- panel 3: Stage B PathC ----------------
    panel(f, 1380, 130, 520, 700, BLUE_F, BLUE, '③', 'Stage B PathC：消费者接回（18e）')
    bullets(f, 1420, 226, [
        'history_consumer + aligned_prior_consumer',
        '+ prior_occ 全开（PathB 只留 posterior）',
        '',
        '检测梯度真实流入 RSSM（8-seed 份额）：',
        '  transition 15.8% · encoder 9.2%',
        '  posterior_mu 8.3% · prior_mu 1.4%',
        '',
        'branch-off 反事实：关掉 RSSM 分支 →',
        '  L_det_box 1.417→1.435 / 1.333→1.424',
        '  （分支不是摆设）· clamp 全程 = 0',
    ], gap=40)
    result_bar(f, 1420, 690, 440,
               'RSSM 进入检测梯度回路 —— 按设计工作',
               BLUE, 'white')

    # ---------------- bottom payoff band ----------------
    f.rr(100, 950, 1800, 130, GREEN_F, GREEN, rx=16, sw=3.5)
    f.tx(1000, 1006, '② + ③ 兑现为 AP：PathC ep9 = 47.03 —— 完整 18e run 的家族最高单点（同卡 dkpdet 基线 45.07，+1.96）',
         26, 'bold', GREEN)
    f.tx(1000, 1048, 'PathB（posterior-only 消费者）同点 46.20@ep9 且 ep12 止损 —— 消费者接全与否直接决定收益', 20, 'normal', SUB)

    out = os.path.join(_REPO, 'assets', 'progress_20261019')
    name = 'fig_kl_revival_stageAB_20261222'
    f.save(name, out=out)

    slides = os.path.join(_REPO, 'slides', 'gm_assets')
    os.makedirs(slides, exist_ok=True)
    for ext in ('svg', 'png', 'pdf'):
        shutil.copyfile(os.path.join(out, f'{name}.{ext}'),
                        os.path.join(slides, f'fig_kl_revival_stageAB.{ext}'))

    cairosvg.svg2png(bytestring=open(os.path.join(out, name + '.svg')).read().encode(),
                     write_to='/tmp/fig_kl_revival_stageAB_preview.png', output_width=1400)
    print('saved', os.path.join(out, name + '.{svg,png,pdf}'))


if __name__ == '__main__':
    main()
