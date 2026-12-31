#!/usr/bin/env python3
"""Group-meeting figure 1: KL autopsy — consumers all bankrupt (2026-12-22).

Facts encoded (probe-measured):
  * recon loss ~ 0.002, pred_loss ~ 0, detection-side gradient = 0 (bypass);
  * free-bits floor is a downward stop point, not an activation switch
    (free-nats arm M1: opening the floor made KL collapse deeper);
  * prior itself is not dead weight (per-sample corr 0.718) — what is missing
    is detection-side upward pressure;
  * prescription: fw future-write head + BPTT k=2; write-gradient-bearing
    subgraph measured = {align -> transition -> encoder -> posterior} only
    (decoder / output_proj / prior = 0).

Outputs:
  assets/progress_20261019/fig_kl_autopsy_20261222.{svg,png,pdf}
  slides/gm_assets/fig_kl_autopsy.{svg,png,pdf}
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
R = '#D98E93'        # dusty rose : observation
R_F = '#FBEEEF'
G = '#6AAE8B'        # sage green : RSSM state
G_F = '#ECF6F1'
B = '#6C9BD9'        # soft blue  : posterior / prior / KL
B_F = '#EDF3FC'
RED = '#D64545'
RED_F = '#FDECEC'
GREY = '#9AA0A8'
GREEN_OK = '#3E7A5E'
GREEN_OK_F = '#ECF6F1'


def add_markers(f):
    def mk(i, c):
        return (f'<marker id="{i}" viewBox="0 0 10 10" refX="8.5" refY="5" '
                f'markerWidth="5.8" markerHeight="5.8" orient="auto-start-reverse">'
                f'<path d="M 0 0 L 10 5 L 0 10 z" fill="{c}"/></marker>')
    f.A('<defs>' + mk('arrR', R) + mk('arrG', G) + mk('arrB', B) + mk('arrK', GREY)
        + '</defs>')


def card(f, x, y, w, h, fill, stroke, title, lines, tsize=26, dash=None,
         tcolor=None):
    f.rr(x, y, w, h, fill, stroke, rx=14, sw=3, dash=dash)
    cx = x + w / 2
    f.tx(cx, y + 38, title, tsize, 'bold', tcolor or TXT)
    yy = y + 38 + (len(lines) and 34 or 0)
    for i, s in enumerate(lines):
        f.tx(cx, yy + i * 32, s, 22, 'normal', SUB)


def dead_badge(f, x, y, w, h, text):
    f.rr(x, y, w, h, RED_F, RED, rx=10, sw=2.5)
    f.tx(x + w / 2, y + h / 2 + 8, text, 21, 'bold', RED)


def xmark(f, cx, cy):
    f.A(f'<circle cx="{cx}" cy="{cy}" r="17" fill="white" stroke="{RED}" '
        f'stroke-width="3"/>')
    f.tx(cx, cy + 8, '×', 26, 'bold', RED)


def main():
    f = Fig(W=W, H=H)
    f.tx(W / 2, 46, 'KL 之死：消费者全破产 —— RSSM 为何长期空转', 30)
    f.tx(W / 2, 76, 'DreamerV1 形态 RSSM · 全部读数为只读探针实测（消费者破产审计 / free-nats 臂 M1 / 写图定谳）',
         17, 'normal', SUB)
    add_markers(f)

    # ---------------- inputs ----------------
    card(f, 130, 250, 220, 120, G_F, G, 'h(t−1), z(t−1)', ['上一步状态'])
    card(f, 130, 540, 220, 120, R_F, R, 'x(t)', ['相机+雷达 → BEV', '→ encoder'])

    # ---------------- RSSM panel ----------------
    f.rr(560, 150, 680, 620, '#FBFDFC', G, rx=18, sw=3.5)
    f.tx(900, 195, 'RSSM 单元（DreamerV1 形态）', 26, 'bold', GREEN_OK)

    card(f, 640, 240, 200, 90, G, G, 'transition GRU', [], tsize=24, tcolor='white')
    card(f, 990, 240, 170, 90, G_F, G, 'h(t)', [], tsize=26)
    card(f, 640, 430, 200, 100, B_F, B, 'posterior', ['q(z(t) | h(t), e(t))'], tsize=24)
    card(f, 990, 430, 170, 100, B_F, B, 'z(t)', ['状态读出'], tsize=26)
    card(f, 640, 620, 200, 100, B_F, B, 'prior', ['p(z(t) | h(t))'], tsize=24, dash='7 5')
    card(f, 990, 590, 170, 80, RED_F, RED, 'KL(q‖p)', ['free-bits floor'], tsize=22)

    # arrows inside panel
    f.ar([(350, 310), (640, 285)], G, marker='arrG')          # history -> transition
    f.ar([(840, 285), (990, 285)], G, marker='arrG')          # transition -> h_t
    f.ar([(1075, 330), (1075, 395), (740, 395), (740, 430)], B, marker='arrB')
    f.ar([(350, 600), (520, 600), (520, 480), (640, 480)], R, marker='arrR')
    f.ar([(840, 480), (990, 480)], B, marker='arrB')          # posterior -> z_t
    f.ar([(1160, 285), (1250, 285), (1250, 690), (840, 690)], G, marker='arrG')
    f.ln(840, 515, 975, 610, B, sw=2, dash='4 5')             # posterior -> KL
    f.ln(840, 655, 990, 645, B, sw=2, dash='4 5')             # prior -> KL

    # ---------------- dead consumers ----------------
    cards = [
        ('① recon 解码器', ['从 z(t) 重建观测'], 'loss ≈ 0.002（死）', 170),
        ('② pred_loss（p vs q）', ['prior 匹配后验'], '≈ 0（死）', 340),
        ('③ 检测头', ['BEV readout 输出'], '检测侧梯度 = 0（旁路）', 510),
    ]
    for title, lines, badge, y in cards:
        h = 130 if title.startswith('③') else 120
        f.rr(1400, y, 470, h, 'white', RED, rx=14, sw=3)
        f.tx(1635, y + 38, title, 25, 'bold', RED)
        f.tx(1635, y + 72, lines[0], 21, 'normal', SUB)
        dead_badge(f, 1480, y + h - 44, 310, 36, badge)
    # forward arrows z_t -> consumers (signal can leave, gradient never returns)
    f.ar([(1160, 475), (1290, 475), (1290, 230), (1400, 230)], GREY, sw=3, marker='arrK')
    f.ar([(1160, 480), (1290, 480), (1290, 400), (1400, 400)], GREY, sw=3, marker='arrK')
    f.ar([(1160, 490), (1290, 490), (1290, 590), (1400, 590)], GREY, sw=3, marker='arrK')
    for cy in (230, 400, 590):
        xmark(f, 1345, cy)
    f.tx(1650, 735, '前向信号可流出，梯度从不回传', 23, 'bold', RED)

    # ---------------- bottom: diagnosis / prescription ----------------
    f.rr(120, 830, 960, 280, RED_F, RED, rx=16, sw=3)
    f.tx(600, 878, '诊断', 27, 'bold', RED)
    diag = [
        '· recon / pred / 检测三大消费者全部破产：loss ≈ 0 即梯度 ≈ 0',
        '· free-bits 地板不是激活开关：M1 臂放开地板，KL 反而塌得更深',
        '· prior 并非死重（样本级 corr 0.718）—— 缺的是检测侧向上压力',
    ]
    for i, s in enumerate(diag):
        f.tx(160, 935 + i * 52, s, 23, 'normal', TXT, anchor='start')

    f.rr(1160, 830, 780, 280, GREEN_OK_F, GREEN_OK, rx=16, sw=3)
    f.tx(1550, 878, '处方（救活证据 → 下一张图）', 27, 'bold', GREEN_OK)
    rx_ = [
        '· fw future-write 写头：检测监督直接写在状态的未来预测上',
        '· BPTT k=2：让梯度穿透两步时序回传',
        '· 写图定谳：承载图恰 = {align→transition→encoder→posterior}',
        '  （decoder / output_proj / prior 写梯度 = 0）',
    ]
    for i, s in enumerate(rx_):
        f.tx(1200, 935 + i * 46, s, 23, 'normal', TXT, anchor='start')

    out = os.path.join(_REPO, 'assets', 'progress_20261019')
    name = 'fig_kl_autopsy_20261222'
    f.save(name, out=out)

    slides = os.path.join(_REPO, 'slides', 'gm_assets')
    os.makedirs(slides, exist_ok=True)
    for ext in ('svg', 'png', 'pdf'):
        shutil.copyfile(os.path.join(out, f'{name}.{ext}'),
                        os.path.join(slides, f'fig_kl_autopsy.{ext}'))

    cairosvg.svg2png(bytestring=open(os.path.join(out, name + '.svg')).read().encode(),
                     write_to='/tmp/fig_kl_autopsy_preview.png', output_width=1400)
    print('saved', os.path.join(out, name + '.{svg,png,pdf}'))


if __name__ == '__main__':
    main()
