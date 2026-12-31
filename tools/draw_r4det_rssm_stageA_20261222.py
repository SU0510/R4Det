#!/usr/bin/env python3
"""Stage A v5c predictive-pretraining variant of the main RSSM architecture figure.

Reuses the updated main architecture layout (3 independent per-frame backbone
paths, state-only alignment panels, RGB palette, large fonts, long arrows),
drops Stage-B detection/readout modules, and shows Stage-A losses and targets.

Outputs:
  assets/progress_20261019/fig24_arch_rssm_stageA_20261222.{svg,png,pdf}
  slides/gm_assets/fig_arch_rssm_stageA.{svg,png,pdf}
"""
import os
import shutil
import sys

import cairosvg

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)

from draw_rssm_variants_adapted_20261020 import Fig  # noqa: E402
import draw_r4det_rssm_stageAB_20261222 as base  # noqa: E402

W, H = 2000, 970
CXS = base.CXS
TXT, R, R_F, R_D = base.TXT, base.R, base.R_F, base.R_D
G, G_F, G_D = base.G, base.G_F, base.G_D
B, B_F, B_D = base.B, base.B_F, base.B_D
PANEL_F, PANEL_S = base.PANEL_F, base.PANEL_S


def dot(f, cx, cy, r, fill):
    f.A(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{fill}"/>')


def txt(f, x, y, s, size, color, bold=True, anchor='start'):
    f.tx(x, y, s, size, 'bold' if bold else 'normal', color, anchor=anchor)


def box(f, x, y, w, h, fill, stroke, rx=14, sw=2.8):
    f.rr(x, y, w, h, fill, stroke, rx=rx, sw=sw)


def draw_per_frame_band(f):
    for cx in CXS:
        f.rr(cx - 156, 14, 312, 280, 'none', R, rx=18, sw=2.0, dash='8 7')
        # inputs
        f.rr(cx - 135, 32, 120, 30, '#FFFFFF', R, rx=9, sw=2.3)
        f.tx(cx - 75, 52, 'camera ×6', 16.5, 'bold', TXT)
        f.rr(cx + 15, 32, 120, 30, '#FFFFFF', R, rx=9, sw=2.3)
        f.tx(cx + 75, 52, 'radar pts', 16.5, 'bold', TXT)
        f.ar([(cx - 75, 62), (cx - 75, 86)], R, 2.8, marker='arrR')
        f.ar([(cx + 75, 62), (cx + 75, 86)], R, 2.8, marker='arrR')

        # backbones + fusion; Image backbone/neck is FROZEN in Stage A
        f.rr(cx - 150, 86, 300, 122, R_F, R, rx=15, sw=2.8)
        f.rr(cx - 146, 96, 158, 38, '#E7EDF5', '#7C8BA1', rx=9, sw=2.2,
             dash='6 4')
        f.tx(cx - 86, 121, 'Image backbone', 14.2, 'bold', '#4D5B70')
        f.rr(cx - 42, 102, 46, 26, '#D6E0EC', '#7C8BA1', rx=7, sw=1.8)
        f.tx(cx - 19, 120, '冻结', 13.5, 'bold', '#425066')
        f.rr(cx + 20, 96, 126, 38, '#FFFFFF', R, rx=9, sw=2.2)
        f.tx(cx + 83, 121, 'Radar backbone', 13.6, 'bold', TXT)
        f.ar([(cx - 75, 134), (cx - 75, 154)], R, 2.5, marker='arrR')
        f.ar([(cx + 75, 134), (cx + 75, 154)], R, 2.5, marker='arrR')
        f.rr(cx - 134, 156, 268, 36, '#FFFFFF', R, rx=9, sw=2.3)
        f.tx(cx, 180, 'RC-BEV fusion', 16.5, 'bold', R_D)
        f.ar([(cx, 192), (cx, 226)], R, 3.0, marker='arrR')

        # fresh BEV for this frame
        f.rr(cx - 142, 228, 284, 50, R_F, R, rx=13, sw=3.0)
        f.tx(cx, 260, 'x_t · fresh BEV', 20.0, 'bold', R_D)


def draw_panels(f):
    for idx, cx in enumerate(CXS):
        f.rr(cx - 160, 316, 320, 320, PANEL_F, PANEL_S, rx=22, sw=3.0)
        f.tx(cx + 146, 342, base.TLAB[idx], 17.0, 'bold', TXT, anchor='end')
        f.rr(cx - 88, 332, 176, 56, G_F, G, rx=14, sw=3.0)
        f.tx(cx, 368, 'h_t (GRU)', 22.5, 'bold', G_D)
        f.tx(cx, 409, 'z_t', 20.5, 'bold', G_D, italic=True)
        f.checker(cx, 416, n=6, cell=15)
        f.ar([(cx - 125, 276), (cx - 125, 552)], R, 3.2, marker='arrR')
        f.A(f'<polygon points="{cx - 152},588 {cx - 102},588 '
            f'{cx - 110},552 {cx - 138},552" fill="{R}" '
            f'stroke="{R_D}" stroke-width="2.6" stroke-linejoin="round"/>')
        f.tx(cx - 126, 574, 'enc', 14.5, 'bold', '#FFFFFF')
        f.rr(cx - 64, 548, 104, 42, B_F, B, rx=10, sw=2.6)
        f.tx(cx - 12, 576, 'q(z|h,e)', 17.0, 'bold', B_D)
        f.rr(cx + 46, 548, 98, 42, B_F, B, rx=10, sw=2.6)
        f.tx(cx + 95, 576, 'p(z|h)', 18.0, 'bold', B_D)
        f.ar([(cx - 102, 570), (cx - 64, 570)], R, 2.8, marker='arrR')
        f.ar([(cx - 58, 388), (cx - 58, 548)], G, 2.8, marker='arrG')
        f.ar([(cx + 68, 388), (cx + 68, 548)], G, 2.8, marker='arrG')
        f.ar([(cx, 506), (cx, 520), (cx - 18, 520), (cx - 18, 548)],
             B, 2.8, marker='arrB')


def draw_stageA_losses(f):
    # right header: supervision signals only
    txt(f, 1290, 320, '预训练监督信号', 23.0, TXT)
    cards = [
        (342, '② 预测当前帧雷达占据',
         ['监督谁：上一帧 h_{t−1} 分支 → 预测头（不看当前帧）',
          '目标：猜当前帧哪些格子有雷达点',
          '做法：先把上一帧状态对齐到当前帧，再逐格判断“有点 / 没点”',
          '细节：有点的格子猜错罚 5 倍；损失权重 2.0']),
        (542, '③ 重建后验 4 通道雷达',
         ['监督谁：后验分支 [h_t, z_t] → 重建头（看过当前帧）',
          '目标：还原当前帧雷达 BEV 的 4 个量',
          '做法：逐格判断有没有点；有点的格子再还原速度、高度、强度',
          '细节：4 个通道一起算损失；损失权重 2.0']),
        (742, '④ 重建先验 4 通道雷达',
         ['监督谁：先验 μ_p 分支 → 重建头（不看当前帧）',
          '目标：还原当前帧雷达 BEV 的 4 个量',
          '做法：损失和 ③ 一样，但不允许用当前帧编码结果',
          '细节：逼先验真的预测当前雷达；损失权重 0.5']),
    ]
    for top, title, lines in cards:
        box(f, 1290, top, 670, 180, '#FCFDFE', B, rx=16, sw=2.8)
        f.rr(1290, top, 9, 180, B, B, rx=5, sw=0)
        txt(f, 1320, top + 37, title, 20.3, B_D)
        for i, line in enumerate(lines):
            txt(f, 1320, top + 73 + i * 29, line, 16.2,
                B_D if i == 0 else TXT, bold=(i == 0))

    # ② forecast from pre-align h_{t-1}
    dot(f, CXS[1], 332, 6, B)
    f.ar([(CXS[1], 332), (CXS[1], 305), (1275, 305),
          (1275, 432), (1290, 432)], B, 2.8, dashed=True, marker='arrB')

    # ③ posterior_occ from [h_t, z_t]
    dot(f, CXS[2] + 45, 461, 6, B)
    f.ar([(CXS[2] + 45, 461), (1245, 461), (1245, 632), (1290, 632)],
         B, 2.8, dashed=True, marker='arrB')
    txt(f, CXS[2] + 57, 451, '[h_t, z_t]', 15.0, B_D)

    # ④ prior_occ from mu_p
    dot(f, CXS[2] + 144, 569, 6, B)
    txt(f, CXS[2] + 120, 538, 'μ_p', 15.5, B_D)
    f.ar([(CXS[2] + 144, 569), (1260, 569), (1260, 832), (1290, 832)],
         B, 2.8, dashed=True, marker='arrB')


def draw_targets(f):
    # one coherent panel: how raw radar becomes the supervision target
    box(f, 50, 660, 1110, 280, PANEL_F, PANEL_S, rx=18, sw=2.8)
    txt(f, 80, 703, '监督目标：雷达重建', 22.0, TXT)

    y, h = 730, 84
    box(f, 80, y, 170, h, '#FFFFFF', R, rx=12, sw=2.8)
    txt(f, 165, y + 51, '原始雷达点', 20.0, R_D, anchor='middle')
    f.ar([(250, y + 42), (285, y + 42)], R, 3.0, marker='arrR')
    box(f, 285, y, 185, h, '#FFFFFF', R, rx=12, sw=2.8)
    txt(f, 377, y + 51, '投到 BEV 网格', 19.5, R_D, anchor='middle')
    f.ar([(470, y + 42), (505, y + 42)], R, 3.0, marker='arrR')

    # 4 target values per occupied BEV cell; numbers are loss weights
    box(f, 515, 712, 615, 118, '#FFFFFF', R, rx=12, sw=2.8)
    for x, name, token in [
        (530, '有没有点', 'occ'),
        (678, '径向速度', 'vel'),
        (826, '高度', 'z'),
        (974, '反射强度', 'rcs'),
    ]:
        box(f, x, 740, 140, 64, '#FFF8F4', R, rx=10, sw=2.0)
        txt(f, x + 70, 768, name, 17.5, TXT, anchor='middle')
        txt(f, x + 70, 792, token, 15.0, TXT, bold=False, anchor='middle')

    # which supervision sees which channels
    box(f, 80, 852, 370, 60, G_F, G, rx=12, sw=2.6)
    txt(f, 265, 889, '② 只猜第 1 项：有没有点', 18.5, G_D,
        anchor='middle')
    box(f, 470, 852, 660, 60, B_F, B, rx=12, sw=2.6)
    txt(f, 800, 889, '③④ 四项全部重建：有点 / 速度 / 高度 / 强度',
        18.5, B_D, anchor='middle')


def main():
    f = Fig(W=W, H=H, font='Noto Sans CJK SC')
    base.add_markers(f)
    draw_per_frame_band(f)
    draw_panels(f)
    base.draw_align_boxes(f)
    draw_stageA_losses(f)
    draw_targets(f)

    out = os.path.join(_REPO, 'assets', 'progress_20261019')
    name = 'fig24_arch_rssm_stageA_20261222'
    f.save(name, out=out)

    slides = os.path.join(_REPO, 'slides', 'gm_assets')
    os.makedirs(slides, exist_ok=True)
    for ext in ('svg', 'png', 'pdf'):
        shutil.copyfile(os.path.join(out, f'{name}.{ext}'),
                        os.path.join(slides, f'fig_arch_rssm_stageA.{ext}'))

    with open(os.path.join(out, name + '.svg')) as fh:
        svg = fh.read()
    cairosvg.svg2png(bytestring=svg.encode(),
                     write_to='/tmp/fig24_arch_rssm_stageA_preview.png',
                     output_width=1400)
    print('saved', os.path.join(out, name + '.{svg,png,pdf}'))


if __name__ == '__main__':
    main()
