#!/usr/bin/env python3
"""Dreamer-style Motion-Aligned RSSM figure — PathC v5c (2026-12-22, open layout).

PathC v5c facts encoded:
  * each frame has its own camera/radar backbone -> RC-BEV fusion -> fresh BEV x_t;
  * ① state-only deformable align consumes only previous h,z (no x_t);
    aligned h,z -> h_t (GRU);
  * x_t -> enc -> q(z|h,e); h_t -> q and p(z|h); q -> z_t;
  * current-frame BEV readout output_proj(z_t) ⊕ x_t is combined with
    ⑤ history consumer residual (h_{t-1}, z_{t-1} -> transition -> prior_mu
    -> output_proj -> channel RMS -> tanh gate (0-init));
  * aux supervision: ② forecast_occ(pre-align h_{t-1}),
    ③ posterior_occ([h_t, z_t]), ④ prior_occ([h_t, mu_p]);
  * SGCB refiner (DKP): 9 keypoints -> Δ bbox_pred, ctx = aligned h,z (detach)
    + radar_occ + aligned-prior evidence.

Outputs:
  assets/progress_20261019/fig24_arch_rssm_stageAB_20261222.{svg,png,pdf}
  slides/gm_assets/fig_arch_rssm_stageAB.{svg,png,pdf}
"""
import os
import shutil
import sys

import cairosvg

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)

from draw_rssm_variants_adapted_20261020 import Fig  # noqa: E402

W, H = 2000, 1040
CXS = [200, 625, 1050]
TLAB = ['t−2', 't−1', 't']

TXT = '#2E3440'
R = '#D98E93'        # dusty rose : observation / BEV / detection
R_F = '#FBEEEF'
R_D = '#9E4F55'
G = '#6AAE8B'        # sage green : RSSM state / alignment
G_F = '#ECF6F1'
G_D = '#3E7A5E'
B = '#6C9BD9'        # soft blue  : posterior/prior, aux, history
B_F = '#EDF3FC'
B_D = '#3F6AA6'
PANEL_F = '#F6F7F9'
PANEL_S = '#E1E5EA'


def add_markers(f):
    def mk(i, c):
        return (f'<marker id="{i}" viewBox="0 0 10 10" refX="8.5" refY="5" '
                f'markerWidth="5.8" markerHeight="5.8" orient="auto-start-reverse">'
                f'<path d="M 0 0 L 10 5 L 0 10 z" fill="{c}"/></marker>')
    f.A('<defs>' + mk('arrR', R) + mk('arrG', G) + mk('arrB', B) + '</defs>')


def dot(f, cx, cy, r, fill):
    f.A(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{fill}"/>')


def plus_node(f, cx, cy, r=16):
    dot(f, cx, cy, r, '#FFFFFF')
    f.A(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="none" '
        f'stroke="{R}" stroke-width="2.6"/>')
    f.ln(cx - r + 5, cy, cx + r - 5, cy, R, 2.8)
    f.ln(cx, cy - r + 5, cx, cy + r - 5, R, 2.8)


def draw_per_frame_band(f):
    for cx in CXS:
        # subtle per-frame group: each frame independently runs its own backbone
        f.rr(cx - 156, 14, 312, 280, 'none', R, rx=18, sw=2.0, dash='8 7')

        # inputs
        f.rr(cx - 135, 32, 120, 30, '#FFFFFF', R, rx=9, sw=2.3)
        f.tx(cx - 75, 52, 'camera ×6', 16.5, 'bold', TXT)
        f.rr(cx + 15, 32, 120, 30, '#FFFFFF', R, rx=9, sw=2.3)
        f.tx(cx + 75, 52, 'radar pts', 16.5, 'bold', TXT)
        f.ar([(cx - 75, 62), (cx - 75, 86)], R, 2.8, marker='arrR')
        f.ar([(cx + 75, 62), (cx + 75, 86)], R, 2.8, marker='arrR')

        # backbones + fusion
        f.rr(cx - 150, 86, 300, 122, R_F, R, rx=15, sw=2.8)
        f.rr(cx - 146, 96, 142, 38, '#FFFFFF', R, rx=9, sw=2.2)
        f.tx(cx - 75, 121, 'Image backbone', 14.5, 'bold', TXT)
        f.rr(cx + 4, 96, 142, 38, '#FFFFFF', R, rx=9, sw=2.2)
        f.tx(cx + 75, 121, 'Radar backbone', 14.5, 'bold', TXT)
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
        f.tx(cx + 146, 342, TLAB[idx], 17.0, 'bold', TXT, anchor='end')

        # h_t
        f.rr(cx - 88, 332, 176, 56, G_F, G, rx=14, sw=3.0)
        f.tx(cx, 368, 'h_t (GRU)', 22.5, 'bold', G_D)

        # z_t: label above checker, clear of the h_t -> q/p arrows
        f.tx(cx, 409, 'z_t', 20.5, 'bold', G_D, italic=True)
        f.checker(cx, 416, n=6, cell=15)

        # x_t -> enc (long vertical arrow through panel left margin)
        f.ar([(cx - 125, 276), (cx - 125, 552)], R, 3.2, marker='arrR')

        # encoder + q / p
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

        if idx == 2:
            f.tx(cx, 624, 'L_KL = KL(q‖p)', 16.5, 'bold', B_D)


def draw_align_boxes(f):
    for cxa, cxb in [(CXS[0], CXS[1]), (CXS[1], CXS[2])]:
        mid = (cxa + cxb) / 2
        f.tx(mid, 330, '① align', 19.5, 'bold', G_D)
        f.rr(mid - 36, 346, 72, 158, G_F, G, rx=14, sw=3.0)
        gx, gy = mid - 21, 385
        for i in range(7):
            f.ln(gx + i * 7, gy, gx + i * 7, gy + 42, '#9AA3AD', 1.3)
        for j in range(7):
            f.ln(gx, gy + j * 7, gx + 42, gy + j * 7, '#9AA3AD', 1.3)
        f.A(f'<polygon points="{gx + 5},{gy + 4} {gx + 37},{gy + 2} '
            f'{gx + 33},{gy + 35} {gx + 2},{gy + 37}" fill="none" '
            f'stroke="{G}" stroke-width="2.4" stroke-dasharray="5 4"/>')
        f.tx(mid, 532, 'state-only', 17.0, 'bold', G_D)
        f.tx(mid, 557, 'no x_t', 17.0, 'bold', R_D)

        # previous h,z -> align; align -> next h_t
        f.ar([(cxa + 88, 360), (mid - 36, 360)], G, 3.0, marker='arrG')
        f.ar([(cxa + 45, 461), (mid - 36, 461)], G, 3.0, marker='arrG')
        f.ar([(mid + 36, 360), (cxb - 88, 360)], G, 3.3, marker='arrG')


def draw_aux_connectors(f):
    # ② forecast: h_{t-1} (pre-align) -> card 1
    dot(f, CXS[1], 332, 6, B)
    f.ar([(CXS[1], 332), (CXS[1], 305), (1270, 305),
          (1270, 412), (1290, 412)], B, 2.8, dashed=True, marker='arrB')

    # ③ posterior radar recon: [h_t, z_t] -> card 2
    dot(f, CXS[2] + 45, 461, 6, B)
    f.ar([(CXS[2] + 45, 461), (1250, 461), (1250, 574), (1290, 574)],
         B, 2.8, dashed=True, marker='arrB')
    f.tx(CXS[2] + 57, 451, '[h_t, z_t]', 15.0, 'bold', B_D, anchor='start')

    # ④ prior radar recon: mu_p from p(z|h) -> card 3
    dot(f, CXS[2] + 144, 569, 6, B)
    f.tx(CXS[2] + 120, 538, 'μ_p', 15.5, 'bold', B_D)
    f.ar([(CXS[2] + 144, 569), (1230, 569), (1230, 736), (1290, 736)],
         B, 2.8, dashed=True, marker='arrB')


def draw_cards(f):
    f.tx(1290, 320, '辅助监督', 23.5, 'bold', TXT, anchor='start')
    cards = [
        (342, '② 预测当前帧雷达占据',
         ['h_{t−1} 先对齐 → 预测当前帧雷达',
          'BCE 前景×5 · 不看 x_t · BPTT=2']),
        (504, '③ 后验雷达重建',
         ['[h_t, z_t] → 重建 4 通道雷达',
          '掩码 L1 · 替代拷贝重建']),
        (666, '④ 先验雷达重建',
         ['[h_t, μ_p] → 重建 4 通道雷达',
          '掩码 L1 · 无当前帧泄漏']),
    ]
    for top, title, lines in cards:
        f.rr(1290, top, 670, 140, '#FCFDFE', B, rx=16, sw=2.8)
        f.rr(1290, top, 9, 140, B, B, rx=5, sw=0)
        f.tx(1320, top + 36, title, 22.0, 'bold', B_D, anchor='start')
        for i, line in enumerate(lines):
            f.tx(1320, top + 80 + i * 36, line, 18.5, 'normal', TXT,
                 anchor='start')


def draw_main_flow(f):
    # ⑤ History consumer under panel t-1; residual -> (+) on current readout
    f.rr(405, 690, 440, 110, B_F, B, rx=14, sw=2.8)
    f.tx(625, 720, '⑤ History consumer', 21.0, 'bold', B_D)
    f.tx(625, 754, 'h_{t−1}, z_{t−1} → transition → prior_mu', 16.5,
         'normal', TXT)
    f.tx(625, 784, 'output_proj → channel RMS → tanh gate (0)', 16.5,
         'normal', TXT)

    # panel t-1 -> history consumer
    f.ar([(CXS[1], 636), (CXS[1], 690)], B, 3.0, marker='arrB')
    f.tx(CXS[1] + 16, 669, 'h_{t−1}, z_{t−1}', 15.0, 'bold', B_D,
         anchor='start')

    # current readout: panel t -> (+) <- history residual -> BEV stream
    f.ar([(CXS[2], 636), (CXS[2], 729)], R, 3.2, marker='arrR')
    f.tx(CXS[2] + 16, 690, 'BEV readout', 15.5, 'bold', R_D, anchor='start')
    plus_node(f, CXS[2], 745)
    f.ar([(845, 745), (CXS[2] - 16, 745)], B, 3.0, marker='arrB')
    f.ar([(CXS[2], 761), (CXS[2], 860)], R, 3.2, marker='arrR')

    # BEV stream -> 3D head -> SGCB refiner (DKP) -> final boxes
    f.rr(890, 860, 320, 130, R_F, R, rx=14, sw=2.8)
    f.tx(1050, 894, 'BEV stream', 24.0, 'bold', R_D)
    f.tx(1050, 926, 'output_proj(z_t) ⊕ x_t', 17.0, 'normal', TXT)
    f.tx(1050, 956, '⊕ history residual', 17.0, 'normal', TXT)

    f.ar([(1210, 925), (1260, 925)], R, 3.2, marker='arrR')
    f.rr(1260, 860, 200, 130, R_F, R, rx=14, sw=2.8)
    f.tx(1360, 894, '3D head', 23.0, 'bold', R_D)
    f.tx(1360, 934, 'cls · bbox_pred · dir', 16.5, 'normal', TXT)

    f.ar([(1460, 925), (1510, 925)], R, 3.2, marker='arrR')
    f.rr(1510, 860, 250, 130, R_F, R, rx=14, sw=2.8)
    f.tx(1635, 890, 'SGCB refiner (DKP)', 20.0, 'bold', R_D)
    f.tx(1635, 920, '9 keypoints → Δ bbox_pred', 16.0, 'normal', TXT)
    f.tx(1635, 944, 'ctx: h,z (detach) + radar_occ', 15.0, 'normal', TXT)
    f.tx(1635, 968, '+ aligned prior evidence', 15.0, 'normal', TXT)

    f.ar([(1760, 925), (1810, 925)], R, 3.2, marker='arrR')
    f.rr(1810, 860, 130, 130, '#FFFFFF', R, rx=14, sw=2.8)
    f.tx(1875, 931, 'final boxes', 20.5, 'bold', R_D)


def main():
    f = Fig(W=W, H=H, font='Noto Sans CJK SC')
    add_markers(f)
    draw_per_frame_band(f)
    draw_panels(f)
    draw_align_boxes(f)
    draw_aux_connectors(f)
    draw_cards(f)
    draw_main_flow(f)

    out = os.path.join(_REPO, 'assets', 'progress_20261019')
    name = 'fig24_arch_rssm_stageAB_20261222'
    f.save(name, out=out)

    slides = os.path.join(_REPO, 'slides', 'gm_assets')
    os.makedirs(slides, exist_ok=True)
    for ext in ('svg', 'png', 'pdf'):
        shutil.copyfile(os.path.join(out, f'{name}.{ext}'),
                        os.path.join(slides, f'fig_arch_rssm_stageAB.{ext}'))

    with open(os.path.join(out, name + '.svg')) as fh:
        svg = fh.read()
    cairosvg.svg2png(bytestring=svg.encode(),
                     write_to='/tmp/fig24_arch_rssm_stageAB_preview.png',
                     output_width=1400)
    print('saved', os.path.join(out, name + '.{svg,png,pdf}'))


if __name__ == '__main__':
    main()
