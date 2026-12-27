#!/usr/bin/env python3
"""Polished architecture figures in the style of assets/r4det_rssm_adapted.png.

The visual language is copied from tools/draw_r4det_rssm_adapted.py:
three Dreamer-style time panels, green deterministic h, checkerboard z,
blue enc / purple dec trapezoids, orange adapted modules, a losses card and
a legend strip.  Variants only change the modules called out in the figure;
the underlying drawing primitives, spacing and typography stay identical.
"""
import os
import cairosvg


def esc(s):
    return str(s).replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')

# ---------------------------------------------------------------- palette
TXT = '#1A1A1A'
SUB = '#666666'
GREEN_F, GREEN_S = '#C9F0DC', '#4CAF50'
TEAL = '#4DB6AC'
GREEN_A = '#66BB6A'
PURP = '#AB7CE0'
ORG_F, ORG_S = '#FFE3D3', '#E8722C'
RED = '#D64545'
ENC_F, ENC_S = '#6FA8DC', '#3D7CC9'
DEC_F, DEC_S = '#D2A8E8', '#9B59B6'
BUS_F, BUS_S = '#FFF2CC', '#B8860B'
PRED_F, PRED_S = '#EDE7F6', '#6A4C93'
READ_F, READ_S = '#E0F2F1', '#00796B'
GP_F, GP_S = '#D9F0EC', '#2A9D8F'
FONT = 'Noto Sans CJK SC'

CHECKER = [
    [1, 0, 1, 1, 0, 0],
    [0, 1, 0, 0, 1, 1],
    [1, 1, 0, 1, 0, 0],
    [0, 0, 1, 0, 1, 1],
    [1, 0, 0, 1, 0, 1],
    [0, 1, 1, 0, 0, 0],
]
XT_CELLS = ['#BFD8C9', '#AFCBE3', '#E3DEBE', '#D8CFC2', '#C2D6CC',
            '#E0D4BE', '#B7CDE0', '#CBDCC2', '#DCD3C6', '#B9CFE2',
            '#CFE0C6', '#D9CEC0', '#C6D8CE', '#E2DCC0', '#B4C9DD']
REC_CELLS = ['#DCE8D9', '#D3E2EF', '#F1EDDC', '#E8E1D8', '#D9E4DC',
             '#EEE7D6', '#D5E2EE', '#DFE9DB', '#EAE3D9', '#D6E1EE',
             '#E0E8DA', '#EAE2D6', '#DAE3DC', '#F0EBDD', '#D3DEEC']


class Fig:
    def __init__(self, W=1800, H=930, title='', subtitle='', font=FONT):
        self.W, self.H, self.font = W, H, font
        self.P = []
        self.A = self.P.append
        self.A(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
               f'viewBox="0 0 {W} {H}">')
        self.A(f'<rect width="{W}" height="{H}" fill="white"/>')
        self._defs()
        if title:
            self.tx(W / 2, 46, title, 30)
        if subtitle:
            self.tx(W / 2, 74, subtitle, 16, 'normal', SUB)

    def _defs(self):
        def mk(i, c):
            return (f'<marker id="{i}" viewBox="0 0 10 10" refX="8.5" refY="5" '
                    f'markerWidth="5" markerHeight="5" orient="auto-start-reverse">'
                    f'<path d="M 0 0 L 10 5 L 0 10 z" fill="{c}"/></marker>')
        self.A('<defs>'
               + mk('arrB', '#333333') + mk('arrTeal', TEAL) + mk('arrGreen', GREEN_A)
               + mk('arrPur', PURP) + mk('arrOrg', ORG_S) + mk('arrGray', '#999999')
               + mk('arrBus', BUS_S) + mk('arrPred', PRED_S) + mk('arrRed', RED)
               + mk('arrRead', READ_S) + mk('arrGP', GP_S)
               + '</defs>')

    # ---------------- primitives ----------------
    def rr(self, x, y, w, h, fill, stroke, rx=14, sw=3, dash=None, opacity=1.0):
        d = f' stroke-dasharray="{dash}"' if dash else ''
        o = f' fill-opacity="{opacity}"' if opacity != 1.0 else ''
        self.A(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" '
               f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d}{o}/>')

    def ln(self, x1, y1, x2, y2, stroke, sw=2, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ''
        self.A(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
               f'stroke="{stroke}" stroke-width="{sw}"{d}/>')

    def ar(self, pts, color, sw=3.5, dashed=False, marker='arrB'):
        d = ' stroke-dasharray="8 6"' if dashed else ''
        p = ' '.join(f'{a:.1f},{b:.1f}' for a, b in pts)
        self.A(f'<polyline points="{p}" fill="none" stroke="{color}" '
               f'stroke-width="{sw}" stroke-linejoin="round"{d} '
               f'marker-end="url(#{marker})"/>')

    def tx(self, x, y, s, size=28, weight='bold', fill=TXT, anchor='middle',
           italic=False, opacity=1.0):
        style = ' font-style="italic"' if italic else ''
        op = f' opacity="{opacity}"' if opacity != 1.0 else ''
        self.A(f'<text x="{x}" y="{y}" font-family="{self.font}" '
               f'font-size="{size}" font-weight="{weight}" fill="{fill}" '
               f'text-anchor="{anchor}"{style}{op}>{esc(s)}</text>')

    def tx2(self, x, y, parts, size=21, anchor='middle', weight='bold'):
        tsp = ''.join(f'<tspan fill="{c}">{esc(s)}</tspan>' for s, c in parts)
        self.A(f'<text x="{x}" y="{y}" font-family="{self.font}" '
               f'font-size="{size}" font-weight="{weight}" '
               f'text-anchor="{anchor}">{tsp}</text>')

    def checker(self, cx, y0, n=6, cell=14):
        x0 = cx - n * cell / 2
        for i in range(n):
            for j in range(n):
                c = '#333333' if CHECKER[i][j] else '#FFFFFF'
                self.A(f'<rect x="{x0 + i * cell}" y="{y0 + j * cell}" '
                       f'width="{cell}" height="{cell}" fill="{c}" '
                       f'stroke="#555555" stroke-width="1.6"/>')

    def bev(self, x, y, cells, w=140, h=90, label=None):
        self.rr(x, y, w, h, '#F4F6F2', '#8A8A8A', rx=10, sw=2.5)
        k = 0
        for j in range(3):
            for i in range(5):
                self.A(f'<rect x="{x + 10 + i * 24}" y="{y + 9 + j * 24}" '
                       f'width="22" height="21" fill="{cells[k]}" '
                       f'stroke="#FFFFFF" stroke-width="1.4"/>')
                k += 1
        if label:
            self.tx(x + w / 2, y + h / 2, label, 13, 'bold', '#666666')

    def trap(self, cx, side, fill, stroke, name, y0=400, y1=470,
             hb=155, ht=75):
        if side < 0:
            pts = [(cx - hb, y1), (cx - 45, y1), (cx - 75, y0), (cx - 125, y0)]
        else:
            pts = [(cx + 45, y0), (cx + 155, y0), (cx + 130, y1), (cx + 70, y1)]
        p = ' '.join(f'{a},{b}' for a, b in pts)
        self.A(f'<polygon points="{p}" fill="{fill}" stroke="{stroke}" '
               f'stroke-width="2.5" stroke-linejoin="round"/>')
        self.tx(cx + side * 100, 442, name, 18, 'bold', '#FFFFFF')

    def align(self, x0, num, title='(1) Deformable Align', badge=None,
              sub='motion offsets'):
        self.rr(x0, 196, 125, 134, ORG_F, ORG_S, rx=14, sw=3)
        gx, gy = x0 + 38, 240
        for i in range(7):
            self.ln(gx + i * 8, gy, gx + i * 8, gy + 48, '#888888', 1.2)
        for j in range(7):
            self.ln(gx, gy + j * 8, gx + 48, gy + j * 8, '#888888', 1.2)
        self.A(f'<polygon points="{gx + 6},{gy + 4} {gx + 42},{gy + 2} '
               f'{gx + 38},{gy + 40} {gx + 2},{gy + 42}" fill="none" '
               f'stroke="{ORG_S}" stroke-width="2.4" stroke-dasharray="5 4"/>')
        self.tx(x0 + 62, 184, title, 13, 'bold', ORG_S)
        self.tx(x0 + 62, 366, sub, 11, 'bold', ORG_S)
        if badge:
            self.rr(x0 + 4, 202, 34, 20, '#FFFFFF', ORG_S, rx=6, sw=1.6)
            self.tx(x0 + 21, 216, badge, 11, 'bold', ORG_S)

    def cross(self, x, y):
        self.ln(x - 9, y - 9, x + 9, y + 9, RED, 4)
        self.ln(x + 9, y - 9, x - 9, y + 9, RED, 4)

    def save(self, name, out='/home/lurui/workspace/R4Det/assets/progress_20261019'):
        self.A('</svg>')
        svg = '\n'.join(self.P)
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, name + '.svg'), 'w') as fh:
            fh.write(svg)
        cairosvg.svg2png(bytestring=svg.encode(), write_to=os.path.join(out, name + '.png'),
                         output_width=self.W * 2, output_height=self.H * 2)
        cairosvg.svg2pdf(bytestring=svg.encode(), write_to=os.path.join(out, name + '.pdf'))
        print('saved', os.path.join(out, name + '.png'))


# ================================================================ base
CXS = [300, 735, 1170]
TLAB = ['t−2', 't−1', 't']


def temporal_base(f, title, subtitle, show_action=True,
                  x_caption='x_t (fused BEV)', loss_title='Training Losses',
                  loss_items=None, output_note='(3) z_t re-injected into the BEV stream',
                  draw_loss=True, legend_mode='base', bptt_note=True,
                  loss_bottom='losses unchanged from the world-model baseline'):
    f.tx(900, 46, title, 30)
    f.tx(900, 74, subtitle, 16, 'normal', SUB)

    for idx, cx in enumerate(CXS):
        tl = TLAB[idx]
        f.tx(cx - 155, 142, tl, 15, 'normal', SUB, anchor='end')

        # grey state panel
        f.rr(cx - 140, 150, 280, 240, '#F2F2F2', '#DBDBDB', rx=26, sw=3)
        f.rr(cx - 62, 172, 124, 72, GREEN_F, GREEN_S, rx=14, sw=3)
        f.tx(cx, 212, 'h_t', 24, 'bold', '#2E7D32', italic=True)
        f.tx(cx, 233, 'GRU hidden', 11, 'normal', SUB)
        f.checker(cx, 264)
        f.ar([(cx, 248), (cx, 258)], GREEN_A, 3, marker='arrGreen')
        f.tx(cx - 52, 376, 'z_t', 18, 'bold', '#333333', italic=True, anchor='end')

        if show_action:
            f.cross(cx, 108)
            f.ar([(cx, 122), (cx, 164)], '#999999', 3, dashed=True, marker='arrGray')
            if idx == 0:
                f.tx(255, 94, 'motion a_t (not used)', 14, 'bold', RED, anchor='end')
                f.tx2(255, 116, [('(2) ', ORG_S), (' no ego velocity in TJ4D', SUB)],
                      12, anchor='end')

        f.trap(cx, -1, ENC_F, ENC_S, 'enc')
        f.trap(cx, +1, DEC_F, DEC_S, 'dec')

        f.bev(cx - 170, 480, XT_CELLS)
        f.tx(cx - 100, 594, x_caption, 13, 'bold')
        f.tx(cx - 100, 612, 'KL(q‖p) · q: post, p: pri', 11, 'normal', SUB)
        for bi, (lbl, col) in enumerate([('q(z_t | h_t, e_t)', ENC_S),
                                         ('p(z_t | h_t)', DEC_S),
                                         ('z_t = μ_q', '#777777')]):
            f.rr(cx - 162, 626 + bi * 42, 124, 34, '#FFFFFF', col, rx=8, sw=2.5)
            f.tx(cx - 100, 648 + bi * 42, lbl, 12.5, 'bold')

        f.bev(cx + 30, 480, REC_CELLS)
        f.tx(cx + 100, 594, 'x_hat_t (recon)', 14, 'bold')
        f.tx(cx + 100, 612, 'L_recon (MSE)', 12, 'normal', SUB)

    # recurrent paths through the align boxes
    for gx0, cxa, cxb in [(440, 300, 735), (875, 735, 1170)]:
        al, ar_ = gx0 + 15, gx0 + 110
        f.ar([(cxa + 62, 208), (al, 208)], GREEN_A, 3.5, marker='arrGreen')
        f.ar([(ar_, 208), (cxb - 66, 208)], GREEN_A, 3.5, marker='arrGreen')
        f.ar([(cxa + 42, 306), (al, 306)], PURP, 3.5, marker='arrPur')
        f.ar([(ar_, 306), (cxb - 46, 306)], PURP, 3.5, marker='arrPur')

    f.align(455, 1)
    f.align(890, 2)


    # output path
    f.A(f'<circle cx="1352" cy="306" r="17" fill="#FFFFFF" stroke="{ORG_S}" stroke-width="3"/>')
    f.tx(1352, 313, '+', 22, 'bold', ORG_S)
    f.ar([(1373, 306), (1391, 306)], ORG_S, 3.5, marker='arrOrg')
    f.rr(1395, 270, 350, 72, '#FFF3E6', ORG_S, rx=14, sw=3)
    f.tx(1570, 300, 'BEV stream', 19, 'bold')
    f.tx(1570, 325, '→ output_proj → 3D detection', 13, 'normal', SUB)
    f.tx(1570, 258, output_note, 14, 'bold', ORG_S)
    f.ar([(1144, 525), (1195, 525), (1195, 380), (1220, 380), (1220, 306), (1331, 306)],
         ORG_S, 2.5, dashed=True, marker='arrOrg')
    f.tx(1170, 556, 'x_t', 12, 'bold', ORG_S)
    f.tx(1170, 572, 'resid.', 11, 'bold', ORG_S)

    # losses card
    if not draw_loss:
        legend(f, mode=legend_mode)
        return
    f.rr(1390, 560, 380, 228, '#FCFCFC', '#999999', rx=14, sw=2.5, dash='8 6')
    f.tx(1580, 590, loss_title, 17, 'bold')
    items = loss_items or [
        ('L_recon', 'MSE(x_hat_t, x_t) — reconstruction', PURP),
        ('L_KL', 'KL(q(z_t|h_t,e_t) ‖ p(z_t|h_t))', PURP),
        ('L_det', '3D detection: Focal + SmoothL1 + Dir', '#3D7CC9'),
        ('L_iou', 'IoU-aware quality (L1, train only)', '#3D7CC9'),
    ]
    n = len(items)
    gap = 30 if n >= 5 else 36
    y0 = 612 if n >= 5 else 620
    for bi, (name, desc, col) in enumerate(items):
        yy = y0 + bi * gap
        f.rr(1412, yy, 84, 24, '#FFFFFF', col, rx=7, sw=2.2)
        f.tx(1454, yy + 17, name, 12.5, 'bold', col)
        f.tx(1510, yy + 17, desc, 12.5 if n <= 5 else 11.5, 'normal', TXT, anchor='start')
    f.tx(1580, 776, loss_bottom, 12, 'normal', SUB)

    legend(f, mode=legend_mode)


def legend(f, y=806, mode='base'):
    f.rr(60, y, 34, 22, GREEN_F, GREEN_S, rx=6, sw=2.2)
    f.tx(104, y + 16, 'h_t — deterministic GRU state', 14, 'normal', TXT, anchor='start')
    for i in range(3):
        for j in range(2):
            c = '#333333' if (i + j) % 2 == 0 else '#FFFFFF'
            f.A(f'<rect x="{426 + i * 11}" y="{y + j * 11}" width="11" height="11" '
                f'fill="{c}" stroke="#555555" stroke-width="1.2"/>')
    f.tx(472, y + 16, 'z_t — stochastic latent', 14, 'normal', TXT, anchor='start')
    if mode == 'mci':
        f.rr(712, y, 34, 22, BUS_F, BUS_S, rx=6, sw=2.2)
        f.tx2(756, y + 16, [('(2) ', BUS_S), (' measurement bus (per frame, stop-grad)', TXT)],
              13, anchor='start')
        f.rr(1060, y, 34, 22, GREEN_F, GREEN_S, rx=6, sw=2.2)
        f.tx2(1104, y + 16, [('(4) ', GREEN_S), (' reliability gates c / r (identity start)', TXT)],
              13, anchor='start')
    elif mode == 'gpmsf':
        f.rr(712, y, 34, 22, GP_F, GP_S, rx=6, sw=2.2)
        f.tx2(756, y + 16, [('(2) ', GP_S), (' GP-MSF front-end (per frame)', TXT)],
              13, anchor='start')
        f.rr(1060, y, 34, 22, GP_F, GP_S, rx=6, sw=2.2)
        f.tx2(1104, y + 16, [('(4) ', GP_S), (' zero-init residual, step-0 identical', TXT)],
              13, anchor='start')
    elif mode == 'balanced':
        f.tx2(712, y + 18, [('(2) ', ORG_S), (' motion a_t not used at every step', TXT)],
              13, anchor='start')
        f.rr(1060, y, 34, 22, PRED_F, PRED_S, rx=6, sw=2.2)
        f.tx2(1104, y + 16, [('(4) ', PRED_S), (' balanced KL + per-cell free-bits', TXT)],
              13, anchor='start')
    else:
        f.tx2(712, y + 18, [('(2) ', ORG_S), (' motion a_t not used at every step', TXT)],
              13, anchor='start')
        f.rr(1060, y, 34, 22, ORG_F, ORG_S, rx=6, sw=2.2)
        f.tx2(1104, y + 16, [('(1)(3) ', ORG_S), (' adapted modules (this network)', TXT)],
              13, anchor='start')
    f.A(f'<polygon points="60,{y+46} 120,{y+46} 108,{y+68} 72,{y+68}" '
        f'fill="{ENC_F}" stroke="{ENC_S}" stroke-width="2.2"/>')
    f.tx(140, y + 62, 'enc = BEV feature encoder', 14, 'normal', TXT, anchor='start')
    f.A(f'<polygon points="426,{y+46} 486,{y+46} 474,{y+68} 438,{y+68}" '
        f'fill="{DEC_F}" stroke="{DEC_S}" stroke-width="2.2"/>')
    f.tx(506, y + 62, 'dec = reconstruction decoder', 14, 'normal', TXT, anchor='start')
    f.tx(800, y + 62, 'inputs x_t are fused BEV features (radar–camera), not raw images',
          14, 'normal', SUB, anchor='start')
    f.tx(1740, y + 62, 'BPTT: 8 steps', 12, 'normal', SUB, anchor='end')


# ============================================================ helpers
def top_band(f, title, chips, formulas, note, fill, stroke, y=86, h=56, chip_x=400):
    """Wide per-frame band above the three time panels."""
    f.rr(60, y, 1680, h, fill, stroke, rx=12, sw=2.5)
    f.tx(80, y + 21, title, 14.5, 'bold', stroke, anchor='start')
    x = chip_x
    for label, w in chips:
        f.rr(x, y + 8, w, 18, '#FFFFFF', stroke, rx=5, sw=1.5)
        f.tx(x + w / 2, y + 21, label, 10.8, 'bold', '#444444')
        x += w + 10
    f.tx(80, y + 44, formulas, 11.5, 'normal', TXT, anchor='start')
    f.tx(1740, y + 44, note, 11, 'bold', stroke, anchor='end')


def custom_loss_card(f, title, items, bottom, y=550, h=238, x=1390, w=380,
                     title_size=16, gap=30, y0=596, desc_size=11.5):
    f.rr(x, y, w, h, '#FCFCFC', '#999999', rx=14, sw=2.5, dash='8 6')
    f.tx(x + w / 2, y + 28, title, title_size, 'bold')
    for bi, (name, desc, col) in enumerate(items):
        yy = y0 + bi * gap
        f.rr(x + 22, yy, 84, 24, '#FFFFFF', col, rx=7, sw=2.2)
        f.tx(x + 64, yy + 17, name, 12.5, 'bold', col)
        f.tx(x + 120, yy + 17, desc, desc_size, 'normal', TXT, anchor='start')
    f.tx(x + w / 2, y + h - 12, bottom, 11.5, 'normal', SUB)


def right_panel(f, title, lines, y=370, h=160, fill='#F7FFFD',
                stroke=GREEN_S, title_color=None, k=1.0):
    f.rr(1390, y, 380, h, fill, stroke, rx=14, sw=2.5, dash='8 6')
    f.tx(1580, y + 27, title, 16, 'bold', title_color or stroke)
    for i, (txt, col, size) in enumerate(lines):
        f.tx(1412, y + 54 + i * 22, txt, size, 'bold' if col != TXT else 'normal',
             col, anchor='start')


# ============================================================ MCI-v2
def mci_v2():
    f = Fig()
    temporal_base(
        f,
        'MCI-v2: Measurement-Conditioned Innovation RSSM',
        'Doppler / modality bus conditions alignment, posterior correction and readout; every new path is identity at step 0',
        show_action=False, legend_mode='mci',
        x_caption='x_t (fused BEV)',
        loss_items=[
            ('L_recon', 'MSE(x_hat_t, x_t)', PURP),
            ('L_KL', 'KL(q||p), motion-aligned posterior', PURP),
            ('L_det', 'Focal + SmoothL1 + Dir', '#3D7CC9'),
            ('L_iou', 'IoU-aware quality (train only)', '#3D7CC9'),
            ('L_obs', '0.05 · obs-prior prediction', BUS_S),
        ],
        loss_bottom='obs-pred term only; detection losses unchanged',
    )
    # measurement bus
    top_band(
        f,
        'Measurement bus (per frame)',
        [('velocity_bev 7ch', 128), ('camera_bev 256ch', 132),
         ('e_mot 32 · e_cam 64', 138), ('c_cam / c_mot · d', 142)],
        'C1 Doppler-conditioned offsets  ·  C2 e_obs = e_t + obs_proj([c_cam·e_cam, c_mot·e_mot])',
        'stop-grad from RSSM state',
        BUS_F, BUS_S,
    )
    for x0 in (445, 880):
        f.ar([(x0, 142), (x0, 190), (x0 + 20, 190), (x0 + 20, 196)],
             BUS_S, 2.5, dashed=True, marker='arrBus')
    for cx in CXS:
        f.ar([(cx, 142), (cx, 168)], BUS_S, 2.2, dashed=True, marker='arrBus')
    # per-panel badges
    for cx in CXS:
        f.rr(cx + 38, 176, 22, 16, '#FFFFFF', GREEN_S, rx=4, sw=1.4)
        f.tx(cx + 49, 188, 'C3', 10.5, 'bold', GREEN_S)
    for x0 in (455, 890):
        f.rr(x0 + 4, 202, 32, 18, '#FFFFFF', ORG_S, rx=5, sw=1.5)
        f.tx(x0 + 20, 215, 'C1', 10.5, 'bold', ORG_S)
    for cx in CXS:
        f.rr(cx - 34, 626, 28, 18, '#FFFFFF', BUS_S, rx=5, sw=1.3)
        f.tx(cx - 20, 639, 'C2', 10, 'bold', BUS_S)
    f.rr(1328, 274, 28, 18, '#FFFFFF', GREEN_S, rx=5, sw=1.5)
    f.tx(1342, 287, 'C4', 10, 'bold', GREEN_S)
    # gate card
    right_panel(
        f, 'Gates: C3 dynamic · C4 reliability',
        [('u\' = u + tanh(β)·d·u·(1−u)', TXT, 12),
         ('g_c = 1 + tanh(gate_conv([c_cam, c_mot, |innovation|]))', TXT, 11.2),
         ('z_t = z_sel + dev_c·(z_sel − μ_p)', TXT, 12),
         ('out = feat + residual + dev_r·residual', TXT, 12),
         ('all dev paths zero-init → identity at step 0', GREEN_S, 11.5)],
        y=370, h=176,
    )
    f.save('fig17_arch_mci_v2')


# ============================================================ MCI-Pred
def mci_pred():
    f = Fig()
    temporal_base(
        f,
        'MCI-Pred: MCI-v2 + Next-Frame Innovation Prediction',
        'predict the next observation innovation from h_t and the prior; detach the target, weight the auxiliary loss',
        show_action=False, legend_mode='mci', draw_loss=False,
        x_caption='x_t (fused BEV)',
    )
    top_band(
        f,
        'Measurement bus (per frame)',
        [('velocity_bev 7ch', 128), ('camera_bev 256ch', 132),
         ('e_mot 32 · e_cam 64', 138), ('c_cam / c_mot · d', 142)],
        'C1 offsets  ·  C2 e_obs  ·  C3 GRU gate  ·  C4 readout gate  →  C5 next-frame predictor',
        'stop-grad from RSSM state',
        BUS_F, BUS_S,
    )
    for x0 in (445, 880):
        f.ar([(x0, 142), (x0, 190), (x0 + 20, 190), (x0 + 20, 196)],
             BUS_S, 2.5, dashed=True, marker='arrBus')
    for cx in CXS:
        f.ar([(cx, 142), (cx, 168)], BUS_S, 2.2, dashed=True, marker='arrBus')
        f.rr(cx + 38, 176, 22, 16, '#FFFFFF', GREEN_S, rx=4, sw=1.4)
        f.tx(cx + 49, 188, 'C3', 10.5, 'bold', GREEN_S)
        f.rr(cx - 34, 626, 28, 18, '#FFFFFF', BUS_S, rx=5, sw=1.3)
        f.tx(cx - 20, 639, 'C2', 10, 'bold', BUS_S)
    for x0 in (455, 890):
        f.rr(x0 + 4, 202, 32, 18, '#FFFFFF', ORG_S, rx=5, sw=1.5)
        f.tx(x0 + 20, 215, 'C1', 10.5, 'bold', ORG_S)
    f.rr(1328, 274, 28, 18, '#FFFFFF', GREEN_S, rx=5, sw=1.5)
    f.tx(1342, 287, 'C4', 10, 'bold', GREEN_S)
    # predictor card
    right_panel(
        f, 'C5 next-frame predictor',
        [('e_hat_{t+1} = g(h_t, μ_p)', TXT, 12.5),
         ('L_pred = SmoothL1(e_hat_{t+1}, sg(e_{t+1}))', TXT, 11.5),
         ('pred_weight = 3.0  ·  KL constant 1.0', PRED_S, 11.5),
         ('LR linear warmup 1000  ·  C1–C4 unchanged', PRED_S, 11.5)],
        y=360, h=170, fill=PRED_F, stroke=PRED_S,
    )
    custom_loss_card(
        f, 'Training losses (MCI-Pred)',
        [('L_recon', 'MSE(x_hat_t, x_t)', PURP),
         ('L_KL', 'KL(q||p), constant weight 1.0', PURP),
         ('L_det', 'Focal + SmoothL1 + Dir', '#3D7CC9'),
         ('L_iou', 'IoU-aware quality (train only)', '#3D7CC9'),
         ('L_obs', '0.05 · observation-prior prediction', BUS_S),
         ('L_pred', '3.0 · next-frame innovation', PRED_S)],
        'auxiliary losses act on the detached innovation target',
        y=548, h=240, y0=586, gap=29, desc_size=11.2,
    )
    f.save('fig20_arch_mci_pred')


# ============================================================ BalancedPred
def balanced_pred():
    f = Fig()
    temporal_base(
        f,
        'BalancedPredictive: KL Balancing + Per-Cell Free-Bits',
        'same motion-aligned RSSM; only the variational objective and the auxiliary predictor change',
        show_action=True, legend_mode='balanced', draw_loss=False,
    )
    # predictor card
    right_panel(
        f, 'Next-frame predictor',
        [('e_hat_{t+1} = g(h_t, μ_p)', TXT, 12.5),
         ('L_pred = SmoothL1(e_hat_{t+1}, sg(e_{t+1}))', TXT, 11.5),
         ('v1: pred_w 1.0 · KL ramp 0→1, ep 0–5', PRED_S, 11.5),
         ('v2: pred_w 3.0 · KL constant 1.0', PRED_S, 11.5)],
        y=370, h=160, fill=PRED_F, stroke=PRED_S,
    )
    custom_loss_card(
        f, 'Balanced KL + free-bits',
        [('L_dyn', 'KL(sg(q) || p), β = 1.0', PURP),
         ('L_rep', 'KL(q || sg(p)), β = 0.1', PURP),
         ('free', 'Σ_c KL_c, clamp 1.0 nat/cell, /latent_dim', PURP),
         ('L_pred', 'SmoothL1(e_hat_{t+1}, sg(e_{t+1}))', PRED_S),
         ('total', 'L_det + L_recon + L_KL + pred_w·L_pred', '#3D7CC9')],
        'v2 is the active 12e single-GPU run · KL constant 1.0',
        y=550, h=238, y0=594, gap=31, desc_size=11.2,
    )
    # annotate the last latent stack
    f.ln(1070, 748, 1070, 762, PURP, 2)
    f.tx(1070, 782, 'per-cell free-bits', 11.5, 'bold', PURP)
    f.tx(1070, 796, 'clamp 1.0 nat/cell', 10.5, 'normal', SUB)
    f.save('fig18_arch_balanced_pred')


# ============================================================ GP-MSF
def gpmsf():
    f = Fig()
    temporal_base(
        f,
        'GP-MSF on the Motion-Aligned RSSM',
        'per-frame geometry-paired front-end before the same temporal fusion',
        show_action=False, legend_mode='gpmsf',
        x_caption='x_t (fused BEV via GP-MSF)',
    )

    # One-row front-end band; the three RSSM panels below are unchanged.
    def bbox(x, y, w, h, title, sub, fill, stroke, ts=9.8, ss=7.6):
        f.rr(x, y, w, h, fill, stroke, rx=8, sw=1.8)
        f.tx(x + w / 2, y + 17, title, ts, 'bold', stroke)
        f.tx(x + w / 2, y + 32, sub, ss, 'normal', '#444444')

    y, h = 82, 45
    bbox(60, y, 130, h, 'Camera BEV C', '256×248×216', '#EAF3FC', ENC_S)
    bbox(200, y, 130, h, 'Radar BEV R', '384×248×216', '#FFF4E6', ORG_S)
    bbox(350, y, 200, h, 'Q + 4 metric addresses',
         'Q_cam / Q_rad · 1×1 + pos + LN', '#F3EEFB', PRED_S,
         ts=9.6, ss=7.2)
    bbox(570, y, 230, h, 'Dual native-pyramid sampling',
         'Camera P2/P3/P4 · Radar R0/R1/R2', '#EAF7EE', GREEN_S,
         ts=9.6, ss=7.4)
    bbox(820, y, 150, h, 'Level softmax', 'masked per modality',
         '#FFFFFF', GREEN_S)
    bbox(990, y, 150, h, 'Pair + null', 'candidate softmax',
         '#FFFFFF', '#757575')
    bbox(1160, y, 140, h, 'M_R / M_I', '64d each', '#F3EEFB', PRED_S)
    bbox(1320, y, 160, h, 'Zero-init residual', 'W_RtoC / W_ItoR',
         '#FFF3E6', ORG_S, ss=7.2)
    bbox(1500, y, 180, h, 'ConcatConv → x_t',
         'same weights · 256×248×216', '#F4F7FF', '#3D7CC9',
         ts=9.7, ss=7.0)

    steps = [
        (190, 198, '#757575'), (330, 348, '#757575'),
        (550, 568, GREEN_S), (800, 818, GREEN_S),
        (970, 988, '#757575'), (1140, 1158, PRED_S),
        (1300, 1318, ORG_S), (1480, 1498, '#3D7CC9'),
    ]
    marker = {GREEN_S: 'arrGreen', PRED_S: 'arrPred',
              ORG_S: 'arrOrg', '#3D7CC9': 'arrB', '#757575': 'arrGray'}
    for x0, x1, col in steps:
        f.ar([(x0, y + 23), (x1, y + 23)], col, 1.8, marker=marker[col])

    f.save('fig16_arch_gpmsf')


# ============================================================ GP-MSF detail
def gpmsf_detail():
    """Standalone local view of the GP-MSF front-end only."""
    f = Fig()
    f.tx(900, 46, 'GP-MSF: geometry-paired multi-scale fusion', 30)
    f.tx(900, 74,
         'per-frame front-end · camera and radar read the same metric address · null falls back to baseline',
         14.5, 'normal', SUB)
    f.rr(60, 105, 1680, 695, '#FCFCFC', '#E0E0E0', rx=24, sw=2)

    def box(x, y, w, h, title, subs, fill, stroke, ts=13, ss=9.2):
        f.rr(x, y, w, h, fill, stroke, rx=10, sw=2)
        f.tx(x + w / 2, y + 22, title, ts, 'bold', stroke)
        for i, s in enumerate(subs):
            f.tx(x + w / 2, y + 42 + i * 17, s, ss, 'normal', '#444444')

    # ---- inputs and queries
    box(80, 170, 240, 75, 'Camera BEV  C', ['256×248×216'],
        '#EAF3FC', ENC_S)
    box(80, 285, 240, 75, 'Radar BEV  R', ['384×248×216'],
        '#FFF4E6', ORG_S)
    box(80, 400, 240, 75, 'Queries  Q', ['Q_cam / Q_rad', '4 heads × 16d'],
        '#F3EEFB', PRED_S, ts=12.5, ss=8.8)
    box(80, 500, 240, 80, 'K = 4 metric addresses',
        ['offset_conv([C, R, pos])', 'radial± / centre / tangent+'],
        GP_F, GP_S, ts=11.2, ss=8.1)

    f.ar([(320, 207), (340, 207), (340, 437), (322, 437)],
         ENC_S, 2.0, marker='arrB')
    f.ar([(320, 322), (340, 322), (340, 455), (322, 455)],
         ORG_S, 2.0, marker='arrOrg')
    f.ar([(200, 475), (200, 498)], PRED_S, 2.0, marker='arrPred')

    # one address bus feeds both lanes
    f.ar([(320, 540), (360, 540), (360, 207), (398, 207)],
         GP_S, 2.2, marker='arrGP')
    f.ar([(360, 397), (398, 397)], GP_S, 2.2, marker='arrGP')
    f.rr(366, 492, 38, 18, '#FFFFFF', GP_S, rx=4, sw=1.2)
    f.tx(385, 505, 'K=4', 8.5, 'bold', GP_S)

    # ---- camera lane
    box(400, 170, 160, 75, 'Project', ['lidar2img', '3 height refs'],
        '#EAF3FC', ENC_S, ts=12.5, ss=8.8)
    f.rr(580, 160, 220, 95, '#EAF3FC', ENC_S, rx=10, sw=2)
    f.tx(690, 180, 'Sample P2/P3/P4', 12.2, 'bold', '#1B4F8A')
    for i, (lbl, fill) in enumerate(
            [('P2', '#F6E3B4'), ('P3', '#EED08A'), ('P4', '#F8E9C4')]):
        xx = 595 + i * 70
        f.rr(xx, 198, 60, 36, '#FFFFFF', '#D9A400', rx=5, sw=1.4)
        f.tx(xx + 30, 221, lbl, 10.5, 'bold', '#8A5A00')
    box(820, 170, 150, 75, 'Level softmax', ['masked over P2–P4'],
        '#EAF3FC', ENC_S, ts=12, ss=8.5)
    box(990, 160, 190, 95, 'Image evidence  I_h',
        ['K × nH × 16', 'depth + geom score'], '#DCEBFA', ENC_S,
        ts=12, ss=8.8)

    # ---- radar lane
    f.rr(400, 360, 160, 75, '#FFF4E6', ORG_S, rx=10, sw=2)
    f.tx(480, 380, 'Echo support', 12.2, 'bold', '#8A4B08')
    for i in range(5):
        for j in range(5):
            c = '#FFE0B2' if (i == 2 and j == 2) else '#FFFFFF'
            f.A(f'<rect x="{412 + i * 6}" y="{392 + j * 6}" width="6" '
                f'height="6" fill="{c}" stroke="#B8860B" stroke-width="0.8"/>')
    f.tx(452, 407, '5×5 window', 8.4, 'normal', '#444444', anchor='start')
    f.tx(452, 421, 'no echo → null', 8.4, 'normal', '#444444', anchor='start')
    f.rr(580, 350, 220, 95, '#FFF4E6', ORG_S, rx=10, sw=2)
    f.tx(690, 370, 'Sample R0/R1/R2', 12.2, 'bold', '#8A4B08')
    for i, (lbl, fill) in enumerate(
            [('R0', '#C9DDF2'), ('R1', '#A8C8E8'), ('R2', '#DCE9F7')]):
        xx = 595 + i * 70
        f.rr(xx, 388, 60, 36, '#FFFFFF', ENC_S, rx=5, sw=1.4)
        f.tx(xx + 30, 411, lbl, 10.5, 'bold', ENC_S)
    box(820, 360, 150, 75, 'Level softmax', ['masked over R0–R2'],
        '#FFF4E6', ORG_S, ts=12, ss=8.5)
    box(990, 350, 190, 95, 'Radar evidence  R_h',
        ['K × 16', 'echo-valid only'], '#FFE8CC', ORG_S,
        ts=12, ss=8.8)

    f.ar([(560, 207), (578, 207)], ENC_S, 2.0, marker='arrB')
    f.ar([(800, 207), (818, 207)], ENC_S, 2.0, marker='arrB')
    f.ar([(970, 207), (988, 207)], ENC_S, 2.0, marker='arrB')
    f.ar([(560, 397), (578, 397)], ORG_S, 2.0, marker='arrOrg')
    f.ar([(800, 397), (818, 397)], ORG_S, 2.0, marker='arrOrg')
    f.ar([(970, 397), (988, 397)], ORG_S, 2.0, marker='arrOrg')

    # ---- pair + select
    f.rr(1200, 160, 440, 120, GP_F, GP_S, rx=12, sw=2.2)
    f.tx(1420, 186, 'Pair + null', 14, 'bold', GP_S)
    f.tx(1420, 210, 'R_h ↔ I_h', 11, 'bold', TXT)
    f.tx(1420, 229, 'geometry + depth score', 9.8, 'normal', '#444444')
    for i in range(4):
        f.A(f'<circle cx="{1235 + i * 24}" cy="258" r="6" fill="{GP_S}" '
            f'stroke="#555555" stroke-width="1.1"/>')
    f.A(f'<circle cx="1331" cy="258" r="6" fill="#BDBDBD" '
        f'stroke="#555555" stroke-width="1.1"/>')
    f.tx(1352, 263, 'K + null', 9, 'normal', SUB, anchor='start')
    f.ar([(1180, 207), (1198, 200)], ENC_S, 2.2, marker='arrB')
    f.ar([(1180, 397), (1198, 250)], ORG_S, 2.2, marker='arrOrg')

    # ---- messages
    f.rr(1200, 300, 440, 112, '#F3EEFB', PRED_S, rx=12, sw=2)
    f.tx(1420, 324, 'Messages', 13, 'bold', PRED_S)
    f.rr(1212, 345, 260, 13, '#F3C08A', ORG_S, rx=3, sw=1)
    f.tx(1216, 341, 'M_R  64d', 8.8, 'bold', '#8A4B08', anchor='start')
    f.rr(1212, 369, 260, 13, '#9CC3E8', ENC_S, rx=3, sw=1)
    f.tx(1216, 365, 'M_I  64d', 8.8, 'bold', '#1B4F8A', anchor='start')
    f.tx(1620, 401, 'null → zero', 8.8, 'normal', SUB, anchor='end')
    f.ar([(1420, 280), (1420, 298)], GP_S, 2.2, marker='arrGP')

    # ---- zero-init residual
    f.rr(1200, 430, 440, 110, '#FFF3E6', ORG_S, rx=12, sw=2)
    f.tx(1420, 456, 'Zero-init residual', 13, 'bold', ORG_S)
    f.tx(1212, 484, 'W_RtoC  64→256', 10, 'normal', TXT, anchor='start')
    f.tx(1212, 506, 'W_ItoR  64→384', 10, 'normal', TXT, anchor='start')
    f.tx(1212, 528, 'step 0: Δ = 0', 8.8, 'normal', SUB, anchor='start')
    f.rr(1600, 440, 24, 18, '#FFFFFF', ORG_S, rx=4, sw=1.2)
    f.tx(1612, 453, '0', 9, 'bold', ORG_S)
    f.ar([(1420, 414), (1420, 428)], PRED_S, 2.2, marker='arrPred')

    # ---- residual add and output
    f.rr(1200, 570, 440, 90, '#F4F7FF', '#3D7CC9', rx=12, sw=2)
    f.tx(1420, 594, 'C_new / R_new', 12.5, 'bold', '#1B4F8A')
    f.tx(1420, 620, 'C + ΔC      ·      R + ΔR', 10.5, 'normal', TXT)
    f.tx(1420, 642, 'skip from C/R', 8.8, 'normal', SUB)
    f.rr(1110, 600, 50, 28, '#FFFFFF', '#757575', rx=6, sw=1.4)
    f.tx(1135, 619, 'C/R', 9, 'bold', '#555555')
    f.tx(1135, 648, 'skip', 8, 'normal', SUB)
    f.ar([(1162, 614), (1198, 614)], ORG_S, 1.8, dashed=True,
         marker='arrOrg')
    f.ar([(1420, 540), (1420, 568)], ORG_S, 2.2, marker='arrOrg')

    f.rr(1200, 690, 440, 90, '#F4F7FF', '#3D7CC9', rx=12, sw=2)
    f.tx(1420, 714, 'ConcatConv → x_t', 13, 'bold', '#1B4F8A')
    f.tx(1420, 740, 'same weights', 9.5, 'normal', '#444444')
    f.tx(1420, 758, '256×248×216', 9.5, 'normal', '#444444')
    f.ar([(1420, 660), (1420, 688)], '#3D7CC9', 2.2, marker='arrB')
    f.rr(1655, 705, 80, 60, GREEN_F, GREEN_S, rx=10, sw=2)
    f.tx(1695, 735, 'x_t', 13, 'bold', '#2E7D32')
    f.tx(1695, 752, 'fused BEV', 8.2, 'normal', SUB)
    f.ar([(1640, 735), (1653, 735)], GREEN_S, 2.2, marker='arrGreen')

    # ---- legend and caveats
    f.rr(80, 824, 28, 18, ENC_F, ENC_S, rx=4, sw=1.5)
    f.tx(116, 838, 'camera lane', 11.5, 'normal', TXT, anchor='start')
    f.rr(350, 824, 28, 18, ORG_F, ORG_S, rx=4, sw=1.5)
    f.tx(386, 838, 'radar lane', 11.5, 'normal', TXT, anchor='start')
    f.rr(620, 824, 28, 18, PRED_F, PRED_S, rx=4, sw=1.5)
    f.tx(656, 838, 'queries / messages', 11.5, 'normal', TXT, anchor='start')
    f.rr(940, 824, 28, 18, GP_F, GP_S, rx=4, sw=1.5)
    f.tx(976, 838, 'pair / null', 11.5, 'normal', TXT, anchor='start')
    f.rr(1210, 824, 28, 18, ORG_F, ORG_S, rx=4, sw=1.5)
    f.tx(1246, 838, 'zero-init residual', 11.5, 'normal', TXT, anchor='start')
    f.tx(900, 875,
         'No GT · no future frame · per-frame front-end. Step 0: zero-init residual ≡ baseline ConcatConv.',
         12.2, 'normal', SUB)
    f.save('fig16b_arch_gpmsf_detail')


# ============================================================ BalancedPred v1
def balanced_pred_v1():
    f = Fig()
    temporal_base(
        f,
        'BalancedPredictive v1: Balanced KL + Next-Frame Predictor',
        'same three-frame motion-aligned RSSM as the mainline; only the objective and predictor change',
        show_action=True, legend_mode='balanced', draw_loss=False,
    )

    # Predictor card in the same right-hand slot as the other variants.
    f.rr(1390, 356, 380, 176, '#FCFCFC', PRED_S, rx=14, sw=2.5, dash='8 6')
    f.tx(1580, 380, 'Next-frame predictor g · pred_w 1.0',
         12.5, 'bold', PRED_S)

    def pbox(x, y, w, h, title, sub, fill, stroke, dash=None,
             ts=9.4, ss=7.6):
        f.rr(x, y, w, h, fill, stroke, rx=7, sw=1.6, dash=dash)
        f.tx(x + w / 2, y + 15, title, ts, 'bold', stroke)
        if sub:
            f.tx(x + w / 2, y + 28, sub, ss, 'normal', '#444444')

    pbox(1402, 392, 80, 40, '[h_t, μ_p]', '512ch', '#FFFFFF', '#757575')
    pbox(1490, 392, 100, 40, 'Conv3×3', '512→128 + BN/ReLU',
         '#F3EEFB', PRED_S, ss=7.2)
    pbox(1598, 392, 100, 40, 'Conv3×3', '128→256',
         '#F3EEFB', PRED_S, ss=7.6)
    pbox(1706, 392, 52, 40, 'ê_{t+1}', '', '#FFFFFF', '#757575',
         dash='5 3', ts=9.2)
    for x0, x1 in ((1482, 1488), (1590, 1596), (1698, 1704)):
        f.ar([(x0, 412), (x1, 412)], PRED_S, 1.8, marker='arrPred')

    pbox(1402, 444, 110, 34, 'sg(e_{t+1})', '', '#FFFFFF', '#757575',
         dash='5 3', ts=9.4)
    pbox(1522, 444, 90, 34, 'SmoothL1', '', '#FFF3E6', ORG_S, ts=9.4)
    pbox(1622, 444, 140, 34, 'L_pred', '× 1.0 · always on',
         '#F3EEFB', PRED_S, ts=9.4, ss=7.2)
    f.ar([(1512, 461), (1520, 461)], '#757575', 1.8, marker='arrGray')
    f.ar([(1612, 461), (1620, 461)], ORG_S, 1.8, marker='arrOrg')
    f.ar([(1732, 432), (1732, 438), (1567, 438), (1567, 442)],
         '#757575', 1.6, marker='arrGray')
    f.tx(1580, 500, 'prediction buffered one step · L_pred not gated',
         8.4, 'normal', SUB)

    # Recurrent source of the predictor, drawn on the last RSSM panel.
    f.rr(1242, 172, 40, 36, '#F3EEFB', PRED_S, rx=6, sw=1.6)
    f.tx(1262, 195, 'g', 12, 'bold', PRED_S)
    f.ar([(1232, 208), (1240, 195)], PRED_S, 1.8, marker='arrPred')

    # Objective card uses the same slot/typography as the other variants.
    f.rr(1402, 550, 26, 16, '#FFFFFF', PURP, rx=4, sw=1.2)
    f.tx(1415, 562, '4', 9, 'bold', PURP)
    custom_loss_card(
        f, 'Balanced KL + free-bits · v1',
        [('L_dyn', 'KL(sg(q) || p), β = 1.0', PURP),
         ('L_rep', 'KL(q || sg(p)), β = 0.1', PURP),
         ('free', 'per-cell clamp 1.0 nat/cell, /256', PURP),
         ('L_pred', 'SmoothL1, pred_w 1.0, always on', PRED_S),
         ('total', 'L_det + L_recon + kl·L_KL + L_pred', '#3D7CC9')],
        'v1: kl_scale 0→1 over ep0–5 · 12e single-GPU',
        y=544, h=244, y0=584, gap=29, desc_size=10.6,
    )
    f.save('fig18b_arch_balanced_pred_v1')


# ============================================================ readout
def readout():
    f = Fig()
    f.tx(900, 46, 'Complementary Readout: Frozen Post-NMS Class Routing', 30)
    f.tx(900, 74, 'post-hoc diagnostic on arm A D_ep16 · no NMS / topK rerun · official KITTI evaluation',
         16, 'normal', SUB)

    # source card
    f.rr(60, 150, 320, 560, '#FAFAFA', '#9E9E9E', rx=18, sw=2.5, dash='8 6')
    f.tx(220, 184, 'Source arm A (D_ep16)', 18, 'bold')
    f.tx(220, 208, '42.129 Overall 3D moderate', 13, 'normal', SUB)
    f.tx(220, 226, 'IoU 0.5 · frozen detections', 12, 'normal', SUB)
    f.rr(80, 246, 280, 86, '#FFFFFF', '#BDBDBD', rx=10, sw=2)
    f.tx(220, 270, 'KITTI-format detections', 13, 'bold')
    f.tx(220, 290, 'Ped · Cyc · Car · Truck', 12, 'normal', TXT)
    f.tx(220, 310, 'boxes + original scores', 12, 'normal', SUB)
    f.tx(220, 350, 'no re-scoring before routing', 11.5, 'normal', SUB)

    rows = [('Ped', '0.25', 'unchanged', '#9E9E9E', 370),
            ('Cyc', '0.25', 'unchanged', '#9E9E9E', 430),
            ('Car', '0.5', '→ image reader', GREEN_S, 490),
            ('Truck', '0.5', '→ reader + IoU', ORG_S, 550)]
    for name, iou, action, col, yy in rows:
        f.rr(80, yy, 72, 34, '#FFFFFF', col, rx=8, sw=2.2)
        f.tx(116, yy + 15, name, 13, 'bold', col)
        f.tx(116, yy + 29, f'IoU {iou}', 9.5, 'normal', SUB)
        f.tx(170, yy + 22, action, 12.5, 'bold', col, anchor='start')
    f.tx(220, 650, 'routing is per class; scores are not changed here', 11.5, 'normal', SUB)
    f.tx(220, 668, 'no NMS, no topK, no score re-calibration', 11.5, 'normal', SUB)

    # car card
    f.rr(470, 160, 470, 210, '#F4FBF7', GREEN_S, rx=16, sw=2.5)
    f.tx(705, 192, 'Car · BoxQueryReader', 19, 'bold', '#1B5E20')
    f.tx(705, 214, 'image-only geometry refinement', 13, 'normal', SUB)
    car_lines = [
        'geometry refined · original score kept',
        'query image features inside the box',
        'predict geometry offsets only',
        'no NMS or topK rerun',
    ]
    for i, txt in enumerate(car_lines):
        f.tx(492, 244 + i * 23, '· ' + txt, 12.2, 'normal', TXT, anchor='start')
    for i, (lbl, xx) in enumerate([('box + s_src', 492), ('image reader', 620),
                                   ('refined box', 748)]):
        f.rr(xx, 332, 112, 26, '#FFFFFF', GREEN_S, rx=7, sw=1.8)
        f.tx(xx + 56, 349, lbl, 10.8, 'bold', '#1B5E20')
    f.ar([(606, 345), (614, 345)], GREEN_S, 2, marker='arrGreen')
    f.ar([(734, 345), (742, 345)], GREEN_S, 2, marker='arrGreen')

    # truck card
    f.rr(470, 400, 470, 210, '#FFF8E8', ORG_S, rx=16, sw=2.5)
    f.tx(705, 432, 'Truck · reader + predicted IoU', 19, 'bold', '#8A4B08')
    f.tx(705, 454, 'geometry kept; confidence calibrated', 13, 'normal', SUB)
    truck_lines = [
        'original box retained (no geometry change)',
        'reader predicts original 3D-IoU',
        'score = sqrt(s_src · σ(pred 3D-IoU))',
        'no NMS or topK rerun',
    ]
    for i, txt in enumerate(truck_lines):
        f.tx(492, 484 + i * 23, '· ' + txt, 12.2, 'normal', TXT, anchor='start')
    for i, (lbl, xx) in enumerate([('box + s_src', 492), ('pred IoU', 620),
                                   ('re-score', 748)]):
        f.rr(xx, 572, 112, 26, '#FFFFFF', ORG_S, rx=7, sw=1.8)
        f.tx(xx + 56, 589, lbl, 10.8, 'bold', '#8A4B08')
    f.ar([(606, 585), (614, 585)], ORG_S, 2, marker='arrOrg')
    f.ar([(734, 585), (742, 585)], ORG_S, 2, marker='arrOrg')

    # ped / cyc card
    f.rr(470, 640, 470, 120, '#F5F5F5', '#9E9E9E', rx=16, sw=2.5, dash='8 6')
    f.tx(705, 672, 'Pedestrian / Cyclist · unchanged', 18, 'bold', '#555555')
    f.tx(705, 696, 'source boxes and scores pass through;', 12.5, 'normal', SUB)
    f.tx(705, 716, 'only the post-hoc class merge is applied.', 12.5, 'normal', SUB)

    # merge card
    f.rr(1060, 300, 300, 250, '#F7FFFD', GREEN_S, rx=16, sw=2.5)
    f.tx(1210, 336, 'Post-hoc class merge', 18, 'bold', '#1B5E20')
    merge_lines = ['merge per class', 'keep routed scores', 'official KITTI eval',
                   'no NMS / topK rerun']
    for i, txt in enumerate(merge_lines):
        f.tx(1082, 368 + i * 23, '· ' + txt, 12.5, 'normal', TXT, anchor='start')
    f.tx(1210, 494, '+1.139', 30, 'bold', GREEN_S)
    f.tx(1210, 518, '42.129 → 43.268', 13, 'normal', SUB)

    # result / gate card
    f.rr(1440, 300, 300, 250, '#FFFFFF', '#9E9E9E', rx=16, sw=2.5, dash='8 6')
    f.tx(1590, 336, 'Gate check', 18, 'bold')
    f.tx(1590, 378, 'BELOW +2.0', 22, 'bold', RED)
    f.tx(1590, 402, 'pre-registered promotion gate', 12, 'normal', SUB)
    f.tx(1590, 438, 'diagnostic, not mainline', 14, 'bold', ORG_S)
    f.tx(1590, 462, 'post-hoc readout only', 12, 'normal', SUB)
    f.tx(1590, 486, 'no detector retraining', 12, 'normal', SUB)
    f.tx(1590, 510, '+1.139 < +2.0', 12, 'normal', RED)

    # arrows
    f.ar([(384, 260), (464, 260)], GREEN_S, 3, marker='arrGreen')
    f.ar([(384, 520), (464, 520)], ORG_S, 3, marker='arrOrg')
    f.ar([(384, 700), (464, 700)], '#9E9E9E', 3, marker='arrGray')
    f.ar([(944, 265), (1000, 265), (1000, 380), (1054, 380)], GREEN_S, 3, marker='arrGreen')
    f.ar([(944, 505), (1000, 505), (1000, 460), (1054, 460)], ORG_S, 3, marker='arrOrg')
    f.ar([(944, 700), (1000, 700), (1000, 500), (1054, 500)], '#9E9E9E', 3,
         dashed=True, marker='arrGray')
    f.ar([(1364, 425), (1434, 425)], GREEN_S, 3, marker='arrGreen')

    # bottom panels
    f.rr(60, 790, 820, 82, '#FCFCFC', '#999999', rx=12, sw=2, dash='8 6')
    f.tx(80, 816, 'Protocol', 14, 'bold')
    f.tx(80, 840, 'frozen D_ep16 detections → per-class routing → post-hoc merge → official KITTI eval',
          12, 'normal', TXT, anchor='start')
    f.tx(80, 860, 'no NMS / topK rerun; no score re-calibration except the Truck IoU term',
          12, 'normal', SUB, anchor='start')
    f.rr(920, 790, 820, 82, '#FFF5F5', RED, rx=12, sw=2, dash='8 6')
    f.tx(940, 816, 'Interpretation', 14, 'bold', RED)
    f.tx(940, 840, '+1.139 is below the +2.0 gate, so this readout is a diagnostic, not a promotion.',
          12, 'normal', TXT, anchor='start')
    f.tx(940, 860, 'It shows where the headroom is, not that the detector has improved.',
          12, 'normal', SUB, anchor='start')

    f.tx(900, 908,
         'green = image reader · orange = predicted-IoU re-score · gray = unchanged',
         12, 'normal', SUB)
    f.save('fig19_arch_readout')


# ============================================================ overview
def mini_box(f, x, y, w, h, lines, fill, stroke, size=11.5):
    f.rr(x, y, w, h, fill, stroke, rx=10, sw=2)
    if isinstance(lines, str):
        lines = [lines]
    n = len(lines)
    for i, s in enumerate(lines):
        f.tx(x + w / 2, y + h / 2 + 4 + (i - (n - 1) / 2) * 14, s, size, 'bold')


def overview():
    f = Fig()
    f.tx(900, 46, 'RSSM Variants Tried (2026-09 → 2026-10)', 30)
    f.tx(900, 74, 'one mechanism per card · detail figures share the mainline visual language',
         16, 'normal', SUB)

    cards = [
        ('Motion-Aligned RSSM', 'baseline temporal fusion', GREEN_F, GREEN_S,
         ['h_{t-1}', 'Deform.\nAlign', 'ConvGRU', 'z_t / x_t'],
         'deformable h/z alignment + ConvGRU', '3-seed window 40.44 ± 1.35',
         'r4det_rssm_adapted.png'),
        ('GP-MSF', 'geometry-paired multi-scale fusion', GP_F, GP_S,
         ['Img P2–P4', '+ Radar R0–R2', 'GP-MSF', 'x_t'],
         "C' = C + v_R·W_RtoC(M_R)", 'zero-init · step-0 identical',
         'fig16_arch_gpmsf'),
        ('MCI-v2', 'measurement-conditioned innovation', BUS_F, BUS_S,
         ['Doppler\nbus', 'C1 align', 'C2 / C3', 'C4 readout'],
         'innovation posterior + reliability gates', 'all gates identity at step 0',
         'fig17_arch_mci_v2'),
        ('MCI-Pred', 'next-frame innovation prediction', PRED_F, PRED_S,
         ['MCI-v2', 'g(h_t, μ_p)', 'e_hat_{t+1}', 'L_pred 3.0'],
         'predict the next innovation', 'KL constant 1.0 · warmup 1000',
         'fig20_arch_mci_pred'),
        ('BalancedPred', 'balanced KL + free-bits', ORG_F, ORG_S,
         ['q / p', 'L_dyn / L_rep', 'free-bits', 'predictor'],
         'β_dyn 1.0 / β_rep 0.1', 'v1: pred_w 1.0 + ramp · v2: 3.0 + const',
         'fig18_arch_balanced_pred'),
        ('Complementary readout', 'frozen post-NMS class routing', '#F0F0F0', '#757575',
         ['arm A boxes', 'class routing', 'Car / Truck', 'merge'],
         'post-hoc, no NMS / topK rerun', '+1.139 vs source · gate +2.0',
         'fig19_arch_readout'),
    ]
    for k, (title, sub, fill, stroke, boxes, formula, metric, ref) in enumerate(cards):
        col, row = k % 3, k // 3
        x, y = 60 + col * 570, 118 + row * 350
        f.rr(x, y, 540, 320, '#FFFFFF', stroke, rx=18, sw=2.5)
        f.A(f'<circle cx="{x + 32}" cy="{y + 32}" r="15" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="2"/>')
        f.tx(x + 32, y + 38, str(k + 1), 13, 'bold', stroke)
        f.tx(x + 60, y + 38, title, 19, 'bold', TXT, anchor='start')
        f.tx(x + 30, y + 66, sub, 12.5, 'normal', SUB, anchor='start')
        for i, lbl in enumerate(boxes):
            bx = x + 18 + i * 128
            mini_box(f, bx, y + 92, 108, 62, lbl.split('\n'), fill, stroke, 11.2)
            if i < 3:
                f.ar([(bx + 109, y + 123), (bx + 123, y + 123)], stroke, 2.2,
                     marker={'#4CAF50': 'arrGreen', '#2A9D8F': 'arrGP',
                             '#B8860B': 'arrBus', '#6A4C93': 'arrPred',
                             '#E8722C': 'arrOrg', '#757575': 'arrGray'}.get(stroke, 'arrB'))
        f.tx(x + 30, y + 196, formula, 13, 'bold', stroke, anchor='start')
        f.tx(x + 30, y + 220, metric, 12.5, 'normal', TXT, anchor='start')
        f.tx(x + 510, y + 300, '→ ' + ref, 10.5, 'normal', SUB, anchor='end')

    f.tx(900, 846,
         'mainline 3-GPU runs use the window mean ep12–16; single-GPU 12e runs are labelled explicitly',
         13, 'normal', SUB)
    f.tx(900, 870,
         'detail figures: fig16/16b GP-MSF · fig17 MCI-v2 · fig18/18b BalancedPred · fig19 readout · fig20 MCI-Pred',
         12, 'normal', SUB)
    f.save('fig15_arch_overview')



if __name__ == '__main__':
    overview()
    gpmsf()
    gpmsf_detail()
    mci_v2()
    balanced_pred()
    balanced_pred_v1()
    readout()
    mci_pred()
