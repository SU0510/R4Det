#!/usr/bin/env python3
"""Four evidence-first mechanism figures (2026-12-22, v2).

Each figure has one claim, one compact mechanism strip, and only the
evidence that supports the claim. No top banner, no pastel card wall,
no gray micro-text. White background, thin rules, 2 accent colors max.
"""
import os
import shutil
import sys

import cairosvg

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)

from draw_rssm_variants_adapted_20261020 import Fig  # noqa: E402

W = 1560
INK = '#172033'
SUB = '#334155'
RULE = '#D8DEE7'
RED = '#B5474F'
RED_BG = '#F7E8E9'
GREEN = '#2E7D5B'
GREEN_BG = '#E8F3ED'
BLUE = '#2F5F9E'
BLUE_BG = '#E9F0F9'
TRACK = '#E7EBF0'


def add_markers(f):
    def mk(i, c):
        return (f'<marker id="{i}" viewBox="0 0 10 10" refX="8.5" refY="5" '
                f'markerWidth="5.4" markerHeight="5.4" orient="auto-start-reverse">'
                f'<path d="M 0 0 L 10 5 L 0 10 z" fill="{c}"/></marker>')
    f.A('<defs>' + mk('arrInk', INK) + mk('arrBlue', BLUE) +
        mk('arrGreen', GREEN) + mk('arrRed', RED) + '</defs>')


def txt(f, x, y, s, fs=20, color=INK, bold=True, anchor='start', italic=False):
    f.tx(x, y, s, fs, 'bold' if bold else 'normal', color,
         anchor=anchor, italic=italic)


def rule(f, x1, x2, y, color=RULE, sw=1.5):
    f.ln(x1, y, x2, y, color, sw)


def box(f, x, y, w, h, stroke, fill='#FFFFFF', rx=6, sw=1.8, dash=None):
    f.rr(x, y, w, h, fill, stroke, rx=rx, sw=sw, dash=dash)


def arrow(f, pts, color=INK, sw=2.2, dashed=False):
    marker = {INK: 'arrInk', BLUE: 'arrBlue', GREEN: 'arrGreen',
              RED: 'arrRed'}[color]
    f.ar(pts, color, sw=sw, marker=marker, dashed=dashed)


def dot(f, cx, cy, r, fill):
    f.A(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{fill}"/>')


def plus_node(f, cx, cy, r=18):
    dot(f, cx, cy, r, '#FFFFFF')
    f.A(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="none" '
        f'stroke="{RED}" stroke-width="2.4"/>')
    f.ln(cx - r + 5, cy, cx + r - 5, cy, RED, 2.6)
    f.ln(cx, cy - r + 5, cx, cy + r - 5, RED, 2.6)


def header(f, kicker, headline, sub):
    txt(f, 70, 62, kicker, 17, BLUE)
    txt(f, 70, 116, headline, 32, INK)
    txt(f, 70, 148, sub, 18, SUB)
    rule(f, 70, 1490, 172, RULE, 1.6)


def save(f, name):
    out = os.path.join(_REPO, 'assets', 'progress_20261019')
    f.save(name, out=out)
    slides = os.path.join(_REPO, 'slides', 'gm_assets')
    os.makedirs(slides, exist_ok=True)
    for ext in ('svg', 'png', 'pdf'):
        shutil.copyfile(os.path.join(out, f'{name}.{ext}'),
                        os.path.join(slides, f'{name}.{ext}'))
    with open(os.path.join(out, name + '.svg')) as fh:
        svg = fh.read()
    cairosvg.svg2png(bytestring=svg.encode(),
                     write_to=f'/tmp/{name}_preview.png',
                     output_width=1350)
    print('saved', name)


# ---------------------------------------------------------------------------
# 1. Pretraining: forecast beats static copy
# ---------------------------------------------------------------------------
def draw_pretrain():
    H = 900
    f = Fig(W=W, H=H, font='DejaVu Sans')
    add_markers(f)
    header(
        f,
        '01 · PRETRAINING',
        'Forecast beats static-copy by 55.7%',
        'static-copy gate PASS · forecast 0.1746 vs copy 0.3941 · 40 batches',
    )

    # --- compact mechanism strip (left)
    y1, h1 = 250, 72
    box(f, 70, y1, 210, h1, GREEN)
    txt(f, 175, y1 + 45, 'h_{t−1}, z_{t−1}', 20, INK, anchor='middle')
    arrow(f, [(280, y1 + 36), (325, y1 + 36)], GREEN)
    box(f, 325, y1, 150, h1, GREEN)
    txt(f, 400, y1 + 45, 'transition', 20, INK, anchor='middle')
    arrow(f, [(475, y1 + 36), (520, y1 + 36)], GREEN)
    box(f, 520, y1, 180, h1, GREEN)
    txt(f, 610, y1 + 45, 'h_t (GRU)', 20, INK, anchor='middle')

    # forecast branch
    dot(f, 175, y1 + h1, 5, GREEN)
    arrow(f, [(175, y1 + h1), (175, 380)], GREEN)
    box(f, 70, 380, 210, 68, GREEN)
    txt(f, 175, 423, 'forecast head', 20, INK, anchor='middle')
    arrow(f, [(280, 414), (325, 414)], GREEN)
    box(f, 325, 380, 190, 68, RED)
    txt(f, 420, 423, 'radar occ_t', 20, RED, anchor='middle')

    # no x_t tag
    box(f, 70, 476, 145, 42, RED, RED_BG, rx=5, sw=1.6)
    txt(f, 142, 504, 'no x_t', 17, RED, anchor='middle')

    # posterior / current path
    y2, h2 = 600, 72
    box(f, 70, y2, 150, h2, RED)
    txt(f, 145, y2 + 45, 'x_t', 21, INK, anchor='middle')
    arrow(f, [(220, y2 + 36), (255, y2 + 36)], RED)
    box(f, 255, y2, 120, h2, RED)
    txt(f, 315, y2 + 45, 'enc', 20, INK, anchor='middle')
    arrow(f, [(375, y2 + 36), (410, y2 + 36)], RED)
    box(f, 410, y2, 250, h2, BLUE)
    txt(f, 535, y2 + 45, 'q(z_t|h_t,e)', 20, INK, anchor='middle')
    arrow(f, [(610, y1 + h1), (610, y2)], GREEN)

    # protocol note
    txt(f, 70, 760, 'Stage A · 3 epochs · BPTT 2 · free-nats 0',
        18, SUB)
    txt(f, 70, 790, 'posterior_occ + prior_occ anchors',
        17, SUB)

    # --- evidence panel (right)
    x0 = 780
    txt(f, x0, 220, 'Static-copy gate · ep2', 21, INK)
    # bars
    bar_x, max_w = 960, 360
    # static copy
    txt(f, x0, 302, 'static-copy', 19, SUB)
    f.rr(bar_x, 278, max_w * (0.39408 / 0.42), 36, '#CBD4DF', '#CBD4DF',
         rx=2, sw=0)
    txt(f, bar_x + max_w * (0.39408 / 0.42) + 14, 304, '0.3941', 24, INK)
    # forecast
    txt(f, x0, 374, 'forecast', 19, SUB)
    f.rr(bar_x, 350, max_w * (0.17459 / 0.42), 36, GREEN, GREEN,
         rx=2, sw=0)
    txt(f, bar_x + max_w * (0.17459 / 0.42) + 14, 376, '0.1746', 24, GREEN)
    txt(f, 1250, 375, '−55.7%', 29, GREEN)

    # val metrics
    txt(f, x0, 520, 'Stage A v4 · ep3 val', 19, SUB)
    metrics = [
        (x0, 590, '0.936', 'posterior occ IoU'),
        (1140, 590, '0.872', 'velocity R²'),
        (x0, 700, '0.959', 'latent parity R²'),
        (1140, 700, '0.483', 'forecast occ IoU'),
    ]
    for x, y, val, lab in metrics:
        txt(f, x, y, val, 36, INK)
        txt(f, x, y + 32, lab, 17, SUB)
    f.ln(1110, 535, 1110, 720, RULE, 1.2)

    save(f, 'fig_mech_pretrain_20261222')


# ---------------------------------------------------------------------------
# 2. Aux supervision: three grounded targets, balanced gradient budget
# ---------------------------------------------------------------------------
def draw_aux():
    H = 880
    f = Fig(W=W, H=H, font='DejaVu Sans')
    add_markers(f)
    header(
        f,
        '02 · AUXILIARY SUPERVISION',
        'Three grounded targets, one balanced gradient budget',
        'forecast / posterior_occ / prior_occ · weights are PathB / PathC',
    )

    # left rows
    rows = [
        (200, GREEN, '② Forecast occ.',
         'pre-align h_{t−1}  →  radar occ_t',
         'BCE fg×5 · 2.0 / 1.8', 'no x_t', RED, None),
        (338, BLUE, '③ Posterior_occ',
         '[h_t, z_t]  →  4ch radar',
         'masked L1 · 1.0 / 0.9', None, None,
         'occ .7 · vel 1.8 · z 2.6 · rcs 1.5'),
        (476, BLUE, '④ Prior_occ',
         '[h_t, μ_p]  →  4ch radar',
         'masked L1 · 0.5 · PathC', None, None,
         'direct prior signal'),
    ]
    for y, acc, title, target, weight, tag, tagc, extra in rows:
        box(f, 70, y, 810, 118, RULE, '#FFFFFF', rx=6, sw=1.6)
        f.rr(70, y, 7, 118, acc, acc, rx=0, sw=0)
        txt(f, 104, y + 42, title, 22, INK)
        txt(f, 856, y + 42, weight, 18, acc, anchor='end')
        txt(f, 104, y + 78, target, 19, SUB, bold=False)
        if tag:
            txt(f, 856, y + 78, tag, 17, tagc, anchor='end')
        if extra:
            txt(f, 104, y + 103, extra, 16, acc)

    # right chart
    x0 = 950
    txt(f, x0, 220, 'Gradient shares vs L_forecast', 20, INK)
    txt(f, x0, 247, 'Stage A v4 ep3 · per-channel', 16, SUB)

    bars = [
        (292, 'post occ', .124, BLUE),
        (334, 'post vel', .198, BLUE),
        (376, 'post z', .137, BLUE),
        (418, 'post rcs', .208, BLUE),
        (478, 'KL', .083, RED),
        (520, 'props', .234, SUB),
    ]
    bx, scale = 1085, 290
    for y, lab, val, col in bars:
        if y == 478:
            f.ln(x0, 455, 1490, 455, RULE, 1.2)
        txt(f, x0, y + 19, lab, 18, SUB)
        f.rr(bx, y, scale * (val / 0.25), 26, col, col, rx=2, sw=0)
        txt(f, bx + scale * (val / 0.25) + 12, y + 21, f'{val:.3f}',
            19, INK)

    # ep3 reconstruction evidence
    rule(f, x0, 1490, 585, RULE, 1.2)
    txt(f, x0, 620, 'Stage A v4 · ep3 val', 18, SUB)
    vals = [
        (x0, 680, '0.936', 'post occ IoU'),
        (1220, 680, '0.966', 'post occ F1'),
        (x0, 770, '0.872', 'velocity R²'),
        (1220, 770, '0.964 ms', 'velocity MAE'),
    ]
    for x, y, val, lab in vals:
        txt(f, x, y, val, 32, INK)
        txt(f, x, y + 29, lab, 16, SUB)

    save(f, 'fig_mech_aux_20261222')


# ---------------------------------------------------------------------------
# 3. New readout: causal, zero-init, training-active
# ---------------------------------------------------------------------------
def draw_readout():
    H = 900
    f = Fig(W=W, H=H, font='DejaVu Sans')
    add_markers(f)
    header(
        f,
        '03 · NEW READOUT',
        'History residual: causal, zero-init, training-active',
        'no x_t / encoder / posterior · aligned prior evidence enters SGCB',
    )

    # row A: history residual chain
    y, h = 210, 60
    box(f, 70, y, 200, h, GREEN)
    txt(f, 170, y + 38, 'h_{t−1}, z_{t−1}', 19, INK, anchor='middle')
    arrow(f, [(270, y + 30), (300, y + 30)], GREEN)
    box(f, 300, y, 140, h, GREEN)
    txt(f, 370, y + 38, 'transition', 18, INK, anchor='middle')
    arrow(f, [(440, y + 30), (470, y + 30)], GREEN)
    box(f, 470, y, 120, h, GREEN)
    txt(f, 530, y + 38, 'prior_mu', 18, INK, anchor='middle')
    arrow(f, [(590, y + 30), (620, y + 30)], BLUE)
    box(f, 620, y, 150, h, BLUE)
    txt(f, 695, y + 38, 'out_proj', 18, INK, anchor='middle')
    arrow(f, [(770, y + 30), (800, y + 30)], BLUE)
    box(f, 800, y, 110, h, BLUE)
    txt(f, 855, y + 38, 'RMS', 18, INK, anchor='middle')
    arrow(f, [(910, y + 30), (940, y + 30)], BLUE)
    box(f, 940, y, 170, h, BLUE)
    txt(f, 1025, y + 38, 'tanh gate (0)', 18, INK, anchor='middle')
    arrow(f, [(1110, y + 30), (1140, y + 30)], BLUE)
    box(f, 1140, y, 190, h, RED)
    txt(f, 1235, y + 38, '⊕ BEV readout', 18, RED, anchor='middle')
    txt(f, 1220, y - 10, 'r_hist', 17, BLUE, anchor='middle')
    arrow(f, [(1330, y + 30), (1360, y + 30)], RED)
    box(f, 1360, y, 130, h, RED)
    txt(f, 1425, y + 38, '3D head', 18, INK, anchor='middle')

    # row B: aligned prior evidence -> SGCB
    y2, h2 = 330, 60
    box(f, 70, y2, 220, h2, GREEN)
    txt(f, 180, y2 + 38, 'μ_p, logσ_p', 19, INK, anchor='middle')
    arrow(f, [(290, y2 + 30), (345, y2 + 30)], BLUE)
    box(f, 345, y2, 300, h2, BLUE)
    txt(f, 495, y2 + 38, 'channel RMS + reliability', 18, INK,
        anchor='middle')
    arrow(f, [(645, y2 + 30), (705, y2 + 30)], BLUE)
    box(f, 705, y2, 220, h2, BLUE)
    txt(f, 815, y2 + 38, 'prior evidence', 18, INK, anchor='middle')
    arrow(f, [(925, y2 + 30), (985, y2 + 30)], BLUE)
    box(f, 985, y2, 300, h2, RED)
    txt(f, 1135, y2 + 24, 'SGCB refiner (DKP)', 18, INK, anchor='middle')
    txt(f, 1135, y2 + 47, '9 kpts → Δ bbox_pred', 15.5, SUB,
        anchor='middle', bold=False)
    arrow(f, [(1285, y2 + 30), (1345, y2 + 30)], RED)
    box(f, 1345, y2, 145, h2, RED)
    txt(f, 1417, y2 + 38, 'final boxes', 17, INK, anchor='middle')

    rule(f, 70, 1490, 430, RULE, 1.4)

    # evidence panel: three columns
    # 1) causal invariance
    x1 = 70
    txt(f, x1, 475, 'CAUSAL INVARIANCE', 16, GREEN)
    txt(f, x1, 558, '0.0', 68, INK)
    txt(f, x1, 600, 'feat-swap max |Δ|', 20, INK)
    txt(f, x1, 632, 'gate open · residual norm 1.485', 16, SUB)
    f.ln(525, 455, 525, 700, RULE, 1.2)

    # 2) gate opens
    x2 = 565
    txt(f, x2, 475, 'GATE OPENS', 16, BLUE)
    txt(f, x2, 510, 'gate param norm', 19, INK)
    vals = [('.051', .051), ('.150', .150), ('.269', .269), ('.423', .423)]
    base_y = 690
    max_h = 145
    bw = 50
    for i, (s, v) in enumerate(vals):
        x = 610 + i * 84
        bh = max_h * (v / 0.45)
        f.rr(x, base_y - bh, bw, bh, BLUE, BLUE, rx=2, sw=0)
        txt(f, x + bw / 2, base_y - bh - 10, s, 17, INK, anchor='middle')
    f.ln(590, base_y + 2, 930, base_y + 2, SUB, 1.6)
    txt(f, x2, 722, '50 optimizer steps', 16, SUB)
    f.ln(1005, 455, 1005, 700, RULE, 1.2)

    # 3) gradient to history path
    x3 = 1040
    txt(f, x3, 475, 'DETECTION REACHES HISTORY', 16, RED)
    txt(f, x3, 510, 'L_det_box gradients', 19, INK)
    bars = [
        (552, 'prior_mu', .112),
        (600, 'transition', .453),
        (648, 'gate', .762),
    ]
    bx, scale = 1180, 210
    for y, lab, val in bars:
        txt(f, x3, y + 20, lab, 18, SUB)
        f.rr(bx, y, scale * (val / 0.8), 28, GREEN, GREEN, rx=2, sw=0)
        txt(f, bx + scale * (val / 0.8) + 12, y + 21,
            f'{val:.3f}', 19, INK)

    save(f, 'fig_mech_readout_20261222')


# ---------------------------------------------------------------------------
# 4. KL / prior rescue: before -> fix -> after
# ---------------------------------------------------------------------------
def draw_kl_prior():
    H = 900
    f = Fig(W=W, H=H, font='DejaVu Sans')
    add_markers(f)
    header(
        f,
        '04 · KL / PRIOR RESCUE',
        'Free-nats clamped 99.9% of KL — removing it revived prior',
        'Stage A v4 ep3 · before → fix → after',
    )

    # fix timeline
    steps = [
        (70, '1', 'free_nats = 0', ['remove per-element clamp']),
        (400, '2', 'split KL', ['L_dyn = KL(sg(q)‖p)', 'L_rep = KL(q‖sg(p))']),
        (720, '3', 'aux balance',
         ['forecast 2.0 · post_occ 2.0', 'occ .7 · vel 1.8 · z 2.6 · rcs 1.5']),
        (1080, '4', 'prior_occ 0.5',
         ['[h_t, μ_p] → 4ch radar', 'v5d logσ share 5.9% → 79.9%']),
    ]
    for x, num, title, lines in steps:
        txt(f, x, 225, num, 20, BLUE)
        txt(f, x + 32, 225, title, 21, INK)
        for j, line in enumerate(lines):
            txt(f, x, 256 + j * 25, line, 16.5, SUB)
    f.ln(70, 314, 1490, 314, RULE, 1.4)

    # left: before
    txt(f, 70, 365, 'BEFORE · free-nats clamp', 19, RED)
    txt(f, 70, 468, '99.9%', 68, RED)
    txt(f, 360, 468, 'KL clamped', 24, INK)
    f.rr(70, 500, 560, 26, TRACK, TRACK, rx=2, sw=0)
    f.rr(70, 500, 560 * 0.999, 26, RED, RED, rx=2, sw=0)
    txt(f, 70, 580, 'prior gradient share', 18, SUB)
    rows = [
        (620, 'prior_mu', .008, '0.8%'),
        (685, 'prior_logσ', .0002, '0.02%'),
    ]
    for y, lab, frac, val in rows:
        txt(f, 70, y + 21, lab, 19, INK)
        f.rr(260, y, 280, 26, TRACK, TRACK, rx=2, sw=0)
        f.rr(260, y, max(2, 280 * frac), 26, RED, RED, rx=2, sw=0)
        txt(f, 560, y + 23, val, 25, RED, anchor='end')
    f.ln(700, 350, 700, 820, RULE, 1.2)

    # right: after
    txt(f, 745, 365, 'AFTER · split KL + prior_occ', 19, GREEN)
    metrics = [
        (745, 468, '0', 'clamp ratio'),
        (935, 468, '0', 'dead_fraction'),
        (1120, 468, '.898', 'corr(μ_q, μ_p)'),
        (1335, 462, '.922 / .892', 'prior / post std'),
    ]
    for x, y, val, lab in metrics:
        fs = 34 if x == 1335 else 46
        txt(f, x, y, val, fs, GREEN if x < 1170 else INK)
        txt(f, x, y + 31, lab, 17, SUB)
    f.ln(745, 535, 1490, 535, RULE, 1.2)

    # rollout chart
    txt(f, 745, 580, 'Prior-only rollout · occ IoU', 20, INK)
    # legend
    f.rr(1235, 568, 15, 15, GREEN, GREEN, rx=2, sw=0)
    txt(f, 1258, 582, 'aligned prior', 16, SUB)
    f.rr(1370, 568, 15, 15, BLUE, BLUE, rx=2, sw=0)
    txt(f, 1393, 582, 'posterior', 16, SUB)

    groups = [
        ('H1', .9348, .9333, 625),
        ('H2', .9298, .9340, 695),
        ('H3', .9302, .9333, 765),
    ]
    bx, width = 815, 300
    for name, a, p, y in groups:
        txt(f, 745, y + 17, name, 20, INK)
        f.rr(bx, y, width * a, 16, GREEN, GREEN, rx=1.5, sw=0)
        f.rr(bx, y + 19, width * p, 16, BLUE, BLUE, rx=1.5, sw=0)
        txt(f, bx + width + 18, y + 17, f'{a:.3f}', 17, GREEN)
        txt(f, bx + width + 90, y + 17, f'{p:.3f}', 17, BLUE)
    txt(f, 745, 825, 'H1–H3 aligned prior .935 / .930 / .930 vs posterior .933 / .934 / .933',
        16.5, SUB)

    save(f, 'fig_mech_kl_prior_20261222')


def main():
    draw_pretrain()
    draw_aux()
    draw_readout()
    draw_kl_prior()


if __name__ == '__main__':
    main()
