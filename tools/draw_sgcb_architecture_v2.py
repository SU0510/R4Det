#!/usr/bin/env python3
"""SGCB v1 overall architecture — visual language cloned from
tools/draw_r4det_two_architectures.py (fig_n4, Run-10 mainline).

Camera / radar backbones are condensed to input icon + one omitted box;
the focus is the post-fusion pipeline: RC-BEV Fusion -> Fused BEV ->
Motion-Aligned RSSM -> 3D head -> box_main (+) SGCB delta -> box_final.

Layout rules baked in (measured, not eyeballed):
  * every inter-node gap >= 50 px (arrowheads are ~25 px at sw=4.5)
  * all node captions share one baseline pair (588 / 614)
  * every caption is width-checked with PIL font metrics -> auto shrink
  * a geometry self-check at the end reports text/text, text/line and
    text/box-overflow problems
"""
import sys
sys.path.insert(0, '/home/lurui/workspace/R4Det/tools')
import cairosvg
from PIL import ImageFont
from draw_r4det_two_architectures import (rr, poly, ln, ar, tx, defs, cube, sheets,
                                          ORANGE_F, ORANGE_S, BLUE_F, BLUE_S,
                                          PURP_F, PURP_S, PURP_L, GRAY_F,
                                          GRAY_S, TXT, SUB)

ORG_F, ORG_S = '#FFF8F0', '#E8722C'
GREEN_S = '#4CAF50'
PURP_DK = '#6B5AA6'

W, H = 2760, 1000
P = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
     f'<rect width="{W}" height="{H}" fill="white"/>', defs()]
A = P.append

# ---------------------------------------------------------------- metrics
_FR = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
_FB = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
_fc = {}
TEXTS, BARS, BOXES = [], [], []


def _font(size, weight):
    k = (round(size, 1), weight)
    if k not in _fc:
        _fc[k] = ImageFont.truetype(_FB if weight == 'bold' else _FR, int(round(size * 8)))
    return _fc[k]


def tw(s, size, weight='bold'):
    return _font(size, weight).getlength(s) / 8.0


def mtx(x, y, s, size=22, weight='bold', fill=TXT, anchor='middle', maxw=None):
    """text with optional width cap (shrinks font until it fits maxw)."""
    if maxw:
        while size > 7 and tw(s, size, weight) > maxw:
            size -= 0.5
    w = tw(s, size, weight)
    asc, desc = 0.76 * size, 0.24 * size
    if anchor == 'middle':
        bb = (x - w / 2, y - asc, x + w / 2, y + desc)
    elif anchor == 'start':
        bb = (x, y - asc, x + w, y + desc)
    else:
        bb = (x - w, y - asc, x, y + desc)
    TEXTS.append((s, bb, size))
    A(tx(x, y, s, size, weight, fill, anchor))


def box(x0, y0, x1, y1, fill, stroke, rx=16, sw=3.5, dash=None, tag=''):
    BOXES.append((tag, (x0, y0, x1, y1)))
    A(rr(x0, y0, x1 - x0, y1 - y0, fill, stroke, rx=rx, sw=sw, dash=dash))


def bar(pts, color='#1A1A1A', sw=4.5, dashed=False, marker='arrB'):
    L = [((pts[i + 1][0] - pts[i][0]) ** 2 + (pts[i + 1][1] - pts[i][1]) ** 2) ** .5
         for i in range(len(pts) - 1)]
    BARS.append((pts, L, sw))
    A(ar(pts, color, sw, dashed, marker))


# ================================================================ title
mtx(1380, 46, 'R4Det + SGCB v1: Overall Architecture (post-fusion focus)', 30)
mtx(1380, 78, 'camera / radar backbones condensed — focus on fusion, RSSM temporal fusion, '
              'and the SGCB readout', 16, 'normal', SUB)

# =========================================================== camera row (y 250)
A(poly([(50, 292), (110, 272), (110, 202), (50, 222)], ORANGE_F, ORANGE_S, 2.6))
A(poly([(120, 228), (163, 238), (163, 272), (120, 282)], ORANGE_F, ORANGE_S, 2.6))
mtx(100, 338, 'Multi-view', 22)
mtx(100, 364, 'Images', 22)
bar([(173, 250), (228, 250)])
box(234, 196, 594, 304, ORANGE_F, ORANGE_S, tag='cam')
A(sheets(287, 250, 44, 36, 2, ORANGE_F, ORANGE_S))
mtx(330, 240, 'Camera Backbone', 19, 'bold', TXT, 'start', maxw=252)
mtx(330, 264, 'ResNet50 + FPN · DepthNet', 13.5, 'normal', SUB, 'start', maxw=252)
mtx(330, 286, 'LSS lift to BEV — omitted', 13.5, 'normal', SUB, 'start', maxw=252)
bar([(594, 250), (648, 250)])
A(cube(650, 320, 110, 72, 46, ORANGE_F, ORANGE_S))
mtx(719, 358, 'Camera Feat.', 22)
mtx(719, 384, '(in BEV)', 22)

# ============================================================ radar row (y 730)
for r in (14, 27, 40):
    A(f'<path d="M {63 + r} {700 - r} A {r} {r} 0 0 1 {63 + r} {700 + r}" '
      f'fill="none" stroke="{BLUE_S}" stroke-width="3.4"/>')
A(f'<circle cx="63" cy="700" r="6" fill="{BLUE_S}"/>')
mtx(115, 788, '4D Radar', 22)
mtx(115, 814, 'Points', 22)
bar([(173, 700), (228, 700)])
box(234, 646, 594, 754, BLUE_F, BLUE_S, tag='rad')
for i in range(3):
    for j in range(3):
        A(rr(258 + i * 21, 668 + j * 21, 16, 16, 'white', BLUE_S, rx=3, sw=2))
mtx(330, 690, 'Radar Backbone', 19, 'bold', TXT, 'start', maxw=252)
mtx(330, 714, 'PillarFeatureNet · Scatter', 13.5, 'normal', SUB, 'start', maxw=252)
mtx(330, 736, 'SECOND + FPN — omitted', 13.5, 'normal', SUB, 'start', maxw=252)
bar([(594, 700), (648, 700)])
A(cube(650, 770, 110, 72, 46, BLUE_F, BLUE_S))
mtx(719, 808, 'Radar Feat.', 22)
mtx(719, 834, '(in BEV)', 22)

# ============================================================= fusion (y 500)
bar([(788, 290), (838, 290), (838, 482), (895, 482)])
bar([(788, 730), (872, 730), (872, 518), (895, 518)])
box(900, 454, 1125, 546, GRAY_F, GRAY_S, tag='rcbev')
A(rr(933, 477, 40, 46, ORANGE_F, ORANGE_S, rx=8, sw=2.6))
A(rr(1053, 477, 40, 46, BLUE_F, BLUE_S, rx=8, sw=2.6))
mtx(1013, 510, '+', 26)
mtx(1012, 588, 'RC-BEV Fusion', 22)
mtx(1012, 614, 'concat + conv', 17, 'normal', SUB)

bar([(1125, 500), (1178, 500)])
A(cube(1225, 510, 80, 44, 34, PURP_F, PURP_S, grid=False, sw=2.6))
A(cube(1205, 524, 80, 44, 34, PURP_F, PURP_S, grid=False, sw=2.6))
A(cube(1185, 538, 80, 44, 34, PURP_F, PURP_S, grid=True, sw=2.6))
mtx(1258, 588, 'Fused BEV Feat.', 22)
mtx(1258, 614, '(t−N … t)', 19, 'normal', SUB)

bar([(1326, 500), (1398, 500)])
mtx(1362, 484, 'x_t', 14, 'normal', SUB)

# ====================================================== Motion-Aligned RSSM
box(1405, 434, 1725, 566, PURP_F, PURP_S, tag='rssm')
mtx(1565, 462, 'Motion-Aligned RSSM', 15.5)
A(poly([(1440, 492), (1580, 492), (1568, 506), (1428, 506)], '#C4B5E8', PURP_S, 2.2))
A(poly([(1440, 518), (1580, 518), (1568, 532), (1428, 532)], '#C4B5E8', PURP_S, 2.2))
A(f'<circle cx="1638" cy="512" r="16" fill="white" stroke="{PURP_S}" stroke-width="2.6"/>')
mtx(1638, 519, 'z', 19)
mtx(1565, 552, 'deform. align · Trans. GRU · gated agg.', 11.5, 'normal', SUB)
A(f'<path d="M 1480 432 C 1480 402, 1600 402, 1600 430" fill="none" '
  f'stroke="#333333" stroke-width="3" marker-end="url(#arrBlk)"/>')
mtx(1540, 394, 'h, z → next frame (BPTT)', 14, 'normal', SUB)

# ============================================================= 3D detection
bar([(1725, 500), (1778, 500)])
box(1778, 454, 2033, 546, GRAY_F, GRAY_S, tag='det')
A(poly([(1806, 528), (1866, 512), (1922, 528), (1862, 544)], '#E8E8E8', '#888888', 2))
A('''<g stroke="#B85450" stroke-width="2.4" fill="none">
<polygon points="1826,520 1848,512 1862,518 1840,526"/>
<line x1="1826" y1="520" x2="1826" y2="508"/><line x1="1848" y1="512" x2="1848" y2="500"/>
<line x1="1862" y1="518" x2="1862" y2="506"/><line x1="1840" y1="526" x2="1840" y2="514"/>
</g>''')
mtx(1905, 588, '3D Detection', 22)
mtx(1905, 614, 'Anchor3DHead (head-v2)', 17, 'normal', SUB)

bar([(2033, 500), (2083, 500)])
box(2083, 474, 2203, 526, '#FFFFFF', '#757575', rx=8, sw=2, tag='boxmain')
mtx(2143, 496, 'box_main', 14, 'bold', '#444444')
mtx(2143, 514, 'candidates', 10.5, 'normal', SUB)
bar([(2203, 500), (2253, 500)])
A(f'<circle cx="2275" cy="500" r="22" fill="white" stroke="#444444" stroke-width="2.8"/>')
mtx(2275, 510, '+', 24)
bar([(2297, 500), (2347, 500)])
box(2347, 474, 2507, 526, '#FFF3E6', ORG_S, rx=8, sw=2, tag='boxfinal')
mtx(2427, 496, 'box_final', 14, 'bold', '#7A4A12')
mtx(2427, 514, '= box_main + wa·Δa', 10.5, 'normal', '#7A4A12')
bar([(2507, 500), (2557, 500)])
A(cube(2561, 540, 62, 42, 30, '#EDEDED', '#999999', grid=True, sw=2.4))
# predicted box: iso wireframe standing on the BEV plane (top face of the cube)
A(cube(2578, 496, 34, 26, 22, 'none', '#B85450', grid=False, sw=2.8))
mtx(2600, 588, '3D Boxes', 22)

# =============================================================== SGCB panel
box(900, 668, 2660, 876, ORG_F, ORG_S, rx=14, sw=2.5, dash='8 6', tag='sgcb')
mtx(1780, 698, 'SGCB readout head (new) · per-anchor BEV-keypoint geometry readout · '
               '&lt; 100K params', 13.5, 'bold', '#B46504', 'middle', maxw=1700)


def pbox(x0, y0, x1, y1, title, sub, stroke, dash=None, ts=12, ss=9.5):
    A(rr(x0, y0, x1 - x0, y1 - y0, '#FFFFFF', stroke, rx=7, sw=1.8, dash=dash))
    cx = (x0 + x1) / 2
    mtx(cx, y0 + 22, title, ts, 'bold', stroke, 'middle', maxw=(x1 - x0) - 14)
    if sub:
        mtx(cx, y0 + 39, sub, ss, 'normal', '#444444', 'middle', maxw=(x1 - x0) - 10)


pbox(930, 716, 1280, 770, '9 BEV keypoints / anchor',
     'center + 4 corners + 4 edge mids', '#757575')
pbox(1380, 716, 1730, 770, 'bilinear pooling',
     'BEV feat. · h_aligned · z_aligned · radar_occ', ORG_S)
pbox(1830, 716, 2180, 770, 'shared MLP ×2',
     'hidden 256 · weights shared over all anchors', ORG_S)
pbox(2280, 716, 2630, 770, 'Δa · σa · wa',
     'tanh ±2m/1m/0.5rad · logvar∈[−6,4] · sigmoid(−4)', '#757575', dash='5 3')
for x0 in (1280, 1730, 2180):
    bar([(x0 + 8, 743), (x0 + 92, 743)], ORG_S, 2, marker='arrOrg')

pbox(930, 792, 1560, 832, 'identity at init: wa ≈ 0.018, Δa ≡ 0', '', GREEN_S, ts=11.5)
pbox(1640, 792, 2630, 832,
     'native head loss + Gaussian NLL (w=0.05) + gate reg (w=0.01) · '
     'ctx detached — no grad into RSSM', '', '#757575', ts=11.5)

# (3) publish path: RSSM -> SGCB card  (straight drop on the left, then right)
bar([(1440, 566), (1440, 664)], ORG_S, 2.5, dashed=True, marker='arrOrg')
mtx(1462, 612, '(3) publish (detach)', 12.5, 'normal', '#B46504', 'start')
mtx(1462, 634, 'h/z + x_t + radar_occ', 12.5, 'normal', '#B46504', 'start')

# wa·Δa: SGCB -> candidate fusion
bar([(2275, 664), (2275, 530)], '#444444', 2.2, dashed=True, marker='arrB')
mtx(2288, 600, 'wa·Δa', 12.5, 'bold', '#B46504', 'start')

# ================================================================== legend
LG = 946
A(rr(50, LG, 34, 24, ORANGE_F, ORANGE_S, rx=6, sw=2.4))
mtx(94, LG + 18, 'Camera branch', 19, 'normal', TXT, 'start')
A(rr(270, LG, 34, 24, BLUE_F, BLUE_S, rx=6, sw=2.4))
mtx(314, LG + 18, 'Radar branch', 19, 'normal', TXT, 'start')
A(rr(490, LG, 34, 24, PURP_F, PURP_S, rx=6, sw=2.4))
mtx(534, LG + 18, 'Motion-Aligned RSSM (mainline)', 19, 'normal', TXT, 'start')
A(rr(1010, LG, 34, 24, ORG_F, ORG_S, rx=6, sw=2.4))
mtx(1054, LG + 18, 'SGCB head (new · only trainable add-on)', 19, 'normal', TXT, 'start')
A(ln(1570, LG + 12, 1630, LG + 12, ORG_S, 3, dash='8 6'))
mtx(1640, LG + 18, 'publish (detach, no grad)', 19, 'normal', TXT, 'start')
mtx(2720, LG + 18, 'Run: LACA+SGCB 12e obs. · BPTT: 0 · ctx detach', 19, 'normal', SUB, 'end')

P.append('</svg>')
svg = '\n'.join(P)

# ================================================================ self-check
def inter(a, b, pad=0.5):
    return not (a[2] + pad < b[0] or b[2] + pad < a[0] or
                a[3] + pad < b[1] or b[3] + pad < a[1])


def seg_hits(p, q, bb, pad=1.5):
    x0, y0, x1, y1 = bb[0] - pad, bb[1] - pad, bb[2] + pad, bb[3] + pad
    dx, dy, t0, t1 = q[0] - p[0], q[1] - p[1], 0.0, 1.0
    for num, den in ((x0 - p[0], dx), (p[0] - x1, -dx), (y0 - p[1], dy), (p[1] - y1, -dy)):
        if abs(den) < 1e-9:
            if num > 0:
                return False
        else:
            t = num / den
            if den > 0:
                t0 = max(t0, t)
            else:
                t1 = min(t1, t)
            if t0 > t1:
                return False
    return True


bad = []
for i in range(len(TEXTS)):
    for j in range(i + 1, len(TEXTS)):
        if inter(TEXTS[i][1], TEXTS[j][1], -0.5):
            bad.append(f'TEXT/TEXT  {TEXTS[i][0]!r} <-> {TEXTS[j][0]!r}')
for s, bb, _ in TEXTS:
    for pts, L, sw in BARS:
        if any(seg_hits(pts[k], pts[k + 1], bb) for k in range(len(pts) - 1)):
            bad.append(f'TEXT/BAR   {s!r} crossed by {pts}')
    for tag, b in BOXES:
        if tag in ('sgcb',):
            continue          # texts legitimately live across the card
        inside = inter(bb, b)
        if inside:
            spill = (max(0, b[0] - bb[0]) + max(0, bb[2] - b[2]) +
                     max(0, b[1] - bb[1]) + max(0, bb[3] - b[3]))
            if spill > 0.5:
                bad.append(f'TEXT/SPILL {s!r} spills {spill:.0f}px of {tag}')
for pts, L, sw in BARS:
    total, head = sum(L), 5.5 * sw
    if total < head * 1.8:
        bad.append(f'SHORT BAR  {pts} total={total:.0f} head~{head:.0f}')
    elif min(L) < 20:
        bad.append(f'SHORT SEG  {pts} min={min(L):.0f}')

out = '/home/lurui/workspace/R4Det/assets/progress_20261019/fig23_arch_sgcb_v1_compact'
with open(out + '.svg', 'w') as f:
    f.write(svg)
cairosvg.svg2png(bytestring=svg.encode(), write_to=out + '.png',
                 output_width=W * 2, output_height=H * 2)
cairosvg.svg2png(bytestring=svg.encode(), write_to='/tmp/fig23_view.png',
                 output_width=int(W * 0.7), output_height=int(H * 0.7))
cairosvg.svg2pdf(bytestring=svg.encode(), write_to=out + '.pdf')

print(f'saved {out}.png  ({len(TEXTS)} texts, {len(BARS)} bars)')
if bad:
    print(f'--- {len(bad)} layout warnings ---')
    for b in sorted(set(bad)):
        print('  ' + b)
else:
    print('--- layout check: clean ---')
