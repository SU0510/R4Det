#!/usr/bin/env python3
"""State-only alignment block for PathC v5c (2026-12-22).

Mirrors the reference "Motion-Aware Alignment" block, with the current
PathC v5c changes made explicit:
  * X_t content is zeroed before concat (zeros_like(X_t)), so offset/mask
    are predicted from history state only;
  * separate align_h and align_z branches (Conv + Offset/Mask + DCN each);
  * aligned h/z are sent to the GRU transition.

Outputs:
  assets/progress_20261019/fig_align_state_only_20261222.{svg,png,pdf}
  slides/gm_assets/fig_align_state_only.{svg,png,pdf}
"""
import os
import shutil
import sys

import cairosvg

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)

from draw_rssm_variants_adapted_20261020 import Fig  # noqa: E402

W, H = 1600, 1000

TXT = '#2E3440'
INK = '#1F3555'
BLUE = '#3F6AA6'
BLUE_D = '#244B7D'
BLUE_L = '#DCE9F7'
BLUE_F = '#F7FAFE'
ROSE = '#C97C82'
ROSE_F = '#FBEEEF'
ROSE_D = '#9E4F55'
STATE_F = '#EDF1F5'
STATE_S = '#5C6B7D'


def add_markers(f):
    def mk(i, c):
        return (f'<marker id="{i}" viewBox="0 0 10 10" refX="8.5" refY="5" '
                f'markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">'
                f'<path d="M 0 0 L 10 5 L 0 10 z" fill="{c}"/></marker>')
    f.A('<defs>' + mk('arrBlue', BLUE) + mk('arrDark', '#3F4A5A') + '</defs>')


def curve(f, pts, color, sw=3.0, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ''
    f.A(f'<path d="{pts}" fill="none" stroke="{color}" stroke-width="{sw}" '
        f'stroke-linecap="round"{d} marker-end="url(#arrBlue)"/>')


def arrow(f, pts, color, sw=3.0, marker='arrBlue'):
    f.ar(pts, color, sw=sw, marker=marker)


def branch(f, x, state_label, out_label, tag):
    cw, ch = 680, 766
    f.rr(x, 164, cw, ch, BLUE_F, BLUE, rx=24, sw=3.0)

    # branch tag
    f.rr(x + 30, 184, 150, 44, BLUE_L, BLUE, rx=12, sw=2.4)
    f.tx(x + 105, 214, tag, 20.5, 'bold', INK)

    # output
    f.rr(x + 170, 238, 340, 56, '#E8F0FA', BLUE, rx=15, sw=2.8)
    f.tx(x + 340, 274, out_label, 22.0, 'bold', INK)
    arrow(f, [(x + 340, 380), (x + 340, 296)], BLUE, 3.2)

    # DCN oval
    f.A(f'<ellipse cx="{x + 340}" cy="460" rx="150" ry="80" '
        f'fill="{BLUE_L}" stroke="{BLUE}" stroke-width="3.2"/>')
    f.tx(x + 340, 472, 'DCN', 32.0, 'bold', INK)

    # conv (with a soft shadow)
    f.rr(x + 249, 594, 190, 64, '#CAD5E3', '#CAD5E3', rx=14, sw=0)
    f.rr(x + 245, 588, 190, 64, '#2F5F9E', BLUE_D, rx=14, sw=2.6)
    f.tx(x + 340, 630, 'conv', 24.0, 'bold', '#FFFFFF')

    # offset / mask curves
    curve(f, f'M {x + 304},588 Q {x + 260},562 {x + 282},540', BLUE, 3.0)
    curve(f, f'M {x + 376},588 Q {x + 420},562 {x + 398},540', BLUE, 3.0)
    f.tx(x + 228, 574, 'Offset', 18.5, 'bold', '#3F4A5A', anchor='end', italic=True)
    f.tx(x + 452, 574, 'Mask', 18.5, 'bold', '#3F4A5A', anchor='start', italic=True)

    # concat circle and arrow to conv
    f.A(f'<circle cx="{x + 340}" cy="712" r="24" fill="#FFFFFF" '
        f'stroke="{BLUE}" stroke-width="3.0"/>')
    f.tx(x + 340, 720, 'C', 21.0, 'bold', BLUE)
    arrow(f, [(x + 340, 688), (x + 340, 654)], '#3F4A5A', 2.8, marker='arrDark')

    # input boxes
    f.rr(x + 45, 795, 250, 80, STATE_F, STATE_S, rx=16, sw=3.0)
    f.tx(x + 170, 848, state_label, 26.0, 'bold', TXT)
    f.rr(x + 385, 795, 250, 80, ROSE_F, ROSE, rx=16, sw=3.0, dash='8 6')
    f.tx(x + 510, 831, 'X_t → 0', 24.0, 'bold', ROSE_D)
    f.tx(x + 510, 859, 'zeros_like(X_t)', 17.5, 'bold', ROSE_D)

    # merge bracket into concat
    f.ln(x + 170, 795, x + 170, 766, '#3F4A5A', 2.8)
    f.ln(x + 510, 795, x + 510, 766, '#3F4A5A', 2.8)
    f.ln(x + 170, 766, x + 510, 766, '#3F4A5A', 2.8)
    arrow(f, [(x + 340, 766), (x + 340, 736)], '#3F4A5A', 2.8, marker='arrDark')

    # state -> DCN skip connection (left curved arrow, as in reference)
    f.A(f'<path d="M {x + 45},832 C {x + 14},790 {x + 14},600 '
        f'{x + 186},474" fill="none" stroke="{BLUE}" stroke-width="3.2" '
        f'stroke-linecap="round" marker-end="url(#arrBlue)"/>')


def main():
    f = Fig(W=W, H=H, font='DejaVu Sans')
    add_markers(f)

    # outer card + header band
    f.rr(20, 20, 1560, 960, '#FFFFFF', BLUE, rx=28, sw=3.6)
    f.A(f'<path d="M 48,22 H 1552 Q 1578,22 1578,48 V 132 H 22 V 48 '
        f'Q 22,22 48,22 Z" fill="{BLUE_L}" stroke="{BLUE}" stroke-width="3"/>')
    f.ln(22, 132, 1578, 132, BLUE, 2.4)
    f.tx(790, 90, 'State-Only Alignment', 34.0, 'bold', INK)

    # version tag
    f.rr(1360, 46, 190, 46, '#FFFFFF', BLUE, rx=13, sw=2.4)
    f.tx(1455, 76, 'PathC v5c', 19.5, 'bold', BLUE)

    branch(f, 70, 'H_{t−1}', 'h̃_t → GRU', 'align_h')
    branch(f, 850, 'Z_{t−1}', 'z̃_t → GRU', 'align_z')

    out = os.path.join(_REPO, 'assets', 'progress_20261019')
    name = 'fig_align_state_only_20261222'
    f.save(name, out=out)

    slides = os.path.join(_REPO, 'slides', 'gm_assets')
    os.makedirs(slides, exist_ok=True)
    for ext in ('svg', 'png', 'pdf'):
        shutil.copyfile(os.path.join(out, f'{name}.{ext}'),
                        os.path.join(slides, f'fig_align_state_only.{ext}'))

    with open(os.path.join(out, name + '.svg')) as fh:
        svg = fh.read()
    cairosvg.svg2png(bytestring=svg.encode(),
                     write_to='/tmp/fig_align_state_only_preview.png',
                     output_width=1300)
    print('saved', os.path.join(out, name + '.{svg,png,pdf}'))


if __name__ == '__main__':
    main()
