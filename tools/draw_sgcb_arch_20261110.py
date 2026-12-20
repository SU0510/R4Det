#!/usr/bin/env python3
"""SGCB v1 architecture figure in the exact visual language of
tools/draw_rssm_variants_adapted_20261020.py (fig18b BalancedPredictive v1).

Reuses Fig / temporal_base / custom_loss_card verbatim; only the called-out
module changes (SGCB readout head instead of the next-frame predictor).
"""
import sys

sys.path.insert(0, '/home/lurui/workspace/R4Det/tools')
import draw_rssm_variants_adapted_20261020 as ref  # noqa: E402


def sgcb_legend(f, y=806, mode='sgcb'):
    """legend() clone with SGCB items and BPTT: 0 steps."""
    f.rr(60, y, 34, 22, ref.GREEN_F, ref.GREEN_S, rx=6, sw=2.2)
    f.tx(104, y + 16, 'h_t — deterministic GRU state', 14, 'normal', ref.TXT, anchor='start')
    for i in range(3):
        for j in range(2):
            c = '#333333' if (i + j) % 2 == 0 else '#FFFFFF'
            f.A(f'<rect x="{426 + i * 11}" y="{y + j * 11}" width="11" height="11" '
                f'fill="{c}" stroke="#555555" stroke-width="1.2"/>')
    f.tx(472, y + 16, 'z_t — stochastic latent', 14, 'normal', ref.TXT, anchor='start')
    f.tx2(712, y + 18, [('(2) ', ref.ORG_S),
                        (' z_t write-back: proj(z_t)+feat (mainline)', ref.TXT)],
          13, anchor='start')
    f.rr(1060, y, 34, 22, ref.ORG_F, ref.ORG_S, rx=6, sw=2.2)
    f.tx2(1104, y + 16, [('(3)(4) ', ref.ORG_S),
                         (' SGCB head + losses — only new trainable module (identity at init)', ref.TXT)],
          13, anchor='start')
    f.A(f'<polygon points="60,{y+46} 120,{y+46} 108,{y+68} 72,{y+68}" '
        f'fill="{ref.ENC_F}" stroke="{ref.ENC_S}" stroke-width="2.2"/>')
    f.tx(140, y + 62, 'enc = BEV feature encoder', 14, 'normal', ref.TXT, anchor='start')
    f.A(f'<polygon points="426,{y+46} 486,{y+46} 474,{y+68} 438,{y+68}" '
        f'fill="{ref.DEC_F}" stroke="{ref.DEC_S}" stroke-width="2.2"/>')
    f.tx(506, y + 62, 'dec = reconstruction decoder', 14, 'normal', ref.TXT, anchor='start')
    f.tx(800, y + 62, 'inputs x_t are fused BEV features (radar–camera), not raw images',
          14, 'normal', ref.SUB, anchor='start')
    f.tx(1740, y + 62, 'BPTT: 0 steps', 12, 'normal', ref.SUB, anchor='end')


def sgcb_v1():
    f = ref.Fig()
    # temporal_base calls the module-global legend(); patch it for this figure.
    ref.legend = sgcb_legend
    ref.temporal_base(
        f,
        'SGCB v1: State-Grounded Candidate Geometry Readout',
        'same three-frame motion-aligned RSSM as the mainline; only the candidate-level readout head changes',
        show_action=True, draw_loss=False, legend_mode='sgcb',
        output_note='(2) z_t write-back into the BEV stream',
    )

    # ---- SGCB head card in the same right-hand slot as the predictor card ----
    f.rr(1390, 356, 380, 176, '#FCFCFC', ref.ORG_S, rx=14, sw=2.5, dash='8 6')
    f.tx(1580, 380, 'SGCB readout head · < 100K params · new', 12.5, 'bold', ref.ORG_S)

    def pbox(x, y, w, h, title, sub, fill, stroke, dash=None, ts=9.4, ss=7.6):
        f.rr(x, y, w, h, fill, stroke, rx=7, sw=1.6, dash=dash)
        f.tx(x + w / 2, y + 15, title, ts, 'bold', stroke)
        if sub:
            f.tx(x + w / 2, y + 28, sub, ss, 'normal', '#444444')

    pbox(1402, 392, 86, 40, '9 kpts', '9 pts / anchor', '#FFFFFF', '#757575')
    pbox(1496, 392, 96, 40, 'bilinear pool', 'BEV·h·z + occ', '#FFF3E6', ref.ORG_S, ss=7.2)
    pbox(1600, 392, 96, 40, 'MLP ×2', 'hidden 256', '#FFF3E6', ref.ORG_S)
    pbox(1704, 392, 54, 40, 'Δa σa wa', '', '#FFFFFF', '#757575', dash='5 3', ts=8.6)
    for x0, x1 in ((1488, 1494), (1596, 1602), (1698, 1704)):
        f.ar([(x0, 412), (x1, 412)], ref.ORG_S, 1.8, marker='arrOrg')

    pbox(1402, 444, 150, 34, 'box_main', 'Anchor3DHead (BEV stream)', '#FFFFFF', '#757575', ss=7.2)
    pbox(1562, 444, 120, 34, 'box_final', '= box_main + wa·Δa', '#FFF3E6', ref.ORG_S, ss=7.2)
    f.ar([(1552, 461), (1560, 461)], '#757575', 1.8, marker='arrGray')
    f.ar([(1732, 432), (1732, 438), (1626, 438), (1626, 442)],
         ref.ORG_S, 1.6, marker='arrOrg')
    f.tx(1580, 500, 'identity at init · ctx detach (no grad into RSSM) · + radar_occ 4th source',
         8.4, 'normal', ref.SUB)

    # ---- source taps on the last RSSM panel (same pattern as the 'g' chip) ----
    f.rr(1246, 190, 46, 34, '#FFF3E6', ref.ORG_S, rx=6, sw=1.6)
    f.tx(1269, 212, 'ctx', 11, 'bold', ref.ORG_S)
    f.tx(1269, 184, '(3)', 9, 'bold', ref.ORG_S)
    f.ar([(1232, 208), (1244, 206)], ref.ORG_S, 1.8, marker='arrOrg')
    f.ar([(1216, 313), (1244, 226)], ref.ORG_S, 1.6, dashed=True, marker='arrOrg')

    # ---- stream box sub-label: mainline detection path + fusion ----
    f.rr(1408, 306, 330, 30, '#FFF3E6', '#FFF3E6', rx=4, sw=0)
    f.tx(1570, 320, '→ Anchor3DHead → box_main', 12.5, 'normal', ref.SUB)
    f.tx(1570, 337, 'box_final = box_main + wa·Δa (SGCB)', 11.5, 'bold', ref.ORG_S)
    f.ar([(1440, 346), (1440, 354)], '#999999', 1.6, marker='arrGray')

    # ---- losses card (same slot/typography as the other variants) ----
    f.rr(1402, 528, 26, 16, '#FFFFFF', ref.PURP, rx=4, sw=1.2)
    f.tx(1415, 540, '4', 9, 'bold', ref.PURP)
    ref.custom_loss_card(
        f, 'SGCB losses · grads: SGCB only',
        [('L_head', 'refined boxes → native cls / reg loss', ref.GREEN_S),
         ('L_nll', 'Gaussian NLL w=0.05 · logvar clamp[−6,4]', ref.PURP),
         ('L_gate', 'bounded sparse gate · w=0.01', ref.ORG_S),
         ('total', 'L_det + L_recon + L_head + L_nll + L_gate', '#3D7CC9')],
        'detach_ctx=True · w 0.05/0.01 · 12e screen → 18e bufpred',
        y=544, h=244, y0=584, gap=29, desc_size=10.6,
    )
    f.save('fig22_arch_sgcb_v1')


if __name__ == '__main__':
    sgcb_v1()
