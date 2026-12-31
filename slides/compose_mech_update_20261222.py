#!/usr/bin/env python3
"""Compose 5-slide mechanism-update deck for the 2026-12-22 group meeting.

Uses python-pptx (run with /tmp/pptxenv/bin/python) and emits:
  slides/rssm_mechanism_update_20261222.pptx
  slides/mech_preview_20261222/slide_01.html ... slide_05.html
"""
import os
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

ROOT = Path('/home/lurui/workspace/R4Det')
OUT_PPTX = ROOT / 'slides' / 'rssm_mechanism_update_20261222.pptx'
PREVIEW_DIR = ROOT / 'slides' / 'mech_preview_20261222'

W, H = 13.333, 7.5
PX = 96
FONT = 'Noto Sans CJK SC'
FONT_LATIN = 'DejaVu Sans'

# soft RGB palette sampled from the figure
INK = '2E3440'
MUTED = '5A6675'
BORDER = 'D8DEE6'
PANEL = 'F6F7F9'
R, R_F, R_D = 'D98E93', 'FBEEEF', '9E4F55'
G, G_F, G_D = '6AAE8B', 'ECF6F1', '3E7A5E'
B, B_F, B_D = '6C9BD9', 'EDF3FC', '3F6AA6'
WHITE = 'FFFFFF'
SOFT_BLUE = 'F4F7FC'
SOFT_HEAD = 'F1F4F8'


def rgb(h):
    return RGBColor.from_string(h.lstrip('#'))


def set_run_font(run, size, color, bold=False, italic=False, latin=FONT_LATIN, ea=FONT):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = rgb(color)
    run.font.name = latin
    rPr = run._r.get_or_add_rPr()
    for tag in ('a:ea', 'a:cs'):
        el = rPr.find(qn(tag))
        if el is None:
            el = rPr.makeelement(qn(tag), {})
            rPr.append(el)
        el.set('typeface', ea)


def set_cell_border(cell, color=BORDER, w_pt=0.75):
    tcPr = cell._tc.get_or_add_tcPr()
    for tag in ('a:lnL', 'a:lnR', 'a:lnT', 'a:lnB'):
        old = tcPr.find(qn(tag))
        if old is not None:
            tcPr.remove(old)
        ln = tcPr.makeelement(qn(tag), {'w': str(int(w_pt * 12700)), 'cap': 'flat'})
        fill = ln.makeelement(qn('a:solidFill'), {})
        clr = fill.makeelement(qn('a:srgbClr'), {'val': color})
        fill.append(clr)
        ln.append(fill)
        tcPr.append(ln)


class Deck:
    def __init__(self):
        self.prs = Presentation()
        self.prs.slide_width = Inches(W)
        self.prs.slide_height = Inches(H)
        self.pages = []

    def slide(self, page, notes=''):
        return Page(self, page, notes)

    def save(self):
        OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
        self.prs.save(OUT_PPTX)
        PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
        for page in self.pages:
            page.write_html(PREVIEW_DIR / f'slide_{page.page:02d}.html')
        print('saved', OUT_PPTX)


class Page:
    def __init__(self, deck, page, notes=''):
        self.deck = deck
        self.page = page
        self.slide = deck.prs.slides.add_slide(deck.prs.slide_layouts[6])
        self.html = []
        self.page = page
        if notes:
            self.slide.notes_slide.notes_text_frame.text = notes
        deck.pages.append(self)

    # ---------------- drawing helpers ----------------
    def rect(self, x, y, w, h, fill=None, line=None, line_w=1.0, rounded=False,
             radius=0.10):
        shape_type = (MSO_SHAPE.ROUNDED_RECTANGLE if rounded
                      else MSO_SHAPE.RECTANGLE)
        shp = self.slide.shapes.add_shape(shape_type, Inches(x), Inches(y),
                                          Inches(w), Inches(h))
        if rounded:
            try:
                shp.adjustments[0] = radius
            except Exception:
                pass
        if fill is not None:
            shp.fill.solid()
            shp.fill.fore_color.rgb = rgb(fill)
        else:
            shp.fill.background()
        if line is not None:
            shp.line.color.rgb = rgb(line)
            shp.line.width = Pt(line_w)
        else:
            shp.line.fill.background()
        shp.shadow.inherit = False
        # HTML
        radius_px = (min(w, h) * PX * radius if rounded else 0)
        style = [
            f'left:{x*PX:.1f}px', f'top:{y*PX:.1f}px',
            f'width:{w*PX:.1f}px', f'height:{h*PX:.1f}px',
            f'background:#{fill}' if fill else 'background:transparent',
            f'border:{line_w}pt solid #{line}' if line else 'border:none',
        ]
        if radius_px:
            style.append(f'border-radius:{radius_px:.1f}px')
        self.html.append(f'<div style="position:absolute;box-sizing:border-box;'
                         f'{";".join(style)};"></div>')
        return shp

    def circle(self, x, y, d, fill, text=None, color='FFFFFF', size=11.5,
               bold=True, font=FONT_LATIN):
        shp = self.slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y),
                                          Inches(d), Inches(d))
        shp.fill.solid()
        shp.fill.fore_color.rgb = rgb(fill)
        shp.line.fill.background()
        shp.shadow.inherit = False
        if text is not None:
            tf = shp.text_frame
            tf.word_wrap = False
            tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
            tf.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER
            r = p.add_run()
            r.text = str(text)
            set_run_font(r, size, color, bold=bold, latin=font)
            self.html.append(
                f'<div style="position:absolute;left:{x*PX:.1f}px;top:{y*PX:.1f}px;'
                f'width:{d*PX:.1f}px;height:{d*PX:.1f}px;border-radius:50%;'
                f'background:#{fill};display:flex;align-items:center;justify-content:center;'
                f'font-family:\'DejaVu Sans\',\'Noto Sans CJK SC\',sans-serif;'
                f'font-size:{size}pt;font-weight:700;color:#{color};">{text}</div>')
        return shp

    def _norm_paras(self, content):
        """Return list of paragraphs; each paragraph is list of run dicts."""
        if isinstance(content, str):
            return [[{'text': t}] for t in content.split('\n')]
        paras = []
        for para in content:
            if isinstance(para, str):
                paras.append([{'text': para}])
            elif isinstance(para, tuple):
                # single run (text, opts)
                paras.append([{ 'text': para[0], **(para[1] if len(para) > 1 else {}) }])
            else:
                runs = []
                for run in para:
                    if isinstance(run, str):
                        runs.append({'text': run})
                    elif isinstance(run, tuple):
                        runs.append({'text': run[0], **(run[1] if len(run) > 1 else {})})
                    else:
                        runs.append(dict(run))
                paras.append(runs)
        return paras

    def text(self, x, y, w, h, content, size=13, color=INK, bold=False,
             align='left', valign='top', line_spacing=1.16, space_after=0,
             latin=FONT_LATIN, ea=FONT, italic=False):
        box = self.slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        tf = box.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        tf.vertical_anchor = {'top': MSO_ANCHOR.TOP, 'middle': MSO_ANCHOR.MIDDLE,
                              'bottom': MSO_ANCHOR.BOTTOM}[valign]
        try:
            tf.auto_size = None
        except Exception:
            pass
        paras = self._norm_paras(content)
        html_paras = []
        for i, para in enumerate(paras):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = {'left': PP_ALIGN.LEFT, 'center': PP_ALIGN.CENTER,
                           'right': PP_ALIGN.RIGHT}[align]
            p.line_spacing = line_spacing
            if space_after and i < len(paras) - 1:
                p.space_after = Pt(space_after)
            spans = []
            for run in para:
                r = p.add_run()
                r.text = run['text']
                rsize = run.get('size', size)
                rcolor = run.get('color', color)
                rbold = run.get('bold', bold)
                ritalic = run.get('italic', italic)
                rf = run.get('latin', latin)
                rea = run.get('ea', ea)
                set_run_font(r, rsize, rcolor, bold=rbold, italic=ritalic,
                             latin=rf, ea=rea)
                spans.append(f'<span style="color:#{rcolor};font-size:{rsize}pt;'
                             f'font-weight:{"700" if rbold else "400"};'
                             f'font-style:{"italic" if ritalic else "normal"};">'
                             f'{escape(run["text"])}</span>')
            html_paras.append(f'<div style="margin-bottom:{space_after if i < len(paras)-1 else 0}pt;">'
                              + ''.join(spans) + '</div>')
        va = {'top': 'flex-start', 'middle': 'center', 'bottom': 'flex-end'}[valign]
        self.html.append(
            f'<div style="position:absolute;left:{x*PX:.1f}px;top:{y*PX:.1f}px;'
            f'width:{w*PX:.1f}px;height:{h*PX:.1f}px;display:flex;flex-direction:column;'
            f'justify-content:{va};text-align:{align};line-height:{line_spacing};'
            f'white-space:pre-wrap;word-break:break-word;overflow:hidden;">'
            + ''.join(html_paras) + '</div>')
        return box

    def image(self, x, y, w, h, path):
        path = Path(path)
        self.slide.shapes.add_picture(str(path), Inches(x), Inches(y),
                                      Inches(w), Inches(h))
        self.html.append(f'<img src="{path.resolve().as_uri()}" style="position:absolute;'
                         f'left:{x*PX:.1f}px;top:{y*PX:.1f}px;width:{w*PX:.1f}px;'
                         f'height:{h*PX:.1f}px;">')

    def table(self, x, y, col_w, row_h, rows, font_size=11.5,
              header=True, first_col_bold=False):
        n_r, n_c = len(rows), len(rows[0])
        width = sum(col_w)
        height = sum(row_h)
        gfx = self.slide.shapes.add_table(n_r, n_c, Inches(x), Inches(y),
                                          Inches(width), Inches(height))
        tbl = gfx.table
        tbl.first_row = False
        tbl.horz_banding = False
        for j, cw in enumerate(col_w):
            tbl.columns[j].width = Inches(cw)
        for i, rh in enumerate(row_h):
            tbl.rows[i].height = Inches(rh)
        html_rows = []
        for i, row in enumerate(rows):
            tds = []
            for j, raw in enumerate(row):
                cell = raw if isinstance(raw, dict) else {'text': str(raw)}
                text = cell.get('text', '')
                bold = cell.get('bold', (header and i == 0) or (first_col_bold and j == 0))
                color = cell.get('color', INK)
                fill = cell.get('fill', SOFT_HEAD if (header and i == 0) else WHITE)
                align = cell.get('align', 'left' if j == 0 else 'center')
                c = tbl.cell(i, j)
                c.margin_left = c.margin_right = Inches(0.07)
                c.margin_top = c.margin_bottom = Inches(0.03)
                c.vertical_anchor = MSO_ANCHOR.MIDDLE
                c.fill.solid()
                c.fill.fore_color.rgb = rgb(fill)
                set_cell_border(c)
                tf = c.text_frame
                tf.word_wrap = True
                lines = str(text).split('\n')
                for k, ln in enumerate(lines):
                    p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
                    p.alignment = {'left': PP_ALIGN.LEFT, 'center': PP_ALIGN.CENTER,
                                   'right': PP_ALIGN.RIGHT}[align]
                    p.line_spacing = 1.05
                    r = p.add_run()
                    r.text = ln
                    set_run_font(r, cell.get('size', font_size), color, bold=bold)
                tds.append(
                    f'<td style="height:{row_h[i]*PX:.1f}px;width:{col_w[j]*PX:.1f}px;'
                    f'background:#{fill};color:#{color};font-size:{cell.get("size", font_size)}pt;'
                    f'font-weight:{"700" if bold else "400"};text-align:{align};'
                    f'padding:3px 7px;vertical-align:middle;border:0.75pt solid #{BORDER};'
                    f'white-space:pre-wrap;word-break:break-word;">{escape(str(text))}</td>')
            html_rows.append(f'<tr>{"".join(tds)}</tr>')
        self.html.append(
            f'<table style="position:absolute;left:{x*PX:.1f}px;top:{y*PX:.1f}px;'
            f'width:{width*PX:.1f}px;table-layout:fixed;border-collapse:collapse;">'
            + ''.join(html_rows) + '</table>')

    def write_html(self, path):
        font_reg = Path('/home/lurui/.local/share/fonts/NotoSansCJKsc-Regular.otf')
        font_bold = Path('/home/lurui/.local/share/fonts/NotoSansCJKsc-Bold.otf')
        css = f"""
@page {{ size: 1280px 720px; margin: 0; }}
@font-face {{ font-family: 'DeckCJK'; src: url('{font_reg.as_uri()}'); font-weight: 400; }}
@font-face {{ font-family: 'DeckCJK'; src: url('{font_bold.as_uri()}'); font-weight: 700; }}
* {{ box-sizing: border-box; }}
html, body {{ margin:0; padding:0; width:1280px; height:720px; overflow:hidden;
  background:#FFFFFF; font-family:'DejaVu Sans','DeckCJK','Noto Sans CJK SC',sans-serif; }}
"""
        html = ('<!doctype html><html><head><meta charset="utf-8">'
                f'<style>{css}</style></head><body>'
                '<div style="position:relative;width:1280px;height:720px;background:#FFFFFF;">'
                + ''.join(self.html) + '</div></body></html>')
        Path(path).write_text(html, encoding='utf-8')


def escape(s):
    import html
    return html.escape(str(s))


def header(page, title, subtitle=None, title_size=25, page_no=True):
    page.text(0.6, 0.33, 11.6, 0.55, title, size=title_size, color=INK,
              bold=True, line_spacing=1.05)
    if subtitle:
        page.text(0.6, 0.95, 11.9, 0.34, subtitle, size=13.0, color=MUTED,
                  line_spacing=1.05)
    if page_no:
        page.text(12.05, 0.37, 0.68, 0.28, f'{page.page} / 5', size=10.0,
                  color=MUTED, align='right')


def footer(page, data_note=None):
    txt = 'R4Det · RSSM 机制研究进展 · 2026-12-22'
    if data_note:
        txt += '　·　' + data_note
    page.text(0.6, 7.16, 11.4, 0.20, txt, size=9.2, color=MUTED)


def banner(page, text, fill=B_F, line=B, color=B_D, y=6.05, h=0.70, size=16):
    page.rect(0.6, y, 12.13, h, fill=fill, line=line, line_w=1.0,
              rounded=True, radius=0.12)
    page.text(0.82, y + 0.06, 11.7, h - 0.12, text, size=size, color=color,
              bold=True, align='center', valign='middle')


def card(page, x, y, w, h, title, body, fill, line, title_color, num=None,
         num_fill=None, title_size=14.5, body_size=11.8, body_extra=None):
    page.rect(x, y, w, h, fill=fill, line=line, line_w=1.0, rounded=True, radius=0.10)
    if num is not None:
        page.circle(x + 0.22, y + 0.22, 0.36, num_fill or line, str(num), size=11.5)
        tx = x + 0.70
    else:
        tx = x + 0.25
    page.text(tx, y + 0.17, w - (tx - x) - 0.18, 0.32, title, size=title_size,
              color=title_color, bold=True)
    if body:
        page.text(x + 0.25, y + 0.60, w - 0.45, h - 0.68, body, size=body_size,
                  color=INK, line_spacing=1.14)
    if body_extra:
        body_extra()


def build():
    deck = Deck()

    # ================= SLIDE 1 =================
    s = deck.slide(1, notes=(
        "口播：上次的 47.52 是 GPU4 单卡 12e 快验的 ep9 单点；同配置 GPU5 复跑 "
        "Best 45.94 / Peak-3 45.75，没有复现。那次 LACA+SGCB 同开，ep9 靠 Cyc 60.65 "
        "单点拉起、类别保护门亮红，旧 eval 代际也不同、ep9 权重已删，所以机制归因不成立。"
        "这页先把旧 47.5 降级为历史单点，统一对照换成 trunk Peak-3 45.9742±2.0。"
        "如果被问：47.5 怎么来的？答：单卡 12e 快验、单 seed、单点 Best，不是稳定收益。"))
    header(s, '旧 SGCB 47.5：单点、未复现、归因不清',
           '先把旧结果重新定位，再谈这轮补了什么机制')
    rows = [
        [{'text': 'Run'}, {'text': '协议 / 卡'}, {'text': 'Best Val@ep'}, {'text': 'Peak-3'}],
        [
            {'text': '旧 SGCB', 'bold': True},
            {'text': 'GPU4 单卡 12e 快验\nLACA + SGCB 同开'},
            {'text': '47.52@ep9', 'bold': True, 'color': R_D, 'fill': R_F},
            {'text': '46.99'},
        ],
        [
            {'text': 'SGCB 同配置复跑'},
            {'text': 'GPU5 · 同配置'},
            {'text': '45.94@ep13'},
            {'text': '45.75'},
        ],
        [
            {'text': '当前主线 trunk', 'bold': True},
            {'text': 'GPU6 · 18e · 预注册锚'},
            {'text': '46.73@ep13'},
            {'text': '45.97±2.0', 'bold': True, 'color': B_D, 'fill': B_F},
        ],
    ]
    s.table(0.6, 1.48, [1.72, 2.00, 1.28, 1.35], [0.52, 1.02, 0.96, 0.96], rows,
            font_size=12.4)
    s.text(0.6, 5.12, 6.35, 0.60,
           '旧 SGCB：GPU4 单卡 12e 快验 · 旧 eval 代际 · ep9 权重已删；47.52 为未复现单点。',
           size=10.8, color=MUTED, line_spacing=1.15)

    cards = [
        (1, '未复现', '同配置 GPU5 复跑：Best 45.94@ep13 / Peak-3 45.75；47.52 是孤峰。'),
        (2, '类别再分配', 'ep9 由 Cyc 60.65 单点拉起；类别保护门亮红（Car strict 未过）。'),
        (3, '归因不清', 'LACA + SGCB 同开；旧 eval 代际不同；ep9 权重已删。'),
    ]
    for i, (num, t, body) in enumerate(cards):
        card(s, 7.2, 1.48 + i * 1.44, 5.53, 1.27, t, body, R_F, R, R_D,
             num=num, num_fill=R, body_size=11.7)
    banner(s, '当前统一锚：trunk Peak-3 45.9742 ± 2.0　·　旧 47.5 仅作历史单点参照',
           y=6.08, h=0.68, size=15.5)
    footer(s)

    # ================= SLIDE 2 =================
    s = deck.slide(2, notes=(
        "口播：旧 recon 是当前帧重建当前帧，loss 很快退到 0.001，prior 基本没有梯度，"
        "KL 还被 free-nats 截掉 99.9%。我们把预训练换成 grounded next-frame forecast："
        "只给上一帧 h_{t-1}，预测当前帧原始雷达 BEV 占据；同时换 4 通道雷达重建和 balanced KL。"
        "static-copy gate 证明不是复制：2e +37.3%，ep2 复测 +55.7%；梯度探针显示 transition/prior 真的被训到。"))
    header(s, 'Stage A：从“重建当前帧”到“用历史预测当前雷达”',
           '把没有梯度的 prior 回路，练成真正的动力学')
    # top strip
    top_y, top_h = 1.48, 1.28
    strip = [
        (0.6, 3.45, PANEL, BORDER, INK, 'Before：copy-recon', '当前帧 → 当前帧（recon 很快退化）'),
        (4.65, 3.55, R_F, R, R_D, '病灶', 'prior 梯度 ≈ 0\nKL 99.9% 被 free-nats 截掉'),
        (8.85, 3.88, G_F, G, G_D, 'After：grounded forecast', 'h_{t-1} → 当前帧雷达占据\nbptt2 · no x_t · 4ch radar recon'),
    ]
    for (x, w, fill, line, color, head, body) in strip:
        s.rect(x, top_y, w, top_h, fill=fill, line=line, line_w=1.0, rounded=True, radius=0.10)
        s.text(x + 0.22, top_y + 0.16, w - 0.44, 0.34, head, size=14.6, color=color, bold=True)
        s.text(x + 0.22, top_y + 0.58, w - 0.44, 0.60, body, size=11.6, color=INK,
               line_spacing=1.20)
    s.text(4.15, top_y + 0.38, 0.45, 0.45, '→', size=24, color=MUTED, bold=True, align='center')
    s.text(8.35, top_y + 0.38, 0.45, 0.45, '→', size=24, color=MUTED, bold=True, align='center')

    # left block
    s.text(0.6, 3.12, 5.8, 0.36, '改了什么', size=16.5, color=INK, bold=True)
    items = [
        ('1', B, 'forecast 只看上一帧 h_{t-1}，预测当前帧雷达 BEV 占据（前景加权 BCE）'),
        ('2', G, '重建目标换成 4 通道：occ / Doppler 速度 / 高度 / RCS'),
        ('3', R, 'KL 去 free-nats，改 balanced β（PathC：0.225 / 0.0225）'),
    ]
    for i, (num, col, txt) in enumerate(items):
        y = 3.62 + i * 0.72
        s.circle(0.64, y + 0.03, 0.33, col, num, size=10.5)
        s.text(1.12, y, 5.35, 0.60, txt, size=12.3, color=INK, line_spacing=1.18)
    s.text(0.64, 5.62, 5.9, 0.30, 'bptt2 梯度回传两帧；forecast head 只吃 prior 状态',
           size=10.8, color=MUTED)

    # right evidence
    s.rect(6.95, 3.12, 2.95, 2.42, fill=B_F, line=B, line_w=1.0, rounded=True, radius=0.10)
    s.text(7.18, 3.30, 2.55, 0.78, '+55.7%', size=34, color=B_D, bold=True, align='left')
    s.text(7.18, 4.10, 2.50, 0.32, 'static-copy gate（ep2）', size=13.2, color=INK, bold=True)
    s.text(7.18, 4.48, 2.50, 0.58, '比静态复制好 55.7%\n2e 时 +37.3%', size=11.0,
           color=MUTED, line_spacing=1.25)

    s.rect(10.15, 3.12, 2.58, 1.10, fill=G_F, line=G, line_w=1.0, rounded=True, radius=0.10)
    s.text(10.34, 3.25, 2.20, 0.30, 'prior 梯度上线', size=13.2, color=G_D, bold=True)
    s.text(10.34, 3.62, 2.20, 0.45, 'forecast 训到\ntransition / prior', size=10.8,
           color=INK, line_spacing=1.20)

    s.rect(10.15, 4.42, 2.58, 1.10, fill=PANEL, line=BORDER, line_w=1.0, rounded=True, radius=0.10)
    s.text(10.34, 4.55, 2.20, 0.30, 'Stage B 准入门', size=13.2, color=INK, bold=True)
    s.text(10.34, 4.92, 2.20, 0.45, '通过后才 launch Stage B', size=10.8, color=MUTED)

    banner(s, '预测的是动力学，不是复制当前帧', fill=G_F, line=G, color=G_D, y=6.08, h=0.68)
    footer(s)

    # ================= SLIDE 3 =================
    s = deck.slide(3, notes=(
        "口播：这张是 PathC v5c 的主架构。重点三根线：① state-only deformable align，"
        "offset 只从上一帧 h,z 算，当前 x_t 不参与，泄漏审计 current_feat_swap 从 0.97 降到 0.00；"
        "⑤ strict history consumer 只吃上一帧 h,z，经零初始化 gate 把残差加回 BEV，不看当前帧；"
        "④ prior_occ 用 [h_t, μ_p] 预测当前帧 4 通道雷达，只用训练作 aux loss。"
        "右边 ②③ 是辅助监督；SGCB/DKP 三臂共有。"
        "注：aligned prior evidence / prior_readout 已按你的要求从图中删掉，配置里仍保留；"
        "如果被问，说明这是 head 侧先验残差，不在图上单列。"))
    s.text(0.55, 0.20, 11.3, 0.42, '因果约定：① 无泄漏对齐 + 受控读出支路', size=21.5,
           color=INK, bold=True)
    s.text(12.05, 0.26, 0.68, 0.25, '3 / 5', size=10.0, color=MUTED, align='right')
    s.image(0.32, 0.68, 12.69, 12.69 * 820 / 1600,
            ROOT / 'assets/progress_20261019/fig24_arch_rssm_stageAB_20261222.png')
    # bottom chips on figure's white margin
    chips = [
        (0.42, 4.02, G_F, G, G_D, '① state-only align · current_feat_swap 0.97 → 0.00'),
        (4.61, 4.02, B_F, B, B_D, '⑤ History consumer · 0-init gate → BEV residual'),
        (8.80, 4.02, B_F, B, B_D, '④ Prior_occ · [h_t, μ_p] → 4ch radar'),
    ]
    for x, w, fill, line, col, txt in chips:
        s.rect(x, 6.74, w, 0.38, fill=fill, line=line, line_w=0.8, rounded=True, radius=0.18)
        s.text(x + 0.08, 6.77, w - 0.16, 0.32, txt, size=9.6, color=col, bold=True,
               align='center', valign='middle')

    # ================= SLIDE 4 =================
    s = deck.slide(4, notes=(
        "口播：三条臂不是一起开，而是开关组合：PathB 当前观测对照，所有 history/prior 消费关掉；"
        "B1 只开无泄漏 aligned-prior 读出；PathC 把 history consumer、prior_occ、aligned prior 全开。"
        "三臂都保留 SGCB/DKP，所以臂间差异不能算到 SGCB 上。"
        "限制：B1/PathB/PathC 在 GPU5/6/7 跨卡，PathB/C 初始值来自不同 Stage A v5b/v5c，"
        "PathB 已停 ep11，所以只作方向性证据，不是干净单变量消融。"))
    header(s, '控制臂设计：同一检测头下只改读出开关',
           'PathB 做对照，B1 测 prior 读出，PathC 测全支路')
    check = {'text': '✓', 'color': G_D, 'bold': True, 'size': 14}
    cross = {'text': '✗', 'color': '9AA3AD', 'bold': True, 'size': 13}
    rows = [
        [{'text': '实验臂'}, {'text': '① state-only'}, {'text': '⑤ history'},
         {'text': 'aligned prior'}, {'text': '④ prior_occ'}, {'text': '回答的问题'}],
        [{'text': 'B1', 'bold': True}, dict(check), dict(cross), dict(check), dict(cross),
         {'text': '只加 aligned-prior 读出，有没有用？', 'align': 'left'}],
        [{'text': 'PathB', 'bold': True}, dict(check), dict(cross), dict(cross), dict(cross),
         {'text': '无历史/先验的纯观测对照', 'align': 'left'}],
        [{'text': 'PathC', 'bold': True}, dict(check), dict(check), dict(check), dict(check),
         {'text': 'history + prior_occ + aligned prior 全开', 'align': 'left'}],
    ]
    s.table(0.6, 1.50, [1.00, 1.25, 1.32, 1.55, 1.20, 2.28],
            [0.60, 0.98, 0.98, 0.98], rows, font_size=11.6)
    s.text(0.6, 5.48, 8.6, 0.34,
           '✓ = 开启　✗ = 关闭　·　三臂均保留每帧主干、state-only 对齐、SGCB/DKP 检测头',
           size=10.8, color=MUTED)

    s.rect(9.45, 1.50, 3.28, 1.48, fill=B_F, line=B, line_w=1.0, rounded=True, radius=0.10)
    s.text(9.67, 1.64, 2.86, 0.30, '三臂共同项', size=14.2, color=B_D, bold=True)
    s.text(9.67, 2.02, 2.86, 0.85,
           '每帧主干 · state-only 对齐\nSGCB / DKP 检测头', size=11.2, color=INK,
           line_spacing=1.25)

    s.rect(9.45, 3.18, 3.28, 2.28, fill=R_F, line=R, line_w=1.0, rounded=True, radius=0.10)
    s.text(9.67, 3.32, 2.86, 0.30, '限制', size=14.2, color=R_D, bold=True)
    s.text(9.67, 3.70, 2.86, 1.95,
           '· B1 / PathB / PathC：GPU5 / 6 / 7 跨卡\n'
           '· PathB/C 初始值不同（v5b / v5c）\n'
           '· PathB 已停在 ep11\n'
           '· 方向性对照，非干净单变量消融\n'
           '· 图中未单列 prior_readout（配置保留）',
           size=10.7, color=INK, line_spacing=1.24, space_after=1.5)
    banner(s, '所有臂共享 SGCB/DKP → 臂间差异不能归功于 SGCB', y=6.08, h=0.68, size=16.0)
    footer(s)

    # ================= SLIDE 5 =================
    s = deck.slide(5, notes=(
        "口播：按论文口径 Best，B1 47.15@ep9 已比当前主线 46.73 高 0.42；"
        "PathC Best 47.03@ep9，但同轮次 ep8–10 均值 46.33 已高过旧 SGCB 同期 45.87 达 0.46。"
        "旧 SGCB 47.52/Peak-3 46.99 未复现。按预注册 Peak-3 门，成立线是 47.97，目前没到；"
        "所以只能说机制路径有正信号、PathC 还有 8 轮，不能说稳定超过 47.5。"
        "数据 12-22 10:20 CST；会前 18:30 刷新；B1 ep18 约今晚 22:15，PathC ep18 约明天 19:20。"))
    header(s, '中期结果：新路线回到 47+，但还不是稳定超过 47.5',
           '同轮次比较 + 预注册判定门；最终等 18e 结果')
    s.image(0.6, 1.45, 7.7, 7.7 * 4.35 / 8.2,
            ROOT / 'slides/gm_assets/fig_mech_pathc_curves_20261222.png')
    # right three stat cards
    def stat_card(y, big, big_color, title, sub, fill, line):
        s.rect(8.55, y, 4.18, 1.18, fill=fill, line=line, line_w=1.0, rounded=True, radius=0.10)
        s.text(8.74, y + 0.14, 1.35, 0.62, big, size=25.5, color=big_color, bold=True)
        s.text(10.08, y + 0.16, 2.48, 0.32, title, size=11.5, color=INK, bold=True)
        s.text(10.08, y + 0.53, 2.48, 0.55, sub, size=10.3, color=MUTED, line_spacing=1.18)

    stat_card(1.48, '47.15', R_D, 'B1 Best@ep9', '+0.42 vs trunk Best 46.73\nPeak-3 45.82 · ep10–15 44–45', '#FBF7F7', R)
    stat_card(2.78, '47.03', B_D, 'PathC Best@ep9', 'ep8–10 46.33 (+0.46 vs SGCB)\n前10轮 Peak-3 46.33 · 10/18 ep', B_F, B)
    stat_card(4.08, '47.52', INK, '旧 SGCB Best@ep9', 'Peak-3 46.99 · 未复现\nGPU4 单卡 12e 快验', WHITE, BORDER)

    banner(s, '能说：机制补全后 B1 / PathC 均出现 47+ 单点，PathC 同轮次超过旧 SGCB（+0.46）\n'
              '不能说：稳定超过 47.5；预注册成立线 Peak-3 ≥ 47.97 尚未达到，等 18e 收官',
           fill=SOFT_BLUE, line=B, color=INK, y=5.78, h=0.90, size=12.6)
    footer(s, '数据截至 12-22 10:20 CST（会前 18:30 刷新）· B1 ep18 ≈ 12-22 22:15 CST · PathC ep18 ≈ 12-23 19:20 CST')

    deck.save()


if __name__ == '__main__':
    build()
