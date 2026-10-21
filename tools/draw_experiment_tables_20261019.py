#!/usr/bin/env python3
"""Table-form comparisons: selected experiments vs the mainline.

Style follows assets/r4det_paper_table_three_way.png: dark-blue headers,
a 3D/BEV band, per-class columns, and orange delta rows.

Each figure contains:
  1. a wide per-class table for the primary caliber (window mean), and
  2. a compact Overall-3D summary (window + all-epoch peak).

The readout figure uses arm A source as its baseline, because the readout
is a frozen post-processing layer on top of arm A, not a new detector.
"""

import glob
import json
import os
import statistics
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle

for _f in ["/home/lurui/.local/share/fonts/NotoSansCJKsc-Regular.otf",
           "/home/lurui/.local/share/fonts/NotoSansCJKsc-Bold.otf"]:
    if os.path.exists(_f):
        font_manager.fontManager.addfont(_f)
plt.rcParams["font.family"] = "Noto Sans CJK SC"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["svg.fonttype"] = "none"

FONT_DELTA = 2


def fs(x):
    return x + FONT_DELTA


HDR_BG, HDR_FG = "#2f5597", "white"
BAND_BG = "#4a6fa5"
OURS_BG, ALT_BG, DELTA_BG, REF_BG = "#eef5ff", "#f7f9fc", "#fff4e6", "#f2f4f7"
MEAN_BG, MEAN_FG = "#e8f0fa", "#1f4e8c"
PEAK_BG, PEAK_FG = "#fdf1e0", "#9a5b00"
EDGE, TXT, DIM, HL, NEG = "#b8c4d6", "#1f2430", "#6b7280", "#b05a00", "#b3261e"

CLASSES = ["Car", "Pedestrian", "Cyclist", "Truck", "Overall"]
QUAL = ["strict", "loose", "loose", "strict", ""]
BAND = ["3D detection (moderate)", "BEV detection (moderate)"]

KEYS = [
    "Car_3D_moderate_strict",
    "Pedestrian_3D_moderate_loose",
    "Cyclist_3D_moderate_loose",
    "Truck_3D_moderate_strict",
    "Overall_3D_moderate",
    "Car_BEV_moderate_strict",
    "Pedestrian_BEV_moderate_loose",
    "Cyclist_BEV_moderate_loose",
    "Truck_BEV_moderate_strict",
    "Overall_BEV_moderate",
]

OUT_DIR = "/home/lurui/workspace/R4Det/assets/progress_20261019"
os.makedirs(OUT_DIR, exist_ok=True)


# ---------------------------------------------------------------- data

def load_val_rows(run_dir):
    rows = []
    for f in sorted(glob.glob(os.path.join(run_dir, "*.log.json"))):
        with open(f) as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if r.get("mode") != "val":
                    continue
                if "pts_bbox/KITTI/Overall_3D_moderate" not in r:
                    continue
                rows.append(r)
    by_epoch = {r["epoch"]: r for r in rows}
    return [by_epoch[e] for e in sorted(by_epoch)]


def vec(row):
    return [row["pts_bbox/KITTI/" + k] for k in KEYS]


def window_vec(rows, lo=12, hi=16):
    rs = [r for r in rows if lo <= r["epoch"] <= hi]
    assert rs, f"no val rows in ep{lo}-{hi}"
    return [sum(vec(r)[i] for r in rs) / len(rs) for i in range(len(KEYS))]


def peak_vec(rows):
    r = max(rows, key=lambda x: x["pts_bbox/KITTI/Overall_3D_moderate"])
    return vec(r), r["epoch"]


def mean_vec(vs):
    return [statistics.mean(v[i] for v in vs) for i in range(len(KEYS))]


BASE_RUNS = [
    f"/data/lurui/work_dirs/fgfull_N4_no2d_igdr_2x4_24e_seed{s}"
    for s in range(3)
]
BASE_ROWS = [load_val_rows(d) for d in BASE_RUNS]
BASE_WIN = [window_vec(r) for r in BASE_ROWS]
BASE_PEAK = [peak_vec(r)[0] for r in BASE_ROWS]
BASE_WIN_EP = [window_vec(r) for r in BASE_ROWS]
BASE_PEAK_EP = [peak_vec(r)[1] for r in BASE_ROWS]
BASE_WIN_MEAN = mean_vec(BASE_WIN)
BASE_PEAK_MEAN = mean_vec(BASE_PEAK)
BASE_WIN_EARLY = [window_vec(r, 8, 12) for r in BASE_ROWS]
BASE_WIN_EARLY_MEAN = mean_vec(BASE_WIN_EARLY)


def experiment_spec(name, run_dir, *, window=(12, 16), window_label=None,
                    subtitle="", notes=(), primary="window", title_name=None):
    rows = load_val_rows(run_dir)
    w = window_vec(rows, *window)
    p, pe = peak_vec(rows)
    return {
        "name": name,
        "title_name": title_name or name,
        "window": w,
        "peak": p,
        "peak_ep": pe,
        "window_label": window_label or f"ep{window[0]}–{window[1]}",
        "subtitle": subtitle,
        "notes": list(notes),
        "rows": rows,
        "primary": primary,
    }


# ---------------------------------------------------------------- drawing

COLW = [0.135] + [0.077] * 10
COLX = [0.0]
for _w in COLW:
    COLX.append(COLX[-1] + _w)

ROWH = {"band": 0.050, "class": 0.060, "qual": 0.045, "data": 0.058}


def cell(ax, x0, x1, y0, y1, text, *, bg=None, fg=TXT, bold=False, size=10.0,
         align="center", boxes=None):
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0,
                           facecolor=bg if bg else "none",
                           edgecolor=EDGE, linewidth=0.8, zorder=1))
    if not text:
        return None
    if align == "center":
        x, ha = (x0 + x1) / 2, "center"
    else:
        x, ha = x0 + 0.010, "left"
    t = ax.text(x, (y0 + y1) / 2, text, ha=ha, va="center", fontsize=fs(size),
                color=fg, fontweight="bold" if bold else "normal", zorder=3,
                linespacing=1.25)
    if boxes is not None:
        boxes.append((t, (x0, x1, y0, y1)))
    return t


def span_cell(ax, i0, i1, y0, y1, text, boxes, **kw):
    cell(ax, COLX[i0], COLX[i1], y0, y1, text, boxes=boxes, **kw)


def wide_header(ax, y_top, boxes):
    y = y_top
    h = ROWH["band"]
    cell(ax, COLX[0], COLX[1], y - h, y, "", boxes=boxes)
    span_cell(ax, 1, 6, y - h, y, BAND[0], boxes, bg=BAND_BG, fg=HDR_FG, bold=True, size=10.0)
    span_cell(ax, 6, 11, y - h, y, BAND[1], boxes, bg=BAND_BG, fg=HDR_FG, bold=True, size=10.0)
    y -= h
    h = ROWH["class"]
    cell(ax, COLX[0], COLX[1], y - h, y, "Method", boxes=boxes,
         bg=HDR_BG, fg=HDR_FG, bold=True, size=10.0)
    for k, cls in enumerate(CLASSES):
        for off in (0, 5):
            i = 1 + off + k
            cell(ax, COLX[i], COLX[i + 1], y - h, y, cls, boxes=boxes,
                 bg=HDR_BG, fg=HDR_FG, bold=True, size=10.0)
    y -= h
    h = ROWH["qual"]
    cell(ax, COLX[0], COLX[1], y - h, y, "", boxes=boxes, bg=ALT_BG)
    for k, q in enumerate(QUAL):
        for off in (0, 5):
            i = 1 + off + k
            cell(ax, COLX[i], COLX[i + 1], y - h, y, q, boxes=boxes,
                 bg=ALT_BG, fg=DIM, size=9.0)
    y -= h
    return y


def data_row(ax, y_top, name, vals, *, bg=None, fg=TXT, bold=False,
             delta=False, size=10.0, boxes=None, label_size=9.5, h=None):
    h = ROWH["data"] if h is None else h
    y0, y1 = y_top - h, y_top
    cell(ax, COLX[0], COLX[1], y0, y1, name, boxes=boxes, bg=bg, fg=fg,
         bold=bold, size=label_size, align="left")
    for i, v in enumerate(vals):
        text = (f"{v:+.2f}" if abs(v) >= 0.005 else "0.00") if delta else f"{v:.2f}"
        cell(ax, COLX[i + 1], COLX[i + 2], y0, y1, text, boxes=boxes, bg=bg,
             fg=fg, bold=bold, size=size)
    return y0


def summary_table(ax, x_left, y_top, headers, rows, widths, boxes):
    """Compact table. rows = [(label, [values...], delta_flags, [epochs...])]."""
    xs = [x_left]
    for w in widths:
        xs.append(xs[-1] + w)
    h = 0.055
    y = y_top
    for i, txt in enumerate(headers):
        cell(ax, xs[i], xs[i + 1], y - h, y, txt, bg=HDR_BG, fg=HDR_FG,
             bold=True, size=9.5, boxes=boxes)
    y -= h
    h = 0.060
    for label, vals, flags, epochs in rows:
        y0, y1 = y - h, y
        cell(ax, xs[0], xs[1], y0, y1, label, bg=ALT_BG, bold=True,
             size=9.5, align="left", boxes=boxes)
        for j, v in enumerate(vals):
            is_delta = flags[j]
            text = (f"{v:+.2f}" if abs(v) >= 0.005 else "0.00") if is_delta else f"{v:.2f}"
            cell(ax, xs[j + 1], xs[j + 2], y0, y1, text,
                 bg=DELTA_BG if is_delta else None,
                 fg=HL if is_delta else TXT, bold=is_delta, size=9.8,
                 boxes=boxes)
        if epochs:
            ax.text(xs[-1], y0 - 0.008, epochs, ha="right", va="top",
                    fontsize=fs(7.5), color=DIM, zorder=4)
        y -= h
    return y


def check_boxes(fig, ax, boxes, loose, tag):
    fig.canvas.draw()
    ren = fig.canvas.get_renderer()
    fb = fig.bbox
    for t, (x0, x1, y0, y1) in boxes:
        bb = t.get_window_extent(renderer=ren)
        assert bb.x0 >= -1 and bb.y0 >= -1, f"{tag}: outside canvas (lo): {t.get_text()!r}"
        assert bb.x1 <= fb.x1 + 1 and bb.y1 <= fb.y1 + 1, f"{tag}: outside canvas (hi): {t.get_text()!r}"
        inv = ax.transData.inverted()
        cx0 = inv.transform((bb.x0, 0))[0]
        cx1 = inv.transform((bb.x1, 0))[0]
        assert cx0 >= x0 - 0.004, f"{tag}: text left of cell: {t.get_text()!r}"
        assert cx1 <= x1 + 0.004, f"{tag}: text right of cell: {t.get_text()!r}"
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a = boxes[i][0].get_window_extent(renderer=ren)
            b = boxes[j][0].get_window_extent(renderer=ren)
            if a.overlaps(b):
                ov = min(a.x1, b.x1) - max(a.x0, b.x0)
                assert ov <= 1.0, (f"{tag}: overlap {boxes[i][0].get_text()!r} / "
                                   f"{boxes[j][0].get_text()!r}")
    for n in loose:
        nb = n.get_window_extent(renderer=ren)
        assert nb.x0 >= -1 and nb.y0 >= -1, f"{tag}: caption outside (lo): {n.get_text()[:24]!r}"
        assert nb.x1 <= fb.x1 + 1 and nb.y1 <= fb.y1 + 1, f"{tag}: caption outside (hi): {n.get_text()[:24]!r}"
    for i in range(len(loose)):
        for j in range(i + 1, len(loose)):
            a = loose[i].get_window_extent(renderer=ren)
            b = loose[j].get_window_extent(renderer=ren)
            assert not a.overlaps(b), f"{tag}: caption overlap: {loose[i].get_text()[:24]!r}"
    for t, _ in boxes:
        bb = t.get_window_extent(renderer=ren)
        for n in loose:
            assert not bb.overlaps(n.get_window_extent(renderer=ren)), \
                f"{tag}: caption overlaps cell: {n.get_text()[:24]!r}"


def assert_vectors(tag, *vs):
    for v in vs:
        assert abs(sum(v[0:4]) / 4 - v[4]) <= 0.0051, (tag, "3D", sum(v[0:4]) / 4, v[4])
        assert abs(sum(v[5:9]) / 4 - v[9]) <= 0.0051, (tag, "BEV", sum(v[5:9]) / 4, v[9])


def delta_vec(a, b):
    out = [round(round(y, 2) - round(x, 2), 2) for x, y in zip(a, b)]
    for x, y, d in zip(a, b, out):
        # each displayed value is rounded by up to 0.005, so a delta read off
        # the displayed values can differ from the exact difference by 0.01.
        assert abs((y - x) - d) <= 0.0101, ("delta", x, y, d)
    return out


def render_training(spec, fname, title, subtitle, *, early=False,
                    notes=(), summary_note="", compact=False):
    warnings.filterwarnings("error", message=".*[Gg]lyph.*")
    fig = plt.figure(figsize=(15.6, 9.4), dpi=200)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0.025, 0.03, 0.95, 0.90])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    boxes = []
    loose = []
    loose.append(fig.text(0.025, 0.982, title, ha="left", va="top",
                          fontsize=fs(13.0), fontweight="bold", color=TXT))
    loose.append(fig.text(0.025, 0.950, subtitle, ha="left", va="top",
                          fontsize=fs(9.8), color=DIM))

    if early:
        base_v = BASE_WIN_EARLY[0]
        base_ref = BASE_WIN_EARLY_MEAN
        base_ep_text = "ep8–12"
        ref_text = "三 seed ep8–12 均值"
    else:
        base_v = BASE_WIN[0]
        base_ref = BASE_WIN_MEAN
        base_ep_text = "ep12–16"
        ref_text = "三 seed ep12–16 均值"

    exp_v = spec["window"]
    d0 = delta_vec(base_v, exp_v)
    dref = delta_vec(base_ref, exp_v)
    peak_d = delta_vec(BASE_PEAK[0], spec["peak"])
    assert_vectors(fname, base_v, exp_v, base_ref, BASE_PEAK[0], spec["peak"])

    if compact:
        # Single five-row table: baseline, window mean, mean delta,
        # peak, peak delta. Rows 2/3 and 4/5 share one tint each.
        row_h = 0.074
        loose.append(ax.text(0.0, 0.912, "表 1　窗口均值与全轮峰值",
                             ha="left", va="bottom", fontsize=fs(11.0),
                             fontweight="bold", color=TXT))
        y = wide_header(ax, 0.900, boxes)
        y = data_row(ax, y, f"基线 seed0\n（{base_ep_text} 窗口均值）", base_v,
                     h=row_h, boxes=boxes)
        y = data_row(ax, y, f"{spec['name']}\n（窗口均值）", exp_v,
                     bg=MEAN_BG, bold=True, h=row_h, boxes=boxes)
        y = data_row(ax, y, "Δ 均值 − 基线均值", d0,
                     bg=MEAN_BG, fg=MEAN_FG, bold=True, delta=True,
                     h=row_h, boxes=boxes)
        y = data_row(ax, y, f"{spec['name']}\n（全轮峰值）", spec["peak"],
                     bg=PEAK_BG, bold=True, h=row_h, boxes=boxes)
        y = data_row(ax, y, "Δ 峰值 − 基线峰值", peak_d,
                     bg=PEAK_BG, fg=PEAK_FG, bold=True, delta=True,
                     h=row_h, boxes=boxes)
    else:
        loose.append(ax.text(0.0, 0.912,
                             f"表 1　窗口均值（{spec['window_label']}）",
                             ha="left", va="bottom", fontsize=fs(11.0),
                             fontweight="bold", color=TXT))

        y = wide_header(ax, 0.900, boxes)
        y = data_row(ax, y, f"主线 seed0（{base_ep_text}）", base_v, boxes=boxes)
        y = data_row(ax, y, spec["name"], exp_v, bg=OURS_BG, bold=True, boxes=boxes)
        y = data_row(ax, y, "Δ（实验 − 主线 seed0）", d0,
                     bg=DELTA_BG, fg=HL, bold=True, delta=True, boxes=boxes)
        y = data_row(ax, y, ref_text, base_ref, bg=REF_BG, fg=DIM, boxes=boxes)
        y = data_row(ax, y, "Δ（实验 − 三 seed 均值）", dref,
                     bg=DELTA_BG, fg=HL, bold=True, delta=True, boxes=boxes)

    if not compact:
        # compact tables drop 表2: its Overall window/peak numbers are
        # already the Overall column of the five-row table above.
        sy = 0.395
        loose.append(ax.text(0.0, sy + 0.012, "表 2　Overall 3D moderate 汇总",
                             ha="left", va="bottom", fontsize=fs(11.0),
                             fontweight="bold", color=TXT))
        win_ref = base_ref[4]
        peak_ref = BASE_PEAK_MEAN[4]
        summary_rows = [
            (f"窗口 {spec['window_label']}", [base_v[4], exp_v[4], d0[4], win_ref, dref[4]],
             [False, False, True, False, True], ""),
            ("全轮峰值", [BASE_PEAK[0][4], spec["peak"][4], peak_d[4],
                        peak_ref,
                        round(round(spec["peak"][4], 2) - round(peak_ref, 2), 2)],
             [False, False, True, False, True], ""),
        ]
        summary_table(
            ax, 0.0, sy,
            ["口径", "主线 seed0", "实验", "Δ vs seed0", "三 seed 参考", "Δ vs 三 seed"],
            summary_rows, [0.240, 0.130, 0.130, 0.130, 0.140, 0.135], boxes,
        )

    if compact:
        win_std = statistics.stdev([v[4] for v in (BASE_WIN_EARLY if early else BASE_WIN)])
        peak_std = statistics.stdev([v[4] for v in BASE_PEAK])
        note_y = 0.230
        note_lines = [
            "口径：Overall 3D = (Ped@0.25 + Cyc@0.25 + Car@0.5 + Truck@0.5)/4；仓库内 strict 指 IoU 0.5。"
            " 窗口为五轮均值；峰值为全轮 Overall 3D 最大的 epoch。",
            f"基线 = 主线 seed0：窗口均值 {base_v[4]:.2f}、全轮峰值 {BASE_PEAK[0][4]:.2f}。"
            f"主线三 seed：窗口 {base_ref[4]:.2f} ± {win_std:.2f}、"
            f"峰值均值 {BASE_PEAK_MEAN[4]:.2f} ± {peak_std:.2f}。"
            " 单 seed 结果不构成显著性；Δ 由显示值相减，可能有 0.01 的舍入差。",
            *notes,
        ]
    else:
        note_y = 0.175
        note_lines = [
            "口径：Overall 3D = (Ped@0.25 + Cyc@0.25 + Car@0.5 + Truck@0.5)/4；仓库内 strict 指 IoU 0.5。"
            " 窗口为五轮均值；峰值为全轮 Overall 3D 最大的 epoch。",
            f"主线三 seed：窗口 {BASE_WIN_MEAN[4]:.2f} ± {statistics.stdev([v[4] for v in BASE_WIN]):.2f}；"
            f"峰值均值 {BASE_PEAK_MEAN[4]:.2f} ± {statistics.stdev([v[4] for v in BASE_PEAK]):.2f}。"
            " 三 seed 参考行是跨 seed 均值，不是配对差值；单 seed 结果不构成显著性。"
            " Δ 由显示值相减，可能有 0.01 的舍入差。",
            *notes,
        ]
    for k, txt in enumerate(note_lines):
        loose.append(ax.text(0.0, note_y - 0.032 * k, txt, ha="left", va="top",
                             fontsize=fs(8.4), color=DIM))

    check_boxes(fig, ax, boxes, loose, fname)
    out = os.path.join(OUT_DIR, fname)
    fig.savefig(out + ".png", dpi=200)
    fig.savefig(out + ".pdf")
    fig.savefig(out + ".svg")
    plt.close(fig)
    print(f"saved {out}.png  ({len(boxes)} cells)")


def render_readout(fname):
    """Readout table, baseline = fixed arm A source (batch1, D_ep16)."""
    warnings.filterwarnings("error", message=".*[Gg]lyph.*")
    out_dir = "/data/lurui/work_dirs/tj4d_readout_replication_20261018"
    source = json.load(open(os.path.join(out_dir, "source_ap.json")))

    def read_vec(d):
        return [d["pts_bbox/KITTI/" + k] for k in KEYS]

    seeds = {}
    for seed in ("20261019", "20261020"):
        rows = {}
        for f in glob.glob(os.path.join(out_dir, f"seed{seed}_ep*_ap.json")):
            ep = int(os.path.basename(f).split("_ep")[1].split("_")[0])
            rows[ep] = read_vec(json.load(open(f)))
        seeds[seed] = rows

    src_v = read_vec(source)
    win = {}
    peak = {}
    peak_ep = {}
    for seed, rows in seeds.items():
        eps = [e for e in sorted(rows) if 12 <= e <= 16]
        win[seed] = [sum(rows[e][i] for e in eps) / len(eps) for i in range(len(KEYS))]
        pe = max(eps, key=lambda e: rows[e][4])
        peak[seed] = rows[pe]
        peak_ep[seed] = pe
    win_mean = [statistics.mean(win[s][i] for s in seeds) for i in range(len(KEYS))]
    peak_mean = [statistics.mean(peak[s][i] for s in seeds) for i in range(len(KEYS))]

    assert_vectors("readout", src_v, win["20261019"], win["20261020"], win_mean,
                   peak["20261019"], peak["20261020"], peak_mean)

    fig = plt.figure(figsize=(15.6, 9.4), dpi=200)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0.025, 0.03, 0.95, 0.90])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    boxes, loose = [], []
    loose.append(fig.text(0.025, 0.982, "互补 readout vs arm A source（TJ4D val, AP40 / %）",
                          ha="left", va="top", fontsize=fs(13.0), fontweight="bold", color=TXT))
    loose.append(fig.text(0.025, 0.950,
                          "冻结后处理：source 固定 armA dense BPTT1 seed0 D_ep16（batch1 = 42.1288）；两个新 reader seed",
                          ha="left", va="top", fontsize=fs(9.8), color=DIM))

    loose.append(ax.text(0.0, 0.912, "表 1　窗口均值 ep12–16",
                         ha="left", va="bottom", fontsize=fs(11.0),
                         fontweight="bold", color=TXT))
    y = wide_header(ax, 0.900, boxes)
    y = data_row(ax, y, "arm A source（D_ep16）", src_v, boxes=boxes)
    y = data_row(ax, y, "readout seed 20261019", win["20261019"], bg=OURS_BG, boxes=boxes)
    y = data_row(ax, y, "readout seed 20261020", win["20261020"], bg=OURS_BG, boxes=boxes)
    y = data_row(ax, y, "两 seed 平均", win_mean, bg=OURS_BG, bold=True, boxes=boxes)
    dm = delta_vec(src_v, win_mean)
    y = data_row(ax, y, "Δ（平均 − source）", dm, bg=DELTA_BG, fg=HL,
                 bold=True, delta=True, boxes=boxes)

    sy = 0.395
    loose.append(ax.text(0.0, sy + 0.012, "表 2　Overall 3D moderate 汇总",
                         ha="left", va="bottom", fontsize=fs(11.0),
                         fontweight="bold", color=TXT))
    peak_deltas = [round(round(peak_mean[4], 2) - round(src_v[4], 2), 2)]
    summary_rows = [
        ("窗口 ep12–16", [src_v[4], win["20261019"][4], win["20261020"][4],
                         win_mean[4], dm[4]], [False, False, False, False, True], ""),
        ("全轮峰值", [src_v[4], peak["20261019"][4], peak["20261020"][4],
                    peak_mean[4], peak_deltas[0]], [False, False, False, False, True],
         f"@R_ep{peak_ep['20261019']} / @R_ep{peak_ep['20261020']}"),
    ]
    summary_table(
        ax, 0.0, sy,
        ["口径", "source", "seed 20261019", "seed 20261020", "两 seed 平均", "Δ 平均 − source"],
        summary_rows, [0.200, 0.140, 0.160, 0.160, 0.140, 0.165], boxes,
    )

    notes = [
        "readout 只改 Car/Truck 的路由分数：Car 用图像几何 + 原 score；Truck 用原框 + sqrt(source score × 预测原框 3D-IoU)；Ped/Cyc 完全不变。",
        "同一 source、同一已查看 val；这是冻结后处理，不是新检测器，也不是独立 source/未见数据确认。两个新 reader seed 的窗口 Δ 分别为 +1.11 / +1.17；稳定性门通过，原 +2 效果门未通过。",
        "source 42.1288 是 D_ep16 batch1；历史上 batch4 的 42.1124 不作为本表基线。峰值取各 reader seed 自己的最佳 R_ep（不是 source 训练 epoch）。",
        "参考：主线 seed0 的 ep12–16 窗口为 39.28；readout 的 +1.14 是对 arm A source 的增量，不是对主线的增量。",
    ]
    for k, txt in enumerate(notes):
        loose.append(ax.text(0.0, 0.175 - 0.032 * k, txt, ha="left", va="top",
                             fontsize=fs(8.4), color=DIM))

    check_boxes(fig, ax, boxes, loose, fname)
    out = os.path.join(OUT_DIR, fname)
    fig.savefig(out + ".png", dpi=200)
    fig.savefig(out + ".pdf")
    fig.savefig(out + ".svg")
    plt.close(fig)
    print(f"saved {out}.png  ({len(boxes)} cells)")


# ---------------------------------------------------------------- specs

def main(argv=()):
    args = list(argv)
    specs = [
        (experiment_spec(
            "GP-MSF + BPTT0",
            "/data/lurui/work_dirs/gpmsf_formal24e_dense_bptt0_seed0",
            subtitle="同 seed0；唯一变量：temporal_fusion 加入 GP-MSF（BPTT0，不做时序反传）",
            notes=[
                "BPTT0 相对同 seed 主线窗口 +1.33、峰值 +1.44；相对三 seed 均值窗口 +0.17，仍在 seed 噪声内。"
                "增益集中在 Car 3D strict，Ped 反向抵消。",
            ],
        ), "fig10_table_gpmsf_bptt0_vs_main"),
        (experiment_spec(
            "GP-MSF + BPTT1 arm A",
            "/data/lurui/work_dirs/gpmsf_formal24e_armA_dense_bptt1_seed0",
            subtitle="同 seed0；唯一变量：GP-MSF + BPTT1 arm A",
            notes=[
                "arm A 相对同 seed 主线窗口 +1.95、峰值 +1.72；但相对三 seed 均值只有 +0.79，仍小于 Overall seed range 4.44。"
                "窗口四类均非负，Car/Ped 是主要来源。",
            ],
        ), "fig11_table_gpmsf_armA_vs_main"),
        (experiment_spec(
            "MCI-v2",
            "/data/lurui/work_dirs/fgfull_N4_no2d_igdr_mci_v2_2x4_24e_seed0",
            subtitle="同 seed0；唯一变量：MCI-v2；峰值 @ep7，窗口 ep12–16 已回落",
            notes=[
                "MCI-v2 的全轮峰值 42.94 @ep7 高于主线，但 ep12–16 窗口只有 39.38（−1.06 vs 三 seed 均值）；"
                "Ped 窗口 23.10，是回落主因。峰值表只作诊断，不能当成熟结果。",
            ],
        ), "fig12_table_mci_v2_vs_main"),
        (experiment_spec(
            "BalancedPredictive v1",
            "/data/lurui/work_dirs/balanced_pred_12e_screen_seed0",
            window=(8, 12), window_label="ep8–12（12e 单卡，最后五轮）",
            subtitle="12e 单卡筛查；BN/有效 batch 与三卡主线不同，不能直接排名",
            notes=[
                "为对齐训练阶段，主线也取 ep8–12；但单卡 12e 与三卡 24e 的 BN/有效 batch 不同，Δ 只作方向参考。"
                "峰值与机制探针 best 同在 ep8；窗口 42.08，Ped 仍是弱项。",
            ],
        ), "fig13_table_balanced_v1_vs_main"),
        (experiment_spec(
            "MCI-Pred",
            "/data/lurui/work_dirs/mci_pred_24e_seed0",
            title_name="MCI-Pred（BalancedPredictive v2 + MCI）",
            subtitle="24e seed0；MCI-v2 + 下一帧预测头（pred_weight=3.0）+ KL 恒满 + LR warmup；相对 MCI-v2 为组合臂",
            notes=[
                "相对主线 seed0：窗口 +1.19、峰值 +1.70；相对 MCI-v2：窗口 +1.09"
                "（Ped loose +5.51、Car strict −2.53），峰值 −0.86（MCI-v2 42.94 @ep7）。",
                "峰值 @ep15 为奇数 epoch、无落盘权重，只作诊断；本 run 是结构 + KL 相位 + LR warmup 的组合臂，"
                "且 G2 机制探针未执行 ⇒ 机制结论 UNRESOLVED，不能写 PASS。",
            ],
        ), "fig21_table_mci_pred_vs_main"),
    ]
    for spec, fname in specs:
        if args and fname not in args:
            continue
        # balanced v1 uses early window; others use ep12-16
        early = spec["window_label"].startswith("ep8")
        compact = fname.startswith(("fig11_", "fig13_", "fig21_"))
        title = f"{spec['title_name']} vs 主线（TJ4D val, AP40 / %）"
        render_training(spec, fname, title, spec["subtitle"],
                        early=early, notes=spec["notes"], compact=compact)
    if not args:
        render_readout("fig14_table_readout_vs_armA")
    print("done")


if __name__ == "__main__":
    main(sys.argv[1:])
