#!/usr/bin/env python3
"""Architecture diagrams for the RSSM variants currently under test.

Visual language follows assets/r4det_rssm_adapted.png: rounded colored
blocks, green deterministic h, checkerboard stochastic z, blue encoder,
purple decoder, orange adapted modules.

Outputs:
  fig15_arch_overview.png      -- 6-card comparison
  fig16_arch_gpmsf.png         -- GP-MSF front-end detail
  fig17_arch_mci_v2.png        -- MCI-v2 / MCI-Pred temporal cell
  fig18_arch_balanced_pred.png -- BalancedPredictive v1/v2
  fig19_arch_readout.png       -- frozen complementary readout
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

for _f in ["/home/lurui/.local/share/fonts/NotoSansCJKsc-Regular.otf",
           "/home/lurui/.local/share/fonts/NotoSansCJKsc-Bold.otf"]:
    if os.path.exists(_f):
        font_manager.fontManager.addfont(_f)
plt.rcParams["font.family"] = "Noto Sans CJK SC"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["svg.fonttype"] = "none"

OUT = "/home/lurui/workspace/R4Det/assets/progress_20261019"
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------- palette
TXT = "#1A1A1A"
SUB = "#5F6368"
EDGE = "#B8C4D6"

IN_F = "#DCE9F7"; IN_S = "#3D7CC9"       # camera / image
RAD_F = "#E4EDF9"; RAD_S = "#5B8BC9"     # radar
FUSE_F = "#F1F3F5"; FUSE_S = "#7A7A7A"   # concat fusion
GP_F = "#D9F0EC"; GP_S = "#2A9D8F"       # GP-MSF
H_F = "#DDF2E4"; H_S = "#4CAF50"         # h state
Z_F = "#FFFFFF"; Z_S = "#333333"         # z checkerboard
PRI_F = "#EADCF6"; PRI_S = "#9B59B6"     # prior / posterior / decoder
NEW_F = "#FFE3D3"; NEW_S = "#E8722C"     # adapted / new modules
DET_F = "#FBE3E1"; DET_S = "#D64545"     # detection head
BUS_F = "#FFF2CC"; BUS_S = "#B8860B"     # Doppler / modality bus
PRED_F = "#EDE7F6"; PRED_S = "#6A4C93"   # next-frame predictor
READ_F = "#E0F2F1"; READ_S = "#00796B"   # readout


def fade(hex_color, alpha=0.45):
    """Return hex with alpha applied (matplotlib accepts 8-digit hex)."""
    h = hex_color.lstrip("#")
    return f"#{h}{int(alpha * 255):02x}"


class Canvas:
    def __init__(self, w, h, figsize, aspect=True):
        self.w, self.h = w, h
        self.fig = plt.figure(figsize=figsize, dpi=200)
        self.fig.patch.set_facecolor("white")
        self.ax = self.fig.add_axes([0.0, 0.0, 1.0, 1.0])
        self.ax.set_xlim(0, w)
        self.ax.set_ylim(0, h)
        if aspect:
            self.ax.set_aspect("equal")
        self.ax.axis("off")

    def box(self, x, y, w, h, title, sub=None, *, fc="white", ec=TXT,
            lw=1.6, tfs=10.5, sfs=8.0, bold=True, align="center",
            title_y=0.63, sub_y=0.30, zorder=3, text_color=TXT,
            dash=None, alpha=None):
        fc = fade(fc, alpha) if alpha is not None else fc
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle=f"round,pad=0,rounding_size={max(1.0, min(w, h) * 0.10):.2f}",
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder,
            linestyle=dash if dash else "solid",
        )
        self.ax.add_patch(p)
        tx = x + w / 2 if align == "center" else x + 0.9
        ha = "center" if align == "center" else "left"
        if title:
            self.ax.text(tx, y + h * title_y, title, ha=ha, va="center",
                         fontsize=tfs, fontweight="bold" if bold else "normal",
                         color=text_color, zorder=zorder + 2, linespacing=1.2)
        if sub:
            self.ax.text(tx, y + h * sub_y, sub, ha=ha, va="center",
                         fontsize=sfs, color=SUB, zorder=zorder + 2,
                         linespacing=1.2)
        return p

    def group(self, x, y, w, h, title, *, ec="#9AA4B2", fc="none", lw=1.3,
              tfs=10.0, dash=(4, 3)):
        p = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0,rounding_size=3",
            facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=(0, dash),
            zorder=1,
        )
        self.ax.add_patch(p)
        if title:
            self.ax.text(x + 1.5, y + h - 1.5, title, ha="left", va="top",
                         fontsize=tfs, fontweight="bold", color=SUB, zorder=2)
        return p

    def arrow(self, p0, p1, *, color=TXT, lw=1.6, ls="-", rad=0.0,
              head=9, zorder=5, shrinkA=1.5, shrinkB=1.5, label=None,
              lpos=None, lfs=7.5, lcolor=None):
        a = FancyArrowPatch(
            p0, p1, arrowstyle="-|>", mutation_scale=head,
            linewidth=lw, color=color, linestyle=ls,
            connectionstyle=f"arc3,rad={rad}", shrinkA=shrinkA,
            shrinkB=shrinkB, zorder=zorder,
        )
        self.ax.add_patch(a)
        if label:
            x, y = lpos if lpos else ((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2)
            self.ax.text(x, y, label, ha="center", va="center",
                         fontsize=lfs, color=lcolor or color, zorder=zorder + 1,
                         bbox=dict(facecolor="white", edgecolor="none", pad=0.5),
                         linespacing=1.1)
        return a

    def line(self, pts, *, color=TXT, lw=1.4, ls="-", zorder=4):
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        self.ax.plot(xs, ys, color=color, linewidth=lw, linestyle=ls,
                     solid_capstyle="round", zorder=zorder)

    def label(self, x, y, text, *, fs=9.5, color=TXT, ha="center", va="center",
              bold=False, zorder=6, linespacing=1.2, bg=False):
        kw = {}
        if bg:
            kw["bbox"] = dict(facecolor="white", edgecolor="none", pad=0.8)
        self.ax.text(x, y, text, ha=ha, va=va, fontsize=fs,
                     fontweight="bold" if bold else "normal", color=color,
                     zorder=zorder, linespacing=linespacing, **kw)

    def checker(self, x, y, w, h, n=6, *, ec="#444444", lw=0.6, zorder=4):
        cw, ch = w / n, h / n
        for i in range(n):
            for j in range(n):
                c = "#333333" if (i + j) % 2 == 0 else "#FFFFFF"
                self.ax.add_patch(Rectangle(
                    (x + i * cw, y + j * ch), cw, ch, facecolor=c,
                    edgecolor=ec, linewidth=lw, zorder=zorder))

    def trapezoid(self, cx, y_bottom, y_top, half_bottom, half_top, *, fc,
                  ec, label, tfs=9.0, zorder=3):
        pts = [(cx - half_bottom, y_bottom), (cx + half_bottom, y_bottom),
               (cx + half_top, y_top), (cx - half_top, y_top)]
        self.ax.add_patch(plt.Polygon(pts, closed=True, facecolor=fc,
                                      edgecolor=ec, linewidth=1.8, zorder=zorder))
        self.ax.text(cx, (y_bottom + y_top) / 2, label, ha="center",
                     va="center", fontsize=tfs, fontweight="bold",
                     color="white", zorder=zorder + 1)

    def title(self, text, sub=None):
        self.ax.text(self.w / 2, self.h - 2.0, text, ha="center", va="top",
                     fontsize=17, fontweight="bold", color=TXT)
        if sub:
            self.ax.text(self.w / 2, self.h - 6.8, sub, ha="center", va="top",
                         fontsize=10.0, color=SUB)

    def save(self, name):
        for ext in ("png", "pdf", "svg"):
            self.fig.savefig(os.path.join(OUT, f"{name}.{ext}"),
                             dpi=220 if ext == "png" else None,
                             facecolor="white", bbox_inches=None)
        plt.close(self.fig)
        print("saved", os.path.join(OUT, name + ".png"))


# ================================================================ MCI-v2

def mci_detail():
    c = Canvas(216, 110, (19.4, 9.88), aspect=True)
    c.title("MCI-v2：测量条件化 + 可靠性门控的时序单元",
            "相对 MAI 的加法改动：C1 Doppler 偏移 · C2 模态观测 · C3 动态 GRU · 两个可靠性门控；全部零初始化（identity start）")

    # ---------------- modality bus ----------------
    c.group(4, 78, 112, 20, "Modality bus（只读；默认 detach）",
            ec=BUS_S, fc="#FFFDF2")
    c.box(6, 80, 44, 13, "velocity_bev · 7ch",
          "motion_encoder → e_mot 32\n→ d = σ(dyn_conv)  (C3)",
          fc=BUS_F, ec=BUS_S, tfs=8.0, sfs=6.7, title_y=0.76, sub_y=0.30)
    c.box(54, 80, 58, 13, "camera_bev · 256ch",
          "camera_encoder → e_cam 64\n→ c_cam, c_mot = σ(1×1)",
          fc=BUS_F, ec=BUS_S, tfs=8.0, sfs=6.7, title_y=0.76, sub_y=0.30)

    # ---------------- temporal cell ----------------
    c.group(4, 32, 192, 40, "", ec=H_S, lw=1.3, fc="#F8FCF9")
    c.label(6, 69.6, "MCI-v2 temporal cell（逐帧；h / z 跨帧）",
            fs=8.5, ha="left", bold=True, color=SUB)

    # x_t and previous state
    c.box(6, 52, 9, 8, "x_t", fc=GP_F, ec=GP_S, tfs=8.5)
    c.box(19, 60, 10, 6, "h_{t-1}", fc=H_F, ec=H_S, tfs=6.8)
    c.checker(19, 49, 7, 7, n=5)
    c.label(22.5, 47.0, "z_{t-1}", fs=6.2, color=Z_S)

    # C1 align
    c.box(33, 50, 22, 18, "C1 Deformable align",
          "offset ← off([x_t, state])\n+ motion_offset(e_mot)",
          fc=NEW_F, ec=NEW_S, tfs=7.0, sfs=6.0, title_y=0.79, sub_y=0.32)

    # C3 GRU
    c.box(59, 54, 16, 10, "ConvGRU",
          "C3 u' = u + tanh(β)·d·u(1−u)",
          fc=H_F, ec=H_S, tfs=7.2, sfs=5.8, title_y=0.74, sub_y=0.28)

    # prior
    c.box(79, 56, 12, 8, "prior", "p(z_t | h_t)",
          fc=PRI_F, ec=PRI_S, tfs=6.8, sfs=5.8, title_y=0.70, sub_y=0.28)

    # C2 observation
    c.box(95, 40, 24, 15, "Observation",
          "e_t = encoder(x_t)\nC2 e_obs = e_t + obs_proj([\n"
          "  c_cam·e_cam, c_mot·e_mot])",
          fc=NEW_F, ec=NEW_S, tfs=7.2, sfs=5.8,
          title_y=0.82, sub_y=0.36)

    # innovation posterior (MAI)
    c.box(121, 44, 26, 15, "Innovation posterior",
          "ê_t = obs_prior(h_t)\nν = e_obs − sg(ê_t)\n"
          "μ_q = μ_p + Δμ([h_t, ν])",
          fc=PRI_F, ec=PRI_S, tfs=6.8, sfs=5.8,
          title_y=0.82, sub_y=0.36)

    # gate input node
    c.box(119, 63.5, 22, 5.5, "gate_in = [c_cam, c_mot, |ν|]",
          fc="#FFFFFF", ec=NEW_S, tfs=5.6, title_y=0.50)

    # correct gate
    c.box(150, 46, 20, 13, "Correct gate",
          "g_c = 1 + tanh(conv(gate_in))\n"
          "z_t = z_sel + dev_c·(z_sel − μ_p)",
          fc=NEW_F, ec=NEW_S, tfs=6.8, sfs=5.6,
          title_y=0.80, sub_y=0.33)

    # readout
    c.box(174, 40, 20, 12, "Readout",
          "output = x_t + res + dev_r·res\nres = output_proj(z_t)",
          fc=READ_F, ec=READ_S, tfs=6.8, sfs=5.4,
          title_y=0.80, sub_y=0.32)

    # head
    c.box(198, 44, 14, 10, "Anchor3D", "head", fc=DET_F, ec=DET_S,
          tfs=6.8, sfs=5.8, title_y=0.66, sub_y=0.28)
    c.box(198, 32, 14, 8, "3D boxes", fc=DET_F, ec=DET_S, tfs=6.6)

    # ---------------- arrows: bus -> cell ----------------
    c.arrow((30, 80), (39, 68), color=BUS_S, lw=1.3)
    c.label(31, 74.5, "e_mot", fs=6.0, color=BUS_S, bg=True)
    c.line([(44, 80), (44, 71.5), (62, 71.5), (62, 64)],
           color=BUS_S, lw=1.3)
    c.arrow((62, 66), (62, 64), color=BUS_S, lw=1.3)
    c.label(50, 75.0, "d (C3)", fs=6.0, color=BUS_S, bg=True)
    c.line([(93, 80), (93, 48), (95, 48)], color=BUS_S, lw=1.3)
    c.arrow((94, 48), (95, 48), color=BUS_S, lw=1.3)
    c.label(88, 73.0, "e_cam", fs=6.0, color=BUS_S, bg=True)
    c.line([(110, 80), (113, 80), (113, 73), (130, 73), (130, 69)],
           color=BUS_S, lw=1.3)
    c.arrow((130, 71), (130, 69), color=BUS_S, lw=1.3)
    c.label(121, 74.2, "c_cam, c_mot", fs=6.0, color=BUS_S, bg=True)

    # ---------------- arrows: state / alignment / GRU ----------------
    c.arrow((15, 58.5), (33, 58.5), color=GP_S, lw=1.2)
    c.arrow((29, 63), (33, 63), color=H_S, lw=1.2)
    c.arrow((26, 53), (33, 53), color=PRI_S, lw=1.2)
    c.arrow((55, 59), (59, 59), color=H_S, lw=1.3)
    c.arrow((75, 59), (79, 60), color=PRI_S, lw=1.3)
    c.arrow((91, 60), (121, 53), color=PRI_S, lw=1.3)
    c.label(110, 61.0, "μ_p", fs=6.0, color=PRI_S, bg=True)
    c.line([(71, 64), (71, 70), (145, 70), (145, 59)], color=H_S, lw=1.2)
    c.arrow((145, 61), (145, 59), color=H_S, lw=1.2)
    c.label(85, 68.7, "h_t", fs=6.0, color=H_S, bg=True)

    # observation -> posterior
    c.arrow((119, 48), (121, 48), color=NEW_S, lw=1.3)
    # posterior -> gate_in (innovation magnitude) and -> correct gate
    c.arrow((130, 59), (130, 63.5), color=NEW_S, lw=1.1)
    c.label(135.5, 61.2, "|ν|", fs=5.8, color=NEW_S, bg=True)
    c.arrow((147, 51.5), (150, 51.5), color=PRI_S, lw=1.3)
    c.label(148.5, 54.4, "z_sel", fs=5.4, color=PRI_S, bg=True)

    # gate_in -> both gates
    c.line([(141, 66.2), (160, 66.2), (160, 59)], color=NEW_S, lw=1.2)
    c.arrow((160, 61), (160, 59), color=NEW_S, lw=1.2)
    c.line([(160, 66.2), (184, 66.2), (184, 52)], color=NEW_S, lw=1.2)
    c.arrow((184, 54), (184, 52), color=NEW_S, lw=1.2)
    c.label(172, 67.5, "同一 gate_in", fs=5.8, color=NEW_S, bg=True)

    # correct gate -> readout -> head
    c.arrow((170, 50), (174, 48), color=NEW_S, lw=1.3)
    c.arrow((194, 46), (198, 48), color=READ_S, lw=1.4)
    c.arrow((205, 44), (205, 40), color=DET_S, lw=1.3)

    # x_t -> observation (bottom route), and residual tap -> readout
    c.line([(10, 52), (10, 38), (107, 38), (107, 40)], color=GP_S, lw=1.2)
    c.arrow((107, 39), (107, 40), color=GP_S, lw=1.2)
    c.label(58, 39.2, "x_t", fs=5.8, color=GP_S, bg=True)
    c.line([(6, 52), (6, 34), (184, 34), (184, 40)], color=GP_S, lw=1.2,
           ls="--")
    c.arrow((184, 36), (184, 40), color=GP_S, lw=1.2, ls="--")
    c.label(105, 35.2, "x_t residual tap", fs=5.8, color=GP_S, bg=True)

    # ---------------- bottom: MCI-Pred + losses ----------------
    c.box(4, 12, 50, 16, "Loss",
          "L_KL + L_det\n+ 0.05·L_obs_pred\n+ 3.0·L_pred（仅 MCI-Pred）",
          fc="#FCFCFC", ec="#C9D1DC", tfs=7.2, sfs=5.8,
          title_y=0.84, sub_y=0.36)
    c.box(121, 12, 72, 16, "MCI-Pred（可选，虚线新增）",
          "g(h_t, μ_p) → ê_{t+1}\n"
          "L_pred = SmoothL1(ê_{t+1}, sg(e_{t+1}))",
          fc=PRED_F, ec=PRED_S, tfs=7.2, sfs=6.0,
          title_y=0.82, sub_y=0.36, dash="--")
    c.arrow((130, 32), (130, 28), color=PRED_S, lw=1.2, ls="--")
    c.label(137, 30.0, "接 h_t, μ_p", fs=5.6, color=PRED_S, bg=True)

    c.label(4, 5.5,
            "C1/C2/C3 与 correct/readout 门控均零初始化（identity start）；"
            "innovation_mag_conv 用 Xavier 初始化，避免乘积零梯度。"
            "action_dim=0，无 ego velocity。",
            fs=6.4, ha="left", color=SUB)
    c.save("fig17_arch_mci_v2")


# ================================================================ overview

def overview():
    c = Canvas(180, 100, (18, 10), aspect=True)
    c.title("当前尝试的几种 R4Det / RSSM 架构",
            "同一检测骨架；颜色只标出相对主线的结构变化（GP-MSF / MCI / BalancedPred / MCI-Pred / readout）")

    cards = [
        # x, y, title, subtitle, fusion, temporal, footer, colors
        (3, 48, "(a) 主线", "ConcatConv + Motion-Aligned RSSM",
         ("ConcatConv", FUSE_F, FUSE_S), ("MA-RSSM", H_F, H_S),
         "基线：运动对齐 + z_t 残差读出", (H_F, H_S)),
        (62, 48, "(b) GP-MSF", "几何配对多尺度前端 + 同一 RSSM",
         ("GP-MSF", GP_F, GP_S), ("MA-RSSM", H_F, H_S),
         "P2–P4 + R0–R2；BPTT0 / arm A (BPTT1)", (GP_F, GP_S)),
        (121, 48, "(c) MCI-v2", "Doppler bus + innovation + 门控",
         ("ConcatConv", FUSE_F, FUSE_S), ("MCI-v2", NEW_F, NEW_S),
         "C1 偏移 / C2 模态观测 / C3 动态门", (NEW_F, NEW_S)),
        (3, 2, "(d) BalancedPred", "KL balancing + free-bits + 预测",
         ("ConcatConv", FUSE_F, FUSE_S), ("Balanced\nPred", PRI_F, PRI_S),
         "v1: pred 1.0 / KL ramp；v2: pred 3.0 / KL 恒定", (PRI_F, PRI_S)),
        (62, 2, "(e) MCI-Pred", "MCI-v2 + 下一帧预测",
         ("ConcatConv", FUSE_F, FUSE_S), ("MCI-Pred", PRED_F, PRED_S),
         "唯一新增：use_next_frame_predictor=True", (PRED_F, PRED_S)),
        (121, 2, "(f) 互补 readout", "冻结后处理，不改检测器",
         ("NMS", FUSE_F, FUSE_S), ("readout", READ_F, READ_S),
         "Car/Truck 路由；Ped/Cyc 不变", (READ_F, READ_S)),
    ]

    for x, y, name, sub, (f_txt, f_fc, f_ec), (t_txt, t_fc, t_ec), footer, _ in cards:
        w, h = 56, 42
        c.group(x, y, w, h, "", ec="#C9D1DC", lw=1.2)
        c.label(x + 2.0, y + h - 3.5, name, fs=11.5, ha="left", bold=True)
        c.label(x + 2.0, y + h - 7.8, sub, fs=7.6, ha="left", color=SUB)

        if name.startswith("(f)"):
            # readout: source -> NMS -> frozen reader -> final boxes
            by = y + 16
            c.box(x + 2, by, 11, 10, "arm A\npreds", None, fc=IN_F, ec=IN_S,
                  tfs=7.2, lw=1.2)
            c.box(x + 15, by, 8, 10, "NMS", None, fc=FUSE_F, ec=FUSE_S,
                  tfs=7.2, lw=1.2)
            c.box(x + 25, by, 14, 10, "frozen\nreader", None, fc=READ_F, ec=READ_S,
                  tfs=7.2, lw=1.6)
            c.box(x + 41, by, 12, 10, "final\nboxes", None, fc=DET_F, ec=DET_S,
                  tfs=7.2, lw=1.2)
            c.arrow((x + 13, by + 5), (x + 15, by + 5), color="#555555", lw=1.2)
            c.arrow((x + 23, by + 5), (x + 25, by + 5), color=READ_S, lw=1.3)
            c.arrow((x + 39, by + 5), (x + 41, by + 5), color="#555555", lw=1.2)
            c.label(x + 2, y + 12.0, "Car: image geom + score", fs=6.8, ha="left", color=SUB)
            c.label(x + 2, y + 8.3, "Truck: box + √(score·IoU)", fs=6.8, ha="left", color=SUB)
            c.label(x + 2, y + 4.6, "Ped/Cyc: unchanged", fs=6.8, ha="left", color=SUB)
            c.label(x + w / 2, y + 1.4, footer, fs=6.9, color=SUB)
            continue

        # mini pipeline: two inputs -> fusion -> temporal -> head
        iy1, iy2 = y + 22, y + 12
        c.box(x + 2, iy1, 12, 7, "Img", None, fc=IN_F, ec=IN_S, tfs=8.0, lw=1.2)
        c.box(x + 2, iy2, 12, 7, "Radar", None, fc=RAD_F, ec=RAD_S, tfs=8.0, lw=1.2)
        c.box(x + 17, y + 15, 13, 12, f_txt, None, fc=f_fc, ec=f_ec,
              tfs=8.2, lw=1.5)
        c.box(x + 33, y + 15, 12, 12, t_txt, None, fc=t_fc, ec=t_ec,
              tfs=7.8, lw=1.8)
        c.box(x + 48, y + 17, 6, 8, "Head", None, fc=DET_F, ec=DET_S,
              tfs=7.2, lw=1.2)

        c.arrow((x + 14, iy1 + 3.5), (x + 17, y + 21), color=IN_S, lw=1.1)
        c.arrow((x + 14, iy2 + 3.5), (x + 17, y + 21), color=RAD_S, lw=1.1)
        c.arrow((x + 30, y + 21), (x + 33, y + 21), color="#555555", lw=1.4)
        c.arrow((x + 45, y + 21), (x + 48, y + 21), color="#555555", lw=1.4)

        # special annotations per card
        if name.startswith("(b)"):
            c.label(x + 39, y + 10.5, "native\nP2–P4 / R0–R2", fs=6.8, color=GP_S)
            c.label(x + 39, y + 5.0, "BPTT0 / arm A", fs=6.6, color=NEW_S)
        elif name.startswith("(c)"):
            c.label(x + 39, y + 10.5, "Doppler\nbus", fs=6.8, color=BUS_S)
            c.label(x + 39, y + 5.0, "innovation\n+ g_c / g_r", fs=6.6, color=NEW_S)
        elif name.startswith("(d)"):
            c.label(x + 39, y + 10.5, "KL balance\nfree-bits", fs=6.8, color=PRI_S)
            c.label(x + 39, y + 5.0, "next-frame\npredictor", fs=6.6, color=PRI_S)
        elif name.startswith("(e)"):
            c.label(x + 39, y + 10.5, "MCI-v2\n+\npredictor", fs=6.6, color=PRED_S)

        c.label(x + w / 2, y + 2.4, footer, fs=6.9, color=SUB)

    # shared notes
    c.label(3, 0.6,
            "实线：前向；虚线/浅色：结构变化或可选路径。所有变体共享 ResNet-50+FPN / SECOND+FPN / LSS / Anchor3D head。",
            fs=7.4, ha="left", color=SUB)
    c.save("fig15_arch_overview")


# ================================================================ GP-MSF

def gpmsf_detail():
    c = Canvas(200, 110, (17.2, 9.46), aspect=True)
    c.title("GP-MSF：在共享米制地址上重取原生多尺度证据",
            "前端单变量：仅把 ConcatConvFusion 换成 GeometryPairedMultiScaleFusion；RSSM / head / 数据与日程不变")

    # ---- front-end ----
    c.box(4, 88, 18, 9, "多视角图像", None, fc=IN_F, ec=IN_S, tfs=9.5)
    c.box(25, 88, 32, 9, "ResNet-50 + FPN", "P2 / P3 / P4", fc=IN_F, ec=IN_S,
          tfs=9.5, sfs=7.5)
    c.box(60, 88, 20, 9, "Depth + LSS", None, fc=IN_F, ec=IN_S, tfs=9.5)
    c.box(83, 88, 22, 9, "Camera BEV", "256 × 248 × 216", fc=IN_F, ec=IN_S,
          tfs=9.0, sfs=7.2)

    c.box(4, 74, 18, 9, "4D Radar", "points", fc=RAD_F, ec=RAD_S, tfs=9.5, sfs=7.5)
    c.box(25, 74, 32, 9, "SECOND + FPN", "R0 / R1 / R2", fc=RAD_F, ec=RAD_S,
          tfs=9.5, sfs=7.5)
    c.box(83, 74, 22, 9, "Radar BEV", "384 × 248 × 216", fc=RAD_F, ec=RAD_S,
          tfs=9.0, sfs=7.2)

    for p0, p1, col in [
        ((22, 92.5), (25, 92.5), IN_S), ((57, 92.5), (60, 92.5), IN_S),
        ((80, 92.5), (83, 92.5), IN_S),
        ((22, 78.5), (25, 78.5), RAD_S), ((57, 78.5), (83, 78.5), RAD_S),
    ]:
        c.arrow(p0, p1, color=col, lw=1.3)

    # ---- one dashed native-evidence bracket ----
    c.line([(57, 78.5), (58.8, 78.5)], color=GP_S, lw=1.2, ls="--")
    c.line([(57, 88), (58.8, 88), (58.8, 58), (108, 58)],
           color=GP_S, lw=1.2, ls="--")
    c.arrow((108, 58), (112, 62), color=GP_S, lw=1.2, ls="--")
    c.label(82, 60.5, "native P2–P4 / R0–R2  +  depth / calib / radar xyz",
            fs=6.7, color=GP_S, bg=True)

    # ---- GP-MSF block ----
    c.group(112, 64, 46, 34, "", ec=GP_S, lw=1.6, fc="#F3FBF9")
    c.label(135, 94.5, "GP-MSF", fs=13.0, bold=True, color=GP_S)
    c.label(135, 90.2, "共享米制地址 · K=4 heads", fs=7.2, color=SUB)
    c.label(135, 86.6, "P2/P3/P4 ↔ R0/R1/R2", fs=7.2, color=SUB)
    c.label(135, 83.0, "双向采样 · masked softmax", fs=7.2, color=SUB)
    c.label(135, 79.4, "null / fallback · zero-init residual", fs=7.2, color=SUB)
    c.label(135, 75.4, "C' = C + v_R·W_RtoC(M_R)", fs=7.0, color=GP_S, bold=True)
    c.label(135, 71.8, "R' = R + v_I·W_ItoR(M_I)", fs=7.0, color=GP_S, bold=True)
    c.label(135, 67.8, "out = conv3×3([C', R'])（保留预训练 concat 路径）",
            fs=6.6, color=SUB)

    c.arrow((105, 92.5), (112, 88), color=IN_S, lw=1.5)
    c.arrow((105, 78.5), (112, 72), color=RAD_S, lw=1.5)

    # ---- fused x_t ----
    c.box(164, 78, 22, 10, "x_t", "256 × 248 × 216", fc=GP_F, ec=GP_S,
          tfs=10.0, sfs=7.2)
    c.arrow((158, 82), (164, 83), color=GP_S, lw=1.6)

    # ---- x_t -> RSSM (route below GP-MSF) ----
    c.line([(175, 78), (175, 60), (137, 60)], color=GP_S, lw=1.5)
    c.arrow((137, 60), (137, 54), color=GP_S, lw=1.5)
    c.label(156, 61.6, "x_t → RSSM", fs=6.8, color=GP_S, bg=True)

    # ---- RSSM block ----
    c.group(112, 28, 50, 26, "", ec=H_S, lw=1.4, fc="#F7FCF8")
    c.label(137, 51.0, "Motion-Aligned RSSM", fs=10.5, bold=True, color="#2E7D32")
    c.label(137, 47.0, "h_{t-1} → deformable align → ConvGRU → h_t",
            fs=7.0, color=SUB)
    c.label(137, 43.2, "z_{t-1} → deformable align → ConvGRU", fs=7.0, color=SUB)
    c.label(137, 39.4, "prior p(z_t|h_t) · posterior q(z_t|h_t,e_t)", fs=7.0, color=SUB)
    c.label(137, 35.4, "BPTT0: history no-grad", fs=6.8, color=SUB)
    c.label(137, 31.8, "arm A (BPTT1): grad through h_{t-1}", fs=6.8, color=NEW_S)

    # ---- head ----
    c.box(166, 42, 22, 10, "Anchor3D head", None, fc=DET_F, ec=DET_S, tfs=9.5)
    c.box(166, 28, 22, 8, "3D boxes", None, fc=DET_F, ec=DET_S, tfs=9.0)
    c.arrow((162, 44), (166, 47), color=DET_S, lw=1.5)
    c.arrow((177, 42), (177, 36), color=DET_S, lw=1.4)

    # residual bypass x_t -> head
    c.line([(182, 78), (182, 52)], color=NEW_S, lw=1.3, ls="--")
    c.arrow((182, 54), (182, 52), color=NEW_S, lw=1.3, ls="--")
    c.label(188, 64, "residual", fs=6.8, color=NEW_S, bg=True)

    # ---- losses ----
    c.group(4, 8, 100, 18, "", ec="#C9D1DC", lw=1.0, fc="#FCFCFC")
    c.label(8, 22.0, "Training losses（与主线同一套）", fs=8.0, ha="left", bold=True)
    c.label(8, 17.5, "L_KL + L_recon + L_det (Focal + SmoothL1 + Dir) + L_iou",
            fs=7.0, ha="left", color=SUB)
    c.label(8, 13.0, "BPTT0 / arm A 只改时序反传深度；损失与 head 不变。",
            fs=7.0, ha="left", color=SUB)
    c.label(8, 9.0, "GP-MSF 新参数零初始化；step 0 与 ConcatConv 逐位相同。",
            fs=7.0, ha="left", color=SUB)

    c.label(4, 3.5,
            "M_R / M_I 只读当前帧原生层、预测深度与标定，不读 GT；Bi 表示双向，不是两个独立检测器。",
            fs=7.4, ha="left", color=SUB)
    c.save("fig16_arch_gpmsf")


# ================================================================ BalancedPred

def balanced_detail():
    c = Canvas(220, 120, (18.4, 10.04), aspect=True)
    c.title("BalancedPredictive：在 Motion-Aligned RSSM 上改训练目标",
            "backbone / head / 数据不变；三处改动 = KL 平衡 · per-cell free-bits · 下一帧预测监督")

    # ---------------- core backbone ----------------
    c.group(4, 46, 146, 60, "Motion-Aligned RSSM backbone（与主线相同）",
            ec=H_S, lw=1.3, fc="#F8FCF9")

    c.box(6, 82, 10, 7, "x_t", fc=GP_F, ec=GP_S, tfs=8.5)
    c.box(20, 90, 11, 5, "h_{t-1}", fc=H_F, ec=H_S, tfs=6.5)
    c.checker(20, 76, 7, 7, n=5)
    c.label(23.5, 74.4, "z_{t-1}", fs=6.0, color=Z_S)

    c.box(36, 80, 22, 16, "Deformable align",
          "offsets from current x_t\n(h and z are both warped)",
          fc=NEW_F, ec=NEW_S, tfs=6.8, sfs=5.6,
          title_y=0.79, sub_y=0.31)

    c.box(64, 84, 16, 9, "ConvGRU", "h_t",
          fc=H_F, ec=H_S, tfs=7.0, sfs=6.0, title_y=0.64, sub_y=0.26)
    c.box(86, 88, 16, 8, "prior", "p(z_t | h_t)",
          fc=PRI_F, ec=PRI_S, tfs=6.8, sfs=5.8, title_y=0.70, sub_y=0.26)

    c.box(64, 64, 18, 8, "Encoder", "e_t = enc(x_t)",
          fc=IN_F, ec=IN_S, tfs=6.8, sfs=5.8, title_y=0.68, sub_y=0.27)
    c.box(88, 62, 24, 12, "posterior", "q([h_t, e_t])；无 innovation",
          fc=PRI_F, ec=PRI_S, tfs=6.8, sfs=5.4, title_y=0.80, sub_y=0.32)
    c.box(118, 66, 12, 7, "z_t", "= μ_q", fc=PRI_F, ec=PRI_S,
          tfs=7.0, sfs=5.6, title_y=0.66, sub_y=0.25)

    c.box(136, 72, 14, 10, "readout", "x_t + proj(z_t)",
          fc=READ_F, ec=READ_S, tfs=6.4, sfs=5.2, title_y=0.72, sub_y=0.28)
    c.box(136, 86, 14, 8, "Anchor3D", "head / 3D boxes",
          fc=DET_F, ec=DET_S, tfs=6.4, sfs=5.2, title_y=0.68, sub_y=0.26)

    c.box(118, 50, 20, 8, "decoder", "x_recon · L_recon (MSE)",
          fc=PRI_F, ec=PRI_S, tfs=6.4, sfs=5.2, title_y=0.68, sub_y=0.26)

    # arrows
    c.arrow((16, 85), (36, 85), color=GP_S, lw=1.2)
    c.arrow((31, 92), (36, 91), color=H_S, lw=1.2)
    c.arrow((27, 79.5), (36, 79.5), color=PRI_S, lw=1.2)
    c.arrow((58, 88), (64, 88), color=H_S, lw=1.3)
    c.arrow((80, 91), (86, 92), color=H_S, lw=1.2)
    c.line([(72, 84), (72, 76), (88, 76), (88, 74)], color=H_S, lw=1.2)
    c.arrow((88, 75), (88, 74), color=H_S, lw=1.2)
    c.label(80, 77.6, "h_t", fs=5.8, color=H_S, bg=True)
    c.arrow((82, 68), (88, 68), color=IN_S, lw=1.2)
    c.arrow((94, 88), (94, 74), color=PRI_S, lw=1.2)
    c.label(97.5, 81.0, "μ_p", fs=5.8, color=PRI_S, bg=True)
    c.arrow((112, 68), (118, 69), color=PRI_S, lw=1.2)
    c.arrow((130, 70), (136, 74), color=READ_S, lw=1.2)
    c.arrow((124, 66), (124, 58), color=PRI_S, lw=1.1)
    c.arrow((143, 82), (143, 86), color=READ_S, lw=1.2)

    # x_t taps: observation encoder + residual readout
    c.line([(8, 82), (8, 60), (64, 60), (64, 64)], color=GP_S, lw=1.1)
    c.arrow((64, 62), (64, 64), color=GP_S, lw=1.1)
    c.label(36, 61.2, "x_t", fs=5.6, color=GP_S, bg=True)
    c.line([(11, 82), (11, 48), (143, 48), (143, 72)], color=GP_S, lw=1.1,
           ls="--")
    c.arrow((143, 70), (143, 72), color=GP_S, lw=1.1, ls="--")
    c.label(77, 49.2, "x_t residual", fs=5.6, color=GP_S, bg=True)

    # ---------------- predictor + total loss ----------------
    c.box(86, 24, 62, 14, "Next-frame predictor（新增）",
          "g(h_t, μ_p) → ê_{t+1}\n"
          "L_pred = SmoothL1(ê_{t+1}, sg(e_{t+1}))",
          fc=PRED_F, ec=PRED_S, tfs=7.0, sfs=5.8,
          title_y=0.82, sub_y=0.34, dash="--")
    c.arrow((130, 46), (130, 38), color=PRED_S, lw=1.2, ls="--")
    c.label(138, 42, "h_t, μ_p", fs=5.6, color=PRED_S, bg=True)

    c.box(4, 24, 78, 14, "Total loss",
          "L_det + L_recon + L_KL + pred_weight·L_pred",
          fc="#FCFCFC", ec="#C9D1DC", tfs=7.0, sfs=5.8,
          title_y=0.72, sub_y=0.28)

    # ---------------- KL balancing + per-cell free-bits ----------------
    c.group(154, 62, 60, 44, "KL balancing + per-cell free-bits",
            ec=PRI_S, lw=1.2, fc="#FBF7FE")
    c.box(157, 90, 27, 11, "L_dyn",
          "KL(sg(q) || p)\nβ_dyn = 1.0  →  prior",
          fc="#FFFFFF", ec=PRI_S, tfs=7.0, sfs=5.8,
          title_y=0.76, sub_y=0.31)
    c.box(187, 90, 24, 11, "L_rep",
          "KL(q || sg(p))\nβ_rep = 0.1  →  posterior",
          fc="#FFFFFF", ec=IN_S, tfs=7.0, sfs=5.8,
          title_y=0.76, sub_y=0.31)
    c.box(168, 78.5, 38, 8, "L_KL = β_dyn·L_dyn + β_rep·L_rep",
          fc="#FFFFFF", ec=PRI_S, tfs=6.0, title_y=0.50)
    c.box(157, 64, 54, 12, "Per-cell free-bits",
          "KL_cell = Σ_c KL_c    (sum over latent channels)\n"
          "KL_cell ← max(KL_cell, 1.0 nat/cell)\n"
          "L_KL = mean(KL_cell) / latent_dim",
          fc="#FFFFFF", ec=PRI_S, tfs=6.4, sfs=5.2,
          title_y=0.82, sub_y=0.37)
    c.arrow((170, 90), (180, 86.5), color=PRI_S, lw=1.1)
    c.arrow((199, 90), (194, 86.5), color=IN_S, lw=1.1)
    c.arrow((187, 78.5), (184, 76), color=PRI_S, lw=1.1)

    # ---------------- v1 / v2 schedule ----------------
    c.group(154, 18, 60, 40, "v1 / v2：同一架构，只改训练目标",
            ec="#9AA4B2", lw=1.1, fc="#FCFCFC")
    c.box(157, 40, 27, 14, "v1 · 12e",
          "pred_weight = 1.0\nKL ramp 0→1 (ep0–5)\nep12 cal_gap −0.035\nwin 0.423",
          fc="#FFFFFF", ec=NEW_S, tfs=7.2, sfs=5.8,
          title_y=0.82, sub_y=0.36)
    c.box(187, 40, 24, 14, "v2 · 12e",
          "pred_weight = 3.0\nKL = 1.0 from step 0\n单变量跟进\n待 §107 probe",
          fc="#FFFFFF", ec=PRED_S, tfs=7.2, sfs=5.8,
          title_y=0.82, sub_y=0.36)
    c.label(157, 34.0,
            "v1 的 predictor 已学会（stat_pred_loss ~1e-3），但权重不足以拉动 prior；",
            fs=6.0, ha="left", color=SUB)
    c.label(157, 30.0,
            "v2 把预测权重 ×3 并取消 KL ramp，让 full KL 与高 LR 窗口重叠。",
            fs=6.0, ha="left", color=SUB)
    c.label(157, 24.0,
            "两个 run 都是单卡 12e screen；AP 与三卡主线不可直接比，判据是 §107 probe。",
            fs=5.8, ha="left", color=SUB)

    c.label(4, 8.0,
            "KL balancing 让 prior 只从 L_dyn 学动力学、posterior 只从 L_rep 学表征；"
            "per-cell free-bits 把‘整格无信息’与‘单通道无信息’区分开。",
            fs=6.4, ha="left", color=SUB)
    c.save("fig18_arch_balanced_pred")


# ================================================================ readout

def readout_detail():
    c = Canvas(220, 120, (18.0, 9.82), aspect=True)
    c.title("Complementary readout：冻结的类互补后处理",
            "不改 backbone、不重跑 NMS；Car 用图像几何头，Truck 用 source-only 质量头，Ped/Cyc 原样保留")

    # ---------------- source + class routing ----------------
    c.box(4, 92, 42, 12, "Source detections",
          "arm A D_ep16 · post-NMS\nboxes / scores / labels（frozen）",
          fc=FUSE_F, ec=FUSE_S, tfs=7.6, sfs=6.0,
          title_y=0.76, sub_y=0.30)

    c.line([(46, 98), (48, 98), (48, 54)], color=FUSE_S, lw=1.3)
    c.box(50, 92, 32, 12, "Car", "label = 2",
          fc=IN_F, ec=IN_S, tfs=8.2, sfs=6.2, title_y=0.68, sub_y=0.27)
    c.box(50, 70, 32, 12, "Truck", "label = 3",
          fc=NEW_F, ec=NEW_S, tfs=8.2, sfs=6.2, title_y=0.68, sub_y=0.27)
    c.box(50, 48, 32, 12, "Ped / Cyc", "protected classes",
          fc="#F1F3F5", ec="#9AA4B2", tfs=7.8, sfs=5.8,
          title_y=0.68, sub_y=0.27)
    for y in (98, 76, 54):
        c.arrow((48, y), (50, y), color=FUSE_S, lw=1.3)

    # ---------------- Car branch ----------------
    c.arrow((82, 98), (88, 98), color=IN_S, lw=1.4)
    c.box(88, 91, 48, 14, "Image geometry reader",
          "image-only BoxQueryReader（frozen）\n"
          "有界几何修正；xy / yaw 不变",
          fc=IN_F, ec=IN_S, tfs=7.2, sfs=5.8,
          title_y=0.80, sub_y=0.33)
    c.arrow((136, 98), (142, 98), color=IN_S, lw=1.4)
    c.box(142, 92, 34, 12, "Car boxes", "geometry refined\nscores unchanged",
          fc=IN_F, ec=IN_S, tfs=7.4, sfs=5.8,
          title_y=0.70, sub_y=0.27)

    # ---------------- Truck branch ----------------
    c.arrow((82, 76), (88, 76), color=NEW_S, lw=1.4)
    c.box(88, 69, 48, 14, "Source-only quality head",
          "HypothesisVerifier（frozen）\n"
          "原始框证据 → q = σ(original 3D-IoU)",
          fc=NEW_F, ec=NEW_S, tfs=7.0, sfs=5.8,
          title_y=0.80, sub_y=0.33)
    c.arrow((136, 76), (142, 76), color=NEW_S, lw=1.4)
    c.box(142, 69, 34, 14, "score ← √(s · σ(q))",
          "box / xy / yaw unchanged",
          fc=NEW_F, ec=NEW_S, tfs=7.0, sfs=5.8,
          title_y=0.68, sub_y=0.27)

    # ---------------- protected branch ----------------
    c.arrow((82, 54), (88, 54), color="#9AA4B2", lw=1.3)
    c.box(88, 48, 48, 12, "Identity", "boxes / scores bitwise unchanged",
          fc="#F8F9FA", ec="#9AA4B2", tfs=7.4, sfs=5.8,
          title_y=0.68, sub_y=0.27)
    c.arrow((136, 54), (142, 54), color="#9AA4B2", lw=1.3)
    c.box(142, 48, 34, 12, "Ped / Cyc", "unchanged",
          fc="#F8F9FA", ec="#9AA4B2", tfs=7.4, sfs=5.8,
          title_y=0.68, sub_y=0.26)

    # ---------------- merge ----------------
    c.box(186, 60, 30, 30, "Per-class merge",
          "只覆盖被路由的类\n→ official KITTI eval\nlabels / slot order 不变\nNMS / topK 不重跑",
          fc="#FFFFFF", ec="#546E7A", tfs=7.4, sfs=5.8,
          title_y=0.84, sub_y=0.38)
    c.line([(176, 98), (190, 98), (190, 90)], color=IN_S, lw=1.4)
    c.arrow((190, 92), (190, 90), color=IN_S, lw=1.4)
    c.arrow((176, 76), (186, 76), color=NEW_S, lw=1.4)
    c.line([(176, 54), (190, 54), (190, 60)], color="#9AA4B2", lw=1.4)
    c.arrow((190, 58), (190, 60), color="#9AA4B2", lw=1.4)

    # ---------------- protocol + caveats ----------------
    c.group(4, 4, 98, 34, "Protocol（复现口径）", ec="#9AA4B2", lw=1.0,
            fc="#FCFCFC")
    c.label(6, 31.5,
            "source: arm A D_ep16；两个 reader 均冻结 eval() + no_grad()。",
            fs=6.4, ha="left", color=SUB)
    c.label(6, 26.0,
            "image: 16×432 frame-step；quality: 16×48185 draws（189 steps/ep）。",
            fs=6.0, ha="left", color=SUB)
    c.label(6, 20.5,
            "Car: geometry mode + original scores；Truck: original box + q；Ped/Cyc: bitwise unchanged。",
            fs=6.0, ha="left", color=SUB)
    c.label(6, 15.0,
            "按类 merge → official KITTI eval；不重跑 NMS/topK，deployment 不读 GT。",
            fs=6.4, ha="left", color=SUB)
    c.label(6, 9.5,
            "reader 的 GT 只用于训练；部署时只用 source 预测、图像/BEV/雷达证据。",
            fs=6.4, ha="left", color=SUB)

    c.group(108, 4, 108, 34, "结论边界（必须一起讲）", ec=DET_S, lw=1.0,
            fc="#FFF8F7")
    c.label(110, 31.5,
            "Post-hoc 类互补组合；不是独立验证，也不是联合训练增益。",
            fs=6.4, ha="left", color=SUB)
    c.label(110, 26.0,
            "窗口 43.268 vs arm A source 42.129（+1.139）；未过 +2 正式效应门。",
            fs=6.4, ha="left", color="#B05A00")
    c.label(110, 20.5,
            "保护条件：Ped/Cyc 逐位不变；Car/Truck 的窗口 Δ 均 ≥ 0。",
            fs=6.4, ha="left", color=SUB)
    c.label(110, 15.0,
            "不能记作新的 RSSM 学术贡献；只作为 readout 层的补充证据。",
            fs=6.4, ha="left", color=SUB)
    c.label(110, 9.5,
            "若要进主线，需要独立 seed / held-out 数据确认，并重跑正式效应门。",
            fs=6.4, ha="left", color=SUB)

    c.label(4, 41.0,
            "互补点：Car 几何头在 Car 上更强，Truck 质量头在 Truck 上更强；按类取各自最强信号，避免跨类干扰。",
            fs=6.6, ha="left", color=SUB)
    c.save("fig19_arch_readout")


if __name__ == "__main__":
    overview()
    gpmsf_detail()
    mci_detail()
    balanced_detail()
    readout_detail()

