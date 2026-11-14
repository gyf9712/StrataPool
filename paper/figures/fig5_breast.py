#!/usr/bin/env python
"""Fig. 5: breast cancer with a breast tissue classifier (summary numbers only; compute node).

(a) F1 per tissue group on BCSS-labelled TCGA breast tiles: breast classifier (patient-grouped 5-fold CV) and the
    colorectal classifier applied to the same tiles; parsed from idea-stage/BCSS_PREPARE.txt.
(b) Readouts against mean pooling, UNI2-h, 905 patients, family-balanced AUC with family-bootstrap 95% intervals;
    from results/structured/breast_head/breast/cross_contrasts_BRCA.csv.
(c) Ordered decomposition of the four-stratum gain at n = 100, UNI2-h: colorectal settings from paper/figures/data/perfm.csv,
    breast from the same contrast file.
"""
import os
import re

import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import figstyle as S
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
GROUPS = ("tumour", "stroma", "immune", "other")
W, H = S.FULL_W, 2.95


def f1_reports():
    txt = open(os.path.join(ROOT, "idea-stage/BCSS_PREPARE.txt")).read()
    out = {}
    for key, head in (("breast", "breast head, patient-grouped 5-fold CV"), ("colorectal", "colorectal head on the same tiles")):
        block = txt.split(head, 1)[1].split("balanced accuracy", 1)[0]
        out[key] = {g: float(re.search(rf"^\s*{g}\s+[\d.]+\s+[\d.]+\s+([\d.]+)\s+\d+", block, re.M).group(1)) for g in GROUPS}
    return out


def box(fig, x, y, w, h):
    return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])


def main():
    S.apply()
    f1 = f1_reports()
    con = pd.read_csv(os.path.join(ROOT, "results/structured/breast_head/breast/cross_contrasts_BRCA.csv"))
    pf = pd.read_csv(os.path.join(HERE, "data", "perfm.csv"))
    fig = plt.figure(figsize=(W, H))

    # ------------------------------------------------------------------------ (a) lightweight breast tissue supervision
    ax = box(fig, 0.5, 0.62, 1.15, 1.55)
    for i, g in enumerate(GROUPS):
        c, b = f1["colorectal"][g], f1["breast"][g]
        ax.plot([c, b], [i, i], color="#E4D8E4", lw=2.2, solid_capstyle="round", zorder=1)
        ax.plot(c, i, "o", ms=4.2, color=S.GREY, zorder=2)
        ax.plot(b, i, "o", ms=4.6, color=S.PLUM, zorder=3)
        ax.text(b + 0.04, i, f"{b:.2f}", va="center", fontsize=S.FS_SMALL, color=S.PLUM)
        ax.add_patch(plt.Rectangle((0.305, i - 0.22), 0.025, 0.44, color=S.TISSUE[g], clip_on=False))
    ax.set_yticks(range(len(GROUPS)))
    ax.set_yticklabels([g.capitalize() for g in GROUPS])
    ax.tick_params(axis="y", length=0, pad=7)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(len(GROUPS) - 0.4, -0.6)
    ax.set_xlim(0.3, 1.08)
    ax.set_xticks([0.4, 0.6, 0.8, 1.0])
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, p: f"{v:.1f}"))
    ax.set_xlabel("F1")
    S.title(ax, "Breast tissue classifier")
    ax.legend(handles=[Line2D([], [], marker="o", ls="none", color=S.GREY, ms=4.2, label="Colorectal classifier"),
                       Line2D([], [], marker="o", ls="none", color=S.PLUM, ms=4.6, label="Breast classifier")],
              loc="upper left", bbox_to_anchor=(-0.55, -0.27), ncol=2, fontsize=S.FS_SMALL, columnspacing=0.8)
    S.letter(fig, ax, "a", x=0.0, y=1 - 0.2 / H)

    # ---------------------------------------------------------------------------- (b) readouts against mean pooling
    ax = box(fig, 2.75, 0.62, 1.6, 1.75)
    arms = [("E_used", "Tissue tiles only", S.AUX), ("E_std", "Tissue-standardised", S.LILAC),
            ("E_comp", "Four strata", "#9A6799"), ("E_if3", "Tissue-stratified (main)", S.PLUM),
            ("E_tum", "Tumour only", S.BURGUNDY), ("E_null", "Shuffled strata", "#6F6F73")]
    S.zero(ax, "x")
    for k, (a, lab, col) in enumerate(arms):
        for n, dy in ((50, -0.17), (100, 0.17)):
            r = con[(con.a == a) & (con.b == "E_uni") & (con.n == n)].iloc[0]
            key = a in ("E_if3", "E_tum")
            S.pointci(ax, r.est, k + dy, r.lo, r.hi, col, filled=n == 100, ms=4.0 if key else 3.4, lw=1.4 if key else 1.0,
                      alpha_ci=0.5)
            if n == 100 and key:
                ax.text(r.hi + 0.002, k + 0.17, S.fmt_d(r.est), fontsize=5.0, va="center", color=col,
                        fontweight="bold" if key else "normal")
    ax.set_yticks(range(len(arms)))
    ax.set_yticklabels([l for _, l, _ in arms])
    for tl, (_, _, col) in zip(ax.get_yticklabels(), arms):
        tl.set_color(col if col not in (S.AUX, S.LILAC) else S.INK)
    ax.get_yticklabels()[3].set_fontweight("bold")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(len(arms) - 0.45, -0.55)
    ax.set_xlim(-0.006, 0.075)
    ax.set_xticks([0, 0.02, 0.04, 0.06])
    ax.xaxis.set_major_formatter(plt.FuncFormatter(S.fmt_tick))
    ax.set_xlabel("Δ AUC vs mean pooling")
    S.title(ax, "TCGA-BRCA readouts")
    ax.legend(handles=S.nhandles(S.SOFT), loc="lower right", bbox_to_anchor=(1.02, 0.0), fontsize=S.FS_SMALL,
              handletextpad=0.2)
    S.letter(fig, ax, "b", x=1.83 / W, y=1 - 0.2 / H)

    # ---------------------------------------------------------------------------------- (c) colorectal vs breast
    ax = box(fig, 5.15, 0.62, 1.3, 1.75)
    comps = [("D1_used-uni", "Tissue selection", S.COMP["selection"], ("E_used", "E_uni")),
             ("D2_std-used", "Composition standardisation", S.COMP["standardisation"], ("E_std", "E_used")),
             ("D3_comp-std", "Tissue-specific coefficients", S.COMP["coefficients"], ("E_comp", "E_std"))]
    rows = [("tcga", "TCGA", 0), ("sr386", "SR386", 1), ("tcga_to_sr386", "TCGA → SR386", 2), ("brca", "TCGA breast", 3.5)]
    for s, lab, y in rows:
        pos = neg = tot = 0.0
        for c, _, col, (a, b) in comps:
            if s == "brca":
                v = float(con[(con.a == a) & (con.b == b) & (con.n == 100)].est.iloc[0])
            else:
                v = float(pf[(pf.family == "decomp") & (pf.contrast == c) & (pf.fm == "uni_v2") & (pf.setting == s) & (pf.n == 100)].est.iloc[0])
            ax.barh(y, v, left=pos if v >= 0 else neg, height=0.62, color=col, edgecolor="white", lw=0.4, zorder=2)
            tot += v
            pos, neg = (pos + v, neg) if v >= 0 else (pos, neg + v)
        ax.plot([tot, tot], [y - 0.4, y + 0.4], color=S.INK, lw=1.0, zorder=3)
    S.zero(ax, "x")
    ax.set_yticks([y for *_, y in rows])
    ax.set_yticklabels([l for _, l, _ in rows])
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.axhline(2.75, color="#E6E6E6", lw=0.6)
    ax.set_ylim(4.0, -0.55)
    ax.set_xlim(-0.004, 0.046)
    ax.set_xticks([0, 0.02, 0.04])
    ax.xaxis.set_major_formatter(plt.FuncFormatter(S.fmt_tick))
    ax.set_xlabel("Δ AUC (four strata)")
    S.title(ax, "Gain decomposition")
    fig.legend(handles=[Patch(color=col, label=lab) for _, lab, col, _ in comps] +
               [Line2D([], [], color=S.INK, lw=1.0, label="Total")], loc="upper left",
               bbox_to_anchor=(4.35 / W, 1 - 2.68 / H), ncol=2, fontsize=5.2, columnspacing=0.8, handlelength=1.0)
    S.letter(fig, ax, "c", x=4.4 / W, y=1 - 0.2 / H)
    print("F1", f1, flush=True)
    S.save(fig, HERE, "fig5_breast")


if __name__ == "__main__":
    main()
