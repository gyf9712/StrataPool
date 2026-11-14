#!/usr/bin/env python
"""Supplementary Fig. S1 and Fig. 3 from data/fig23_data.csv and data/perfm.csv (summary numbers made on HPC).

S1: per-encoder gain of the stratified readout over mean pooling, all tiles, four settings, n = 50 and 100, simultaneous
    95% intervals of the 48-contrast family.
Fig. 3: (a) ordered decomposition of the four-stratum gain per encoder; (b) the three components as a heat map with
    simultaneous-interval marks; (c) controls against mean pooling per encoder, encoder mean with its simultaneous interval.
"""
import os

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import figstyle as S
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROWS = S.ENC_ORDER + ["mean5"]
NAMES = [S.ENC_NAME[e] for e in S.ENC_ORDER] + ["Encoder mean"]
S3 = ["tcga", "sr386", "tcga_to_sr386"]


def rowy(e):
    return ROWS.index(e) + (0.45 if e == "mean5" else 0)


def box(fig, W, H, x, y, w, h):
    return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])


def rows_axis(ax, labels=True):
    ax.set_yticks([rowy(e) for e in ROWS])
    ax.set_yticklabels(NAMES if labels else [])
    if labels:
        ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(len(ROWS) - 0.1, -0.6)
    ax.axhspan(rowy("mean5") - 0.5, rowy("mean5") + 0.5, color="#F5F0F5", lw=0, zorder=0)


def fig_s1(t):
    d = t[t.family == "fig2_main"]
    W, H = S.FULL_W, 2.45
    fig = plt.figure(figsize=(W, H))
    sets = ["tcga", "sr386", "tcga_to_sr386"]
    for j, s in enumerate(sets):
        ax = box(fig, W, H, 0.85 + j * 1.9, 0.45, 1.65, 1.55)
        S.zero(ax, "x")
        for e in ROWS:
            for n, dy in ((50, -0.16), (100, 0.16)):
                r = d[(d.setting == s) & (d.fm == e) & (d.n == n)].iloc[0]
                col = S.PLUM if e == "mean5" else "#8D8D91"
                S.pointci(ax, r.est, rowy(e) + dy, r.lo, r.hi, col, filled=n == 100, ms=3.6 if e == "mean5" else 3.0,
                          lw=1.2 if e == "mean5" else 0.9, alpha_ci=0.6)
        rows_axis(ax, j == 0)
        ax.set_xlim(-0.09, 0.17)
        ax.set_xticks([-0.05, 0, 0.05, 0.10, 0.15])
        ax.xaxis.set_major_formatter(plt.FuncFormatter(S.fmt_tick))
        ax.set_title(S.SETTING.get(s, "TCGA → CPTAC"), fontsize=S.FS_TITLE, pad=3)
    fig.text((0.85 + 2.72) / W, 0.02, "Δ AUC vs mean pooling", ha="center",
             va="bottom", fontsize=S.FS)
    fig.legend(handles=S.nhandles(S.SOFT) + [Line2D([], [], marker="o", color=S.PLUM, ms=3.6, lw=1.2,
                                                   label="Encoder mean")],
               loc="upper center", bbox_to_anchor=(0.55, 1.02), ncol=3, fontsize=S.FS_SMALL)
    S.save(fig, HERE, "figS1_gain")
    plt.close(fig)


def fig3(t, pf):
    COMPS = {"D1_used-uni": ("Tissue selection", S.COMP["selection"]),
             "D2_std-used": ("Composition standardisation", S.COMP["standardisation"]),
             "D3_comp-std": ("Tissue-specific coefficients", S.COMP["coefficients"])}

    def val(fam_mean, fam_fm, con, e, s, n=100):
        if e == "mean5":
            return t[(t.family == fam_mean) & (t.contrast == con) & (t.setting == s) & (t.n == n) & (t.fm == "mean5")].iloc[0]
        return pf[(pf.family == fam_fm) & (pf.contrast == con) & (pf.setting == s) & (pf.n == n) & (pf.fm == e)].iloc[0]

    W, H = S.FULL_W, 6.95
    fig = plt.figure(figsize=(W, H))
    # ------------------------------------------------------------------------------------- (a) ordered decomposition
    for j, s in enumerate(S3):
        ax = box(fig, W, H, 0.85 + j * 1.9, 0.62, 1.68, 1.75)
        for e in ROWS:
            y = rowy(e)
            pos = neg = tot = 0.0
            for c, (lab, col) in COMPS.items():
                v = float(val("fig3a_chain", "decomp", c, e, s).est)
                tot += v
                ax.barh(y, v, left=pos if v >= 0 else neg, height=0.62, color=col, edgecolor="white", lw=0.4, zorder=2)
                pos, neg = (pos + v, neg) if v >= 0 else (pos, neg + v)
            ax.plot([tot, tot], [y - 0.4, y + 0.4], color=S.INK, lw=1.1, zorder=3)
        S.zero(ax, "x")
        rows_axis(ax, j == 0)
        ax.set_xlim(-0.02, 0.075)
        ax.set_xticks([0, 0.025, 0.05, 0.075])
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, p: "0" if v == 0 else ("−" if v < 0 else "") + f"{abs(v):.3f}".rstrip("0")))
        ax.set_title(S.SETTING[s], fontsize=S.FS_TITLE, pad=3)
        if j == 0:
            ax_a = ax
    fig.text((0.85 + 2.75) / W, 1 - 2.56 / H, "Δ AUC vs mean pooling (n = 100)",
             ha="center", va="top", fontsize=S.FS)
    fig.legend(handles=[Patch(color=col, label=lab) for lab, col in COMPS.values()] +
               [Line2D([], [], color=S.INK, lw=1.1, label="Total gain")],
               loc="upper center", bbox_to_anchor=(0.55, 1.0), ncol=4, fontsize=S.FS_SMALL)
    S.letter(fig, ax_a, "a", x=0.0, y=1 - 0.42 / H)

    # ---------------------------------------------------------------------------------------- (b) component heat map
    M = np.full((len(ROWS), 9), np.nan)
    SIG = np.zeros_like(M, dtype=bool)
    for ci, c in enumerate(COMPS):
        for si, s in enumerate(S3):
            for ri, e in enumerate(ROWS):
                r = val("fig3a_chain", "decomp", c, e, s)
                M[ri, ci * 3 + si] = r.est
                SIG[ri, ci * 3 + si] = r.lo > 0
    ax = box(fig, W, H, 0.85, 3.3, 3.05, 1.4)
    vmax = 0.05
    for (ri, ci), v in np.ndenumerate(M):
        y = rowy(ROWS[ri])
        ax.add_patch(plt.Rectangle((ci - 0.5, y - 0.5), 1, 1, facecolor=S.DIV(0.5 + v / (2 * vmax)), edgecolor="white", lw=0.6))
        ax.text(ci, y, S.fmt_d(v) + ("*" if SIG[ri, ci] else ""), ha="center", va="center", fontsize=5.0,
                color="white" if v > 0.03 else S.INK, fontweight="bold" if ROWS[ri] == "mean5" else "normal")
    for k in (3, 6):
        ax.axvline(k - 0.5, color="white", lw=3)
    ax.set_xlim(-0.5, 8.5)
    ax.set_ylim(rowy("mean5") + 0.5, -0.5)
    ax.set_yticks([rowy(e) for e in ROWS])
    ax.set_yticklabels(NAMES)
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.set_xticks(range(9))
    ax.set_xticklabels(["TCGA", "SR386", "T→S"] * 3, fontsize=5.0, color=S.SOFT)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    for ci, (lab, col) in enumerate(COMPS.values()):
        ax.text(ci * 3 + 1, -0.62, lab.replace(" ", "\n", 1) if len(lab) > 18 else lab, ha="center", va="bottom",
                fontsize=S.FS_SMALL)
        ax.add_patch(plt.Rectangle((ci * 3 - 0.45, -1.62), 2.9, 0.1, color=col, clip_on=False))
    cax = box(fig, W, H, 4.0, 3.55, 0.07, 1.15)
    cb = plt.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(-vmax, vmax), cmap=S.DIV), cax=cax)
    cb.set_ticks([-0.05, 0, 0.05])
    cb.set_ticklabels(["−0.05", "0", "0.05"])
    cb.ax.tick_params(labelsize=S.FS_SMALL, length=1.5, width=0.4)
    cb.outline.set_linewidth(0.4)
    cb.set_label("Δ AUC", fontsize=S.FS_SMALL, labelpad=2)
    S.letter(fig, ax, "b", x=0.0, y=1 - 2.95 / H)

    # ------------------------------------------------------------------------------------------------- (c) controls
    CT = {"stratified4-mean": ("Tissue-stratified (four strata)", S.PLUM, "D", 3.6),
          "standardised-mean": ("Tissue-standardised mean", S.LILAC, "D", 3.6),
          "regadj-mean": ("Regression-adjusted mean", "#C08A3E", "^", 3.4),
          "shuffled-mean": ("Shuffled strata", "#6F6F73", "s", 3.0)}
    for j, s in enumerate(S3):
        ax = box(fig, W, H, 0.85 + j * 1.9, 5.5, 1.68, 1.15)
        S.zero(ax, "x")
        for e in ROWS:
            for k, (c, (lab, col, mk, ms)) in enumerate(CT.items()):
                r = val("fig3b_controls", "controls", c, e, s)
                y = rowy(e) + (k - 1.5) * 0.17
                if e == "mean5":
                    ax.plot([r.lo, r.hi], [y, y], color=col, lw=1.1, alpha=0.55, solid_capstyle="butt")
                ax.plot(r.est, y, mk, color=col, ms=ms if e == "mean5" else ms * 0.78, mec="white" if mk == "D" else col,
                        mew=0.3, zorder=3)
        rows_axis(ax, j == 0)
        ax.set_xlim(-0.05, 0.095)
        ax.set_xticks([-0.03, 0, 0.03, 0.06, 0.09])
        ax.xaxis.set_major_formatter(plt.FuncFormatter(S.fmt_tick))
        ax.grid(axis="x", color="#F0F0F0", lw=0.5)
        ax.set_axisbelow(True)
        ax.set_title(S.SETTING[s], fontsize=S.FS_TITLE, pad=3)
        if j == 0:
            ax_c = ax
    fig.text((0.85 + 2.75) / W, 1 - 6.87 / H, "Δ AUC vs mean pooling (n = 100)", ha="center", va="top", fontsize=S.FS)
    fig.legend(handles=[Line2D([], [], marker=mk, color=col, ls="none", ms=ms, mec="white" if mk == "D" else col, mew=0.3,
                               label=lab) for lab, col, mk, ms in CT.values()],
               loc="upper center", bbox_to_anchor=(0.55, 1 - 5.02 / H), ncol=4, fontsize=S.FS_SMALL)
    S.letter(fig, ax_c, "c", x=0.0, y=1 - 5.1 / H)

    # composition-mixing key, beside the heat map
    ax = box(fig, W, H, 4.75, 3.3, 1.65, 1.6)
    ax.axis("off")
    # illustrative mixing weights of the tissue means for two patients (not data)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    tc = [S.TISSUE[k] for k in ("tumour", "stroma", "immune", "other")]
    mixes = {"patient 1": [0.62, 0.18, 0.08, 0.12], "patient 2": [0.25, 0.45, 0.18, 0.12]}
    ref = [0.42, 0.32, 0.12, 0.14]
    ax.text(0, 0.98, r"$m(X)=\sum_k \pi_k(X)\,\mu_k(X)$", fontsize=S.FS, va="top")
    ax.text(0, 0.47, r"$\tilde m(X)=\sum_k \bar\pi_k\,\mu_k(X)$", fontsize=S.FS, va="top", color=S.PLUM)
    for block, y0 in ((0, 0.62), (1, 0.11)):
        for i, (lab, fr) in enumerate(mixes.items()):
            left, y = 0.3, y0 + 0.12 - i * 0.12
            for f, c in zip(fr if block == 0 else ref, tc):
                ax.add_patch(plt.Rectangle((left, y), f * 0.68, 0.085, color=c, lw=0))
                left += f * 0.68
            ax.text(0.27, y + 0.042, lab, fontsize=5.0, ha="right", va="center", color=S.SOFT)
    S.save(fig, HERE, "fig3_decomposition")


def main():
    S.apply()
    t = pd.read_csv(os.path.join(HERE, "data", "fig23_data.csv"))
    pf = pd.read_csv(os.path.join(HERE, "data", "perfm.csv"))
    fig_s1(t)
    fig3(t, pf)


if __name__ == "__main__":
    main()
