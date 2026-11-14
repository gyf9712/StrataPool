#!/usr/bin/env python
"""Fig. 2: benchmark per foundation model (summaries only; compute node).

(a) task-averaged AUC of every method for each encoder, setting and label budget (data/fig2_bench.csv);
(b) advantage of the tissue-stratified readout over each comparator per encoder, n = 100, with the pre-specified
    simultaneous-interval marks of the encoder mean (data/fig2_bench.csv);
(c) readout choice against encoder choice, n = 100: per-encoder AUC under mean pooling and under the stratified readout
    (data/fig2_bench.csv, data/spread.csv), and the readout gain against the encoder range and the mean pairwise encoder
    difference with 95% crossed-bootstrap intervals (results/figures/readout_encoder/summary.csv);
(d) median time per fitted model (data/study_scale.json).
"""
import json
import os

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import figstyle as S
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SET = ["tcga", "sr386", "tcga_to_sr386"]
ROWS = S.ENC_ORDER + ["mean"]
W_IN, H_IN = S.FULL_W, 6.55
METH = {"STAMP": ("STAMP-style transformer", "#BDBDC1", "P", 3.0), "TransMIL": ("TransMIL", "#BDBDC1", "v", 3.0),
        "CLAM_SB": ("CLAM-SB", S.MIL, "^", 3.0), "ABMIL": ("ABMIL", S.MIL, "o", 2.8),
        "E_uni_cap": ("Mean pooling", S.GREY, "s", 3.4), "E_if3_cap": ("Tissue-stratified (ours)", S.PLUM, "D", 4.4)}


def box(fig, x, y, w, h):
    """Axes from inches, y measured from the top of the figure."""
    return fig.add_axes([x / W_IN, 1 - (y + h) / H_IN, w / W_IN, h / H_IN])


def rowy(e):
    return ROWS.index(e) + (0.45 if e == "mean" else 0)


def main():
    S.apply()
    t = pd.read_csv(os.path.join(HERE, "data", "fig2_bench.csv"))
    sp = pd.read_csv(os.path.join(HERE, "data", "spread.csv"))
    re = pd.read_csv(os.path.join(ROOT, "results/figures/readout_encoder/summary.csv"))
    st = json.load(open(os.path.join(HERE, "data", "study_scale.json")))["seconds"]
    ab = t[t.family == "abs_five"]
    fig = plt.figure(figsize=(W_IN, H_IN))
    names = [S.ENC_NAME[e] for e in S.ENC_ORDER] + ["Encoder mean"]

    # ------------------------------------------------------------------------------------------ (a) AUC per encoder
    x0, w, g1, g2, top, h = 0.86, 0.865, 0.06, 0.2, 0.62, 1.3
    for j, s in enumerate(SET):
        lo = ab[ab.setting == s].est.min()
        hi = ab[ab.setting == s].est.max()
        for k, n in enumerate((50, 100)):
            ax = box(fig, x0 + j * (2 * w + g1 + g2) + k * (w + g1), top, w, h)
            ax.axhspan(rowy("mean") - 0.5, rowy("mean") + 0.5, color="#F5F0F5", lw=0, zorder=0)
            for e in ROWS:
                y = rowy(e)
                v = {m: ab[(ab.contrast == m) & (ab.setting == s) & (ab.n == n) & (ab.fm == e)].est.iloc[0] for m in METH}
                comp = [v[m] for m in METH if m != "E_if3_cap"]
                ax.plot([min(comp), max(comp)], [y, y], color="#E2E2E2", lw=1.6, solid_capstyle="round", zorder=1)
                for m, (lab, col, mk, ms) in METH.items():
                    ours = m == "E_if3_cap"
                    ax.plot(v[m], y, mk, ms=ms, color=col, mec="white" if ours else col, mew=0.35, zorder=4 if ours else 2)
            ax.set_ylim(len(ROWS) - 0.1, -0.6)
            ax.set_yticks([rowy(e) for e in ROWS])
            ax.set_yticklabels(names if j == 0 and k == 0 else [])
            ax.tick_params(axis="y", length=0)
            ax.spines["left"].set_visible(False)
            ax.set_xlim(np.floor(lo * 20) / 20 - 0.008, np.ceil(hi * 20) / 20 + 0.004)
            grid = np.arange(np.ceil(lo * 20) / 20, hi + 0.01, 0.05)
            # with leading zeros, four labels do not fit a panel: label every 0.1 and keep the 0.05 grid as minor ticks
            major = grid if len(grid) <= 3 else grid[np.isclose(np.round(grid * 10) / 10, grid)]
            ax.set_xticks(major)
            ax.set_xticks(grid, minor=True)
            ax.tick_params(axis="x", which="minor", length=1.2)
            ax.xaxis.set_major_formatter(plt.FuncFormatter(S.fmt_tick))
            ax.grid(axis="x", which="both", color="#EFEFEF", lw=0.5)
            ax.set_axisbelow(True)
            ax.set_title(f"n = {n}", fontsize=S.FS_SMALL, color=S.SOFT, pad=2)
            if j == 0 and k == 0:
                ax.get_yticklabels()[-1].set_fontweight("bold")
                ax_a = ax
        xc = (x0 + j * (2 * w + g1 + g2) + w + g1 / 2) / W_IN
        fig.text(xc, 1 - (top - 0.2) / H_IN, S.SETTING[s], ha="center", va="bottom", fontsize=S.FS_TITLE)
    fig.text((x0 + 1.5 * (2 * w + g1) + g2) / W_IN, 1 - (top + h + 0.24) / H_IN, "Task-averaged AUC", ha="center",
             va="top", fontsize=S.FS)
    handles = [Line2D([], [], marker=mk, color=col, ls="none", ms=ms, mec="white" if m == "E_if3_cap" else col, mew=0.35,
                      label=lab) for m, (lab, col, mk, ms) in reversed(list(METH.items()))]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.54, 1.0), ncol=6, fontsize=S.FS_SMALL,
               columnspacing=1.0)
    S.letter(fig, ax_a, "a", x=0.0, y=1 - 0.42 / H_IN)

    # ------------------------------------------------------------------------------------- (b) advantage heat map
    COMP = [("E_uni_cap", "Mean pooling"), ("ABMIL", "ABMIL"), ("CLAM_SB", "CLAM-SB"), ("TransMIL", "TransMIL"),
            ("STAMP", "STAMP-style"), ("ABMIL_T", "Tissue-informed ABMIL†")]
    FAM = {("E_uni_cap", "tcga"): ("MEANPOOL", "MeanPool"), ("E_uni_cap", "sr386"): ("MEANPOOL", "MeanPool"),
           ("E_uni_cap", "tcga_to_sr386"): ("TRANSFER", "MeanPool")}
    for m in ("ABMIL", "CLAM_SB", "TransMIL", "STAMP"):
        FAM.update({(m, "tcga"): ("P1", m), (m, "sr386"): ("P1", m), (m, "tcga_to_sr386"): ("TRANSFER", m)})
    for s in SET:
        FAM[("ABMIL_T", s)] = ("TI" if s != "tcga_to_sr386" else "TI_transfer", "mean2:if3cap-ABMIL_T")
    N = 100
    M = np.full((len(ROWS), len(COMP) * 3), np.nan)
    sig = np.zeros_like(M, dtype=bool)
    for ci, (m, _) in enumerate(COMP):
        for si, s in enumerate(SET):
            c = ci * 3 + si
            for ri, e in enumerate(ROWS):
                fam = "abs_two" if m == "ABMIL_T" else "abs_five"
                if m == "ABMIL_T" and e not in ("uni_v2", "gigapath", "mean"):
                    continue
                a = t[(t.family == fam) & (t.contrast == "E_if3_cap") & (t.setting == s) & (t.n == N) & (t.fm == e)]
                b = t[(t.family == fam) & (t.contrast == m) & (t.setting == s) & (t.n == N) & (t.fm == e)]
                M[ri, c] = a.est.iloc[0] - b.est.iloc[0]
            fam, con = FAM[(m, s)]
            r = t[(t.family == fam) & (t.contrast == con) & (t.setting == s) & (t.n == N)]
            sig[-1, c] = r.lo.iloc[0] > 0
    ax = box(fig, x0, 2.6, 5.25, 1.15)
    yy = [rowy(e) for e in ROWS]
    for (ri, ci), v in np.ndenumerate(M):
        y = yy[ri]
        if np.isnan(v):
            ax.add_patch(plt.Rectangle((ci - 0.5, y - 0.5), 1, 1, facecolor="white", hatch="//////", edgecolor="#E4E4E4",
                                       lw=0))
            continue
        ax.add_patch(plt.Rectangle((ci - 0.5, y - 0.5), 1, 1, facecolor=S.DIV((v + 0.1) / 0.2), edgecolor="white", lw=0.6))
        ax.text(ci, y, S.fmt_d(v) + ("*" if sig[ri, ci] else ""), ha="center", va="center", fontsize=5.0,
                color="white" if v > 0.062 else S.INK, fontweight="bold" if ROWS[ri] == "mean" else "normal")
    for k in range(1, len(COMP)):
        ax.axvline(k * 3 - 0.5, color="white", lw=3)
    ax.set_xlim(-0.5, len(COMP) * 3 - 0.5)
    ax.set_ylim(yy[-1] + 0.5, -0.5)
    ax.set_yticks(yy)
    ax.set_yticklabels(names)
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.set_xticks(range(len(COMP) * 3))
    ax.set_xticklabels(["TCGA", "SR386", "T→S"] * len(COMP), fontsize=5.0, color=S.SOFT)
    ax.tick_params(length=0)
    for sp_ in ax.spines.values():
        sp_.set_visible(False)
    for ci, (_, lab) in enumerate(COMP):
        ax.text(ci * 3 + 1, -0.62, lab, ha="center", va="bottom", fontsize=S.FS_SMALL)
    ax.text(-0.5, -1.35, "Stratified readout − comparator (n = 100)", fontsize=S.FS_TITLE, va="bottom")
    cax = box(fig, x0 + 5.38, 2.72, 0.07, 0.9)
    cb = plt.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(-0.1, 0.1), cmap=S.DIV), cax=cax)
    cb.set_ticks([-0.1, 0, 0.1])
    cb.set_ticklabels(["−0.10", "0", "0.10"])
    cb.ax.tick_params(labelsize=S.FS_SMALL, length=1.5, width=0.4)
    cb.outline.set_linewidth(0.4)
    cb.set_label("Δ AUC", fontsize=S.FS_SMALL, labelpad=2)
    S.letter(fig, ax, "b", x=0.0, y=1 - 2.3 / H_IN)

    # ------------------------------------------------------------------------- (c) readout choice vs encoder choice
    ctop, ch = 4.42, 0.92
    for j, s in enumerate(SET):
        ax = box(fig, x0 + j * 0.95, ctop, 0.62, ch)
        for e in S.ENC_ORDER:
            ys = [ab[(ab.contrast == a) & (ab.setting == s) & (ab.n == 100) & (ab.fm == e)].est.iloc[0]
                  for a in ("E_uni_cap", "E_if3_cap")]
            ax.plot([0, 1], ys, "-", color=S.ENC_COL[e], lw=0.9, alpha=0.9)
            ax.plot([0, 1], ys, "o", color=S.ENC_COL[e], ms=2.6, mec="white", mew=0.3)
        ax.set_title(S.SETTING[s], fontsize=S.FS_SMALL, pad=3)
        ax.set_xlim(-0.3, 1.3)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Mean\npooling", "Strati-\nfied"], fontsize=5.0)
        ax.get_xticklabels()[1].set_color(S.PLUM)
        ax.set_ylim(0.565, 0.765)
        ax.set_yticks([0.6, 0.65, 0.7, 0.75])
        ax.yaxis.set_major_formatter(plt.FuncFormatter(S.fmt_tick))
        if j == 0:
            ax.set_ylabel("AUC (n = 100)")
            ax_c = ax
        else:
            ax.set_yticklabels([])
    fig.legend(handles=[Line2D([], [], color=S.ENC_COL[e], marker="o", ms=2.6, lw=0.9, label=S.ENC_NAME[e])
                        for e in S.ENC_ORDER], loc="upper left", bbox_to_anchor=((x0 - 0.1) / W_IN, 1 - (ctop + ch + 0.33) / H_IN),
               ncol=3, fontsize=5.2, columnspacing=0.7, handlelength=1.1)
    S.letter(fig, ax_c, "c", x=0.0, y=1 - (ctop - 0.42) / H_IN)
    fig.text(0.0 + 0.12 / W_IN, 1 - (ctop - 0.42) / H_IN, "", fontsize=1)

    ax = box(fig, 4.12, ctop, 2.25, ch)
    Q = [("gain", "Readout gain", S.PLUM, 3.8),
         ("enc_range", "Encoder range", "#5E5E62", 3.2),
         ("enc_pair", "Mean pairwise encoder difference", "#B4B4B8", 3.2)]
    r100 = re[re.n == 100]
    for i, s in enumerate(SET):
        for k, (q, lab, col, ms) in enumerate(Q):
            r = r100[(r100.setting == s) & (r100.quantity == q)].iloc[0]
            S.pointci(ax, r.est, i + (k - 1) * 0.24, r.lo, r.hi, col, ms=ms, lw=1.2, alpha_ci=0.5)
    S.zero(ax, "x")
    ax.set_yticks(range(3))
    ax.set_yticklabels([S.SETTING[s] for s in SET])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(2.5, -0.5)
    ax.set_xlim(-0.002, 0.11)
    ax.set_xticks([0, 0.05, 0.10])
    ax.xaxis.set_major_formatter(plt.FuncFormatter(S.fmt_tick))
    ax.set_xlabel("Δ AUC")
    ax.legend(handles=[Line2D([], [], marker="o", color=c, ms=m - 0.6, lw=1.0, label=l) for _, l, c, m in Q],
              loc="lower left", bbox_to_anchor=(-0.3, 0.98), ncol=3, fontsize=5.0, handlelength=1.0, borderaxespad=0.1, columnspacing=0.6)
    ax.text(-0.3, 1.0 + 0.24 / ch, "Readout vs encoder effect (n = 100)", transform=ax.transAxes, fontsize=S.FS_TITLE,
            va="bottom")

    # -------------------------------------------------------------------------------------- (d) cost per fitted model
    items = [("Stratified readout (CPU)", st["ridge_fit_median"], S.PLUM)] + [
        (f"{lab} (GPU)", st["mil_median"][k], "#B9B9BD") for lab, k in
        (("ABMIL", "ABMIL"), ("CLAM-SB", "CLAM_SB"), ("TransMIL", "TransMIL"), ("STAMP-style", "STAMP"),
         ("Tissue-informed ABMIL", "ABMIL_T"))]
    ax = box(fig, 4.25, 5.78, 1.45, 0.52)
    ys = np.arange(len(items))
    ax.barh(ys, [v for _, v, _ in items], color=[c for *_, c in items], height=0.62)
    for yv, (_, v, c) in zip(ys, items):
        ax.text(v * 1.25, yv, (f"{v:.4f} s" if v < 0.01 else f"{v:.1f} s"), va="center", fontsize=5.0,
                color=S.PLUM if c == S.PLUM else S.SOFT)
    ax.set_xscale("log")
    ax.set_yticks(ys)
    ax.set_yticklabels([lb for lb, _, _ in items], fontsize=5.0)
    ax.get_yticklabels()[0].set_color(S.PLUM)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(items) - 0.5, -0.5)
    ax.set_xlim(st["ridge_fit_median"] / 3, max(v for _, v, _ in items) * 9)
    ax.tick_params(axis="x", which="minor", length=0)
    ax.set_xlabel("Seconds per fitted model", fontsize=S.FS_SMALL)
    S.letter(fig, ax, "d", x=2.95 / W_IN, y=1 - 5.72 / H_IN)
    S.save(fig, HERE, "fig2_benchmark")


if __name__ == "__main__":
    main()
