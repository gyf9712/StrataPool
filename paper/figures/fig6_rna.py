#!/usr/bin/env python
"""Fig. 6: tumour biology recovered from tissue-structured representations and its reuse (summaries only; compute node).

(a) TCGA, UNI2-h, site-held-out Pearson r of predicted with measured RNA targets, mean pooling vs tissue-stratified,
    95% intervals as stored.
(b) SR386 endpoints: AUC difference against mean pooling for B (stratified), C (six Hallmark scores) and C_int
    (16 tumour-intrinsic targets), encoder mean, simultaneous 95% intervals as stored; right, C_int - B from the same
    family as C_int.
(c) Task level C_int - B (encoder mean, point estimates).
"""
import os

import pandas as pd
from matplotlib.lines import Line2D

import figstyle as S
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(os.path.dirname(os.path.dirname(HERE)), "results/rna_programs")
GROUPS = [("Hallmark", [("program", "proliferation", "Proliferation"), ("program", "myc", "MYC"),
                        ("program", "emt", "EMT"), ("program", "hypoxia", "Hypoxia")]),
          ("CRIS", [("target", f"cris_{c}", f"CRIS-{c}") for c in "ABCDE"]),
          ("Drug-target genes", [("target", "tyms", "TYMS"), ("target", "top1", "TOP1")])]
W, H = S.FULL_W, 4.1


def box(fig, x, y, w, h):
    return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])


def values(prog, intr, setting):
    out = []
    for g, rows in GROUPS:
        for kind, key, lab in rows:
            t, col = (prog, "program") if kind == "program" else (intr, "target")
            for rep in ("mean", "stratified"):
                r = t[(t.setting == setting) & (t.representation == rep) & (t[col] == key) & (t.metric == "pearson")].iloc[0]
                out.append(dict(group=g, label=lab, rep=rep, est=r.est, lo=r.lo, hi=r.hi))
    return pd.DataFrame(out)


def main():
    S.apply()
    prog, intr = pd.read_csv(os.path.join(RES, "validation.csv")), pd.read_csv(os.path.join(RES, "validation_intrinsic.csv"))
    c1, c2 = pd.read_csv(os.path.join(RES, "sr386_transfer_contrasts.csv")), pd.read_csv(os.path.join(RES, "sr386_transfer_contrasts_v2.csv"))
    tasks = pd.read_csv(os.path.join(RES, "sr386_transfer_tasks.csv"))
    d = values(prog, intr, "tcga|uni_v2")
    fig = plt.figure(figsize=(W, H))

    # ------------------------------------------------------------------------------------------ (a) recovery, TCGA
    ax = box(fig, 0.95, 0.42, 1.75, 3.3)
    y, ticks, labs = 0.0, [], []
    for gi, (g, rows) in enumerate(GROUPS):
        if gi:
            ax.axhline(y - 0.35, color="#E6E6E6", lw=0.6, zorder=0)
        ax.text(-0.52, y + (len(rows) - 1) / 2, g, transform=ax.get_yaxis_transform(), rotation=90, ha="center",
                va="center", fontsize=S.FS_SMALL, color=S.SOFT, fontweight="bold")
        for _, _, lab in rows:
            for rep, dy, col in (("mean", -0.17, S.GREY), ("stratified", 0.17, S.PLUM)):
                r = d[(d.label == lab) & (d.rep == rep)].iloc[0]
                S.pointci(ax, r.est, y + dy, r.lo, r.hi, col, ms=3.3, lw=1.0)
            ticks.append(y)
            labs.append(lab)
            y += 1
        y += 0.3
    S.zero(ax, "x")
    ax.set_yticks(ticks)
    ax.set_yticklabels(labs)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(y - 0.6, -0.6)
    ax.set_xlim(-0.06, 0.86)
    ax.set_xticks([0, 0.25, 0.5, 0.75])
    ax.xaxis.set_major_formatter(plt.FuncFormatter(S.fmt_tick))
    ax.set_xlabel("Pearson r")
    S.title(ax, "Predicted vs measured expression, TCGA")
    ax.legend(handles=[Line2D([], [], marker="o", color=S.GREY, ms=3.3, lw=1.0, label="Mean pooling"),
                       Line2D([], [], marker="o", color=S.PLUM, ms=3.3, lw=1.0, label="Stratified")],
              loc="lower right", bbox_to_anchor=(1.03, -0.01), fontsize=S.FS_SMALL)
    S.letter(fig, ax, "a", x=0.0, y=1 - 0.2 / H)

    # -------------------------------------------------------------------------------- (b) downstream use, SR386
    ax = box(fig, 3.95, 0.42, 1.5, 1.45)
    arms = [("B", c1, "mean5 B-A", S.PLUM), ("C", c1, "mean5 C-A", S.AUX), ("C$_{int}$", c2, "mean5 Cint-A", S.MAGENTA)]
    S.zero(ax, "x")
    for k, (lab, tab, key, col) in enumerate(arms):
        for n, dy, filled in ((50, -0.17, False), (100, 0.17, True)):
            r = tab[(tab.contrast == key) & (tab.n == n)].iloc[0]
            S.pointci(ax, r.est, k + dy, r.lo, r.hi, col, filled=filled, ms=4.2, lw=1.5, alpha_ci=0.45)
    ax.set_yticks(range(3))
    ax.set_yticklabels([a[0] for a in arms], fontsize=S.FS)
    for tl, (_, _, _, col) in zip(ax.get_yticklabels(), arms):
        tl.set_color(col if col != S.AUX else "#6E6476")
        tl.set_fontweight("bold")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(2.5, -0.5)
    ax.set_xlim(-0.035, 0.13)
    ax.set_xticks([0, 0.05, 0.10])
    ax.xaxis.set_major_formatter(plt.FuncFormatter(S.fmt_tick))
    ax.set_xlabel("Δ AUC vs mean pooling")
    S.title(ax, "Predicted programs as features, SR386")
    ax.legend(handles=S.nhandles(S.SOFT), loc="upper right", bbox_to_anchor=(1.02, 1.02), fontsize=S.FS_SMALL,
              handletextpad=0.2)
    S.letter(fig, ax, "b", x=3.15 / W, y=1 - 0.2 / H)
    axi = box(fig, 5.62, 0.42, 0.75, 1.45)
    S.zero(axi, "x")
    for n, yy, filled in ((50, 1.83, False), (100, 2.17, True)):
        r = c2[(c2.contrast == "mean5 Cint-B") & (c2.n == n)].iloc[0]
        S.pointci(axi, r.est, yy, r.lo, r.hi, S.MAGENTA, filled=filled, ms=4.2, lw=1.5, alpha_ci=0.45)
        axi.text(r.hi + 0.004, yy, S.fmt_d(r.est), fontsize=S.FS_SMALL, va="center", color=S.MAGENTA, fontweight="bold")
    axi.set_ylim(2.5, -0.5)
    axi.set_yticks([])
    axi.spines["left"].set_visible(False)
    axi.set_xlim(-0.02, 0.105)
    axi.set_xticks([0, 0.05])
    axi.xaxis.set_major_formatter(plt.FuncFormatter(S.fmt_tick))
    axi.set_xlabel("C$_{int}$ − B")
    axi.set_title("Increment", fontsize=S.FS_SMALL, color=S.MAGENTA, pad=4)

    # ------------------------------------------------------------------------------------------ (c) per endpoint
    ax = box(fig, 3.95, 2.55, 2.42, 1.17)
    rows = [("MSI_or_dMMR", "MSI/dMMR"), ("BRAF_V600E", "BRAF"), ("KRAS_hotspot", "KRAS"), ("node_positive", "Nodal"),
            ("right_sided", "Right-sided")]
    S.zero(ax, "x")
    yv = [0, 1, 2, 3.4, 4.4]
    for (key, lab), y in zip(rows, yv):
        v50 = tasks[(tasks.task == key) & (tasks.n == 50)]["Cint-B"].iloc[0]
        v100 = tasks[(tasks.task == key) & (tasks.n == 100)]["Cint-B"].iloc[0]
        ax.plot([v50, v100], [y, y], color=S.MAGENTA, lw=1.0, alpha=0.35, zorder=2)
        ax.plot(v50, y, "o", ms=4.0, mfc="white", mec=S.MAGENTA, mew=0.8, zorder=3)
        ax.plot(v100, y, "o", ms=4.0, mfc=S.MAGENTA, mec=S.MAGENTA, mew=0.8, zorder=3)
    ax.axhline(2.7, color="#E6E6E6", lw=0.6, zorder=0)
    for txt, yy in (("molecular", 1.0), ("clinical", 3.9)):
        ax.text(1.0, yy, txt, transform=ax.get_yaxis_transform(), fontsize=S.FS_SMALL, color=S.SOFT, ha="right",
                va="center", style="italic")
    ax.set_yticks(yv)
    ax.set_yticklabels([l for _, l in rows])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(4.9, -0.5)
    ax.set_xlim(-0.03, 0.12)
    ax.set_xticks([0, 0.05, 0.10])
    ax.xaxis.set_major_formatter(plt.FuncFormatter(S.fmt_tick))
    ax.set_xlabel("Δ AUC, C$_{int}$ − B")
    S.title(ax, "Per endpoint")
    S.letter(fig, ax, "c", x=3.15 / W, y=1 - 2.35 / H)
    S.save(fig, HERE, "fig6_rna")


if __name__ == "__main__":
    main()
