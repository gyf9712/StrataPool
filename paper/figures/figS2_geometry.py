#!/usr/bin/env python
"""Supplementary Fig. S2: label-free embedding diagnostics against the gains of stratification, per encoder (n = 100).
Top row: pre-specified question (standardisation-displacement variance ratio vs composition-standardisation component).
Bottom row: post hoc (ratio vs total gain of the four-stratum readout; composition R^2 of leading PCs vs TCGA total gain).
Top right: per-encoder components in transfer. No fitted lines. Data: data/diagnostics.csv, data/perfm.csv."""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import figstyle as S

HERE = os.path.dirname(os.path.abspath(__file__))
dg = pd.read_csv(os.path.join(HERE, "data", "diagnostics.csv"))
pf = pd.read_csv(os.path.join(HERE, "data", "perfm.csv"))
S.apply()
ENC = {"uni_v2": "UNI2-h", "conch_v1": "CONCH v1", "conch_v15": "CONCH v1.5", "virchow2": "Virchow2", "gigapath": "Prov-GigaPath"}
COL = S.ENC_COL
MK = {"uni_v2": "o", "virchow2": "o", "gigapath": "o", "conch_v1": "^", "conch_v15": "^"}
SET = {"tcga": "TCGA", "sr386": "SR386", "tcga_to_sr386": "TCGA → SR386"}
N = 100


def get(fam, con, e, s):
    r = pf[(pf.family == fam) & (pf.contrast == con) & (pf.fm == e) & (pf.setting == s) & (pf.n == N)]
    return r.iloc[0]


def scatter(ax, xs, rows, ylab, xlab):
    S.zero(ax, "y")
    for e, x in xs.items():
        r = rows[e]
        ax.plot([x, x], [r.lo, r.hi], color=COL[e], lw=1.0, alpha=0.6, solid_capstyle="butt")
        ax.plot(x, r.est, MK[e], color=COL[e], ms=4, mec="white", mew=0.4)
    ax.set_xlabel(xlab)
    ax.set_ylabel(ylab)


fig, axes = plt.subplots(2, 3, figsize=(S.FULL_W, 4.4))
for j, s in enumerate(("tcga", "sr386")):
    cvs = {e: float(dg[(dg.cohort == s) & (dg.fm == e)].cvs.iloc[0]) for e in ENC}
    scatter(axes[0, j], cvs, {e: get("decomp", "D2_std-used", e, s) for e in ENC}, "Standardisation (Δ AUC)",
            "Displacement ratio")
    S.title(axes[0, j], SET[s] + "  ·  pre-specified")
    scatter(axes[1, j], cvs, {e: get("controls", "stratified4-mean", e, s) for e in ENC}, "Total gain (Δ AUC)",
            "Displacement ratio")
    S.title(axes[1, j], SET[s] + "  ·  post hoc")
# composition R^2 of leading PCs vs TCGA total gain (post hoc)
r2 = {e: float(dg[(dg.cohort == "tcga") & (dg.fm == e)].uni_R2_top5_wtd.iloc[0]) for e in ENC}
scatter(axes[1, 2], r2, {e: get("controls", "stratified4-mean", e, "tcga") for e in ENC}, "Total gain (Δ AUC)",
        "Composition R² (top-5 PCs)")
S.title(axes[1, 2], "TCGA  ·  post hoc")
# components per encoder in transfer
ax = axes[0, 2]
comps = [("D1_used-uni", "Tissue\nselection"), ("D2_std-used", "Composition\nstandardisation"), ("D3_comp-std", "Tissue-specific\ncoefficients")]
w = 0.15
for k, e in enumerate(ENC):
    for c, (con, _) in enumerate(comps):
        r = get("decomp", con, e, "tcga_to_sr386")
        x = c + (k - 2) * w
        ax.plot([x, x], [r.lo, r.hi], color=COL[e], lw=1.0, alpha=0.6, solid_capstyle="butt")
        ax.plot(x, r.est, MK[e], color=COL[e], ms=3.5, mec="white", mew=0.4)
S.zero(ax, "y")
ax.set_xticks(range(len(comps)))
ax.set_xticklabels([c[1] for c in comps], fontsize=5.5)
ax.set_ylabel("Δ AUC")
S.title(ax, "TCGA → SR386 components")
handles = [plt.Line2D([], [], marker=MK[e], color=COL[e], ls="none", ms=4, mec="white", mew=0.4, label=lab) for e, lab in ENC.items()]
handles += [plt.Line2D([], [], marker="o", color="#777777", ls="none", ms=4, label="self-supervised, images only"),
            plt.Line2D([], [], marker="^", color="#777777", ls="none", ms=4, label="vision–language")]
fig.legend(handles=handles, loc="upper center", ncol=7, frameon=False, bbox_to_anchor=(0.5, 1.08), fontsize=5.8, handletextpad=0.2, columnspacing=0.8)
fig.tight_layout(h_pad=1.2, w_pad=1.0)
for a in axes.flat:
    a.yaxis.set_major_formatter(plt.FuncFormatter(S.fmt_tick))
for a in list(axes[0, :2]) + list(axes[1, :]):
    a.xaxis.set_major_formatter(plt.FuncFormatter(S.fmt_tick))
for a, l in zip(axes.flat, "abcdef"):
    S.letter(fig, a, l, dx=-0.075, dy=0.012)
S.save(fig, HERE, "figS2_geometry")
