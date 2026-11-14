#!/usr/bin/env python
"""Fig. 4: exact tile- and stratum-level contributions on whole-slide images (Prov-GigaPath, TCGA-CRC, MSI/dMMR).
Assets made on HPC by fig4_interp_data.py (public TCGA slides; identifiers stay on HPC); per-encoder AUCs from
data/perfm.csv. Runs on a compute node.
"""
import json
import os

import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from PIL import Image

import figstyle as S
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
AS = os.path.join(HERE, "assets_fig4")
BLK = {"tum": ("Tumour", S.TISSUE["tumour"]), "str": ("Stroma", S.TISSUE["stroma"]), "oth": ("Other", S.TISSUE["other"]),
       "ft": ("Tumour interface", S.TISSUE["tumour interface"]), "fh": ("Host interface", S.TISSUE["host interface"])}
W, H = S.FULL_W, 6.8


def box(fig, x, y, w, h):
    return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])


def canvas(z, key, vmax, h, w):
    img = np.ones((h, w, 3))
    s = float(z["size"])
    cols = S.CONTRIB(TwoSlopeNorm(vcenter=0, vmin=-vmax, vmax=vmax)(np.clip(z[key], -vmax, vmax)))[:, :3]
    for (x0, y0), c in zip(z["xy"], cols):
        img[int(y0):int(y0 + s) + 1, int(x0):int(x0 + s) + 1] = c
    return img


def main():
    S.apply()
    summ = json.load(open(os.path.join(AS, "summary.json")))
    data = {tag: (np.asarray(Image.open(os.path.join(AS, f"thumb_{tag}.png")).convert("RGB")), np.load(os.path.join(AS, f"tiles_{tag}.npz")))
            for tag in ("msi", "mss")}
    vmax = {k: max(np.percentile(np.abs(z[k]), 99) for _, z in data.values()) for k in ("contrib_strat", "contrib_mean")}
    fig = plt.figure(figsize=(W, H))

    # --------------------------------------------------------------------------------------- (a) two held-out slides
    heads = [("H&E", S.INK), ("Mean pooling", "#6F6F73"), ("Tissue-stratified readout", S.PLUM)]
    lim = max(abs(v) for t2 in ("msi", "mss") for v in summ[t2]["stratum_contrib"].values()) * 1.12
    for r, (tag, lab) in enumerate((("msi", "MSI/dMMR"), ("mss", "Microsatellite stable"))):
        thumb, z = data[tag]
        h, w = thumb.shape[:2]
        sz = float(z["size"])
        x0c, y0c = max(int(z["xy"][:, 0].min()) - 15, 0), max(int(z["xy"][:, 1].min()) - 15, 0)
        x1c, y1c = min(int(z["xy"][:, 0].max() + sz) + 15, w), min(int(z["xy"][:, 1].max() + sz) + 15, h)
        ims = [thumb, canvas(z, "contrib_mean", vmax["contrib_mean"], h, w), canvas(z, "contrib_strat", vmax["contrib_strat"], h, w)]
        ims = [im[y0c:y1c, x0c:x1c] for im in ims]
        top = 0.42 + r * 1.42
        for c, im in enumerate(ims):
            ax = box(fig, 0.3 + c * 1.38, top, 1.32, 1.26)
            ax.imshow(im, interpolation="none" if c else "antialiased")
            ax.set_axis_off()
            if r == 0:
                ax.set_title(heads[c][0], fontsize=S.FS_TITLE, color=heads[c][1], pad=4,
                             fontweight="bold" if c == 2 else "normal")
            if c == 0:
                um = float(z["um_per_px"])
                hh = im.shape[0]
                ax.plot([30, 30 + 5000 / um], [hh - 25, hh - 25], color="black", lw=1.0, solid_capstyle="butt")
                ax.text(30 + 2500 / um, hh - 45, "5 mm", ha="center", va="bottom", fontsize=5.0)
                ax.text(-0.06, 0.5, lab, transform=ax.transAxes, rotation=90, ha="right", va="center", fontsize=S.FS,
                        fontweight="bold")
        ax = box(fig, 5.3, top + 0.14, 1.15, 0.98)
        sc = summ[tag]["stratum_contrib"]
        ks = list(BLK)
        ax.barh(range(len(ks)), [sc[k] for k in ks], color=[BLK[k][1] for k in ks], height=0.66)
        S.zero(ax, "x")
        ax.axvline(0, color="#9A9A9A", lw=0.6)
        ax.set_yticks(range(len(ks)))
        ax.set_yticklabels([BLK[k][0] for k in ks], fontsize=5.4)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.set_ylim(len(ks) - 0.5, -0.5)
        ax.set_xlim(-lim, lim)
        ax.set_xticks([-0.4, -0.2, 0, 0.2, 0.4])
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, p: "0" if v == 0 else ("−" if v < 0 else "") + f"{abs(v):.1f}"))
        if r == 0:
            ax.set_title("Stratum contributions", fontsize=S.FS_TITLE, pad=4)
            ax.set_xticklabels([])
        else:
            ax.set_xlabel("Contribution")
            ax_bars = ax
    cax = box(fig, 1.95, 3.2, 2.2, 0.06)
    cb = plt.colorbar(plt.cm.ScalarMappable(norm=TwoSlopeNorm(vcenter=0, vmin=-1, vmax=1), cmap=S.CONTRIB), cax=cax,
                      orientation="horizontal")
    cb.set_ticks([-1, 0, 1])
    cb.set_ticklabels(["toward MSS", "0", "toward MSI/dMMR"])
    cb.ax.tick_params(labelsize=5.2, length=1.5, width=0.4)
    cb.outline.set_linewidth(0.4)
    S.letter(fig, ax_bars, "a", x=0.0, y=1 - 0.3 / H)

    # -------------------------------------------------------------------------------- (b) cohort-level contributions
    d = pd.read_csv(os.path.join(AS, "strata_contrib.csv"))
    ax = box(fig, 0.55, 4.0, 3.15, 1.15)
    rng = np.random.default_rng(0)
    for i, k in enumerate(BLK):
        for lab, dx in ((0, -0.19), (1, 0.19)):
            col = "#A7A9AC" if lab == 0 else BLK[k][1]
            v = d.loc[d.label == lab, f"contrib_{k}"].dropna().values
            ax.plot(i + dx + rng.uniform(-0.09, 0.09, len(v)), v, "o", ms=1.3, color=col, alpha=0.35, mew=0, zorder=1)
            ax.boxplot([v], positions=[i + dx], widths=0.26, showfliers=False, patch_artist=True, zorder=2,
                       boxprops=dict(facecolor="none", edgecolor=col if lab else "#7D7D80", lw=0.8),
                       medianprops=dict(color=col if lab else "#5A5A5E", lw=1.3),
                       whiskerprops=dict(color=col if lab else "#7D7D80", lw=0.6), capprops=dict(lw=0))
    S.zero(ax, "y")
    ax.set_xticks(range(len(BLK)))
    ax.set_xticklabels([v[0].replace(" ", "\n") for v in BLK.values()], fontsize=S.FS_SMALL)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("Contribution")
    ax.set_xlim(-0.6, len(BLK) - 0.4)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(S.fmt_tick))
    S.title(ax, "Stratum contributions, all patients")
    ax.legend(handles=[Line2D([], [], marker="s", ls="none", mfc="none", mec="#7D7D80", ms=4, label="MSS"),
                       Line2D([], [], marker="s", ls="none", mfc="none", mec=S.TISSUE["tumour"], ms=4,
                              label="MSI/dMMR")],
              loc="upper right", bbox_to_anchor=(1.0, 1.12), ncol=2, fontsize=5.2)
    S.letter(fig, ax, "b", x=0.0, y=1 - 3.75 / H)

    # ---------------------------------------------------------------------------- (c) AUC per encoder, paired
    pf = pd.read_csv(os.path.join(HERE, "data", "perfm.csv"))
    ms = pf[pf.family == "msi"]
    ax = box(fig, 4.75, 4.0, 1.0, 1.15)
    for i, e in enumerate(S.ENC_ORDER):
        a_s = ms[(ms.fm == e) & (ms.contrast == "stratified")].est.iloc[0]
        a_m = ms[(ms.fm == e) & (ms.contrast == "mean")].est.iloc[0]
        ax.plot([a_m, a_s], [i, i], color="#E4D8E4", lw=2.0, solid_capstyle="round", zorder=1)
        ax.plot(a_m, i, "s", color=S.GREY, ms=3.4, zorder=2)
        ax.plot(a_s, i, "D", color=S.PLUM, ms=3.8, mec="white", mew=0.3, zorder=3)
    ax.set_yticks(range(5))
    ax.set_yticklabels([S.ENC_NAME[e] for e in S.ENC_ORDER], fontsize=S.FS_SMALL)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(4.5, -0.6)
    ax.set_xlim(0.69, 0.89)
    ax.set_xticks([0.7, 0.75, 0.8, 0.85])
    ax.xaxis.set_major_formatter(plt.FuncFormatter(S.fmt_tick))
    ax.grid(axis="x", color="#F0F0F0", lw=0.5)
    ax.set_axisbelow(True)
    ax.set_xlabel("AUC")
    S.title(ax, "Readout AUC")
    ax.legend(handles=[Line2D([], [], marker="s", ls="none", color=S.GREY, ms=3.4, label="Mean pooling"),
                       Line2D([], [], marker="D", ls="none", color=S.PLUM, ms=3.8, mec="white", mew=0.3,
                              label="Tissue-stratified")],
              loc="upper left", bbox_to_anchor=(-0.05, -0.32), ncol=1, fontsize=5.2)
    S.letter(fig, ax, "c", x=3.95 / W, y=1 - 3.75 / H)

    # ------------------------------------------------------------------------ (d) AUC of each stratum contribution
    M = np.array([[ms[(ms.fm == e) & (ms.contrast == f"stratum_{k}")].est.iloc[0] for k in BLK] for e in S.ENC_ORDER])
    ax = box(fig, 1.15, 5.9, 2.55, 0.8)
    for (ri, ci), v in np.ndenumerate(M):
        ax.add_patch(plt.Rectangle((ci - 0.5, ri - 0.5), 1, 1, facecolor=S.SEQ((v - 0.5) / 0.45), edgecolor="white", lw=0.6))
        ax.text(ci, ri, f"{v:.2f}", ha="center", va="center", fontsize=5.0, color="white" if v > 0.78 else S.INK)
    ax.set_xlim(-0.5, 4.5)
    ax.set_ylim(4.5, -0.5)
    ax.set_xticks(range(len(BLK)))
    ax.set_xticklabels([v[0].replace(" ", "\n") for v in BLK.values()], fontsize=5.2)
    ax.xaxis.tick_top()
    ax.set_yticks(range(5))
    ax.set_yticklabels([S.ENC_NAME[e] for e in S.ENC_ORDER], fontsize=S.FS_SMALL)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cax = box(fig, 3.8, 5.93, 0.06, 0.72)
    cb = plt.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0.5, 0.95), cmap=S.SEQ), cax=cax)
    cb.set_ticks([0.5, 0.7, 0.9])
    cb.set_ticklabels(["0.50", "0.70", "0.90"])
    cb.ax.tick_params(labelsize=5.2, length=1.5, width=0.4)
    cb.outline.set_linewidth(0.4)
    cb.set_label("AUC, stratum alone", fontsize=5.2)
    S.letter(fig, ax, "d", x=0.0, y=1 - 5.55 / H)
    S.save(fig, HERE, "fig4_interpretability")


if __name__ == "__main__":
    main()
