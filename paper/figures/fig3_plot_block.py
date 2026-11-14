# Fig. 3 (executed from fig23_plot.py, which defines t, HERE, OURS, OURS_LIGHT, SET, ENC, save, letter).
# Per-encoder decomposition and controls; encoder-mean rows from fig23_data.csv, per-encoder rows from perfm.csv.
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

pf = pd.read_csv(os.path.join(HERE, "data", "perfm.csv"))
S3 = ["tcga", "sr386", "tcga_to_sr386"]
ROWS = ["uni_v2", "conch_v1", "conch_v15", "virchow2", "gigapath", "mean5"]
COMPS = {"D1_used-uni": ("Tissue selection", "#c9c9c9"), "D2_std-used": ("Composition\nstandardisation", OURS_LIGHT),
         "D3_comp-std": ("Tissue-specific\ncoefficients", OURS)}
N3 = 100


def val(fam_mean, fam_fm, con, e, s, n=N3):
    if e == "mean5":
        r = t[(t.family == fam_mean) & (t.contrast == con) & (t.setting == s) & (t.n == n) & (t.fm == "mean5")]
    else:
        r = pf[(pf.family == fam_fm) & (pf.contrast == con) & (pf.setting == s) & (pf.n == n) & (pf.fm == e)]
    return r.iloc[0]


fig = plt.figure(figsize=(7.2, 5.6))
ylab = [ENC[e] if e != "mean5" else "Encoder mean" for e in ROWS]
ypos = [len(ROWS) - 1 - i + (0 if e != "mean5" else -0.3) for i, e in enumerate(ROWS)]
# (a) stacked decomposition per encoder
letter(fig, 0.0, 0.995, "a")
for j, s in enumerate(S3):
    ax = fig.add_axes([0.13 + j * 0.29, 0.58, 0.25, 0.36])
    for e, y in zip(ROWS, ypos):
        if e == "mean5":
            ax.axhspan(y - 0.45, y + 0.45, color="#f2f2f2", zorder=0, lw=0)
        pos = neg = tot = 0.0
        for c, (lab, col) in COMPS.items():
            v = float(val("fig3a_chain", "decomp", c, e, s).est)
            tot += v
            left = pos if v >= 0 else neg
            ax.barh(y, v, left=left, height=0.6, color=col, edgecolor="white", lw=0.3)
            if v >= 0:
                pos += v
            else:
                neg += v
        ax.plot([tot, tot], [y - 0.38, y + 0.38], color="black", lw=1.0)
    ax.axvline(0, color="#555555", lw=0.5)
    ax.set_yticks(ypos)
    ax.set_yticklabels(ylab if j == 0 else [])
    if j == 0:
        ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.set_xlim(-0.02, 0.075)
    ax.set_xticks([0, 0.025, 0.05, 0.075])
    ax.set_xticklabels(["0", ".025", ".05", ".075"])
    ax.set_title(SET[s], fontsize=7, pad=3)
    ax.set_ylim(-0.9, len(ROWS) - 0.5)
fig.text(0.55, 0.535, "Δ AUC over mean pooling (n = 100)", ha="center", va="top")
fig.legend(handles=[Patch(color=col, label=lab.replace("\n", " ")) for lab, col in COMPS.values()] + [Line2D([], [], color="black", lw=1.0, label="Total")],
           loc="upper center", bbox_to_anchor=(0.55, 1.035), ncol=4, frameon=False, fontsize=6)

# (b) components per encoder, heat map with simultaneous-interval marks
letter(fig, 0.0, 0.48, "b")
cm = LinearSegmentedColormap.from_list("gain", ["#b2182b", "#f7f7f7", "#e5f0e7", OURS], N=256)
M = np.full((len(ROWS), 9), np.nan)
SIG = np.zeros_like(M, dtype=bool)
for ci, c in enumerate(COMPS):
    for si, s in enumerate(S3):
        for ri, e in enumerate(ROWS):
            r = val("fig3a_chain", "decomp", c, e, s)
            M[ri, ci * 3 + si] = r.est
            SIG[ri, ci * 3 + si] = r.lo > 0
ax = fig.add_axes([0.13, 0.05, 0.5, 0.36])
im = ax.imshow(M, cmap=cm, vmin=-0.05, vmax=0.05, aspect="auto")
for (ri, ci), v in np.ndenumerate(M):
    ax.text(ci, ri, f"{v:+.3f}".replace("0.", ".") + ("*" if SIG[ri, ci] else ""), ha="center", va="center", fontsize=4.8,
            fontweight="bold" if ri == len(ROWS) - 1 else "normal", color="white" if v > 0.035 else "black")
for k in (3, 6):
    ax.axvline(k - 0.5, color="white", lw=2)
ax.axhline(len(ROWS) - 1.5, color="white", lw=2)
ax.set_yticks(range(len(ROWS)))
ax.set_yticklabels(ylab)
ax.get_yticklabels()[-1].set_fontweight("bold")
ax.set_xticks(range(9))
ax.set_xticklabels(["TCGA", "SR386", "T→S"] * 3, fontsize=5.5)
ax.tick_params(length=0)
for sp in ax.spines.values():
    sp.set_visible(False)
for ci, (lab, _) in enumerate(COMPS.values()):
    ax.text(ci * 3 + 1, -0.75, lab, ha="center", va="bottom", fontsize=6)

# (c) controls per encoder against mean pooling
letter(fig, 0.66, 0.48, "c")
CT = {"standardised-mean": ("Tissue-standardised", OURS_LIGHT, "D"), "stratified4-mean": ("Tissue-stratified", OURS, "D"),
      "shuffled-mean": ("Shuffled strata", "#555555", "s"), "regadj-mean": ("Regression-adjusted", "#c28a3a", "^")}
ax = fig.add_axes([0.80, 0.05, 0.19, 0.36])
ax.axvline(0, color="#555555", lw=0.5, ls=(0, (2, 2)))
yy = []
for si, s in enumerate(S3):
    for ei, e in enumerate(ROWS):
        y = (len(S3) - 1 - si) * 7.5 + (len(ROWS) - 1 - ei) + (0 if e != "mean5" else -0.3)
        yy.append((y, s, e))
        for c, (lab, col, mk) in CT.items():
            r = val("fig3b_controls", "controls", c, e, s)
            ax.plot(r.est, y, mk, color=col, ms=2.6 if e != "mean5" else 3.4, mec="white" if mk == "D" else col, mew=0.3)
SHORT = {"uni_v2": "UNI2-h", "conch_v1": "CONCH v1", "conch_v15": "CONCH v1.5", "virchow2": "Virchow2", "gigapath": "GigaPath", "mean5": "Mean"}
ax.set_yticks([y for y, _, _ in yy])
ax.set_yticklabels([SHORT[e] for _, _, e in yy], fontsize=4.6)
for tl, (_, _, e) in zip(ax.get_yticklabels(), yy):
    if e == "mean5":
        tl.set_fontweight("bold")
for si, s in enumerate(S3):
    ax.text(-0.62, (len(S3) - 1 - si) * 7.5 + 2.4, SET[s], transform=ax.get_yaxis_transform(), rotation=90,
            ha="center", va="center", fontsize=6)
ax.set_xlim(-0.045, 0.09)
ax.set_xticks([-0.03, 0, 0.03, 0.06])
ax.set_xticklabels(["−.03", "0", ".03", ".06"])
ax.set_xlabel("Δ AUC over mean pooling")
for si in range(1, len(S3)):
    ax.axhline((len(S3) - si) * 7.5 - 1.6, color="#dddddd", lw=0.5)
ax.legend(handles=[Line2D([], [], marker=mk, color=col, ls="none", ms=3, label=lab) for lab, col, mk in CT.values()],
          loc="upper center", bbox_to_anchor=(0.45, 1.2), frameon=False, ncol=2, fontsize=5.5, handletextpad=0.2, columnspacing=0.6)
save(fig, "fig3_decomposition")
