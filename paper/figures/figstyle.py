"""Shared figure style for the manuscript (all main and supplementary figures).

One import gives every plotting script the same typography, colour semantics, interval style, panel labels and export.
Colours encode method identity, not panels: the tissue-stratified readout is always PLUM, mean pooling always GREY.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

# ----------------------------------------------------------------------------------------------------------- sizes
MM = 1 / 25.4
FULL_W = 165 * MM          # manuscript text width; figures are placed at 100% (no rescaling of type)
HALF_W = 88 * MM           # single column
FS = 6.5                   # base font size (pt) at final print size
FS_SMALL = 5.6             # tick labels, value labels
FS_TITLE = 7               # panel titles
FS_LETTER = 9              # panel letters
LW = 0.6                   # axes and interval lines
MS = 3.6                   # marker size

# --------------------------------------------------------------------------------------------------------- colours
GREY = "#A7A9AC"           # mean pooling / conventional baseline
PLUM = "#713B70"           # tissue-stratified readout (main method)
LILAC = "#AC82B5"          # tissue-standardised mean
BURGUNDY = "#B54770"       # tumour-only representation
MAGENTA = "#8E285B"        # tumour-intrinsic RNA-guided representation (C_int)
TEAL = "#4B918A"           # unsupervised prototype controls
AUX = "#9C91A5"            # auxiliary methods (e.g. Hallmark scores C, four strata)
MIL = "#6F6F73"            # learned aggregation (MIL) comparators
REF = "#C8C8C8"            # reference / zero lines
INK = "#262626"            # text and axes
SOFT = "#6B6B6B"           # secondary text

# components of the ordered decomposition (sequential lightness within the plum family, grey for selection)
COMP = {"selection": "#CFCBD3", "standardisation": "#B892BE", "coefficients": "#5E2F5D"}

# tissue groups (semantic, unchanged across figures)
TISSUE = {"tumour": "#8C2A45", "stroma": "#DE8A6A", "immune": "#433F8C", "other": "#77A3BA",
          "interface": "#E3BE55", "tumour interface": "#E3BE55", "host interface": "#B39A4A"}

# encoders (qualitative, muted, distinct from the method colours)
ENC_ORDER = ["uni_v2", "conch_v1", "conch_v15", "virchow2", "gigapath"]
ENC_NAME = {"uni_v2": "UNI2-h", "conch_v1": "CONCH v1", "conch_v15": "CONCH v1.5", "virchow2": "Virchow2",
            "gigapath": "Prov-GigaPath"}
ENC_COL = {"uni_v2": "#2F5D87", "conch_v1": "#C0803A", "conch_v15": "#E0B567", "virchow2": "#4E9A8C",
           "gigapath": "#8C8F3C"}

# sequential plum map for magnitudes, diverging map for signed values centred at zero
SEQ = LinearSegmentedColormap.from_list("plum_seq", ["#FBF8FB", "#E7D6E8", "#C49BC6", "#8E5A8E", "#4D1F4C"])
DIV = LinearSegmentedColormap.from_list("plum_div", ["#3B6E8F", "#9DBBD0", "#F7F7F7", "#C9A3C9", "#5E2459"])
CONTRIB = plt.get_cmap("RdBu_r")   # spatial contributions: blue toward negative class, red toward positive class

SETTING = {"tcga": "TCGA", "sr386": "SR386", "tcga_to_sr386": "TCGA → SR386", "cptac": "TCGA → CPTAC"}


def apply():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "Nimbus Sans", "TeX Gyre Heros", "DejaVu Sans"],
        "font.size": FS, "axes.titlesize": FS_TITLE, "axes.labelsize": FS, "xtick.labelsize": FS_SMALL,
        "ytick.labelsize": FS_SMALL, "legend.fontsize": FS_SMALL, "axes.linewidth": LW, "axes.edgecolor": INK,
        "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "text.color": INK,
        "xtick.major.width": LW, "ytick.major.width": LW, "xtick.major.size": 2.2, "ytick.major.size": 2.2,
        "xtick.major.pad": 1.8, "ytick.major.pad": 1.8, "axes.labelpad": 2.5, "axes.titlepad": 4,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False, "legend.frameon": False,
        "legend.handlelength": 1.4, "legend.handletextpad": 0.4, "legend.columnspacing": 1.2,
        "lines.linewidth": LW, "lines.markersize": MS, "patch.linewidth": 0.4,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "mathtext.default": "regular",
        "savefig.dpi": 600, "figure.dpi": 150,
    })


def font_report():
    from matplotlib import font_manager
    return font_manager.findfont(font_manager.FontProperties(family=plt.rcParams["font.sans-serif"]))


def letter(fig, ax, s, dx=-0.0, dy=0.0, x=None, y=None):
    """Bold lowercase panel letter at the top-left of an axes (figure coordinates)."""
    bb = ax.get_position()
    fig.text(bb.x0 + dx if x is None else x, bb.y1 + dy if y is None else y, s, fontsize=FS_LETTER,
             fontweight="bold", va="bottom", ha="left", color="black")


def title(ax, s, sub=None, loc="left"):
    ax.set_title(s, fontsize=FS_TITLE, loc=loc, pad=4 if sub is None else 11, color=INK)
    if sub:
        ax.text(0 if loc == "left" else 0.5, 1.012, sub, transform=ax.transAxes, fontsize=FS_SMALL, color=SOFT,
                ha=loc if loc != "center" else "center", va="bottom")


def zero(ax, axis="x", v=0.0):
    (ax.axvline if axis == "x" else ax.axhline)(v, color=REF, lw=0.7, zorder=0)


def pointci(ax, x, y, lo, hi, color, horizontal=True, filled=True, ms=MS, lw=0.9, marker="o", z=3, alpha_ci=0.55):
    """Estimate with interval: interval drawn in the same hue at lower weight, marker on top."""
    if horizontal:
        ax.plot([lo, hi], [y, y], color=color, lw=lw, alpha=alpha_ci, solid_capstyle="butt", zorder=z)
    else:
        ax.plot([x, x], [lo, hi], color=color, lw=lw, alpha=alpha_ci, solid_capstyle="butt", zorder=z)
    ax.plot(x, y, marker, ms=ms, mfc=color if filled else "white", mec=color, mew=0.8, zorder=z + 1)


def nhandles(color=INK):
    return [Line2D([], [], marker="o", ls="none", ms=MS, mfc="white", mec=color, mew=0.8, label="n = 50"),
            Line2D([], [], marker="o", ls="none", ms=MS, mfc=color, mec=color, mew=0.8, label="n = 100")]


def fmt_d(v, plus=False):
    """AUC differences in the manuscript's number style (as in the tables): 0.040, −0.012, 0.000."""
    s = f"{abs(v):.3f}"
    if round(v, 3) == 0:
        return s
    return ("+" if v > 0 and plus else ("−" if v < 0 else "")) + s


def fmt_tick(v, pos=None):
    """Axis ticks with leading zero and true minus: 0.05, −0.02, 0."""
    if abs(v) < 1e-9:
        return "0"
    s = f"{abs(v):.2f}" if abs(v) < 1 else f"{abs(v):g}"
    return ("−" if v < 0 else "") + s


def save(fig, here, name, png_dpi=300):
    try:
        import figcheck
        figcheck.check(fig, name)
    except ImportError:
        pass
    for ext in ("pdf", "svg", "png"):
        fig.savefig(os.path.join(here, f"{name}.{ext}"), dpi=png_dpi if ext == "png" else 600,
                    bbox_inches="tight", pad_inches=0.02)
    print(f"{name} written; font {font_report()}", flush=True)
