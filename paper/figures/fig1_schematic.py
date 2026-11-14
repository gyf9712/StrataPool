#!/usr/bin/env python
"""Fig. 1. (a) A public TCGA-CRC slide, its predicted tissue strata (Prov-GigaPath tissue classifier), example tiles per stratum,
and the tile x feature matrix. (b) Tile weights A and feature weights W of four readouts (synthetic values).
Assets come from fig1_assets.py (run on HPC); panel b uses toy values only."""
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
AS = os.path.join(HERE, "assets")
rng = np.random.default_rng(3)

TISSUE = {"Tumour": "#8C2A45", "Stroma": "#DE8A6A", "Immune": "#433F8C", "Other": "#77A3BA", "Interface": "#E3BE55"}
NAMES = list(TISSUE)
UNUSED = "#d9d9d9"
FIXED_EDGE = "#8c8c8c"
LEARN = None  # set after figstyle import
GREY = plt.cm.Greys

import figstyle as S  # noqa: E402
S.apply()
LEARN = S.SEQ
W_IN, H_OLD, H_C = S.FULL_W, S.FULL_W * 5.4 / 7.2, 1.25
H_IN = H_OLD + H_C
SC, OFF = H_OLD / H_IN, H_C / H_IN
fig = plt.figure(figsize=(W_IN, H_IN))


def A(rect):
    x, y, w, h = rect
    return fig.add_axes([x, OFF + y * SC, w, h * SC])


def box(ax, x, y, w, h, fc, ec="white", lw=0.3):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=lw))


def letter(x, y, s):
    fig.text(x, OFF + y * SC, s, fontsize=9, fontweight="bold", va="top")


# ======================= panel a =======================
letter(0.005, 0.995, "a")
thumb = np.asarray(Image.open(os.path.join(AS, "thumb.png")).convert("RGB"))
z = np.load(os.path.join(AS, "tiles.npz"))
H, W = thumb.shape[:2]
um_px = float(z["um_per_px"])

# H&E thumbnail with scale bar
ax = A([0.0, 0.66, 0.27, 0.30])
ax.imshow(thumb)
ax.axis("off")
bar = 5000 / um_px
ax.plot([60, 60 + bar], [H - 40, H - 40], color="black", lw=1.2)
ax.text(60 + bar / 2, H - 70, "5 mm", ha="center", va="bottom", fontsize=6)
ax.set_title("H&E whole-slide image", fontsize=6.5, pad=2)

# predicted tissue strata on the same slide
canvas = np.ones((H, W, 3))
cols = [to_rgb(TISSUE[n]) for n in NAMES[:4]] + [to_rgb(UNUSED)]
s = float(z["size"])
for (x0, y0), g in zip(z["xy"], z["group"]):
    canvas[int(y0):int(y0 + s) + 1, int(x0):int(x0 + s) + 1] = cols[g]
for (x0, y0) in z["xy"][z["iface_tumour"] | z["iface_host"]]:
    canvas[int(y0):int(y0 + s) + 1, int(x0):int(x0 + s) + 1] = to_rgb(TISSUE["Interface"])
ax = A([0.275, 0.66, 0.27, 0.30])
ax.imshow(canvas)
ax.axis("off")
ax.set_title("Predicted tissue strata", fontsize=6.5, pad=2)

# example tiles per stratum
crops = {"Tumour": "g0", "Stroma": "g1", "Immune": "g2", "Other": "g3", "Interface": "if"}
PICK = {"Other": (1, 2)}  # the first "other" example is mostly background
x0, wcell, gap = 0.565, 0.062, 0.006
hcell = wcell * 7.2 / 5.4
for k, (name, tag) in enumerate(crops.items()):
    for i in range(2):
        a2 = A([x0 + k * (wcell + gap), 0.81 - i * (hcell + 0.012), wcell, hcell])
        a2.imshow(Image.open(os.path.join(AS, f"crop_{tag}_{PICK.get(name, (0, 1))[i]}.png")))
        a2.set_xticks([])
        a2.set_yticks([])
        for sp in a2.spines.values():
            sp.set_edgecolor(TISSUE[name])
            sp.set_linewidth(1.6)
        if i == 0:
            a2.set_title(name, fontsize=6, pad=2)
fig.text(x0 + 2.5 * (wcell + gap) - gap / 2, OFF + 0.965 * SC, "Example tiles (256 px, 20×)", ha="center", va="top", fontsize=6.5)

# tile x feature matrix
ax = A([0.0, 0.53, 1.0, 0.12])
ax.set_xlim(0, 100)
ax.set_ylim(0, 10)
ax.axis("off")
GROUP = np.repeat(np.arange(5), [6, 5, 2, 3, 3])
T = len(GROUP)
FM_EDGE, FM_FILL = "#4A4A4E", "#F1F1F2"
arrow = lambda x1, x2, y=5.0: ax.add_patch(FancyArrowPatch((x1, y), (x2, y), arrowstyle="-|>", mutation_scale=7, color="#555555", lw=0.7))

# stack of tiles entering the encoder
for i, (tag, k) in enumerate((("g2", 0), ("g3", 1), ("g0", 0))):
    t_ax = A([0.035 + 0.011 * i, 0.548 + 0.014 * i, 0.05, 0.05 * 7.2 / 5.4])
    t_ax.imshow(Image.open(os.path.join(AS, f"crop_{tag}_{k}.png")))
    t_ax.set_xticks([])
    t_ax.set_yticks([])
    for sp in t_ax.spines.values():
        sp.set_edgecolor("white")
        sp.set_linewidth(0.8)
fig.text(0.072, OFF + 0.525 * SC, "Tiles", ha="center", va="top", fontsize=6)
arrow(14.5, 19.0)

# frozen pathology foundation model
ax.add_patch(Polygon([(19.5, 0.6), (19.5, 9.4), (32.5, 7.4), (32.5, 2.6)], closed=True, facecolor=FM_FILL, edgecolor=FM_EDGE, linewidth=0.9))
ax.text(25.6, 6.0, "Pathology\nfoundation model", ha="center", va="center", fontsize=6, color=FM_EDGE)
ax.text(25.6, 3.4, "frozen", ha="center", va="center", fontsize=5.5, color=FM_EDGE, style="italic")
for j, name in enumerate(("UNI2-h", "CONCH v1", "CONCH v1.5", "Virchow2", "Prov-GigaPath")):
    ax.text(34.0, 8.6 - j * 1.8, name, va="center", fontsize=5.5, color="#333333")
arrow(44.0, 48.5)

# tile x feature matrix
D = 18
cw, ch = 1.4, 8.6 / T
mx0, my0 = 51.0, 0.6
for i, g in enumerate(GROUP):
    box(ax, mx0 - 1.0, my0 + (T - 1 - i) * ch, 0.7, ch, TISSUE[NAMES[g]], lw=0.1)
Xv = rng.uniform(0.15, 0.85, size=(T, D))
for i in range(T):
    for j in range(D):
        box(ax, mx0 + j * cw, my0 + (T - 1 - i) * ch, cw, ch, GREY(Xv[i, j]), lw=0.1)
ax.text(mx0 + D * cw + 1.5, 6.2, r"$X$: tiles × features", va="center", fontsize=6.5)
ax.text(mx0 + D * cw + 1.5, 3.8, r"$d$ = 512 to 2,560", va="center", fontsize=5.5, color="#555555")

# ======================= panel b =======================
letter(0.005, 0.50, "b")
bx = A([0.0, 0.0, 1.0, 0.47])
bx.set_xlim(0, 25)
bx.set_ylim(-0.4, 10.1)
bx.axis("off")
rows = [("mean", "Mean pooling"), ("att", "Attention MIL"),
        ("std", "Tissue-standardised\nmean embedding"), ("strat", "Tissue-stratified\nmean embedding")]
ys = [7.55, 5.45, 2.95, 0.75]
rh = 1.75
tch = rh / T
ax_a, ax_w = 7.4, 12.0
D = 22
OURS_FILL, OURS_EDGE = "#F8F3F8", S.PLUM
# band that groups the readouts proposed here
bx.add_patch(Rectangle((0.9, ys[3] - 0.35), 23.6, ys[2] + rh + 0.35 - (ys[3] - 0.35), facecolor=OURS_FILL, edgecolor=OURS_EDGE, linewidth=0.9, zorder=0))
bx.text(1.4, (ys[2] + rh + ys[3]) / 2, "This work", rotation=90, ha="center", va="center", fontsize=7, fontweight="bold", color=OURS_EDGE)
bx.text(1.4, (ys[0] + rh + ys[1]) / 2, "Baselines", rotation=90, ha="center", va="center", fontsize=6.5, color="#777777")
bx.text(ax_a + 1.4, 9.75, r"Tile weights $A$", ha="center", fontsize=7, fontweight="bold")
bx.text(ax_w + 4.0, 9.75, r"Feature weights $W$", ha="center", fontsize=7, fontweight="bold")
bx.text(22.6, 9.75, r"$s=\mathrm{tr}(W^{\top}X^{\top}A)$", ha="center", fontsize=7)
SIZES = np.bincount(GROUP)
std_w = np.array([0.30, 0.30, 0.10, 0.20, 0.10])
for (kind, name), y in zip(rows, ys):
    ours = kind in ("std", "strat")
    bx.text(ax_a - 0.6, y + rh / 2, name, ha="right", va="center", fontsize=6.8 if ours else 6.5,
            fontweight="bold" if ours else "normal", color="black" if ours else "#666666")
    for i, g in enumerate(GROUP):
        box(bx, ax_a - 0.35, y + (T - 1 - i) * tch, 0.22, tch, TISSUE[NAMES[g]], lw=0.1)
    wcol = 0.55
    if kind == "mean":
        for i in range(T):
            box(bx, ax_a, y + (T - 1 - i) * tch, wcol, tch, GREY(0.45), lw=0.15)
    elif kind == "std":
        w = std_w[GROUP] / SIZES[GROUP]
        w = w / w.max()
        for i in range(T):
            box(bx, ax_a, y + (T - 1 - i) * tch, wcol, tch, GREY(0.15 + 0.75 * w[i]), lw=0.15)
    elif kind == "strat":
        for k in range(5):
            for i in range(T):
                box(bx, ax_a + k * wcol, y + (T - 1 - i) * tch, wcol, tch, TISSUE[NAMES[k]] if GROUP[i] == k else "#f4f4f4", lw=0.15)
    else:
        att = rng.dirichlet(np.ones(T) * 0.6)
        att = att / att.max()
        for i in range(T):
            box(bx, ax_a, y + (T - 1 - i) * tch, wcol, tch, LEARN(0.15 + 0.8 * att[i]), lw=0.15)
    wa = wcol * (5 if kind == "strat" else 1)
    bx.add_patch(Rectangle((ax_a, y), wa, rh, fill=False, edgecolor=(LEARN(0.85) if kind == "att" else FIXED_EDGE), linewidth=1.0))
    fw, fh = 0.36, 0.3
    nv = 5 if kind == "strat" else 1
    top = y + rh / 2 + nv * fh / 2
    for v in range(nv):
        yy = top - (v + 1) * fh
        vals = rng.uniform(0.1, 0.95, D)
        for j in range(D):
            box(bx, ax_w + j * fw, yy, fw, fh * 0.85, LEARN(vals[j]), lw=0.1)
        if kind == "strat":
            box(bx, ax_w - 0.35, yy, 0.22, fh * 0.85, TISSUE[NAMES[v]], lw=0.1)
    bx.add_patch(Rectangle((ax_w, top - nv * fh), D * fw, nv * fh, fill=False, edgecolor=LEARN(0.85), linewidth=1.0))
    if kind == "att":
        bx.text(ax_w + D * fw + 0.3, y + rh / 2, "+ non-linear head", va="center", fontsize=6, color="#555555")
# legends
bx.add_patch(Rectangle((ax_a, -0.35), 0.55, 0.3, fill=False, edgecolor=FIXED_EDGE, linewidth=1.0))
bx.text(ax_a + 0.75, -0.2, "fixed by external tissue labels", va="center", fontsize=6)
bx.add_patch(Rectangle((ax_w + 2.5, -0.35), 0.55, 0.3, facecolor=LEARN(0.55), edgecolor=LEARN(0.85), linewidth=1.0))
bx.text(ax_w + 3.25, -0.2, "learned from endpoint labels", va="center", fontsize=6)
lg = A([0.0, 0.485, 1.0, 0.03])
lg.set_xlim(0, 100)
lg.set_ylim(0, 1)
lg.axis("off")
for k, (nme, col) in enumerate(TISSUE.items()):
    xk = 22 + k * 11
    lg.add_patch(Rectangle((xk, 0.25), 1.2, 0.5, facecolor=col, edgecolor="none"))
    lg.text(xk + 1.6, 0.5, nme, va="center", fontsize=6)
lg.add_patch(Rectangle((22 + 5 * 11, 0.25), 1.2, 0.5, facecolor=UNUSED, edgecolor="none"))
lg.text(22 + 5 * 11 + 1.6, 0.5, "Not pooled (adipose, background)", va="center", fontsize=6)

# ======================= panel c: allocation of supervision (icons) =======================
from matplotlib.patches import Circle, Ellipse  # noqa: E402

fig.text(0.005, OFF - 0.012, "c", fontsize=9, fontweight="bold", va="top")
cx = fig.add_axes([0.0, 0.0, 1.0, OFF * 0.92])
cx.set_xlim(0, 100)
cx.set_ylim(0, 10)
cx.axis("off")
ASP = (W_IN * 1.0 / 100) / (H_IN * OFF * 0.92 / 10)     # x-units per y-unit, for round icons
GREYL = "#9A9A9E"


def arr(x1, y1, x2, y2, col=GREYL, lw=0.8):
    cx.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=6.5, color=col, lw=lw))


def dot(x, y, r, col, ec="none"):
    cx.add_patch(Ellipse((x, y), 2 * r, 2 * r * ASP, facecolor=col, edgecolor=ec, lw=0.5))


def label(x, y, s, col=S.INK, bold=False):
    cx.text(x, y, s, ha="center", va="top", fontsize=6.0, color=col, fontweight="bold" if bold else "normal")


# 1. annotated region (tile with drawn tissue outlines)
t = Image.open(os.path.join(AS, "crop_if_0.png"))
ia = fig.add_axes([0.035, 0.30 * OFF, 0.075, 0.075 * W_IN / H_IN])
ia.imshow(t)
ia.set_xticks([])
ia.set_yticks([])
for sp in ia.spines.values():
    sp.set_edgecolor("#B0B0B4")
    sp.set_linewidth(0.6)
ia.add_patch(Polygon([(20, 30), (120, 15), (150, 90), (60, 120)], closed=True, fill=False, edgecolor=TISSUE["Tumour"], lw=1.2))
ia.add_patch(Polygon([(140, 140), (240, 130), (245, 240), (150, 235)], closed=True, fill=False, edgecolor=TISSUE["Stroma"], lw=1.2))
label(7.3, 1.6, "Tissue labels")
arr(12.6, 5.2, 17.6, 5.2)
cx.text(15.1, 6.1, "once\nper organ", ha="center", va="bottom", fontsize=5.2, color=S.SOFT, linespacing=0.95)

# 2. tissue head: linear probe drawn as a small network
xi, xo = 20.5, 27.0
ins = [7.4, 5.9, 4.4, 2.9]
outs = [7.8, 6.6, 5.4, 4.2, 3.0]
ocol = [TISSUE[k] for k in ("Tumour", "Stroma", "Immune", "Other", "Interface")]
for yi in ins:
    for yo in outs:
        cx.plot([xi, xo], [yi, yo], color="#D3D3D6", lw=0.4, zorder=1)
for yi in ins:
    dot(xi, yi, 0.55, "#7A7A7E")
for yo, c in zip(outs, ocol):
    dot(xo, yo, 0.6, c)
cx.text(23.7, 8.75, r"$g(\cdot)$", ha="center", va="bottom", fontsize=6.5, color=S.INK)
label(23.7, 1.6, "Tissue classifier")
arr(29.2, 5.2, 33.6, 5.2)

# 3. shared tile weights A (block-diagonal assignment)
ax0, ay0, bw, bh = 34.5, 2.6, 7.0, 5.6
rows = [0, 0, 0, 1, 1, 2, 3, 3, 4]
for i, g in enumerate(rows):
    for k in range(5):
        box(cx, ax0 + k * bw / 5, ay0 + bh - (i + 1) * bh / len(rows), bw / 5, bh / len(rows),
            ocol[k] if g == k else "#F3F3F4", lw=0.15)
cx.add_patch(Rectangle((ax0, ay0), bw, bh, fill=False, edgecolor=FIXED_EDGE, lw=0.9))
label(ax0 + bw / 2, 1.6, "A, shared")
cx.text(ax0 + bw / 2, 8.75, "fixed", ha="center", va="bottom", fontsize=5.4, color=S.SOFT, style="italic")


# 4. endpoints with icons, each with its own feature weights W
def helix(x, y, w=3.4, h=1.05, col="#6F6F73"):
    xs = np.linspace(0, 1, 40)
    cx.plot(x + xs * w, y + h / 2 * np.sin(xs * 2 * np.pi * 1.5), color=col, lw=0.8)
    cx.plot(x + xs * w, y - h / 2 * np.sin(xs * 2 * np.pi * 1.5), color=col, lw=0.8)
    for xr in np.linspace(0.08, 0.92, 7):
        a = h / 2 * np.sin(xr * 2 * np.pi * 1.5)
        cx.plot([x + xr * w, x + xr * w], [y - a, y + a], color=col, lw=0.4, alpha=0.7)


def node(x, y, col="#6F6F73"):
    cx.add_patch(Ellipse((x + 1.7, y), 3.0, 1.35 * ASP * 0.75, facecolor="#F1EAF1", edgecolor=col, lw=0.7))
    for dx, dy in ((0.9, 0.2), (1.8, -0.25), (2.5, 0.25)):
        dot(x + dx, y + dy, 0.28, col)


tasks = [("MSI/dMMR", helix), ("BRAF", helix), ("KRAS", helix), ("Nodal status", node)]
ys = [8.3, 6.15, 4.0, 1.85]
for (tname, icon), y in zip(tasks, ys):
    arr(ax0 + bw + 0.6, ay0 + bh / 2, 49.6, y, col="#C4C4C8", lw=0.6)
    icon(50.3, y)
    cx.text(55.0, y, tname, ha="left", va="center", fontsize=5.8)
    cx.text(65.6, y, "×", ha="center", va="center", fontsize=6.5, color=S.SOFT)
    vals = rng.uniform(0.15, 0.95, 12)
    for j in range(12):
        box(cx, 67.2 + j * 1.25, y - 0.5, 1.25, 1.0, LEARN(vals[j]), lw=0.1)
    cx.add_patch(Rectangle((67.2, y - 0.5), 12 * 1.25, 1.0, fill=False, edgecolor=S.PLUM, lw=0.7))
    arr(82.6, y, 85.6, y, col=S.PLUM, lw=0.6)
    dot(86.6, y, 0.55, S.PLUM)
cx.text(73.5, 9.6, "W, per endpoint", ha="center", va="bottom", fontsize=6.0, color=S.PLUM, fontweight="bold")
cx.text(88.6, 5.1, "score $s$\nn = 50–100", ha="left", va="center", fontsize=5.8, color=S.SOFT, linespacing=1.3)

S.save(fig, HERE, "fig1_schematic")
