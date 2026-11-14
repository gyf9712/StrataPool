#!/usr/bin/env python
"""Contact sheet of the six main figures (from the PNG previews), for the editorial review of the figure set."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
NAMES = ["fig1_schematic", "fig2_benchmark", "fig3_decomposition", "fig4_interpretability", "fig5_breast", "fig6_rna"]
fig, axes = plt.subplots(2, 3, figsize=(16, 13), gridspec_kw=dict(wspace=0.04, hspace=0.06))
for k, (ax, n) in enumerate(zip(axes.flat, NAMES)):
    ax.imshow(Image.open(os.path.join(HERE, f"{n}.png")).convert("RGB"))
    ax.set_title(f"Figure {k + 1}", fontsize=13, loc="left")
    ax.axis("off")
fig.savefig(os.path.join(HERE, "contact_sheet.png"), dpi=160, bbox_inches="tight", facecolor="white")
print("contact sheet written", flush=True)
