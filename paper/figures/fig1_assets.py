#!/usr/bin/env python
"""Fig. 1 assets from one public TCGA-CRC slide (compute node only).

Picks the TCGA Aperio slide whose tumour, stroma and other shares are most balanced (immune share >= .02, 4,000-15,000 tiles),
using the Prov-GigaPath tissue classifier (not UNI2-h). Writes to results/figures/fig1_assets/:
  thumb.png            slide thumbnail (longest side 1600 px)
  tiles.npz            tile boxes in thumbnail pixels, tissue group (0 tumour, 1 stroma, 2 immune, 3 other, 4 unused), interface flags,
                       microns per thumbnail pixel
  crop_<group>_<i>.png example 256 x 256 tiles at 20x for each group and for the tumour interface
The slide identifier is written only to provenance.txt, which stays on HPC.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "idea-stage"))
import method_benchmark as mb  # noqa: E402

fb, fx, hq, cf = mb.fb, mb.fx, mb.hq, mb.cf
ENC = "gigapath"
OUT = os.path.join(mb.ROOT, "results/figures/fig1_assets")


def main():
    import openslide
    os.makedirs(OUT, exist_ok=True)
    head = fb.head_of(ENC)
    t = fx.slides("tcga")
    best = None
    for r in t.itertuples():
        try:
            x, xy, lv0 = hq.read(ENC, r.slide_key)
        except (OSError, KeyError, AssertionError):
            continue
        if not 4000 <= len(x) <= 15000:
            continue
        g = hq.groups(x, head)
        sh = np.bincount(g, minlength=5) / len(g)
        if sh[2] < .02:
            continue
        score = min(sh[0], sh[1], sh[3])
        if best is None or score > best[0]:
            best = (score, r, g, xy, lv0, sh)
    score, r, g, xy, lv0, sh = best
    print("chosen slide: tiles", len(g), "group shares", np.round(sh, 3).tolist(), "balance score", round(float(score), 3), flush=True)
    s = openslide.OpenSlide(r.path)
    W, H = s.dimensions
    thumb = s.get_thumbnail((1600, 1600))
    f = thumb.size[0] / W
    thumb.save(os.path.join(OUT, "thumb.png"))
    mpp = float(s.properties.get("openslide.mpp-x", "nan"))
    a, b, step = cf.interface(xy, g == 0, (g == 1) | (g == 2))
    np.savez(os.path.join(OUT, "tiles.npz"), xy=(xy * f).astype(np.float32), size=np.float32(lv0 * f), group=g.astype(np.int8),
             iface_tumour=a, iface_host=b, um_per_px=np.float32(mpp / f), thumb_size=np.array(thumb.size))
    rng = np.random.default_rng(0)
    picks = {f"g{k}": np.where(g == k)[0] for k in range(4)}
    picks["if"] = np.where(a)[0]
    for name, idx in picks.items():
        for i, j in enumerate(rng.choice(idx, size=min(3, len(idx)), replace=False)):
            x0, y0 = map(int, xy[j])
            im = s.read_region((x0, y0), 0, (lv0, lv0)).convert("RGB").resize((256, 256))
            im.save(os.path.join(OUT, f"crop_{name}_{i}.png"))
    with open(os.path.join(OUT, "provenance.txt"), "w") as fh:
        fh.write(f"slide {r.slide_key}\nencoder {ENC}\nshares {np.round(sh, 4).tolist()}\nmpp {mpp}\nthumb scale {f}\n")
    print("assets written", flush=True)


if __name__ == "__main__":
    main()
