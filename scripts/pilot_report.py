#!/usr/bin/env python
"""Evaluate the pilot against the G0 criteria that can be computed, and draw sheets for those that need eyes.

Writes docs/PILOT_REPORT.txt and results/pilot/sheets/*.png. Manual criteria (tissue precision and
sensitivity, ink recall) are judged from the sheets and are not decided here.
"""
import glob
import json
import os
import sys
import warnings

import cv2
import h5py
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from trident.wsi_objects.CZIWSI import CZIWSI
from trident.wsi_objects.WSIFactory import load_wsi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pilot_gate import BLACK_MAX, TISSUE_MIN, keep
from wsidicom_reader import WsiDicomWSI

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "pilot")
SHEETS = os.path.join(OUT, "sheets")
os.makedirs(SHEETS, exist_ok=True)
pd.set_option("display.width", 220, "display.max_rows", 120, "display.max_columns", 30)
d = pd.read_csv(os.path.join(ROOT, "manifests/pilot_slides.tsv"), sep="\t")
log = pd.DataFrame([json.loads(x) for x in open(os.path.join(OUT, "run_log.jsonl"))])
TARGET_UM = {512: 256.0, 256: 128.0}
checks = []


def check(name, passed, detail=""):
    checks.append((name, "PASS" if passed else "FAIL", str(detail)))


def open_slide(r):
    kw = dict(name=r.slide_key, lazy_init=False)
    if r.kind == "dicom":
        return WsiDicomWSI(r.path, max_workers=0, **kw)
    if r.kind == "czi":
        return CZIWSI(r.path, max_workers=0, **kw)
    return load_wsi(r.path, **kw)


# The log is appended across reruns, so a step's state is its most recent attempt.
last = log.groupby(["slide", "step"]).tail(1)
fails = last[~last.ok]
print("steps", len(log), "failed", len(fails))
if len(fails):
    print(fails[["slide", "step", "error"]].to_string())
check("all 40 slides ran every step without error", len(fails) == 0 and log.slide.nunique() == 40, f"{log.slide.nunique()} slides, {len(fails)} failed steps")


def coords_of(arm, px, key, rounded=False):
    name = f"{arm}_{px}px" + ("_rounded" if rounded else "")
    p = os.path.join(OUT, "coords", name, "patches", f"{key}_patches.h5")
    if not os.path.exists(p):
        return None, None
    with h5py.File(p, "r") as f:
        return f["coords"][:], dict(f["coords"].attrs)


rows = []
for r in d.itertuples():
    wsi = open_slide(r)
    mpp, w, h = wsi.mpp, wsi.width, wsi.height
    rec = dict(slide=r.slide_key, stratum=r.stratum, mpp=round(mpp, 4))
    for px in (512, 256):
        xy, attrs = coords_of("hest", px, r.slide_key)
        if xy is None:
            continue
        lv0 = float(attrs["patch_size_level0"])
        rec[f"n_{px}"] = len(xy)
        rec[f"um_{px}"] = round(lv0 * mpp, 1)
        rec[f"out_of_bounds_{px}"] = int(((xy[:, 0] < 0) | (xy[:, 1] < 0) | (xy[:, 0] + lv0 > w + lv0 * 0.5) | (xy[:, 1] + lv0 > h + lv0 * 0.5)).sum())
        rec[f"dup_{px}"] = int(len(xy) - len(np.unique(xy, axis=0)))
    for arm in ("grandqc", "hest_artifact", "hest_penonly"):
        xy, _ = coords_of(arm, 512, r.slide_key)
        rec[f"n_512_{arm}"] = None if xy is None else len(xy)
    for enc, tag in (("conch_v15", "hest_physical"), ("uni_v2", "hest_physical")):
        p = os.path.join(OUT, "features", tag, enc, f"{r.slide_key}.h5")
        if os.path.exists(p):
            with h5py.File(p, "r") as f:
                x = f["features"][:]
                rec[f"{enc}_dim"] = x.shape[-1]
                rec[f"{enc}_n"] = x.shape[0] if x.ndim == 2 else x.shape[1]
                rec[f"{enc}_nan"] = int((~np.isfinite(x)).sum())
                rec[f"{enc}_const"] = int((x.reshape(-1, x.shape[-1]).std(0) == 0).all())
                rec[f"{enc}_mb"] = round(os.path.getsize(p) / 1e6, 1)
    wsi.release()
    rows.append(rec)
t = pd.DataFrame(rows)
t.to_csv(os.path.join(OUT, "pilot_slides_qc.tsv"), sep="\t", index=False)
print(t.groupby("stratum")[[c for c in t.columns if c.startswith(("n_", "um_"))]].median().round(1).to_string())

# Every accepted tile, from the pixel audit, before the draft gate.
gate = {arm: pd.read_csv(os.path.join(OUT, "gate", f"{arm}_512px.tsv.gz"), sep="\t") for arm in ("hest", "grandqc", "hest_artifact", "hest_penonly")}
for arm, g in gate.items():
    s = g.groupby("stratum").apply(lambda x: pd.Series(dict(tiles=len(x), black=(x.black > BLACK_MAX).mean(), blank=(x.tissue < TISSUE_MIN).mean(), overhang=(x.overhang > 0).mean(), dropped=1 - keep(x).mean())))
    print(f"\n{arm} 512px before the gate\n" + s.round(4).to_string())

for px, want in TARGET_UM.items():
    err = (t[f"um_{px}"] - want).abs() / want
    check(f"realized field within 2% at {px}px", bool(err.notna().all() and err.max() <= 0.02), f"max error {err.max():.4f}, {int(err.isna().sum())} slides missing")
check("no duplicate coordinates", int(t[[c for c in t.columns if c.startswith("dup_")]].sum().sum()) == 0)
check("no NaN or constant features", int(t[[c for c in t.columns if c.endswith(("_nan", "_const"))]].sum().sum()) == 0)
check("feature count equals tile count", bool((t.conch_v15_n == t.n_512).all() and (t.uni_v2_n == t.n_256).all()), f"{int(t.conch_v15_n.isna().sum())} slides without CONCH features, {int(t.uni_v2_n.isna().sum())} without UNI2-h")
for arm, g in gate.items():
    bad = g[(g.black > BLACK_MAX) | (g.tissue < TISSUE_MIN)]
    share = g.groupby("stratum").apply(lambda x: ((x.black > BLACK_MAX) | (x.tissue < TISSUE_MIN)).mean())
    check(f"black or blank tiles at most 1% before the gate ({arm})", bool(share.max() <= 0.01), f"{len(bad)} of {len(g)}, worst {share.max():.3f} on {share.idxmax()}")
    lost = g.groupby("slide").apply(lambda x: 1 - keep(x).mean())
    check(f"gate drops at most 10% of any slide ({arm})", bool(lost.max() <= 0.10), f"worst {lost.max():.3f} on {g[g.slide == lost.idxmax()].stratum.iloc[0]}")

print("\nsame slide extracted twice: tile cosine")
cos = []
for p in glob.glob(os.path.join(OUT, "features", "hest_repeat", "conch_v15", "*.h5")):
    q = p.replace("hest_repeat", "hest_physical")
    with h5py.File(p, "r") as a, h5py.File(q, "r") as b:
        x, y = a["features"][:].reshape(-1, 768).astype(np.float64), b["features"][:].reshape(-1, 768).astype(np.float64)
    c = (x * y).sum(1) / (np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1))
    cos.append(c.min())
    print(" ", os.path.basename(p)[:40], "min", round(float(c.min()), 6), "mean", round(float(c.mean()), 6))
check("repeat extraction cosine at least 0.999", len(cos) > 0 and min(cos) >= 0.999, f"min {min(cos) if cos else None}, n={len(cos)}")

print("\nphysical versus rounded tiling, same slide, slide mean embedding")
rows2 = []
for p in glob.glob(os.path.join(OUT, "features", "hest_rounded", "conch_v15", "*.h5")):
    q = p.replace("hest_rounded", "hest_physical")
    with h5py.File(p, "r") as a, h5py.File(q, "r") as b:
        x, y = a["features"][:].reshape(-1, 768).mean(0), b["features"][:].reshape(-1, 768).mean(0)
    key = os.path.basename(p)[:-3]
    rows2.append(dict(slide=key[:28], stratum=d[d.slide_key == key].stratum.iloc[0], cosine=float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y))), l2=float(np.linalg.norm(x - y))))
sc = pd.DataFrame(rows2)
means = []
for p in sorted(glob.glob(os.path.join(OUT, "features", "hest_physical", "conch_v15", "*.h5"))):
    with h5py.File(p, "r") as f:
        means.append(f["features"][:].reshape(-1, 768).mean(0))
means = np.array(means)
dd = np.linalg.norm(means[:, None] - means[None], axis=2)
between = float(np.median(dd[np.triu_indices(len(means), 1)]))
print(sc.round(4).to_string())
print(f"median L2 between different slides {between:.3f}; scale effect is {sc.l2.median() / between:.3f} of that")

print("\nthroughput")
tiles = {r.slide: r for r in t.itertuples()}
steps = {"feat_conch_v15": "conch_v15_n", "feat_uni_v2": "uni_v2_n"}
for step, col in steps.items():
    s = log[(log.step == step) & log.ok & (log.seconds > 1)].copy()
    s["n"] = [getattr(tiles[x], col, np.nan) for x in s.slide]
    s["cohort"] = s.stratum.str.split().str[0]
    g = s.groupby("cohort").agg(seconds=("seconds", "sum"), tiles=("n", "sum"))
    g["tiles_per_s"] = (g.tiles / g.seconds).round(1)
    print(step, g.to_dict("index"))
# Reruns log skipped steps at about zero seconds, so leave those out of the medians.
print("step seconds by stratum\n", log[log.ok & (log.seconds > 0.5)].pivot_table(index="stratum", columns="step", values="seconds", aggfunc="median").round(0).dropna(axis=1, how="all").to_string())
print("storage MB per slide median", t[[c for c in t.columns if c.endswith("_mb")]].median().to_dict())


def read_tile(wsi, x0, y0, lv0, cell):
    lev = int(np.argmin([abs(dd_ - lv0 / 256) for dd_ in wsi.level_downsamples]))
    n = int(lv0 / wsi.level_downsamples[lev])
    return cv2.resize(np.asarray(wsi.read_region((int(x0), int(y0)), lev, (n, n), read_as="numpy"))[:, :, :3], (cell, cell), interpolation=cv2.INTER_AREA)


# Review sheets: tiles the two segmenters disagree on, and what the artifact model removes.
CELL = 120
for stratum, group in d.groupby("stratum"):
    rows_n = len(group)
    canvas = Image.new("RGB", (16 * CELL + 170, rows_n * (CELL + 2) + 20), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((170, 2), "after the gate: HEST only (5) | GrandQC only (5) | removed by pen-only (3) | removed by full artifact model (3)", fill="black")
    for i, r in enumerate(group.itertuples()):
        a, attrs = coords_of("hest", 512, r.slide_key)
        b, _ = coords_of("grandqc", 512, r.slide_key)
        c, _ = coords_of("hest_artifact", 512, r.slide_key)
        e, _ = coords_of("hest_penonly", 512, r.slide_key)
        y = 20 + i * (CELL + 2)
        draw.text((2, y + 40), f"{r.slide_key[:24]}\nH {0 if a is None else len(a)} G {0 if b is None else len(b)}\nP {0 if e is None else len(e)} A {0 if c is None else len(c)}", fill="black")
        if a is None or b is None or c is None or e is None:
            continue
        wsi = open_slide(r)
        lv0 = int(attrs["patch_size_level0"])
        rng = np.random.default_rng(i)
        passed = {arm: set(zip(g[(g.slide == r.slide_key) & keep(g)].x, g[(g.slide == r.slide_key) & keep(g)].y)) for arm, g in gate.items() if arm in ("hest", "grandqc")}
        sa, sb, sc_, se = passed["hest"], passed["grandqc"], set(map(tuple, c)), set(map(tuple, e))
        col = 0
        for pool, k in ((sorted(sa - sb), 5), (sorted(sb - sa), 5), (sorted(sa - se), 3), (sorted(sa - sc_), 3)):
            take = [pool[j] for j in rng.choice(len(pool), min(k, len(pool)), replace=False)] if pool else []
            for j, (x0, y0) in enumerate(take):
                canvas.paste(Image.fromarray(read_tile(wsi, x0, y0, lv0, CELL - 2)), (170 + (col + j) * CELL, y))
            col += k
        wsi.release()
    canvas.save(os.path.join(SHEETS, "seg_" + stratum.replace(" ", "_") + ".png"))

    # Whole-slide outlines per arm, for tissue sensitivity and precision.
    ARMS = ("hest", "grandqc", "hest_penonly", "hest_artifact")
    W = 340
    canvas = Image.new("RGB", (W * len(ARMS) + 170, rows_n * (W + 2) + 20), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((170, 2), " | ".join(ARMS), fill="black")
    for i, r in enumerate(group.itertuples()):
        y = 20 + i * (W + 2)
        draw.text((2, y + 40), r.slide_key[:24], fill="black")
        for j, arm in enumerate(ARMS):
            p = os.path.join(OUT, f"seg_{arm}", "contours", f"{r.slide_key}.jpg")
            if os.path.exists(p):
                im = Image.open(p).convert("RGB")
                im.thumbnail((W - 2, W - 2))
                canvas.paste(im, (170 + j * W, y))
    canvas.save(os.path.join(SHEETS, "outline_" + stratum.replace(" ", "_") + ".png"))
print("\nG0 automatic checks")
for c in checks:
    print(" ", *c, sep=" | ")
print("Manual G0 items still open: tissue sensitivity and precision, DM ink recall, choice of segmenter.")
