#!/usr/bin/env python
"""Patient-level UNI2-h compartment means for SR386 and CPTAC, with label-free head checks. Protocol: EXTERNAL_PROTOCOL.md.

Reuses compartment_features.slide unchanged, so block and interface definitions match the TCGA run. CPTAC patients have several slides:
slides without 10 tumour tiles are dropped and the rest pooled by tile count. Writes data/features/uni2h/external_<cohort>.npz and,
for the main analysis, also the single slide with the most tumour tiles as the sensitivity version. Montages hold random tiles per class.
"""
import glob
import os
import sys

import h5py
import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import compartment_features as cf
import external_extract as ee

ROOT = cf.ROOT
FEAT = os.path.join(ee.OWN, "features/hest_physical/uni_v2")
COORD = os.path.join(ee.OWN, "coords/hest_256px/patches")
KEYS = ("all", "comp", "null", "iface")
THUMB, PER_CLASS = 128, 36
BLACK = .05


def read(key, mask=True):
    """Features and coordinates. Tiles with an unscanned black share at or above BLACK are dropped where external_black_mask.py wrote a mask."""
    with h5py.File(os.path.join(FEAT, f"{key}.h5"), "r") as f:
        x = np.squeeze(f["features"][:]).astype(np.float32)
    with h5py.File(os.path.join(COORD, f"{key}_patches.h5"), "r") as f:
        xy, lv0 = f["coords"][:].astype(np.float64), int(f["coords"].attrs["patch_size_level0"])
    assert len(x) == len(xy) and x.ndim == 2 and np.isfinite(x).all(), key
    p = os.path.join(ee.OWN, "black", f"{key}.npy")
    if mask and os.path.exists(p):
        keep = np.load(p) < BLACK
        assert len(keep) == len(x), key
        x, xy = x[keep], xy[keep]
    return x, xy, lv0


def pool(parts):
    """Tile-weighted mean per block across a patient's slides. Blocks with no slide reaching the tile floor stay NaN."""
    out = {}
    for k, count in (("all", None), ("comp", "block_tiles"), ("null", "block_tiles"), ("iface", "iface_tiles")):
        arr = np.stack([p[k] for p in parts])
        w = np.array([np.sum(p["counts"]) for p in parts], float) if count is None else np.array([p[count] for p in parts], float)
        w = np.where(np.isfinite(arr).all(-1), w, 0) if count else w
        filled = np.nan_to_num(arr)
        total = w.sum(0)
        if count:
            mean = (filled * w[..., None]).sum(0) / np.where(total > 0, total, np.nan)[..., None]
        else:
            mean = (filled * w[:, None]).sum(0) / total
        out[k] = mean
    out["counts"] = np.sum([p["counts"] for p in parts], 0)
    out["block_tiles"] = np.sum([p["block_tiles"] for p in parts], 0)
    out["iface_tiles"] = np.sum([p["iface_tiles"] for p in parts], 0)
    return out


def montage(cohort, rows, classes, rng):
    """Random tiles per predicted class. For a person to look at; nothing downstream reads it."""
    t = ee.slides(cohort).set_index("slide_key")
    for c, picks in rows.items():
        take = [picks[i] for i in rng.permutation(len(picks))[:PER_CLASS]]
        side = int(np.ceil(np.sqrt(PER_CLASS)))
        sheet = Image.new("RGB", (side * THUMB, side * THUMB), "white")
        for j, (key, xy, lv0) in enumerate(take):
            r = t.loc[key]
            r = pd.Series(dict(slide_key=key, kind=r.kind, path=r.path))
            wsi = ee.open_slide(r)
            tile = wsi.read_region((int(xy[0]), int(xy[1])), 0, (lv0, lv0), read_as="pil").convert("RGB").resize((THUMB, THUMB))
            wsi.release()
            sheet.paste(tile, ((j % side) * THUMB, (j // side) * THUMB))
        sheet.save(os.path.join(ROOT, "results/qc", f"external_{cohort}_{c}.png"))


def main():
    head = dict(np.load(os.path.join(ROOT, "results/tissue/head.npz"), allow_pickle=True))
    classes = [str(c) for c in head["classes"]]
    rng = np.random.default_rng(cf.SEED)
    for cohort in os.environ.get("EXT_COHORTS", "sr386,cptac").split(","):
        t = ee.slides(cohort)
        done, bad, parts, picks = [], [], {}, {c: [] for c in classes}
        for r in t.itertuples():
            try:
                x, xy, lv0 = read(r.slide_key)
            except (OSError, KeyError, AssertionError) as e:
                bad.append((r.slide_key, repr(e)[:80]))
                continue
            s = cf.slide(x, xy, head, classes, rng)
            s["key"] = r.slide_key
            pid = f"CPTAC::{r.slide_key.split('__')[0]}" if cohort == "cptac" else "SURGEN::SR386::" + r.slide_key.split("_T")[1][:3]
            parts.setdefault(pid, []).append(s)
            done.append(r.slide_key)
            code = cf.classify(x, head)
            for i, c in enumerate(classes):
                w = np.where(code == i)[0]
                if len(w):
                    j = rng.choice(w)
                    picks[c].append((r.slide_key, xy[j], lv0))
        print(f"\n##### {cohort}: slides listed {len(t)}, read {len(done)}, unreadable {len(bad)}", bad[:10], flush=True)
        shares = pd.DataFrame([p["counts"] / p["counts"].sum() for ps in parts.values() for p in ps], columns=classes)
        print("class share medians, slides\n" + shares.median().round(3).to_string())
        print("head flag: BACK", round(float(shares.BACK.median()), 3), "DEB", round(float(shares.DEB.median()), 3), "suspect" if shares.BACK.median() > .30 or shares.DEB.median() > .20 else "not flagged")
        tiles = np.array([p["counts"].sum() for ps in parts.values() for p in ps])
        print("tiles per slide", pd.Series(tiles).describe().round(0).to_dict())
        names, out, single, n_kept = [], [], [], []
        for pid, ps in parts.items():
            keep = [p for p in ps if p["block_tiles"][0] >= cf.MIN_TILES] if cohort == "cptac" else ps
            if not keep:
                continue
            names.append(pid)
            n_kept.append(len(keep))
            out.append(pool(keep))
            single.append(pool([max(keep, key=lambda p: p["block_tiles"][0])]))
        block = np.array([o["block_tiles"] for o in out])
        iface = np.array([o["iface_tiles"] for o in out])
        print("patients", len(names), "of", len(parts), "slides kept per patient", pd.Series(n_kept).value_counts().to_dict())
        print("block tiles median", dict(zip(cf.BLOCKS, np.median(block, 0).round(0))), "missing share", dict(zip(cf.BLOCKS, (block < cf.MIN_TILES).mean(0).round(3))))
        print("interface tiles median", np.median(iface, 0).round(0).tolist(), "missing share", (iface < cf.MIN_TILES).mean(0).round(3).tolist(), flush=True)
        arrays = {k: np.array([o[k] for o in out], np.float32) for k in KEYS}
        arrays.update({f"single_{k}": np.array([o[k] for o in single], np.float32) for k in KEYS})
        np.savez(os.path.join(ROOT, f"data/features/uni2h/external_{cohort}.npz"), names=np.array(names), classes=np.array(classes), blocks=np.array(list(cf.BLOCKS)), counts=np.array([o["counts"] for o in out]), block_tiles=block, iface_tiles=iface, **arrays)
        montage(cohort, picks, classes, rng)
    print("\nown against public features on Aperio pilot slides, cosine of whole-slide means")
    z = np.load(os.path.join(ROOT, "data/features/uni2h/means.npz"), allow_pickle=True)
    pub = {str(n).upper(): i for i, n in enumerate(z["names"])}
    vals = []
    for p in glob.glob(os.path.join(ROOT, "results/pilot/features/hest_physical/uni_v2/TCGA-*.h5")):
        key = os.path.basename(p)[:-3].upper()
        if key in pub and key[5:7] not in ("AA", "AG"):
            with h5py.File(p, "r") as f:
                a = np.squeeze(f["features"][:]).astype(np.float64).mean(0)
            b = z["X"][pub[key]].astype(np.float64)
            vals.append(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    print("slides", len(vals), "min", round(min(vals), 4) if vals else None, "median", round(float(np.median(vals)), 4) if vals else None)


if __name__ == "__main__":
    main()
