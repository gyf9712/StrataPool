"""Which position in the HoVer-Net files is on the nucleus? Reads the actual slide at obsm/spatial, at the bbox centre and at a random offset."""
import glob
import os
import urllib.request

import h5py
import numpy as np
import openslide
import pandas as pd
from scipy.spatial import cKDTree

ROOT = os.path.expanduser("~/crc_wsi_repr")
CELL = os.path.join(ROOT, "data/features/hovernet")
BASE = "https://store.cancerdatasci.org/"
N, HALF = 1500, 8
rng = np.random.default_rng(20261103)

q = pd.read_csv(os.path.join(ROOT, "results/qc/slide_qc.tsv"), sep="\t")
q = q[q.cohort == "TCGA"].assign(key=lambda d: d.slide_id.str.upper()).drop_duplicates("key").set_index("key")
cat = pd.read_csv(os.path.join(ROOT, "idea-stage/catalog/crc_hovernet_h5ad.tsv"), sep="\t")
cat["key"] = cat.fnsansext.str.upper()
cat["mpp"] = cat.key.map(q.mpp)
print("mpp distribution in catalog", cat.mpp.round(2).value_counts().head(8).to_dict(), flush=True)
pick = list(cat[cat.fnsansext.str.startswith(("TCGA-3L-AA1B-01Z-00-DX1", "TCGA-4N-A93T"))].index)
pick += list(cat[cat.mpp > 0.4].index[:2]) + list(cat[cat["TSS.Code"] == "AA"].index[:2]) + list(cat[cat["TSS.Code"] == "AG"].index[:2]) + list(cat[cat["TSS.Code"] == "CM"].index[:1])


def gray(slide, x, y):
    im = np.asarray(slide.read_region((int(x) - HALF, int(y) - HALF), 0, (2 * HALF, 2 * HALF)).convert("L"), dtype=float)
    return im.mean()


for i in dict.fromkeys(pick):
    r = cat.loc[i]
    path = os.path.join(CELL, os.path.basename(r.fullpath))
    if not os.path.exists(path):
        req = urllib.request.Request(BASE + r.fullpath, headers={"User-Agent": "crc-wsi-repr/1.0"})
        with urllib.request.urlopen(req, timeout=300) as resp, open(path + ".part", "wb") as out:
            out.write(resp.read())
        os.replace(path + ".part", path)
    wsi = glob.glob(os.path.join(ROOT, "data/raw/tcga_coadread/*", r.fnsansext + ".svs"))
    if not wsi:
        print("no slide file", r["TSS.Code"])
        continue
    with h5py.File(path, "r") as h:
        xy, box, mean, var, nn = h["obsm/spatial"][:], h["uns/spatial/HoVer_Net/bbox"][:], h["obs/mean_intensity"][:], h["obs/variance_intensity"][:], h["obs/nearest_neighbor_distance"][:]
    centre = box.mean(1)
    gap = xy - centre
    idx = rng.choice(len(xy), min(N, len(xy)), replace=False)
    s = openslide.OpenSlide(wsi[0])
    at_xy = np.array([gray(s, *xy[j]) for j in idx])
    at_box = np.array([gray(s, *centre[j]) for j in idx])
    at_swap = np.array([gray(s, centre[j, 1], centre[j, 0]) for j in idx])
    off = rng.uniform(40, 200, (len(idx), 2)) * rng.choice([-1, 1], (len(idx), 2))
    at_off = np.array([gray(s, *(xy[j] + off[k])) for k, j in enumerate(idx)])
    s.close()
    corr = lambda a: round(float(np.corrcoef(a, mean[idx])[0, 1]), 3)
    t1, t2 = cKDTree(xy), cKDTree(centre)
    d1 = t1.query(xy[idx], k=2)[0][:, 1]
    d2 = t2.query(centre[idx], k=2)[0][:, 1]
    print(f"\nsite {r['TSS.Code']} mpp {r.mpp} nuclei {len(xy)} objective {q.loc[r.key, 'objective']}")
    print(f"  xy minus box centre: x+y sum gap median {np.median(np.abs(gap.sum(1))):.2f}, |dx| p50 {np.median(np.abs(gap[:, 0])):.0f} max {np.abs(gap[:, 0]).max():.0f}, share |dx|<1 {(np.abs(gap[:, 0]) < 1).mean():.3f}")
    print(f"  gray median: at xy {np.median(at_xy):.0f}, at bbox centre {np.median(at_box):.0f}, at random offset {np.median(at_off):.0f}, stored mean_intensity {np.median(mean[idx]):.0f}")
    print(f"  corr with stored mean_intensity: xy {corr(at_xy)}, bbox {corr(at_box)}, swapped bbox {corr(at_swap)}, random offset {corr(at_off)}")
    print(f"  share gray>220: at xy {(at_xy > 220).mean():.3f}, at bbox {(at_box > 220).mean():.3f}, offset {(at_off > 220).mean():.3f}, stored {(mean[idx] > 220).mean():.3f}")
    print(f"  stored nn vs kd-tree: on xy corr {np.corrcoef(d1, nn[idx])[0, 1]:.3f} median {np.median(d1):.1f}; on bbox corr {np.corrcoef(d2, nn[idx])[0, 1]:.3f} median {np.median(d2):.1f}; stored median {np.median(nn[idx]):.1f}")
    print(f"  box side px median {np.median(np.abs(box[:, 1] - box[:, 0]), axis=0).tolist()} that is {np.median(np.abs(box[:, 1] - box[:, 0])) * r.mpp:.2f} um; share var=0 {(var == 0).mean():.3f}", flush=True)
