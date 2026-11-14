import os

import h5py
import numpy as np
import pandas as pd

ROOT = os.path.expanduser("~/crc_wsi_repr")
CELL = os.path.join(ROOT, "data/features/hovernet")
q = pd.read_csv(os.path.join(ROOT, "results/qc/slide_qc.tsv"), sep="\t")
q = q[q.cohort == "TCGA"].assign(key=lambda d: d.slide_id.str.upper()).set_index("key")
z = np.load(os.path.join(ROOT, "data/features/uni2h/means.npz"), allow_pickle=True)
names = [str(n).upper() for n in z["names"]]
print("uni2h means", z["X"].shape, "unique", len(set(names)), "median tiles", np.median(z["tiles"]), "first name len", len(names[0]))
cat = pd.read_csv(os.path.join(ROOT, "idea-stage/catalog/crc_hovernet_h5ad.tsv"), sep="\t")
k = cat.fnsansext.str.upper()
print("catalog", len(k), "in uni2h", k.isin(names).sum(), "in slide QC", k.isin(q.index).sum(), "patients", cat["Case.ID"].nunique(), "patients in uni2h", cat[k.isin(names)]["Case.ID"].nunique())
print("catalog sites", cat["TSS.Code"].value_counts().head(8).to_dict())
for n in sorted(os.listdir(CELL)):
    if not n.endswith(".gz"):
        continue
    key = n.replace(".h5ad.gz", "").upper()
    with h5py.File(os.path.join(CELL, n), "r") as h:
        cats = [c.decode() for c in h["obs/type/categories"][:]]
        code, xy, box = h["obs/type/codes"][:], h["obsm/spatial"][:], h["uns/spatial/HoVer_Net/bbox"][:]
        mean, var, nn = h["obs/mean_intensity"][:], h["obs/variance_intensity"][:], h["obs/nearest_neighbor_distance"][:]
    r = q.loc[key]
    print("\nslide tail", key[-8:], "mpp", r.mpp, "objective", r.objective, "width", r.width, "height", r.height, "nuclei", len(code))
    print(" xy max", xy.max(0).round(0), "xy min", xy.min(0).round(0), "box first", box[0].tolist(), "xy first", xy[0].tolist())
    w = box[:, 1] - box[:, 0]
    print(" box side px quantiles", np.quantile(np.abs(w), [.05, .5, .95], axis=0).round(1).tolist(), "centre gap", np.abs(box.mean(1) - xy).mean(0).round(2))
    print(" nn px median", round(float(np.median(nn)), 1), "code<0", int((code < 0).sum()), "var=0 share", round(float((var == 0).mean()), 3))
    print(" mean-intensity quantiles all", np.quantile(mean, [.01, .1, .5, .9, .99]).round(0).tolist(), "share >220", round(float((mean > 220).mean()), 3), "share >200", round(float((mean > 200).mean()), 3))
    for i, c in enumerate(cats):
        m = code == i
        if m.any():
            print(f"  {c:20s} share {m.mean():.3f} intensity p10,50,90 {np.quantile(mean[m], [.1, .5, .9]).round(0).tolist()} var median {np.median(var[m]):.1f} box area median {np.median(np.abs(w[m, 0] * w[m, 1])):.0f} share>220 {(mean[m] > 220).mean():.3f}")
