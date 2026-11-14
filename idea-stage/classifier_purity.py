#!/usr/bin/env python
"""Does the colorectal tissue classifier recognise tumour in other cancers? (STRUCTURED_READOUT_PROTOCOL.md, part E). Compute node only.

Purity proxy per patient: 2 x median variant allele fraction of autosomal SNVs with tumour depth >= 30 in primary-tumour
samples, at least 10 such mutations, capped at 1. Class shares among tissue tiles (ADI, BACK excluded), slides pooled per
patient. Per cancer: Spearman correlation of the proxy with every class share and group share, patient bootstrap intervals
for the tumour class and the stroma group, median shares. Summaries only.
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UNI = os.path.join(ROOT, "data/features/uni2h")
LAB = os.path.join(ROOT, "data/labels/cbioportal")
OUT = os.path.join(ROOT, "results/structured")
STUDY = {c: f"{c.lower()}_tcga_pan_can_atlas_2018" for c in ("COADREAD", "HNSC", "BLCA", "LUAD", "BRCA")}
GROUP_OF = {"TUM": 0, "STR": 1, "MUS": 1, "LYM": 2, "NORM": 3, "MUC": 3, "DEB": 3, "ADI": 4, "BACK": 4}
GROUPS = ("tumour", "stroma", "immune", "other")
B, SEED, MIN_DEPTH, MIN_MUT = 2000, 20261113, 30, 10


def purity(cancer):
    p = os.path.join(LAB, STUDY[cancer], "data_mutations.txt")
    skip = 0
    with open(p) as f:
        for line in f:
            if not line.startswith("#"):
                break
            skip += 1
    m = pd.read_csv(p, sep="\t", skiprows=skip, usecols=["Tumor_Sample_Barcode", "Chromosome", "Variant_Type", "t_ref_count", "t_alt_count"],
                    dtype={"Chromosome": str, "Tumor_Sample_Barcode": str, "Variant_Type": str}, low_memory=False)
    chrom = m.Chromosome.str.replace("chr", "", regex=False)
    m = m[m.Variant_Type.eq("SNP") & chrom.isin([str(i) for i in range(1, 23)]) & m.Tumor_Sample_Barcode.str[13:15].eq("01")]
    ref, alt = pd.to_numeric(m.t_ref_count, errors="coerce"), pd.to_numeric(m.t_alt_count, errors="coerce")
    depth = ref + alt
    keep = (depth >= MIN_DEPTH).values
    d = pd.DataFrame({"patient": m.Tumor_Sample_Barcode.str[:12].values[keep], "vaf": (alt / depth).values[keep]})
    g = d.groupby("patient").vaf
    out = pd.DataFrame({"purity": (2 * g.median()).clip(upper=1), "n_mut": g.size()})
    print(f"{cancer}: mutations kept {len(d)}, patients {len(out)}, with >= {MIN_MUT} mutations {(out.n_mut >= MIN_MUT).sum()}", flush=True)
    return out.loc[out.n_mut >= MIN_MUT, "purity"]


def counts(cancer):
    if cancer == "COADREAD":
        z = np.load(os.path.join(UNI, "compartments.npz"), allow_pickle=True)
        pats = [str(n)[:12] for n in z["names"]]
    else:
        z = np.load(os.path.join(UNI, "partition", f"confirm_{cancer}.npz"), allow_pickle=True)
        pats = [str(k).split("::")[-1][:12] for k in z["keys"]]
    df = pd.DataFrame(np.asarray(z["counts"], float), columns=[str(c) for c in z["classes"]])
    df["patient"] = pats
    return df.groupby("patient").sum()


def boot_rho(v, y, rng):
    r = []
    for _ in range(B):
        s = rng.integers(0, len(y), len(y))
        r.append(spearmanr(v[s], y[s])[0])
    return np.nanpercentile(r, [2.5, 97.5])


def analyse(cancer, rng):
    c, pur = counts(cancer), purity(cancer)
    common = c.index.intersection(pur.index)
    c, y = c.loc[common], pur.loc[common].values
    tissue = c[[k for k in c.columns if GROUP_OF.get(k, 4) != 4]]
    tot = tissue.sum(1).clip(lower=1)
    cls = tissue.div(tot, axis=0)
    grp = pd.DataFrame({g: tissue[[k for k in tissue.columns if GROUP_OF[k] == i]].sum(1) for i, g in enumerate(GROUPS)}).div(tot, axis=0)
    rows = []
    for name, col in [(k, cls[k]) for k in cls.columns] + [(f"group:{g}", grp[g]) for g in GROUPS]:
        rows.append(dict(cancer=cancer, feature=name, rho=float(spearmanr(col.values, y)[0]), median_share=float(col.median()), mean_share=float(col.mean())))
    r = pd.DataFrame(rows)
    for name, col in (("TUM", cls["TUM"]), ("group:stroma", grp["stroma"])):
        lo, hi = boot_rho(col.values, y, rng)
        r.loc[r.feature.eq(name), ["lo", "hi"]] = [lo, hi]
    info = dict(cancer=cancer, patients=len(common), purity_median=float(np.median(y)), purity_q25=float(np.quantile(y, .25)), purity_q75=float(np.quantile(y, .75)),
                tum_share_median=float(cls.TUM.median()), tum_share_zero=float((cls.TUM == 0).mean()))
    return r, info


def main():
    pd.set_option("display.width", 250, "display.max_rows", 500, "display.max_columns", 40)
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(SEED)
    res, infos = [], []
    for cancer in STUDY:
        r, i = analyse(cancer, rng)
        res.append(r)
        infos.append(i)
    r, info = pd.concat(res), pd.DataFrame(infos).set_index("cancer")
    r.to_csv(os.path.join(OUT, "purity_check.csv"), index=False, float_format="%.4f")
    info.to_csv(os.path.join(OUT, "purity_info.csv"), float_format="%.4f")
    print("\npatients and purity proxy\n" + info.round(3).to_string())
    print("\nSpearman correlation of purity proxy with share among tissue tiles\n" + r.pivot(index="feature", columns="cancer", values="rho")[list(STUDY)].round(3).to_string())
    print("\nmedian share among tissue tiles\n" + r.pivot(index="feature", columns="cancer", values="median_share")[list(STUDY)].round(3).to_string())
    b = r.dropna(subset=["lo"])
    print("\nbootstrap intervals\n" + b[["cancer", "feature", "rho", "lo", "hi"]].round(3).to_string(index=False))
    cl = r[~r.feature.str.startswith("group:")]
    top = cl.sort_values("rho", ascending=False).groupby("cancer").head(1)
    print("\nclass with the largest positive correlation with purity\n" + top[["cancer", "feature", "rho", "median_share"]].round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
