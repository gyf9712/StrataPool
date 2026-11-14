#!/usr/bin/env python
"""Pick the 40 pilot slides per DECISIONS_2026-11-02.md section 6. Uses no molecular labels.

Writes manifests/pilot_slides.tsv and manifests/pilot_sr1482.tsv, the SR1482 files to
fetch ahead of the main download. SR1482 slides come from single-slide cases only,
because tumour_site is recorded per case and could not be assigned to one of two slides.
"""
import csv
import os
import re

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
EBI = "https://ftp.ebi.ac.uk/biostudies/fire/S-BIAD/285/S-BIAD1285/Files/"
SEED = 20261102
METASTASIS = r"liver|hepatectomy|lung|peritone|omentum|omental|adrenal"
PRIMARY = {"caecum", "sigmoid colon", "ascending colon", "transverse colon", "descending colon", "rectum", "sigmoid", "splenic flexure", "hepatic flexure"}

q = pd.read_csv(os.path.join(ROOT, "results/qc/slide_qc.tsv"), sep="\t")
rng = np.random.default_rng(SEED)
rows = []


def take(df, n, stratum):
    if len(df) < n:
        raise SystemExit(f"{stratum}: only {len(df)} candidates, need {n}")
    for _, r in df.sample(n, random_state=SEED).iterrows():
        rows.append(dict(slide_id=r.slide_id, cohort=r.cohort, stratum=stratum, tag=r.tag))


t = q[(q.cohort == "TCGA") & q.mpp.notna() & (q.tissue_mm2 >= 10)].copy()
take(t[t.tss == "AA"], 4, "TCGA Mirax AA")
take(t[t.tss == "AG"], 4, "TCGA Mirax AG")
take(t[(t.tss == "DM") & (t.pen_frac > 0.15)], 4, "TCGA DM ink")
aperio = t[(t.group == "TCGA/mpp 0.25") & (t.tss != "DM") & (t.pen_frac <= 0.05)]
sites = aperio.tss.value_counts().head(8).index
for site in sites:
    take(aperio[aperio.tss == site], 1, "TCGA Aperio clean")

c = q[(q.cohort == "CPTAC") & (q.tissue_mm2 >= 10)]
take(c[c.tag == "Normal"], 5, "CPTAC Normal tag")
take(c[c.tag == "Tumor"], 5, "CPTAC Tumor tag")

s = q[q.cohort == "SurGen"]
black = s[s.black_frac > 0.1]
take(black, 2, "SR386 black region")
take(s[~s.slide_id.isin(black.slide_id)], 2, "SR386 no black region")

names = [r["rel_path"] for r in csv.DictReader(open(os.path.join(ROOT, "manifests/surgen_czi.tsv")), delimiter="\t")]
stems = [os.path.basename(n)[:-4] for n in names if n.startswith("SR1482")]
per_case = pd.Series(stems).str.extract(r"_T(\d+)_")[0].value_counts()
single = {f"{int(k):03d}" for k, v in per_case.items() if v == 1}
lab = pd.read_csv(os.path.join(ROOT, "data/labels/surgen/SR1482_labels.csv"), dtype=str, keep_default_na=False)
lab = lab[lab.case_id.isin(single)]
site = lab.tumour_site.str.lower().str.strip()
primary = lab[site.isin(PRIMARY)]
metastasis = lab[site.str.contains(METASTASIS, regex=True) & ~site.str.contains("flexure")]
print("SR1482 single-slide cases: primary", len(primary), "metastasis", len(metastasis))
fetch = []
for df, n, stratum in ((primary, 3, "SR1482 primary"), (metastasis, 3, "SR1482 metastasis")):
    for _, r in df.sample(n, random_state=SEED).iterrows():
        sid = f"SR1482_40X_HE_T{r.case_id}_01"
        rows.append(dict(slide_id=sid, cohort="SurGen", stratum=stratum, tag="SR1482"))
        fetch.append(dict(url=f"{EBI}SR1482_WSIs/{sid}.czi", rel_path=f"SR1482_WSIs/{sid}.czi", size="", md5=""))
        print(stratum, sid, r.tumour_site)
d = pd.DataFrame(rows)


def where(r):
    if r.cohort == "TCGA":
        return os.path.join(RAW, "tcga_coadread", r.tag, r.slide_id + ".svs"), "openslide"
    if r.cohort == "CPTAC":
        return os.path.join(RAW, "cptac_coad", *r.slide_id.split("::")), "dicom"
    return os.path.join(RAW, "surgen", r.tag + "_WSIs", r.slide_id + ".czi"), "czi"


d[["path", "kind"]] = [where(r) for r in d.itertuples()]
d["slide_key"] = [re.sub(r"[^A-Za-z0-9_.-]", "_", x)[:90] for x in d.slide_id]
d.to_csv(os.path.join(ROOT, "manifests/pilot_slides.tsv"), sep="\t", index=False)
pd.DataFrame(fetch).to_csv(os.path.join(ROOT, "manifests/pilot_sr1482.tsv"), sep="\t", index=False)
print(d.groupby("stratum").size().to_string())
print("total", len(d))
