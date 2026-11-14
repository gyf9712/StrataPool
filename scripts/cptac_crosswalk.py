#!/usr/bin/env python
"""Crosswalk CPTAC-COAD slides across IDC annotations, TCIA cohort builder and Patho-Bench's slide list."""
import collections
import os

import numpy as np
import pandas as pd
from idc_index import IDCClient

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pd.set_option("display.width", 200, "display.max_rows", 60, "display.max_columns", 30)
c = IDCClient()
c.fetch_index("sm_index")
idc = pd.read_csv(os.path.join(ROOT, "manifests/cptac_coad_idc.tsv"), sep="\t")
sm = c.sm_index[c.sm_index.SeriesInstanceUID.isin(idc.SeriesInstanceUID)]
d = idc.merge(sm[["SeriesInstanceUID", "ContainerIdentifier", "primaryAnatomicStructureModifier_CodeMeaning"]], on="SeriesInstanceUID")
d["idc_tag"] = d.primaryAnatomicStructureModifier_CodeMeaning.map({"Normal": "Normal", "Neoplasm, Primary": "Tumor"}).fillna("unannotated")
d["slide_id"] = d.PatientID + "-" + d.ContainerIdentifier.astype(str)
pb = {x.strip() for x in open(os.path.join(ROOT, "manifests/pb_slides_all.txt"))}
tb = pd.read_csv(os.path.join(ROOT, "manifests/coad_cohort_builder.tsv"), sep="\t", dtype=str)
print("IDC series", len(d), "slide id e.g.", d.slide_id.head(3).tolist())
print("Patho-Bench slides", len(pb), "found in IDC", len(pb & set(d.slide_id)), "missing e.g.", sorted(pb - set(d.slide_id))[:5])
print("cohort builder slides", tb.slide_id.nunique(), "e.g.", tb.slide_id.head(3).tolist(), "exact in IDC", len(set(tb.slide_id) & set(d.slide_id)))
d["in_pb"] = d.slide_id.isin(pb)
s = pd.read_csv(os.path.join(ROOT, "data/labels/cbioportal/coad_cptac_2019/data_clinical_sample.txt"), sep="\t", comment="#")
d["molecular"] = d.PatientID.isin(set(s.PATIENT_ID))
print("\nseries by idc_tag x Patho-Bench\n", pd.crosstab(d.idc_tag, d.in_pb))
print("\nseries by idc_tag x molecular\n", pd.crosstab(d.idc_tag, d.molecular))
print("\nPatho-Bench slides: patients", d[d.in_pb].PatientID.nunique(), "with cBioPortal molecular", d[d.in_pb & d.molecular].PatientID.nunique())
q = pd.read_csv(os.path.join(ROOT, "results/qc/slide_qc.tsv"), sep="\t")
q = q[q.cohort == "CPTAC"].copy()
q["SeriesInstanceUID"] = q.slide_id.str.split("::").str[1]
m = d.merge(q[["SeriesInstanceUID", "tissue_mm2", "file_gb", "laplacian_median", "nuc_diam_median", "od_rgb"]], on="SeriesInstanceUID")
print("\nmedian QC by group\n", m.groupby(["idc_tag", "in_pb"])[["tissue_mm2", "file_gb", "laplacian_median", "nuc_diam_median"]].median().round(2))
per = m[m.molecular].groupby("PatientID").agg(n=("in_pb", "size"), pb=("in_pb", "sum"), tags=("idc_tag", lambda x: "+".join(sorted(set(x)))))
print("\nmolecular patients by tag combination, and how many have a Patho-Bench slide\n", per.groupby("tags").agg(patients=("n", "size"), with_pb=("pb", lambda x: int((x > 0).sum()))))
d[["PatientID", "SeriesInstanceUID", "ContainerIdentifier", "slide_id", "idc_tag", "in_pb", "molecular"]].to_csv(os.path.join(ROOT, "manifests/cptac_slide_crosswalk.tsv"), sep="\t", index=False)
