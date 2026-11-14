#!/usr/bin/env python
"""Build manifests/targets_long.csv with harmonized molecular labels, and print label QC.

Rules: non-results stay missing with a reason, never negative. Patient ids carry the
cohort, because SurGen reuses case_id across SR386 and SR1482. RAS tasks cover codons
12, 13 and 61, the region tested in every cohort; mutations elsewhere are missing, not negative.
"""
import collections
import csv
import os
import re

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAB = os.path.join(ROOT, "data", "labels")
OUT = os.path.join(ROOT, "manifests", "targets_long.csv")
HOTSPOT = {12, 13, 61}
AA3 = r"(?:Gly|Ala|Gln|Lys|Val|Asp|Cys|Ser|Arg|Leu|His|Thr|Pro|Ile|Asn|Glu|Phe|Tyr|Trp|Met)"
rows = []


def add(pid, task, family, value, method, source, missing=""):
    assert (value == "") == bool(missing), (pid, task, value, missing)
    rows.append(dict(patient_id=pid, task=task, family=family, value=value, label_method=method,
                     unit="binary", time="", event="", source_file=source, missing_reason=missing))


def hotspot_from_codons(codons):
    """1 if any codon is a hotspot, '' if only non-hotspot mutations were found."""
    return 1 if set(codons) & HOTSPOT else ""


def sr386_status(value):
    """Return WT, M, or a missing reason for one tested region."""
    v = (value or "").strip()
    if v.upper() == "WT":
        return "WT"
    if v.startswith("M"):
        return "M"
    return "NA"


def surgen_sr386():
    src = "surgen/SR386_labels.csv"
    d = pd.read_csv(os.path.join(LAB, src), dtype=str, keep_default_na=False)
    for _, r in d.iterrows():
        pid = f"SURGEN::SR386::{r.case_id}"
        for gene, cols, task in (("KRAS", ["kras_ex_2", "kras_ex_3"], "KRAS_hotspot"), ("NRAS", ["nras_ex_2", "nras_ex_3"], "NRAS_hotspot")):
            st = [sr386_status(r[c]) for c in cols]
            if "M" in st:
                # Exons 2 and 3 also hold non-hotspot changes, such as KRAS G60V and NRAS codon 14.
                cods = [int(x) for c in cols for x in re.findall(r"(?:\b[A-Z]|codon )(\d+)", r[c])]
                hit = hotspot_from_codons(cods)
                add(pid, task, "RAS", hit, "SR386 exon2/3 assay", src, "" if hit != "" else "non-hotspot mutation")
            elif all(s == "WT" for s in st):
                other = sr386_status(r.get("kras_codon_117", "")) if gene == "KRAS" else "WT"
                add(pid, task, "RAS", 0, "SR386 exon2/3 assay", src) if other != "M" else add(pid, task, "RAS", "", "SR386 exon2/3 assay", src, "non-hotspot KRAS mutation (codon 117)")
            else:
                add(pid, task, "RAS", "", "SR386 exon2/3 assay", src, "exon 2 or 3 not resulted")
        b = r.braf_mutant_status.strip()
        if b.upper() == "WT":
            add(pid, "BRAF_V600E", "MSI", 0, "SR386 assay", src)
        elif "V600E" in b:
            add(pid, "BRAF_V600E", "MSI", 1, "SR386 assay, low level" if "LOW" in b.upper() else "SR386 assay", src)
        elif b.startswith("M"):
            add(pid, "BRAF_V600E", "MSI", "", "SR386 assay", src, "non-V600E BRAF change")
        else:
            add(pid, "BRAF_V600E", "MSI", "", "SR386 assay", src, f"not resulted: {b or 'blank'}")
        m = r.mmr_loss_binary.strip()
        method = "IHC MLH1 and PMS2 only"
        add(pid, "MMR_loss", "MSI", int(m), method, src) if m in ("0", "1") else add(pid, "MMR_loss", "MSI", "", method, src, "blank")
        add(pid, "MSI_or_dMMR", "MSI", int(m), method, src) if m in ("0", "1") else add(pid, "MSI_or_dMMR", "MSI", "", method, src, "blank")
        v = r.died_within_5_years.strip()
        days = pd.to_numeric(r.days_till_death, errors="coerce")
        if v not in ("0", "1"):
            add(pid, "died_5y", "survival", "", "all-cause, registry", src, "blank")
        elif v == "1" and days > 1826:
            add(pid, "died_5y", "survival", "", "all-cause, registry", src, "coded died within 5y but days_till_death>1826")
        else:
            add(pid, "died_5y", "survival", int(v), "all-cause, registry", src)
        diff = r.differentiation.strip().lower()
        if diff.startswith("poor"):
            add(pid, "poorly_diff", "morphology", 1, "pathology record", src)
        elif diff in ("mod", "well") or diff.startswith("mod (pred"):
            add(pid, "poorly_diff", "morphology", 0, "pathology record", src)
        else:
            add(pid, "poorly_diff", "morphology", "", "pathology record", src, f"mixed or blank: {diff or 'blank'}")
        tt = r.tumour_type.strip().lower()
        add(pid, "mucinous", "morphology", int("mucin" in tt), "pathology record", src) if tt else add(pid, "mucinous", "morphology", "", "pathology record", src, "blank")
        lvi = r.em_lvi.strip().lower()
        if lvi in ("y", "n", "not identified", "not present"):
            add(pid, "lvi", "morphology", int(lvi == "y"), "pathology record", src)
        else:
            add(pid, "lvi", "morphology", "", "pathology record", src, f"unclear: {lvi or 'blank'}")
    return d


def sr1482_ras(value):
    v = value.strip()
    # "No mutation (codon 117 failed)" counts as negative: 117 is outside the hotspot task.
    if v.lower().startswith("no mutation"):
        return 0, ""
    codons = [int(x) for x in re.findall(rf"p\.\(?{AA3}(\d+)", v)]
    if codons:
        hit = hotspot_from_codons(codons)
        return (hit, "") if hit != "" else ("", "non-hotspot mutation")
    return "", f"not resulted: {v or 'blank'}"


def surgen_sr1482():
    src = "surgen/SR1482_labels.csv"
    d = pd.read_csv(os.path.join(LAB, src), dtype=str, keep_default_na=False)
    odd = collections.Counter()
    conflict = 0
    for _, r in d.iterrows():
        pid = f"SURGEN::SR1482::{r.case_id}"
        for gene, task in (("KRAS", "KRAS_hotspot"), ("NRAS", "NRAS_hotspot")):
            val, why = sr1482_ras(r[gene])
            add(pid, task, "RAS", val, "SR1482 clinical assay", src, why)
        b = r.BRAF.strip()
        if b.lower() == "no mutation":
            add(pid, "BRAF_V600E", "MSI", 0, "SR1482 clinical assay", src)
        elif "Val600Glu" in b:
            add(pid, "BRAF_V600E", "MSI", 1, "SR1482 clinical assay", src)
        elif "p.(" in b:
            add(pid, "BRAF_V600E", "MSI", "", "SR1482 clinical assay", src, "non-V600E BRAF change")
        else:
            add(pid, "BRAF_V600E", "MSI", "", "SR1482 clinical assay", src, f"not resulted: {b or 'blank'}")
        mmr_t = r.MMR.strip()
        low = mmr_t.lower()
        if low == "no loss":
            mmr = 0
        elif re.fullmatch(r"loss of (mlh1 & pms2|msh2 & msh6|pms2|msh6|msh2|mlh1)", low):
            mmr = 1
        elif low == "pms2 loss" or low.startswith(("loss of mlh1 & pms2. focal", "ss of nuclear staining for mlh1, pms2")):
            # Read by hand: clear loss in free text. Cases 284, 239, 063; 284 and 063 are also MSI High.
            # Cases 020 (partial, inconsistent pattern) and 412 (patchy MSH6, No MSI) stay missing below.
            mmr = 1
        elif low in ("not performed", ""):
            mmr = None
        else:
            mmr = None
            odd[mmr_t[:90]] += 1
        msi_t = r.MSI.strip().lower()
        msi = 1 if msi_t == "msi high" else 0 if msi_t == "no msi" else None
        add(pid, "MMR_loss", "MSI", mmr if mmr is not None else "", "IHC panel", src, "" if mmr is not None else f"not usable: {mmr_t[:40] or 'blank'}")
        add(pid, "MSI_PCR", "MSI", msi if msi is not None else "", "PCR fragment analysis", src, "" if msi is not None else f"not usable: {r.MSI.strip() or 'blank'}")
        known = [x for x in (mmr, msi) if x is not None]
        if msi_t == "msi low":
            add(pid, "MSI_or_dMMR", "MSI", "", "composite", src, "MSI-Low, not assigned")
        elif not known:
            add(pid, "MSI_or_dMMR", "MSI", "", "composite", src, "neither assay usable")
        elif mmr is not None and msi is not None and mmr != msi:
            conflict += 1
            add(pid, "MSI_or_dMMR", "MSI", "", "composite", src, "IHC and PCR disagree")
        else:
            add(pid, "MSI_or_dMMR", "MSI", max(known), "composite: " + "+".join(n for n, x in (("IHC", mmr), ("PCR", msi)) if x is not None), src)
    print("SR1482 MMR free-text values set to missing:", dict(odd))
    print("SR1482 IHC and PCR disagreements excluded from composite:", conflict)
    return d


def maf_tasks(path, cases, sample_to_case=None):
    m = pd.read_csv(path, sep="\t", comment="#", low_memory=False, usecols=["Hugo_Symbol", "Tumor_Sample_Barcode", "Variant_Classification", "HGVSp_Short"])
    m["case"] = m.Tumor_Sample_Barcode.map(sample_to_case) if sample_to_case else m.Tumor_Sample_Barcode.str[:12]
    seq = set(m.case.dropna()) & set(cases)
    silent = {"Silent", "Intron", "3'UTR", "5'UTR", "3'Flank", "5'Flank", "IGR", "RNA"}
    ns = m[~m.Variant_Classification.isin(silent)]
    calls = {g: collections.defaultdict(list) for g in ("KRAS", "NRAS", "BRAF", "TP53", "APC", "PIK3CA", "SMAD4")}
    for g, c, h in zip(ns.Hugo_Symbol, ns.case, ns.HGVSp_Short.fillna("")):
        if g in calls:
            calls[g][c].append(h)
    return seq, calls


def tcga():
    out = os.path.join(LAB, "cbioportal/coadread_tcga_pan_can_atlas_2018")
    meta = pd.read_csv(os.path.join(ROOT, "manifests/tcga_coadread_dx.meta.tsv"), sep="\t")
    cases = set(meta.case)
    src = "cbioportal/coadread_tcga_pan_can_atlas_2018"
    seq, calls = maf_tasks(os.path.join(out, "data_mutations.txt"), cases)
    for c in sorted(seq):
        pid = f"TCGA::{c}"
        for gene, task in (("KRAS", "KRAS_hotspot"), ("NRAS", "NRAS_hotspot")):
            cods = [int(x) for h in calls[gene][c] for x in re.findall(r"p\.[A-Z](\d+)", h)]
            if not calls[gene][c]:
                add(pid, task, "RAS", 0, "WES MC3", src)
            elif hotspot_from_codons(cods) == 1:
                add(pid, task, "RAS", 1, "WES MC3", src)
            else:
                add(pid, task, "RAS", "", "WES MC3", src, "non-hotspot mutation")
        b = calls["BRAF"][c]
        if not b:
            add(pid, "BRAF_V600E", "MSI", 0, "WES MC3", src)
        elif any("V600E" in h for h in b):
            add(pid, "BRAF_V600E", "MSI", 1, "WES MC3", src)
        else:
            add(pid, "BRAF_V600E", "MSI", "", "WES MC3", src, "non-V600E BRAF change")
        for gene in ("TP53", "APC", "PIK3CA", "SMAD4"):
            add(pid, f"{gene}_any", "driver", int(bool(calls[gene][c])), "WES MC3, any non-silent", src)
    s = pd.read_csv(os.path.join(out, "data_clinical_sample.txt"), sep="\t", comment="#", low_memory=False)
    s = s[s.PATIENT_ID.isin(cases)].drop_duplicates("PATIENT_ID")
    for c, v in zip(s.PATIENT_ID, pd.to_numeric(s.MSI_SCORE_MANTIS, errors="coerce")):
        if pd.isna(v):
            add(f"TCGA::{c}", "MSI_or_dMMR", "MSI", "", "MANTIS>0.4", src, "no score")
        else:
            add(f"TCGA::{c}", "MSI_or_dMMR", "MSI", int(v > 0.4), "MANTIS>0.4", src)
    p = pd.read_csv(os.path.join(out, "data_clinical_patient.txt"), sep="\t", comment="#", low_memory=False)
    sub = dict(zip(p.PATIENT_ID, p.SUBTYPE))
    agree = collections.Counter()
    for c, v in zip(s.PATIENT_ID, pd.to_numeric(s.MSI_SCORE_MANTIS, errors="coerce")):
        st = sub.get(c)
        if isinstance(st, str) and not pd.isna(v):
            agree[(st.split("_")[1], "MANTIS_pos" if v > 0.4 else "MANTIS_neg")] += 1
    print("TCGA subtype versus MANTIS:", sorted(agree.items()))


def cptac():
    out = os.path.join(LAB, "cbioportal/coad_cptac_2019")
    src = "cbioportal/coad_cptac_2019"
    s = pd.read_csv(os.path.join(out, "data_clinical_sample.txt"), sep="\t", comment="#", low_memory=False)
    samp = dict(zip(s.SAMPLE_ID, s.PATIENT_ID))
    seq, calls = maf_tasks(os.path.join(out, "data_mutations.txt"), set(s.PATIENT_ID), samp)
    for c in sorted(seq):
        pid = f"CPTAC::{c}"
        for gene, task in (("KRAS", "KRAS_hotspot"), ("NRAS", "NRAS_hotspot")):
            cods = [int(x) for h in calls[gene][c] for x in re.findall(r"p\.[A-Z](\d+)", h)]
            if not calls[gene][c]:
                add(pid, task, "RAS", 0, "WES", src)
            elif hotspot_from_codons(cods) == 1:
                add(pid, task, "RAS", 1, "WES", src)
            else:
                add(pid, task, "RAS", "", "WES", src, "non-hotspot mutation")
        b = calls["BRAF"][c]
        if not b:
            add(pid, "BRAF_V600E", "MSI", 0, "WES", src)
        elif any("V600E" in h for h in b):
            add(pid, "BRAF_V600E", "MSI", 1, "WES", src)
        else:
            add(pid, "BRAF_V600E", "MSI", "", "WES", src, "non-V600E BRAF change")
    for c, v in zip(s.PATIENT_ID, s.MSI_STATUS.fillna("")):
        pid = f"CPTAC::{c}"
        if v in ("MSI-H", "MSS"):
            add(pid, "MSI_or_dMMR", "MSI", int(v == "MSI-H"), "study MSI status", src)
        else:
            add(pid, "MSI_or_dMMR", "MSI", "", "study MSI status", src, f"not resulted: {v or 'blank'}")


surgen_sr386()
surgen_sr1482()
tcga()
cptac()
df = pd.DataFrame(rows)
assert not df.duplicated(["patient_id", "task"]).any(), df[df.duplicated(["patient_id", "task"], keep=False)].head()
df.to_csv(OUT, index=False, quoting=csv.QUOTE_MINIMAL)
df["cohort"] = df.patient_id.str.replace(r"::[^:]*$", "", regex=True).str.replace(r"^(TCGA|CPTAC)::.*", r"\1", regex=True)
df["v"] = pd.to_numeric(df.value, errors="coerce")
tab = df.groupby(["task", "cohort"]).agg(pos=("v", lambda x: int((x == 1).sum())), neg=("v", lambda x: int((x == 0).sum())), missing=("v", lambda x: int(x.isna().sum())))
tab["K_max_80pct"] = (tab[["pos", "neg"]].min(axis=1) * 0.8).astype(int)
print(tab.to_string())
print("\nmissing reasons, top per task")
for t, g in df[df.missing_reason != ""].groupby("task"):
    print(t, g.missing_reason.str.slice(0, 40).value_counts().head(5).to_dict())
print("\nBRAF_V600E low-level positives:", int(df[(df.task == "BRAF_V600E") & df.label_method.str.contains("low level")].shape[0]))
print("composite methods:", df[df.task == "MSI_or_dMMR"].label_method.value_counts().to_dict())
print("rows", len(df), "patients", df.patient_id.nunique(), "written to", OUT)
