#!/usr/bin/env python
"""Build data/multimodal/: slide, clinical, mutation, report and treatment tables per patient.

Patient ids match manifests/targets_long.csv. Untested is never wild type: a gene outside a
cohort's assay stays blank. Only TCGA has reports. KRAS_hotspot, NRAS_hotspot and BRAF_V600E come
from targets_long so that all cohorts share one definition; {GENE}_any exists only with WES.

Report text can state a molecular result, so reports.jsonl also holds text_masked, which drops any
sentence naming a test or gene. The TF-IDF baselines measure what still predicts the label after that.
"""
import json
import os
import re
import zipfile

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAB = os.path.join(ROOT, "data", "labels")
OUT = os.path.join(ROOT, "data", "multimodal")
TCGA_STUDY, CPTAC_STUDY = "coadread_tcga_pan_can_atlas_2018", "coad_cptac_2019"
NA = {"", "NA", "-", "[Not Available]", "[Not Applicable]", "[Unknown]", "[Discrepancy]", "Not specifed", "Not specified"}
SEED = 20261102

ICD_LOCATION = {"C18.0": "right", "C18.2": "right", "C18.3": "right", "C18.4": "right", "C18.5": "left", "C18.6": "left", "C18.7": "left", "C19.9": "rectum", "C20.9": "rectum"}
# Rectum first so rectosigmoid goes with rectum, as in SR386's own grouping. Transverse goes with right.
LOCATION = (("rectum", r"\brecto|\brectum|\brectal"), ("right", r"caecum|cecum|ascending|hepati[xc] flexure|transverse|tranverse"), ("left", r"descending|splenic flexure|sigmoid"))
METASTASIS = r"liver|hepatectomy|lung|peritone|omentum|omental|adrenal"

PANEL = ["APC", "TP53", "KRAS", "NRAS", "BRAF", "PIK3CA", "SMAD4", "FBXW7", "TCF7L2", "ARID1A", "SOX9", "AMER1", "RNF43", "ZNRF3", "CTNNB1", "BCL9L", "ACVR2A", "TGFBR2", "SMAD2", "SMAD3",
         "PTEN", "ERBB2", "ERBB3", "EGFR", "MET", "GNAS", "ATM", "RBM10", "POLE", "POLD1", "MLH1", "MSH2", "MSH6", "PMS2"]
PATHWAYS = {"WNT": ["APC", "CTNNB1", "TCF7L2", "AMER1", "RNF43", "ZNRF3", "SOX9", "BCL9L"], "RAS_RAF": ["KRAS", "NRAS", "BRAF", "ERBB2", "ERBB3", "EGFR", "MET"], "PI3K": ["PIK3CA", "PTEN"],
            "TP53": ["TP53", "ATM"], "TGFB": ["SMAD4", "SMAD2", "SMAD3", "ACVR2A", "TGFBR2"], "DNA_REPAIR": ["POLE", "POLD1", "MLH1", "MSH2", "MSH6", "PMS2"]}
SILENT = {"Silent", "Intron", "3'UTR", "5'UTR", "3'Flank", "5'Flank", "IGR", "RNA"}

REGIMENS = {"FOLFOXIRI": ("fluorouracil", "leucovorin", "oxaliplatin", "irinotecan"), "FOLFOX": ("fluorouracil", "leucovorin", "oxaliplatin"), "FOLFIRI": ("fluorouracil", "leucovorin", "irinotecan"),
            "XELOX": ("capecitabine", "oxaliplatin"), "CAPOX": ("capecitabine", "oxaliplatin"), "CAPEOX": ("capecitabine", "oxaliplatin")}
AGENTS = {"fluorouracil": r"5\s*-?\s*FU|FLUOROURACIL|FLOUROURACIL|FLUORUORACIL|ADRUCIL", "leucovorin": r"LEUCOVORIN|LEVCOVORIN|FOLINIC|\bLV\b", "oxaliplatin": r"OXALIPLATIN|ELOXATIN", "irinotecan": r"IRINOTECAN|CAMPTOSAR|CPT-?11",
          "capecitabine": r"CAPECITABINE|XELODA", "bevacizumab": r"BEVACIZUMAB|AVASTIN", "cetuximab": r"CETUXIMAB|ERBITUX", "panitumumab": r"PANITUMUMAB|VECTIBIX"}

MOLECULAR = re.compile(r"microsatellite|\bMSI\b|\bMSS\b|mismatch repair|\b[dp]?MMR\b|MLH-?1|MSH-?2|MSH-?6|PMS-?2|\bK-?RAS\b|\bN-?RAS\b|\bBRAF\b|PIK3CA|\bp53\b|\bTP53\b|\bAPC\b|\bSMAD4\b|mutation|mutated|wild[- ]type|"
                       r"\bEGFR\b|sequenc|\bPCR\b|immunohistochem|\bIHC\b|immunostain|\bmolecular\b|lynch|hereditary|HNPCC", re.I)


def clean(v):
    v = str(v).strip()
    return "" if v in NA else v


def read_table(path, **kw):
    """Tab-separated file with leading # comment lines. A # later in a row is data, so comment= is not used."""
    with open(path, errors="replace") as f:
        skip = 0
        while f.readline().startswith("#"):
            skip += 1
    return pd.read_csv(path, sep="\t", skiprows=skip, dtype=str, keep_default_na=False, quoting=3, **kw)


def cbio(study, name, **kw):
    return read_table(os.path.join(LAB, "cbioportal", study, name), **kw)


def location(text):
    t = str(text).lower()
    for name, pattern in LOCATION:
        if re.search(pattern, t):
            return name
    return ""


def tnm(text, letter, top):
    m = re.search(rf"(?<![A-Za-z])y?[pc]?{letter}\s?([0-{top}])", str(text), re.I)
    return m.group(1) if m else ""


def stage_group(v):
    m = re.match(r"(IV|III|II|I|[1-4])", clean(v).upper().replace("STAGE", "").strip())
    return {"I": "1", "II": "2", "III": "3", "IV": "4"}.get(m.group(1), m.group(1)) if m else ""


def stage_from_tnm(t, n, m):
    if m == "1":
        return "4"
    if n and n != "0":
        return "3"
    if n == "0" and m != "1":
        return {"1": "1", "2": "1", "3": "2", "4": "2"}.get(t, "")
    return ""


def yes_no(v):
    v = clean(v).upper()
    return "1" if v in ("YES", "Y") else "0" if v in ("NO", "N") else ""


def event(v):
    v = clean(v)
    return v[0] if v[:1] in ("0", "1") else ""


def num(v):
    v = clean(v)
    try:
        return f"{float(v):g}"
    except ValueError:
        return ""


def build_slides():
    q = pd.read_csv(os.path.join(ROOT, "results/qc/slide_qc.tsv"), sep="\t").drop_duplicates("slide_id", keep="last").set_index("slide_id")
    rows = []
    for r in pd.read_csv(os.path.join(ROOT, "manifests/tcga_coadread_dx.meta.tsv"), sep="\t", dtype=str).itertuples():
        reason = ""
        if r.slide_id in q.index:
            if pd.isna(q.loc[r.slide_id, "mpp"]):
                reason = "no mpp, too low resolution"
            elif q.loc[r.slide_id, "tissue_mm2"] < 1:
                reason = "near blank, pending full-resolution check"
        rows.append(dict(patient_id=f"TCGA::{r.case}", cohort="TCGA", subcohort=r.project, site=r.tss, slide_id=r.slide_id, on_disk=1, qc_done=int(r.slide_id in q.index), exclude_reason=reason))
    for r in pd.read_csv(os.path.join(ROOT, "manifests/cptac_slide_crosswalk.tsv"), sep="\t", dtype=str, keep_default_na=False).itertuples():
        mol = str(r.molecular).lower() in ("true", "1", "yes")
        rows.append(dict(patient_id=f"CPTAC::{r.PatientID}", cohort="CPTAC", subcohort=r.idc_tag, site="CPTAC", slide_id=r.slide_id, on_disk=1, qc_done=int(f"{r.PatientID}::{r.SeriesInstanceUID}" in q.index), exclude_reason="" if mol else "no molecular data"))
    raw = os.path.join(ROOT, "data/raw/surgen")
    for p in pd.read_csv(os.path.join(ROOT, "manifests/surgen_czi.tsv"), sep="\t", dtype=str).rel_path:
        sub, case = re.search(r"(SR\d+)_40X_HE_T(\d+)_", os.path.basename(p)).groups()
        sid = os.path.basename(p)[:-4]
        rows.append(dict(patient_id=f"SURGEN::{sub}::{case}", cohort="SurGen", subcohort=sub, site=sub, slide_id=sid, on_disk=int(os.path.exists(os.path.join(raw, p))), qc_done=int(sid in q.index), exclude_reason=""))
    return pd.DataFrame(rows)


def clinical_tcga(slides):
    p = cbio(TCGA_STUDY, "data_clinical_patient.txt")
    s = cbio(TCGA_STUDY, "data_clinical_sample.txt")
    s = s[s.SAMPLE_ID.str.endswith("-01")].drop_duplicates("PATIENT_ID").set_index("PATIENT_ID")
    bio = pd.concat([pd.read_csv(os.path.join(LAB, f"tcga_biotab/nationwidechildrens.org_clinical_patient_{x}.txt"), sep="\t", skiprows=[1, 2], dtype=str, keep_default_na=False) for x in ("coad", "read")])
    bio = bio.drop_duplicates("bcr_patient_barcode").set_index("bcr_patient_barcode")
    site = slides[slides.cohort == "TCGA"].drop_duplicates("patient_id").set_index("patient_id").site
    rows = []
    for r in p.to_dict("records"):
        c = r["PATIENT_ID"]
        pid = f"TCGA::{c}"
        smp = s.loc[c] if c in s.index else {}
        b = bio.loc[c] if c in bio.index else {}
        detail = clean(smp.get("CANCER_TYPE_DETAILED", ""))
        rows.append(dict(patient_id=pid, cohort="TCGA", subcohort=r["CANCER_TYPE_ACRONYM"], site=site.get(pid, clean(smp.get("TISSUE_SOURCE_SITE_CODE", ""))), age=num(r["AGE"]), sex=clean(r["SEX"])[:1].upper(),
                         stage_group=stage_group(r["AJCC_PATHOLOGIC_TUMOR_STAGE"]), stage_source="reported", pT=tnm(r["PATH_T_STAGE"], "T", 4), pN=tnm(r["PATH_N_STAGE"], "N", 3), pM=tnm(r["PATH_M_STAGE"], "M", 1),
                         location=ICD_LOCATION.get(clean(r["ICD_O_3_SITE"]), ""), location_raw=clean(r["ICD_O_3_SITE"]), is_metastasis="0", is_biopsy="", mucinous=("1" if "mucinous" in detail.lower() else "0") if detail else "",
                         poorly_diff="", lvi=yes_no(b.get("lymphovascular_invasion_indicator", "")), venous_invasion=yes_no(b.get("vascular_invasion_indicator", "")), perineural_invasion=yes_no(b.get("perineural_invasion", "")),
                         neoadjuvant=yes_no(r["HISTORY_NEOADJUVANT_TRTYN"]), os_months=num(r["OS_MONTHS"]), os_event=event(r["OS_STATUS"]), dfs_months=num(r["DFS_MONTHS"]), dfs_event=event(r["DFS_STATUS"]), died_5y=""))
    return rows


def clinical_cptac():
    rows = []
    for r in cbio(CPTAC_STUDY, "data_clinical_patient.txt").to_dict("records"):
        hist = clean(r["HISTOLOGY"])
        rows.append(dict(patient_id=f"CPTAC::{r['PATIENT_ID']}", cohort="CPTAC", subcohort="CPTAC", site="CPTAC", age=num(r["AGE"]), sex=clean(r["SEX"])[:1].upper(), stage_group=stage_group(r["STAGE"]), stage_source="reported",
                         pT=tnm(r["PATHOLOGY_T_STAGE"], "T", 4), pN=tnm(r["PATHOLOGY_N_STAGE"], "N", 3), pM="", location=location(r["TUMOR_SITE"]), location_raw=clean(r["TUMOR_SITE"]), is_metastasis="0", is_biopsy="",
                         mucinous={"Mucinous": "1", "Not Mucinous": "0"}.get(hist, ""), poorly_diff="", lvi="", venous_invasion="", perineural_invasion="", neoadjuvant="", os_months=num(r["OS_MONTHS"]), os_event=event(r["OS_STATUS"]),
                         dfs_months=num(r["DFS_MONTHS"]), dfs_event=event(r["DFS_STATUS"]), died_5y=""))
    return rows


def clinical_surgen(wide):
    rows = []
    d = pd.read_csv(os.path.join(LAB, "surgen/SR386_labels.csv"), dtype=str, keep_default_na=False)
    print("SR386 primary_metastatic", d.primary_metastatic.value_counts().to_dict())
    for r in d.to_dict("records"):
        pid = f"SURGEN::SR386::{r['case_id']}"
        pT, pN, pM = tnm(r["pT"], "T", 4), tnm(r["pN"], "N", 3), tnm(r["pM"], "M", 1)
        reported = stage_group(r["stage_subgroup"]) or stage_group(r["stage"])
        y = "1" if r["pT"].strip().lower().startswith("y") or r["pN"].strip().lower().startswith("y") else ""
        pre = {clean(r["pre-op_radio"]).upper(), clean(r["pre-op_chemo"]).upper()}
        rows.append(dict(patient_id=pid, cohort="SurGen", subcohort="SR386", site="SR386", age=num(r["age_at_diagnosis"]), sex=clean(r["sex"])[:1].upper(), stage_group=reported or stage_from_tnm(pT, pN, pM), stage_source="reported" if reported else "derived from TNM",
                         pT=pT, pN=pN, pM=pM, location=location(r["site_of_tumour"]), location_raw=clean(r["site_of_tumour"]), is_metastasis={"P": "0", "M": "1"}.get(r["primary_metastatic"].strip().upper(), ""), is_biopsy="1" if "biopsy" in r["site_of_tumour"].lower() else "",
                         mucinous=wide.get("mucinous", {}).get(pid, ""), poorly_diff=wide.get("poorly_diff", {}).get(pid, ""), lvi=wide.get("lvi", {}).get(pid, ""), venous_invasion="", perineural_invasion="",
                         neoadjuvant="1" if y or "Y" in pre else "0" if "N" in pre else "", os_months="", os_event="", dfs_months="", dfs_event="", died_5y=wide.get("died_5y", {}).get(pid, "")))
    d = pd.read_csv(os.path.join(LAB, "surgen/SR1482_labels.csv"), dtype=str, keep_default_na=False)
    for r in d.to_dict("records"):
        site = r["tumour_site"].lower()
        text = " ".join(r[c] for c in ("pT", "pN", "pM", "stage_notes", "dukes"))
        pT, pN, pM = tnm(text, "T", 4), tnm(text, "N", 3), tnm(text, "M", 1)
        meta = bool(re.search(METASTASIS, site)) and "flexure" not in site
        derived = stage_from_tnm(pT, pN, pM)
        rows.append(dict(patient_id=f"SURGEN::SR1482::{r['case_id']}", cohort="SurGen", subcohort="SR1482", site="SR1482", age=num(r["age"]), sex=clean(r["sex"])[:1].upper(), stage_group=derived, stage_source="derived from TNM" if derived else "",
                         pT=pT, pN=pN, pM=pM, location="" if meta else location(site), location_raw=clean(r["tumour_site"]), is_metastasis="1" if meta else "", is_biopsy="1" if "biopsy" in site else "", mucinous="", poorly_diff="", lvi="", venous_invasion="", perineural_invasion="",
                         neoadjuvant="1" if re.search(r"\by[pc]?[TN]\s?\d", text) else "", os_months="", os_event="", dfs_months="", dfs_event="", died_5y=""))
    return rows


def molecular_summary():
    rows = []
    s = cbio(TCGA_STUDY, "data_clinical_sample.txt")
    s = s[s.SAMPLE_ID.str.endswith("-01")].drop_duplicates("PATIENT_ID")
    sub = cbio(TCGA_STUDY, "data_clinical_patient.txt").set_index("PATIENT_ID").SUBTYPE
    for r in s.to_dict("records"):
        rows.append(dict(patient_id=f"TCGA::{r['PATIENT_ID']}", subtype=clean(sub.get(r["PATIENT_ID"], "")), tmb_nonsyn=num(r["TMB_NONSYNONYMOUS"]), msi_mantis=num(r["MSI_SCORE_MANTIS"]), msi_sensor=num(r["MSI_SENSOR_SCORE"]), aneuploidy=num(r["ANEUPLOIDY_SCORE"])))
    p = cbio(CPTAC_STUDY, "data_clinical_patient.txt").set_index("PATIENT_ID")
    for r in cbio(CPTAC_STUDY, "data_clinical_sample.txt").to_dict("records"):
        c = r["PATIENT_ID"]
        rows.append(dict(patient_id=f"CPTAC::{c}", subtype=clean(p.loc[c, "INTEGRATED_PHENOTYPE"]), tmb_nonsyn=num(r["TMB_NONSYNONYMOUS"]), msi_mantis="", msi_sensor="", aneuploidy=""))
    return pd.DataFrame(rows)


def mutations():
    cols = ["Hugo_Symbol", "Tumor_Sample_Barcode", "Variant_Classification", "HGVSp_Short", "Hotspot", "t_ref_count", "t_alt_count"]
    parts, profiled = [], {}
    for cohort, study in (("TCGA", TCGA_STUDY), ("CPTAC", CPTAC_STUDY)):
        m = cbio(study, "data_mutations.txt", usecols=cols)
        if cohort == "TCGA":
            other = m[~m.Tumor_Sample_Barcode.str.endswith("-01")]
            print("TCGA MAF rows outside primary tumour samples:", len(other), "samples", other.Tumor_Sample_Barcode.nunique())
            m = m[m.Tumor_Sample_Barcode.str.endswith("-01")].copy()
            m["patient_id"] = "TCGA::" + m.Tumor_Sample_Barcode.str[:12]
        else:
            m["patient_id"] = "CPTAC::" + m.Tumor_Sample_Barcode
        profiled[cohort] = set(m.patient_id)
        m = m[~m.Variant_Classification.isin(SILENT)]
        ref, alt = pd.to_numeric(m.t_ref_count, errors="coerce"), pd.to_numeric(m.t_alt_count, errors="coerce")
        parts.append(pd.DataFrame(dict(patient_id=m.patient_id, cohort=cohort, gene=m.Hugo_Symbol, variant_class=m.Variant_Classification, hgvsp=m.HGVSp_Short, hotspot=m.Hotspot, t_vaf=(alt / (alt + ref)).round(3))))
    return pd.concat(parts), profiled


def mutation_matrix(long, profiled, wide, patients):
    panel = long[long.gene.isin(PANEL)].groupby(["patient_id", "gene"]).size().unstack(fill_value=0).reindex(columns=PANEL, fill_value=0).gt(0).astype(int)
    rows = []
    for pid in patients:
        cohort = pid.split("::")[0]
        row = dict(patient_id=pid, assay="WES" if cohort in profiled and pid in profiled[cohort] else "targeted" if cohort == "SURGEN" else "")
        for t in ("KRAS_hotspot", "NRAS_hotspot", "BRAF_V600E"):
            row[t] = wide.get(t, {}).get(pid, "")
        if row["assay"] == "WES":
            hit = panel.loc[pid] if pid in panel.index else pd.Series(0, index=PANEL)
            row.update({f"{g}_any": int(hit[g]) for g in PANEL})
            row.update({f"pathway_{k}": int(hit[v].any()) for k, v in PATHWAYS.items()})
        rows.append(row)
    out = pd.DataFrame(rows)
    # Nullable integers, so blanks do not turn 0 and 1 into floats on disk.
    binary = [c for c in out.columns if c.endswith("_any") or c.startswith("pathway_")]
    out[binary] = out[binary].astype("Int64")
    return out


def treatments():
    rows = []
    for x in ("coad", "read"):
        d = pd.read_csv(os.path.join(LAB, f"tcga_biotab/nationwidechildrens.org_clinical_drug_{x}.txt"), sep="\t", skiprows=[1, 2], dtype=str, keep_default_na=False)
        for r in d.to_dict("records"):
            raw = clean(r["pharmaceutical_therapy_drug_name"])
            up = raw.upper()
            found = set()
            for k, v in REGIMENS.items():
                if k in up:
                    found.update(v)
            found.update(a for a, p in AGENTS.items() if re.search(p, up))
            base = dict(patient_id=f"TCGA::{r['bcr_patient_barcode']}", drug_raw=raw, therapy_type=clean(r["pharmaceutical_therapy_type"]), start_days=num(r["pharmaceutical_tx_started_days_to"]), end_days=num(r["pharmaceutical_tx_ended_days_to"]), best_response=clean(r["treatment_best_response"]))
            rows += [dict(base, agent=a) for a in sorted(found)] or [dict(base, agent="")]
    return pd.DataFrame(rows)


def ocr_reports(cases):
    """TCGA-Reports (Kefeli and Tatonetti): OCR text of the GDC PDFs, independent of the HistGen cleaning."""
    with zipfile.ZipFile(os.path.join(ROOT, "data/annotations/tcga_reports/TCGA_Reports.csv.zip")) as z:
        name = [n for n in z.namelist() if n.endswith(".csv") and not n.startswith("__")][0]
        with z.open(name) as f:
            d = pd.read_csv(f, dtype=str, keep_default_na=False)
    print("TCGA-Reports columns", list(d.columns), "rows", len(d))
    d["case"] = d.patient_filename.str[:12]
    d = d[d.case.isin(cases)]
    return pd.DataFrame(dict(patient_id="TCGA::" + d.case, file=d.patient_filename, text=d.text, text_masked=d.text.map(lambda t: " ".join(s for s in split_sentences(t) if not MOLECULAR.search(s)))))


def split_sentences(text):
    return [s for s in re.split(r"(?<=[.;])\s+", text) if s.strip()]


def build_reports():
    rows, fields = [], []
    with open(os.path.join(ROOT, "data/annotations/histgen/coadread_reports.jsonl")) as f:
        for line in f:
            e = json.loads(line)
            text = e["report"]
            sentences = split_sentences(text)
            kept = [s for s in sentences if not MOLECULAR.search(s)]
            pid = f"TCGA::{e['case']}"
            rows.append(dict(patient_id=pid, slide_id=e["slide_id"], exact_slide_match=e["exact_slide_match"], histgen_split=e["histgen_split"], text=text, text_masked=" ".join(kept)))
            low = text.lower()
            node = re.search(r"(\d+)\s*(?:/|of|out of)\s*(\d+)[^.;]{0,60}?(?:positive|metasta|involved)", low)
            grade = re.search(r"well|moderate|poor", low)
            fields.append(dict(patient_id=pid, slide_id=e["slide_id"], n_chars=len(text), n_sentences=len(sentences), n_masked=len(sentences) - len(kept), molecular_terms="|".join(sorted({m.group(0).lower() for m in MOLECULAR.finditer(text)})),
                               location_mention=location(low), mucinous_mention=int("mucin" in low), grade_mention=grade.group(0) if grade else "", nodes_positive=node.group(1) if node else "", nodes_examined=node.group(2) if node else "",
                               lvi_mention=int(bool(re.search(r"lymphovascular|lymph-vascular|lymphatic invasion|vascular invasion", low))), perineural_mention=int("perineural" in low), neoadjuvant_mention=int(bool(re.search(r"neo-?adjuvant", low)))))
    return pd.DataFrame(rows), pd.DataFrame(fields)


def text_baselines(reports, wide, clinical):
    """How far report text alone goes, before and after masking. Stratified folds, so site is not held out."""
    one = reports.drop_duplicates("patient_id").set_index("patient_id")
    make = lambda: make_pipeline(TfidfVectorizer(min_df=3, ngram_range=(1, 2), sublinear_tf=True), LogisticRegression(C=10, class_weight="balanced", max_iter=2000))
    folds = StratifiedKFold(5, shuffle=True, random_state=SEED)
    for task in ("MSI_or_dMMR", "BRAF_V600E", "KRAS_hotspot", "NRAS_hotspot", "TP53_any", "APC_any"):
        y = pd.Series({p: wide[task].get(p, "") for p in one.index})
        y = y[y.isin(["0", "1"])].astype(int)
        res = {}
        for col in ("text", "text_masked"):
            res[col] = roc_auc_score(y, cross_val_predict(make(), one.loc[y.index, col], y, cv=folds, method="predict_proba")[:, 1])
        print(f"report text AUC {task:14s} n={len(y)} pos={y.sum():3d} raw={res['text']:.3f} masked={res['text_masked']:.3f}")
        if task == "MSI_or_dMMR":
            m = make().fit(one.loc[y.index, "text_masked"], y)
            names = m[0].get_feature_names_out()
            top = np.argsort(-m[1].coef_[0])[:15]
            print("  top masked terms for MSI:", ", ".join(names[top]))
    site = clinical.set_index("patient_id").site.reindex(one.index)
    big = site[site.map(site.value_counts()) >= 20]
    pred = cross_val_predict(make(), one.loc[big.index, "text_masked"], big, cv=folds)
    print(f"site from masked text: accuracy {(pred == big).mean():.3f}, majority class {big.value_counts(normalize=True).iloc[0]:.3f}, {big.nunique()} sites, {len(big)} patients")


def availability(slides, clinical, reports, ocr, matrix, treat):
    ids = lambda study, name: cbio(study, name, nrows=0).columns
    mrna = {f"TCGA::{c[:12]}" for c in ids(TCGA_STUDY, "data_mrna_seq_v2_rsem.txt") if c.startswith("TCGA-") and c.endswith("-01")} | {f"CPTAC::{c}" for c in ids(CPTAC_STUDY, "data_mrna_seq_v2_rsem.txt") if c not in ("Hugo_Symbol", "Entrez_Gene_Id")}
    protein = {f"CPTAC::{c}" for c in ids(CPTAC_STUDY, "data_protein_quantification.txt") if c != "Composite.Element.REF"}
    usable = slides[slides.exclude_reason == ""]
    p = pd.DataFrame(dict(patient_id=sorted(set(slides.patient_id) | set(clinical.patient_id))))
    p["cohort"] = p.patient_id.str.split("::").str[0]
    p["subcohort"] = p.patient_id.map(slides.drop_duplicates("patient_id").set_index("patient_id").subcohort).fillna(p.patient_id.map(clinical.set_index("patient_id").subcohort))
    p.loc[p.cohort == "CPTAC", "subcohort"] = "CPTAC"
    p["has_slide"] = p.patient_id.isin(usable.patient_id).astype(int)
    p["slide_on_disk"] = p.patient_id.isin(usable[usable.on_disk == 1].patient_id).astype(int)
    p["has_clinical"] = p.patient_id.isin(clinical.patient_id).astype(int)
    p["has_report"] = p.patient_id.isin(reports.patient_id).astype(int)
    p["has_report_ocr"] = p.patient_id.isin(ocr.patient_id).astype(int)
    p["has_wes"] = p.patient_id.isin(matrix[matrix.assay == "WES"].patient_id).astype(int)
    p["has_targeted"] = p.patient_id.isin(matrix[matrix.assay == "targeted"].patient_id).astype(int)
    p["has_mrna"] = p.patient_id.isin(mrna).astype(int)
    p["has_protein"] = p.patient_id.isin(protein).astype(int)
    p["has_treatment"] = p.patient_id.isin(treat.patient_id).astype(int)
    return p


def main():
    os.makedirs(OUT, exist_ok=True)
    pd.set_option("display.width", 220, "display.max_rows", 300, "display.max_columns", 40)
    targets = pd.read_csv(os.path.join(ROOT, "manifests/targets_long.csv"), dtype=str, keep_default_na=False)
    wide = {t: g.set_index("patient_id").value.to_dict() for t, g in targets.groupby("task")}

    slides = build_slides()
    slides.to_csv(os.path.join(OUT, "slides.tsv"), sep="\t", index=False)
    print("===== slides\n", slides.groupby(["cohort", "subcohort"]).agg(slides=("slide_id", "size"), patients=("patient_id", "nunique"), on_disk=("on_disk", "sum"), qc_done=("qc_done", "sum"), excluded=("exclude_reason", lambda v: (v != "").sum())).to_string())

    print("\n===== clinical")
    clinical = pd.DataFrame(clinical_tcga(slides) + clinical_cptac() + clinical_surgen(wide))
    print("duplicate clinical patients dropped:", int(clinical.patient_id.duplicated().sum()))
    clinical = clinical.drop_duplicates("patient_id")
    clinical.to_csv(os.path.join(OUT, "clinical.tsv"), sep="\t", index=False)
    print("share non-blank by subcohort\n", clinical.drop(columns=["patient_id", "cohort", "site", "location_raw", "stage_source"]).groupby("subcohort").agg(lambda v: (v != "").mean()).round(2).T.to_string())
    for c in ("sex", "stage_group", "pT", "pN", "pM", "location", "mucinous", "lvi", "neoadjuvant", "is_metastasis"):
        print(c, pd.crosstab(clinical.subcohort, clinical[c]).to_string(), sep="\n")
    print("age by subcohort\n", pd.to_numeric(clinical.age, errors="coerce").groupby(clinical.subcohort).describe().round(1).to_string())
    print("unmapped location values:", clinical[(clinical.location == "") & (clinical.location_raw != "") & (clinical.is_metastasis != "1")].groupby("subcohort").location_raw.apply(lambda v: v.value_counts().head(12).to_dict()).to_dict())

    molecular_summary().to_csv(os.path.join(OUT, "molecular.tsv"), sep="\t", index=False)

    print("\n===== mutations")
    long, profiled = mutations()
    long.to_csv(os.path.join(OUT, "mutations_long.tsv.gz"), sep="\t", index=False)
    print("protein-changing calls", long.groupby("cohort").size().to_dict(), "profiled patients", {k: len(v) for k, v in profiled.items()})
    patients = sorted(set(clinical.patient_id) | set(slides.patient_id))
    matrix = mutation_matrix(long, profiled, wide, patients)
    matrix.to_csv(os.path.join(OUT, "mutation_matrix.tsv"), sep="\t", index=False)
    wes = matrix[matrix.assay == "WES"]
    print("mutation rate on WES, by cohort\n", wes.assign(cohort=wes.patient_id.str.split("::").str[0]).groupby("cohort")[[f"{g}_any" for g in PANEL] + [f"pathway_{k}" for k in PATHWAYS]].mean().round(3).T.to_string())
    # Callers differ between cohorts: compare within MSI status, since MSI drives indel calls in these genes.
    msi = wes.patient_id.map(wide["MSI_or_dMMR"]).fillna("")
    calls = long.groupby("patient_id").size()
    for label, v in (("MSI", "1"), ("MSS", "0")):
        g = wes[msi == v]
        c = g.patient_id.str.split("::").str[0]
        print(label, "patients", c.value_counts().to_dict(), "median protein-changing calls", g.patient_id.map(calls).groupby(c).median().to_dict())
        print(g[["ACVR2A_any", "RNF43_any", "TGFBR2_any", "BCL9L_any", "APC_any", "TP53_any", "KRAS_any"]].astype(float).groupby(c).mean().round(3).T.to_string())
    print("assay by cohort", pd.crosstab(matrix.patient_id.str.split("::").str[0], matrix.assay).to_dict())
    for g in ("TP53", "APC", "PIK3CA", "SMAD4"):
        t = pd.Series(wide[f"{g}_any"]).reindex(wes.patient_id).values
        ok = np.isin(t, ["0", "1"])
        print(f"{g}_any against targets_long: {int((wes[f'{g}_any'].values[ok].astype(int).astype(str) != t[ok]).sum())} differ of {int(ok.sum())}")

    print("\n===== reports")
    reports, fields = build_reports()
    with open(os.path.join(OUT, "reports.jsonl"), "w") as f:
        for r in reports.to_dict("records"):
            f.write(json.dumps(r) + "\n")
    fields.to_csv(os.path.join(OUT, "report_fields.tsv"), sep="\t", index=False)
    with open(os.path.join(ROOT, "data/annotations/histgen/annotation.json")) as f:
        full = {e["id"][:12] for items in json.load(f).values() for e in items}
    cases = set(reports.patient_id.str[6:])
    tcga_cases = set(slides[slides.cohort == "TCGA"].patient_id.str[6:])
    print(f"annotation712_update cases {len(cases)}; annotation.json has {len(full & tcga_cases)} of our TCGA cases, {len((full & tcga_cases) - cases)} of them absent from the update; our TCGA cases {len(tcga_cases)}")
    gdc = pd.read_csv(os.path.join(ROOT, "manifests/tcga_reports.meta.tsv"), sep="\t")
    print(f"GDC PDFs for our TCGA cases: {len(set(gdc.case) & tcga_cases)} cases; our cases with a PDF but no HistGen text: {len((set(gdc.case) & tcga_cases) - cases)}")
    print(f"reports {len(reports)}, patients {reports.patient_id.nunique()}, per-patient max {reports.groupby('patient_id').size().max()}, not an exact slide match {int((~reports.exact_slide_match).sum())}")
    print("characters", fields.n_chars.describe().round(0).to_dict())
    print(f"reports with a sentence masked {(fields.n_masked > 0).mean():.3f}; sentences masked {fields.n_masked.sum()} of {fields.n_sentences.sum()}; reports emptied {(reports.text_masked.str.len() == 0).sum()}")
    print("molecular terms", fields.molecular_terms.str.split("|").explode().replace("", np.nan).value_counts().head(20).to_dict())
    print("mention rates", fields[["mucinous_mention", "lvi_mention", "perineural_mention", "neoadjuvant_mention"]].mean().round(3).to_dict(), "nodes parsed", round((fields.nodes_positive != "").mean(), 3), "grade", fields.grade_mention.value_counts().to_dict())
    one = fields.drop_duplicates("patient_id").merge(clinical, on="patient_id")
    print("Does each report match its patient's table? (a wrong link would show as chance agreement)")
    n = one[(one.nodes_positive != "") & (one.pN != "")]
    print(" nodes positive vs pN+\n", pd.crosstab(n.nodes_positive.astype(int) > 0, n.pN != "0").to_string())
    l = one[(one.location_mention != "") & (one.location != "")]
    print(" location\n", pd.crosstab(l.location_mention, l.location).to_string())
    m = one[one.mucinous != ""]
    print(" mucinous\n", pd.crosstab(m.mucinous_mention, m.mucinous).to_string())
    text_baselines(reports, wide, clinical)
    ocr = ocr_reports(tcga_cases)
    with open(os.path.join(OUT, "reports_ocr.jsonl"), "w") as f:
        for r in ocr.to_dict("records"):
            f.write(json.dumps(r) + "\n")
    both = set(ocr.patient_id) & set(reports.patient_id)
    print(f"OCR reports {len(ocr)}, patients {ocr.patient_id.nunique()}, with HistGen too {len(both)}, adds {ocr.patient_id.nunique() - len(both)}; our TCGA cases without either {len(tcga_cases - (set(ocr.patient_id.str[6:]) | cases))}")
    fld = fields.drop_duplicates("patient_id").set_index("patient_id")
    loc = pd.DataFrame(dict(histgen=fld.location_mention.reindex(sorted(both)), ocr=ocr.drop_duplicates("patient_id").set_index("patient_id").text.reindex(sorted(both)).map(location)))
    print("location named by HistGen text vs OCR text (spot check of the cleaning)\n", pd.crosstab(loc.histgen, loc.ocr).to_string())

    print("\n===== treatments (no standardised response; exploratory only)")
    treat = treatments()
    treat.to_csv(os.path.join(OUT, "treatments.tsv"), sep="\t", index=False)
    print(f"rows {len(treat)}, patients {treat.patient_id.nunique()}, unmapped rows {(treat.agent == '').sum()}")
    print("agents", treat.agent.value_counts().to_dict())
    print("unmapped names", treat[treat.agent == ""].drop_duplicates(["patient_id", "drug_raw"]).drug_raw.str.upper().value_counts().head(15).to_dict())
    print("best response on raw rows", treat.drop_duplicates(["patient_id", "drug_raw", "start_days"]).best_response.value_counts().to_dict())
    print("patients with oxaliplatin and any response", treat[(treat.agent == "oxaliplatin") & (treat.best_response != "")].patient_id.nunique())

    print("\n===== availability (patients)")
    p = availability(slides, clinical, reports, ocr, matrix, treat)
    p.to_csv(os.path.join(OUT, "patients.tsv"), sep="\t", index=False)
    flags = [c for c in p.columns if c.startswith(("has_", "slide_"))]
    print(p.groupby("subcohort")[flags].sum().assign(patients=p.groupby("subcohort").size()).to_string())
    t = p[(p.cohort == "TCGA") & (p.has_slide == 1)]
    print("TCGA usable slide:", len(t), "| + report", int(t.has_report.sum()), "| + report + WES", int((t.has_report & t.has_wes).sum()), "| + report + WES + mRNA", int((t.has_report & t.has_wes & t.has_mrna).sum()))
    site = slides[slides.cohort == "TCGA"].drop_duplicates("patient_id").set_index("patient_id").site
    cover = t.assign(site=t.patient_id.map(site)).groupby("site").agg(size=("has_report", "size"), histgen=("has_report", "mean"), ocr=("has_report_ocr", "mean")).sort_values("size", ascending=False).head(12).round(2)
    print("report coverage by largest TCGA sites (not missing at random if this varies)\n", cover.T.to_string())
    for task in ("MSI_or_dMMR", "KRAS_hotspot", "BRAF_V600E"):
        y = t.patient_id.map(wide[task]).fillna("")
        print(task, "positive rate with report", round((y[t.has_report == 1] == "1").sum() / max(1, y[t.has_report == 1].isin(["0", "1"]).sum()), 3), "without", round((y[t.has_report == 0] == "1").sum() / max(1, y[t.has_report == 0].isin(["0", "1"]).sum()), 3), "n without", int(y[t.has_report == 0].isin(["0", "1"]).sum()))


if __name__ == "__main__":
    main()
