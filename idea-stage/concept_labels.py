#!/usr/bin/env python
"""Concept labels from report text: 1 stated present, 0 stated absent, blank when not stated.

Not stated is never negative, and uncertain wording is blank. Line breaks are spaces, because synoptic
reports put the value on the line after the field name. Regex on cleaned text, so these are weak, case-level
labels: the report covers the whole case, and one slide may not hold the focus. BioTab fields, entered
separately from the text, measure errors and silence. Printed snippets are for checking the parser by eye.
Writes data/multimodal/report_concepts.tsv.
"""
import json
import os
import re

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MM = os.path.join(ROOT, "data", "multimodal")
CONCEPTS = {
    "rc_lvi": r"lympho-?vascular|lymph-vascular|lymphatic (?:vessel |space )?invasion|angiolymphatic",
    "rc_venous": r"(?<!lympho)(?<!lympho-)vascular (?:space )?invasion|venous invasion|blood vessel invasion",
    "rc_pni": r"perineural|peri-neural|neural invasion",
    "rc_necrosis": r"necrosis|necrotic",
    "rc_mucinous": r"mucinous|colloid|mucin[- ]producing",
    "rc_signet": r"signet",
    "rc_budding": r"budding",
    "rc_til": r"tumou?r[- ]infiltrating|peritumou?ral lymphocyt|lymphocytic (?:infiltrat|response|reaction)|crohn",
    "rc_desmoplasia": r"desmoplas",
    "rc_ulceration": r"ulcerat",
    "rc_adenoma": r"adenoma|tubulovillous|villous|polyp",
    "rc_deposits": r"tumou?r deposit|satellite nodule",
    "rc_inflammation": r"inflammat|colitis",
}
UNKNOWN = re.compile(r"not (?:specified|reported|stated|available|assessed|applicable|determined|evaluated)|unknown|cannot be (?:assessed|determined)|indeterminate", re.I)
UNCERTAIN = re.compile(r"cannot (?:be )?rule|can ?not (?:be )?exclude|not (?:be )?(?:ruled out|excluded)|suspicious|possible|equivocal|questionable|\bcannot\b", re.I)
# A negator only reaches the term if nothing like "with" or "but" stands between them.
BEFORE = re.compile(r"\b(?:no|not|without|absent|negative for|free of|none|lack of|lacks|nor)\b(?:(?!\b(?:with|but|and|except|however|while|although|shows?|has)\b)[^,:])*$", re.I)
AFTER = re.compile(r"^[\s:\-=]*(?:\w+[\s:\-=]+){0,2}?(?:is |are |was |were )?(?:absent|not (?:identified|seen|present|found|detected|noted)|negative|none|no\b)", re.I)
TESTS = [("Lymphovascular invasion:\nNot identified", "rc_lvi", 0.0), ("LYMPHOVASCULAR INVASION: Present", "rc_lvi", 1.0), ("no lymph-node metastasis with lymphovascular invasion", "rc_lvi", 1.0), ("cannot rule out lymphovascular invasion", "rc_lvi", np.nan),
         ("lymphovascular invasion: not specified", "rc_lvi", np.nan), ("No perineural invasion is seen.", "rc_pni", 0.0), ("Perineural invasion is present.", "rc_pni", 1.0), ("without necrosis", "rc_necrosis", 0.0), ("Tumor necrosis: absent", "rc_necrosis", 0.0),
         ("vascular invasion: present", "rc_venous", 1.0), ("lymphovascular invasion: present", "rc_venous", np.nan), ("mucinous adenocarcinoma", "rc_mucinous", 1.0), ("the bowel wall", "rc_lvi", np.nan)]


def read_label(text, pattern):
    """Any clause stating presence wins over a clause stating absence; uncertain clauses say nothing."""
    pos = neg = False
    for clause in re.split(r"(?<!\d)[.;]+", re.sub(r"\s+", " ", text)):
        for m in re.finditer(pattern, clause, re.I):
            before, after = clause[max(0, m.start() - 60):m.start()], clause[m.end():m.end() + 45]
            if UNKNOWN.search(before[-25:] + " " + after[:35]) or UNCERTAIN.search(before + " " + after[:30]):
                continue
            if BEFORE.search(before) or AFTER.search(after):
                neg = True
            else:
                pos = True
    return 1.0 if pos else 0.0 if neg else np.nan


def snippets(text, pattern, width=50):
    t = re.sub(r"\s+", " ", text)
    m = re.search(pattern, t, re.I)
    return t[max(0, m.start() - width):m.end() + width] if m else t[:80]


def main():
    for text, concept, want in TESTS:
        got = read_label(text, CONCEPTS[concept])
        assert (np.isnan(got) and np.isnan(want)) or got == want, (text, concept, got, want)
    print("parser tests passed", len(TESTS))
    pd.set_option("display.width", 200, "display.max_columns", 30, "display.max_rows", 100, "display.max_colwidth", 140)
    rows = [json.loads(line) for line in open(os.path.join(MM, "reports.jsonl"))]
    ocr = {}
    for line in open(os.path.join(MM, "reports_ocr.jsonl")):
        e = json.loads(line)
        ocr.setdefault(e["patient_id"], e["text"])
    text = {}
    for r in rows:
        text.setdefault(r["patient_id"], r["text"])
    h = pd.DataFrame([dict(patient_id=p, source="HistGen", **{c: read_label(t, q) for c, q in CONCEPTS.items()}) for p, t in text.items()]).set_index("patient_id")
    o = pd.DataFrame([dict(patient_id=p, **{c: read_label(t, q) for c, q in CONCEPTS.items()}) for p, t in ocr.items()]).set_index("patient_id")
    h.reset_index().to_csv(os.path.join(MM, "report_concepts.tsv"), sep="\t", index=False)
    print(f"patients with HistGen {len(h)}, OCR {len(o)}")
    print("counts from HistGen text\n", pd.DataFrame({"present": (h[list(CONCEPTS)] == 1).sum(), "absent": (h[list(CONCEPTS)] == 0).sum(), "silent": h[list(CONCEPTS)].isna().sum()}).to_string())
    both = h.index.intersection(o.index)
    print("HistGen against OCR on patients with both")
    for c in CONCEPTS:
        a, b = h.loc[both, c], o.loc[both, c]
        ok = a.notna() & b.notna()
        print(f"  {c:16s} both stated {int(ok.sum()):4d} agree {(a[ok] == b[ok]).mean() if ok.sum() else np.nan:.3f} | HistGen silent, OCR states {int((a.isna() & b.notna()).sum()):4d} | HistGen states, OCR silent {int((a.notna() & b.isna()).sum()):4d}")
    c = pd.read_csv(os.path.join(MM, "clinical.tsv"), sep="\t", dtype=str, keep_default_na=False).set_index("patient_id")
    num = lambda s: pd.to_numeric(s.replace("", np.nan), errors="coerce")
    print("\nReport label against BioTab field (rows report, -1 is silent; columns BioTab)")
    for concept, field in (("rc_lvi", "lvi"), ("rc_venous", "venous_invasion"), ("rc_pni", "perineural_invasion"), ("rc_mucinous", "mucinous")):
        t = pd.DataFrame(dict(report=h[concept], biotab=num(c[field]).reindex(h.index))).dropna(subset=["biotab"])
        ok = t.report.notna()
        print(f"{concept} vs {field}\n{pd.crosstab(t.report.fillna(-1), t.biotab).to_string()}")
        if ok.sum():
            print(f"  stated {int(ok.sum())} of {len(t)}; agreement {(t.report[ok] == t.biotab[ok]).mean():.3f}; BioTab positive rate when silent {t.biotab[~ok].mean():.3f}, when stated {t.biotab[ok].mean():.3f}")
    site = pd.read_csv(os.path.join(MM, "slides.tsv"), sep="\t", dtype=str, keep_default_na=False).drop_duplicates("patient_id").set_index("patient_id").site.reindex(h.index)
    big = site.value_counts().head(8).index
    print("\nShare of reports stating each concept, by large site (a reporting habit, not biology)")
    print(h[list(CONCEPTS)].notna().groupby(site.where(site.isin(big))).mean().round(2).T.to_string())
    print("\nSnippets for checking the parser")
    rng = np.random.default_rng(0)
    for concept, pattern in CONCEPTS.items():
        for value, name in ((1.0, "present"), (0.0, "absent")):
            ids = h.index[h[concept] == value]
            for p in rng.choice(ids, min(6, len(ids)), replace=False):
                print(f"{concept} {name}: ...{snippets(text[p], pattern)}...")


if __name__ == "__main__":
    main()
