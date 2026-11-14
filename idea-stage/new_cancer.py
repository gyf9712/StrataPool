#!/usr/bin/env python
"""Same-cohort k-means partitions against the whole-slide mean on cancers never looked at before. Protocol: NEW_CANCER_PROTOCOL.md, fixed before any download.

Modes, each taking the cancer as second argument where it applies:
fetch downloads public features and cBioPortal labels. features picks one slide per patient, fits the partitions on each fold's training sites and stores
patient means, and prints label-free checks. qc prints task counts and shuffled-label AUCs. run fits all arms and prints the verdict.
Outputs hold task-level summaries only.
"""
import io
import os
import re
import shutil
import sys
import tarfile
import urllib.request

import h5py
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import adjusted_rand_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cell_vs_embedding as cv
import compartment_features as cf
import compartment_vs_embedding as ce
import idea_pilot as ip
import partition_features as pf
import partition_pilot as pp
import tile_selection as ts

ROOT, SEED, OUT = ip.ROOT, ip.SEED, cv.OUT
REPO = "MahmoodLab/UNI2-h-features"
TCGA_DIR = os.path.join(ts.UNI, "TCGA")
LAB = os.path.join(ROOT, "data/labels/cbioportal")
CBIO = "https://datahub.assets.cbioportal.org/"
MIN_SLIDE_TILES = 100
SILENT = {"Silent", "Intron", "3'UTR", "5'UTR", "3'Flank", "5'Flank", "IGR", "RNA"}
TMB_HIGH = 10.0
CANCERS = {
    "LUAD": dict(tars=["TCGA-LUAD"], study="luad_tcga_pan_can_atlas_2018", genes={"RTK_RAS": ["KRAS", "EGFR", "BRAF", "MET", "NF1", "ERBB2"], "suppressors": ["TP53", "STK11", "KEAP1", "SMARCA4", "RBM10", "ATM", "RB1", "CDKN2A", "ARID1A", "SETD2"]}, morphology=("mucinous", "mucinous"), subtypes=()),
    "BRCA": dict(tars=["TCGA-BRCA_IDC", "TCGA-BRCA_OTHERS"], study="brca_tcga_pan_can_atlas_2018", genes={"PI3K": ["PIK3CA", "PTEN", "AKT1"], "suppressors": ["TP53", "GATA3", "MAP3K1", "KMT2C", "NF1", "RUNX1", "ARID1A", "CBFB"]}, morphology=("lobular", "lobular"), subtypes=("Basal", "Her2", "LumA", "LumB")),
}
PRIMARY = (("E_km8", "E_uni"), ("E_km8", "E_kmnull8"))
EXTRA = (("E_km4", "E_uni"), ("E_km16", "E_uni"), ("E_comp", "E_uni"), ("E_if", "E_uni"), ("E_if3", "E_uni"), ("E_km8", "E_if3"))


def fetch(cancer):
    from huggingface_hub import HfApi, hf_hub_download
    c = CANCERS[cancer]
    info = HfApi().dataset_info(REPO, files_metadata=True)
    print("dataset revision", info.sha, flush=True)
    sizes = {s.rfilename: s.size for s in info.siblings}
    for t in c["tars"]:
        name = f"TCGA/{t}.tar.gz"
        p = hf_hub_download(REPO, name, repo_type="dataset", revision=info.sha, local_dir=ts.UNI)
        print(name, "size", os.path.getsize(p), "expected", sizes[name], "match", os.path.getsize(p) == sizes[name], flush=True)
    out = os.path.join(LAB, f"{c['study']}.tar.gz")
    if not os.path.exists(out):
        urllib.request.urlretrieve(f"{CBIO}{c['study']}.tar.gz", out)
    wanted = ("data_mutations.txt", "data_clinical_patient.txt", "data_clinical_sample.txt", "data_mrna_seq_v2_rsem.txt")
    os.makedirs(os.path.join(LAB, c["study"]), exist_ok=True)
    with tarfile.open(out, "r:gz") as tar:
        for m in tar:
            if os.path.basename(m.name) in wanted and m.isfile():
                with open(os.path.join(LAB, c["study"], os.path.basename(m.name)), "wb") as f:
                    shutil.copyfileobj(tar.extractfile(m), f)
    print("labels", {w: os.path.exists(os.path.join(LAB, c["study"], w)) for w in wanted}, flush=True)


def chosen_slides(names):
    """One primary diagnostic slide per patient: sample code 01, the lowest DX number."""
    rows = []
    for name in names:
        s = os.path.basename(name)[:-3]
        m = re.match(r"(TCGA-..-....)-(\d\d).*-DX(\d+)", s.upper())
        if m and m.group(2) == "01":
            rows.append((m.group(1), int(m.group(3)), s, name))
    t = pd.DataFrame(rows, columns=["case", "dx", "slide", "member"]).sort_values(["case", "dx", "slide"]).drop_duplicates("case")
    print("slides listed", len(list(names)), "primary diagnostic", len(rows), "patients", len(t), flush=True)
    return t


def read_member(tar, member):
    with h5py.File(io.BytesIO(tar.extractfile(member).read()), "r") as h:
        return np.squeeze(h["features"][:]).astype(np.float32), np.squeeze(h["coords"][:]).astype(np.float64)


def stream(cancer, keep):
    """Yields (key, features, coordinates) for the listed tar members."""
    for t in CANCERS[cancer]["tars"]:
        with tarfile.open(os.path.join(TCGA_DIR, f"{t}.tar.gz"), "r:gz") as tar:
            for m in tar:
                if m.name in keep:
                    yield keep[m.name], *read_member(tar, m)


def features(cancer):
    pd.set_option("display.width", 220, "display.max_columns", 40)
    names = []
    for t in CANCERS[cancer]["tars"]:
        with tarfile.open(os.path.join(TCGA_DIR, f"{t}.tar.gz"), "r:gz") as tar:
            names += [n for n in tar.getnames() if n.endswith(".h5")]
    t = chosen_slides(names)
    rng = np.random.default_rng(SEED + 70)
    head = dict(np.load(os.path.join(ROOT, "results/tissue/head.npz"), allow_pickle=True))
    classes = [str(c) for c in head["classes"]]
    index = dict(zip(t.member, t.case))
    samples, slides, tiles = {}, {}, {}
    for case, x, xy in stream(cancer, index):
        tiles[case] = len(x)
        if len(x) < MIN_SLIDE_TILES:
            continue
        samples[case] = x[rng.choice(len(x), pf.PER_PATIENT, replace=len(x) < pf.PER_PATIENT)]
        slides[case] = cf.slide(x, xy, head, classes, rng)
    cases = sorted(samples)
    print("tiles per slide", pd.Series(tiles).describe().round(0).to_dict(), "dropped under the floor", len(tiles) - len(cases), flush=True)
    meta = pd.DataFrame(dict(site=[c[5:7] for c in cases]), index=pd.Index([f"TCGA::{c}" for c in cases], name="patient_id"))
    folds = ip.make_folds(meta, 4, ())
    print(f"{cancer}: patients {len(meta)}, sites {meta.site.nunique()}, fold sizes {np.bincount(folds).tolist()}", flush=True)
    share = pd.DataFrame([slides[c]["counts"] / slides[c]["counts"].sum() for c in cases], columns=classes)
    print("head class share medians\n" + share.median().round(3).to_string())
    print("sites with median BACK above .30:", share.BACK.groupby(meta.site.values).median().loc[lambda v: v > .3].round(2).to_dict(), flush=True)
    tensors = np.stack([samples[c] for c in cases])
    centres = pf.fit_all(tensors, {f"f{f}": folds != f for f in np.unique(folds)})
    x = torch.from_numpy(tensors[::4].reshape(-1, tensors.shape[-1])).to(pf.DEV)
    for k in pf.KS:
        a = [pf.assign(x, centres[("f0", k, s)]).cpu().numpy() for s in pf.SEEDS]
        print(f"adjusted Rand between seeds, fold 0, K={k}", [round(adjusted_rand_score(a[i], a[j]), 3) for i, j in ((0, 1), (0, 2), (1, 2))], flush=True)
    code = cf.classify(tensors.reshape(-1, tensors.shape[-1]), head)
    a = pf.assign(torch.from_numpy(tensors.reshape(-1, tensors.shape[-1])).to(pf.DEV), centres[("f0", 8, 0)]).cpu().numpy()
    tab = np.zeros((8, len(classes)))
    np.add.at(tab, (a, code), 1)
    print("K=8, fold 0: head class share per cluster\n" + pd.DataFrame(tab / np.maximum(tab.sum(1, keepdims=True), 1), columns=classes).round(2).to_string(), flush=True)
    pos = {c: i for i, c in enumerate(cases)}
    store = pf.Store(centres, len(cases), tensors.shape[-1])
    done = 0
    for case, x, _ in stream(cancer, {m: c for m, c in index.items() if c in pos}):
        store.add(pos[case], x, rng)
        done += 1
        if done % 100 == 0:
            print("slides", done, flush=True)
    assert done == len(cases)
    pf.qc_store(store, cancer, meta.site.values)
    os.makedirs(pf.OUTDIR, exist_ok=True)
    extra = {k: np.array([slides[c][k] for c in cases], np.float32) for k in ("all", "comp", "null", "iface")}
    store.save(f"new_{cancer}", list(meta.index), extra)


def mutations(cancer, index):
    c = CANCERS[cancer]
    m = pd.read_csv(os.path.join(LAB, c["study"], "data_mutations.txt"), sep="\t", comment="#", usecols=["Hugo_Symbol", "Tumor_Sample_Barcode", "Variant_Classification"], dtype=str)
    m = m[m.Tumor_Sample_Barcode.str.endswith("-01")].copy()
    m["pid"] = "TCGA::" + m.Tumor_Sample_Barcode.str[:12]
    profiled = set(m.pid)
    m = m[~m.Variant_Classification.isin(SILENT)]
    y, fam = {}, {}
    for family, genes in c["genes"].items():
        for g in genes:
            hit = set(m[m.Hugo_Symbol == g].pid)
            y[f"{g}_any"] = pd.Series([(1.0 if p in hit else 0.0) if p in profiled else np.nan for p in index], index=index)
            fam[f"{g}_any"] = family
    return y, fam


def tasks_for(cancer, meta, folds):
    c = CANCERS[cancer]
    index = meta.index
    y, fam = mutations(cancer, index)
    read = lambda n: pd.read_csv(os.path.join(LAB, c["study"], n), sep="\t", comment="#", dtype=str, keep_default_na=False)
    p = read("data_clinical_patient.txt").set_index("PATIENT_ID")
    p.index = "TCGA::" + p.index
    p = p.reindex(index).fillna("")
    s = read("data_clinical_sample.txt")
    s = s[s.SAMPLE_ID.str.endswith("-01")].drop_duplicates("PATIENT_ID").set_index("PATIENT_ID")
    s.index = "TCGA::" + s.index
    s = s.reindex(index).fillna("")
    num = lambda v: pd.to_numeric(v.replace("", np.nan), errors="coerce")
    tmb, an = num(s.TMB_NONSYNONYMOUS), num(s.ANEUPLOIDY_SCORE)
    y["tmb_high"], fam["tmb_high"] = (tmb >= TMB_HIGH).astype(float).where(tmb.notna()), "genome"
    y["aneuploidy_high"], fam["aneuploidy_high"] = (an > an.median()).astype(float).where(an.notna()), "genome"
    first = lambda v, letter: pd.to_numeric(v.str.extract(rf"^{letter}(\d)", expand=False), errors="coerce")
    t, n = first(p.PATH_T_STAGE, "T"), first(p.PATH_N_STAGE, "N")
    y["t34"], fam["t34"] = (t >= 3).astype(float).where(t.notna()), "stage"
    y["node_positive"], fam["node_positive"] = (n >= 1).astype(float).where(n.notna()), "stage"
    st = p.AJCC_PATHOLOGIC_TUMOR_STAGE.str.upper().str.extract(r"^STAGE (IV|III|II|I)", expand=False)
    y["stage34"], fam["stage34"] = st.isin(["III", "IV"]).astype(float).where(st.notna()), "stage"
    if c["morphology"]:
        word, name = c["morphology"]
        d = s.CANCER_TYPE_DETAILED
        y[name], fam[name] = d.str.lower().str.contains(word).astype(float).where(d != ""), "morphology"
    for sub in c["subtypes"]:
        y[f"subtype_{sub}"], fam[f"subtype_{sub}"] = p.SUBTYPE.str.endswith(f"_{sub}").astype(float).where(p.SUBTYPE != ""), "subtype"
    y = pd.DataFrame(y)
    keep = [k for k in y.columns if min((y[k] == 1).sum(), (y[k] == 0).sum()) >= 15]
    print("tasks before the floor", len(y.columns), "kept", len(keep), "dropped", sorted(set(y.columns) - set(keep)))
    print(pd.DataFrame(dict(pos=(y[keep] == 1).sum(), neg=(y[keep] == 0).sum(), family=[fam[k] for k in keep]), index=keep).to_string(), flush=True)
    Y, fam = y[keep], {k: fam[k] for k in keep}
    ip.RNA = os.path.join(LAB, c["study"], "data_mrna_seq_v2_rsem.txt")
    v = ip.load_rna(index)
    only = {}
    for f in np.unique(folds):
        ry, rf = ip.rna_modules(v, set(index[folds != f]), int(f))
        Y = Y.join(ry.reindex(index))
        fam.update(rf)
        only.update({col: int(f) for col in ry.columns})
    print("RNA patients", v.shape[1], flush=True)
    return Y, fam, only


def setup(cancer):
    z = np.load(os.path.join(pf.OUTDIR, f"new_{cancer}.npz"), allow_pickle=True)
    names = [str(k) for k in z["keys"]]
    meta = pd.DataFrame(dict(site=[k[11:13] for k in names]), index=pd.Index(names, name="patient_id"))
    folds = ip.make_folds(meta, 4, ())
    Y, fam, only = tasks_for(cancer, meta, folds)
    C = {k: z[k] for k in ("comp", "null", "iface")}
    return meta, folds, Y, fam, only, C, z["all"].astype(np.float64), z


def verdict(res, pb):
    gate = {n: (res[("E_km8", "E_uni", n)], res[("E_km8", "E_kmnull8", n)][0]) for n in (50, 100)}
    if all(g >= .01 and lo > 0 and null >= .01 for (g, lo, _), null in gate.values()):
        patient = all(pb[("E_km8", "E_uni", n)][0] > 0 for n in (50, 100))
        return "pass" if patient else "pass in direction, test sampling noise not excluded"
    if all(g <= -.01 and hi < 0 for (g, _, hi), _ in gate.values()):
        return "harmful"
    if all(g < .01 for (g, _, _), _ in gate.values()):
        return "not reached"
    return "cannot separate"


def run(cancer):
    pd.set_option("display.width", 220, "display.max_rows", 400, "display.max_columns", 40)
    meta, folds, Y, fam, only, C, E, z = setup(cancer)
    sites = meta.site.values
    tasks = lambda f: ip.tasks_in(Y, only, f)
    family = lambda t: ip.report_family(fam[t])
    keep = {}
    r = pp.run(Y, tasks, family, folds, sites, E, C, z, False, cv.SIZES, 8, keep=keep, keep_arms=("E_uni", "E_km8", "E_kmnull8"))
    r.to_csv(os.path.join(OUT, f"new_{cancer}.tsv.gz"), sep="\t", index=False)
    print("tasks per n", r[r.arm == "E_uni"].groupby("n").task.nunique().to_dict(), "; failed draws by n", r[r.arm == "E_uni"].groupby("n").failed.mean().round(3).to_dict())
    pp.seed_spread(r, "within")
    merged = pp.merge_seeds(r)
    res = pp.summarise(merged, "within", cancer)
    w = ce.family_means(merged, "within")
    res.update(pp.diffs(w, EXTRA, f"{cancer}, secondary"))
    print("\nE_km8 - E_uni by family\n" + (w["E_km8"] - w["E_uni"]).unstack("n").round(3).to_string())
    print("\nE_km8 - E_comp by family\n" + (w["E_km8"] - w["E_comp"]).unstack("n").round(3).to_string())
    print("\nE_km8 - E_uni, family median", (w["E_km8"] - w["E_uni"]).groupby(level="n").median().round(4).to_dict())
    for n in (50, 100):
        d = (w["E_km8"] - w["E_uni"]).xs(n, level="n")
        print(f"leave one family out, n={n}", {k: round(float(d.drop(k).mean()), 4) for k in d.index})
    ff = merged.groupby(["n", "arm", "family", "task", "fold"]).within.mean().groupby(["n", "arm", "family", "fold"]).mean().unstack("arm")
    print("\nfold level, E_km8 - E_uni\n" + (ff["E_km8"] - ff["E_uni"]).groupby(["n", "fold"]).mean().round(4).unstack("fold").to_string())
    t = merged[~merged.task.str.startswith("rna")].groupby(["n", "arm", "family", "task", "fold"]).within.mean().groupby(["n", "arm", "family", "task"]).mean().unstack("arm")
    print("\ntask level, E_km8 - E_uni\n" + (t["E_km8"] - t["E_uni"]).unstack("n").round(3).to_string())
    pb = ts.patient_bootstrap(keep, sites, fam, PRIMARY)
    print("\npatient bootstrap, within-site", {f"{a}-{b} n={n}": (round(lo, 4), round(hi, 4)) for (a, b, n), (lo, hi) in pb.items()})
    print(f"\nVERDICT {cancer}:", verdict(res, pb), flush=True)


def qc(cancer):
    pd.set_option("display.width", 220, "display.max_rows", 400, "display.max_columns", 40)
    meta, folds, Y, fam, only, C, E, z = setup(cancer)
    pp.checks(Y, lambda f: ip.tasks_in(Y, only, f), lambda t: ip.report_family(fam[t]), folds, meta.site.values, E, C, z, False, cancer)


def reverdict(cancer):
    """Verdict from the saved table, after the first run crashed in verdict(). The patient interval only matters for a pass, so a pass here needs the run log's interval. Also the post hoc split of E_if3 - E_uni."""
    pd.set_option("display.width", 220, "display.max_rows", 400, "display.max_columns", 40)
    w = ce.family_means(pp.merge_seeds(pd.read_csv(os.path.join(OUT, f"new_{cancer}.tsv.gz"), sep="\t")), "within")
    res = pp.diffs(w, PRIMARY + (("E_null", "E_uni"), ("E_comp", "E_null"), ("E_if3", "E_comp"), ("E_if3", "E_null"), ("E_if3", "E_uni")), f"{cancer}, saved table")
    print("\nE_null - E_uni by family\n" + (w["E_null"] - w["E_uni"]).unstack("n").round(3).to_string())
    print("\nE_comp - E_null by family\n" + (w["E_comp"] - w["E_null"]).unstack("n").round(3).to_string())
    print("\nE_if3 - E_uni by family\n" + (w["E_if3"] - w["E_uni"]).unstack("n").round(3).to_string())
    print(f"\nVERDICT {cancer}:", verdict(res, {("E_km8", "E_uni", n): (float("nan"), float("nan")) for n in (50, 100)}), flush=True)


if __name__ == "__main__":
    {"fetch": fetch, "features": features, "qc": qc, "run": run, "reverdict": reverdict}[sys.argv[1]](sys.argv[2])
