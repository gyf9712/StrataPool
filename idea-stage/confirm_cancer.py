#!/usr/bin/env python
"""The borrowed colorectal head with the fixed E_if3 reader on two cancers never looked at before. Protocol: CONFIRM_CANCER_PROTOCOL.md, fixed before any download.

Modes, each taking the cancer as second argument:
fetch downloads public features and cBioPortal labels. features stores slide means per block and prints label-free checks. qc prints task counts and shuffled-label AUCs.
dry runs the whole analysis on an already used cancer, checks its rows against the saved table, and exercises the verdict; it is not evidence. run is the main analysis.
Outputs hold task-level summaries only.
"""
import os
import sys
import tarfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cell_vs_embedding as cv
import compartment_features as cf
import compartment_selection as sel
import compartment_vs_embedding as ce
import external_validation as ev
import idea_pilot as ip
import new_cancer as nc
import partition_features as pf
import partition_pilot as pp
import tile_selection as ts

ROOT, SEED, OUT = ip.ROOT, ip.SEED, cv.OUT
nc.CANCERS.update({
    "HNSC": dict(tars=["TCGA-HNSC"], study="hnsc_tcga_pan_can_atlas_2018", genes={"RTK_PI3K": ["PIK3CA", "HRAS", "EGFR", "ERBB2", "PTEN"], "suppressors": ["TP53", "CDKN2A", "FAT1", "NOTCH1", "KMT2D", "NSD1", "CASP8", "AJUBA", "EP300", "FBXW7"]}, morphology=None, subtypes=("HPV+",)),
    "BLCA": dict(tars=["TCGA-BLCA"], study="blca_tcga_pan_can_atlas_2018", genes={"RTK_PI3K": ["FGFR3", "PIK3CA", "ERBB2", "ERBB3", "TSC1", "HRAS"], "suppressors": ["TP53", "RB1", "KDM6A", "KMT2D", "ARID1A", "EP300", "STAG2", "ELF3", "CREBBP", "FAT1"]}, morphology=None, subtypes=()),
})
PRIMARY = (("E_if3", "E_uni"), ("E_if3", "E_null"))
SECONDARY = (("E_null", "E_uni"), ("E_comp", "E_null"), ("E_if3", "E_comp"), ("E_if3", "E_if"), ("E_comp", "E_uni"), ("E_comp3", "E_uni")) + tuple(("E_if3", f"E_if3_no_{b}") for b in pp.IF3)
KEEP = ("E_uni", "E_if3", "E_null")
SIZES_NEEDED = (50, 100)


def kernels_for(arms=None):
    """Same block kernels as partition_pilot.fold_kernels, without the k-means arms. E_if3_no_x drops one block."""
    def fold_kernels(E, C, z, f, folds, frozen):
        train = folds != f
        base, lib = sel.kernels(E, C, train)
        out = {a: lib[a] for a in pp.FIXED if a in lib}
        out["E_if3"] = sum(base[b] for b in pp.IF3)
        out["E_null"] = ev.null_kernel(C, train)
        for b in pp.IF3:
            out[f"E_if3_no_{b}"] = sum(base[x] for x in pp.IF3 if x != b)
        return {a: out[a] for a in (arms or out)}
    return fold_kernels


def path(cancer):
    return os.path.join(pf.OUTDIR, f"confirm_{cancer}.npz")


def describe(C):
    print("patients with a missing block, share", dict(zip(("tum", "str", "imm", "oth"), np.isnan(C["comp"][:, :, 0]).mean(0).round(3).tolist())), "interface", dict(zip(("ft", "fh"), np.isnan(C["iface"][:, :, 0]).mean(0).round(3).tolist())), flush=True)


def features(cancer):
    names = []
    for t in nc.CANCERS[cancer]["tars"]:
        with tarfile.open(os.path.join(nc.TCGA_DIR, f"{t}.tar.gz"), "r:gz") as tar:
            names += [n for n in tar.getnames() if n.endswith(".h5")]
    t = nc.chosen_slides(names)
    rng = np.random.default_rng(SEED + 70)
    head = dict(np.load(os.path.join(ROOT, "results/tissue/head.npz"), allow_pickle=True))
    classes = [str(c) for c in head["classes"]]
    slides, tiles = {}, {}
    for case, x, xy in nc.stream(cancer, dict(zip(t.member, t.case))):
        tiles[case] = len(x)
        if len(x) >= nc.MIN_SLIDE_TILES:
            slides[case] = cf.slide(x, xy, head, classes, rng)
        if len(tiles) % 100 == 0:
            print("slides", len(tiles), flush=True)
    cases = sorted(slides)
    print("tiles per slide", pd.Series(tiles).describe().round(0).to_dict(), "dropped under the floor", len(tiles) - len(cases), flush=True)
    meta = pd.DataFrame(dict(site=[c[5:7] for c in cases]), index=pd.Index([f"TCGA::{c}" for c in cases], name="patient_id"))
    folds = ip.make_folds(meta, 4, ())
    print(f"{cancer}: patients {len(meta)}, sites {meta.site.nunique()}, fold sizes {np.bincount(folds).tolist()}", flush=True)
    share = pd.DataFrame([slides[c]["counts"] / slides[c]["counts"].sum() for c in cases], columns=classes)
    print("head class share medians\n" + share.median().round(3).to_string())
    print("sites with median BACK above .30:", share.BACK.groupby(meta.site.values).median().loc[lambda v: v > .3].round(2).to_dict(), flush=True)
    os.makedirs(pf.OUTDIR, exist_ok=True)
    arrays = {k: np.array([slides[c][k] for c in cases], np.float32) for k in ("all", "comp", "null", "iface")}
    np.savez(path(cancer), keys=np.array(list(meta.index)), classes=np.array(classes), **arrays, **{k: np.array([slides[c][k] for c in cases], np.float64) for k in ("counts", "block_tiles", "iface_tiles", "step")})
    describe(arrays)
    print("saved", len(cases), flush=True)


def setup(cancer):
    z = np.load(path(cancer), allow_pickle=True)
    names = [str(k) for k in z["keys"]]
    meta = pd.DataFrame(dict(site=[k[11:13] for k in names]), index=pd.Index(names, name="patient_id"))
    folds = ip.make_folds(meta, 4, ())
    Y, fam, only = nc.tasks_for(cancer, meta, folds)
    return meta, folds, Y, fam, only, {k: z[k] for k in ("comp", "null", "iface")}, z["all"].astype(np.float64)


def verdict(res, pb):
    a, b = ([res[(*p, n)] for n in SIZES_NEEDED] for p in PRIMARY)
    gain = lambda rows: all(m >= .01 and lo > 0 for m, lo, _ in rows)
    if gain(a) and gain(b):
        patient = all(pb[(*p, n)][0] > 0 for p in PRIMARY for n in SIZES_NEEDED)
        return "pass" if patient else "pass in direction, test sampling noise not excluded"
    if gain(a):
        return "gain against the whole-slide mean only"
    if all(m <= -.01 and hi < 0 for m, _, hi in a):
        return "harmful"
    if all(m < .01 for m, _, _ in a):
        return "not reached"
    return "cannot separate"


def selftest():
    def fake(a, b):
        return {(*p, n): v for p, v in zip(PRIMARY, (a, b)) for n in SIZES_NEEDED}
    good, weak, bad, wide = (.02, .01, .03), (.005, -.01, .02), (-.02, -.03, -.01), (.02, -.01, .05)
    clean = {(*p, n): (.001, .03) for p in PRIMARY for n in SIZES_NEEDED}
    noisy = {(*p, n): (-.001, .03) for p in PRIMARY for n in SIZES_NEEDED}
    cases = ((good, good, clean, "pass"), (good, good, noisy, "pass in direction, test sampling noise not excluded"), (good, weak, clean, "gain against the whole-slide mean only"), (bad, weak, clean, "harmful"), (weak, good, clean, "not reached"), (wide, good, clean, "cannot separate"))
    for a, b, pb, want in cases:
        got = verdict(fake(a, b), pb)
        assert got == want, (a, b, got, want)
    print("verdict self test passed,", len(cases), "cases", flush=True)


def analyse(r, keep, sites, fam, cancer):
    merged = pp.merge_seeds(r)
    w = ce.family_means(merged, "within")
    print(f"\n===== {cancer}: within, family-balanced\n" + w.groupby(level="n").mean().round(4).to_string())
    res = pp.diffs(w, PRIMARY, f"{cancer}, primary")
    pp.diffs(w, SECONDARY, f"{cancer}, secondary")
    for a, b in PRIMARY + SECONDARY[:4]:
        if a in w and b in w:
            print(f"\n{a} - {b} by family\n" + (w[a] - w[b]).unstack("n").round(3).to_string())
    t = merged[~merged.task.str.startswith("rna")].groupby(["n", "arm", "family", "task", "fold"]).within.mean().groupby(["n", "arm", "family", "task"]).mean().unstack("arm")
    print("\ntask level, E_if3 - E_uni\n" + (t["E_if3"] - t["E_uni"]).unstack("n").round(3).to_string())
    for n in SIZES_NEEDED:
        d = (w["E_if3"] - w["E_uni"]).xs(n, level="n")
        print(f"leave one family out, E_if3 - E_uni, n={n}", {k: round(float(d.drop(k).mean()), 4) for k in d.index})
    pb = ts.patient_bootstrap(keep, sites, fam, PRIMARY)
    print("\npatient bootstrap, within-site", {f"{a}-{b} n={n}": (round(lo, 4), round(hi, 4)) for (a, b, n), (lo, hi) in pb.items()})
    print(f"\nVERDICT {cancer}:", verdict(res, pb), flush=True)


def fit(cancer, Y, fam, only, folds, sites, E, C, arms=None):
    pp.fold_kernels = kernels_for(arms)
    keep = {}
    r = pp.run(Y, lambda f: ip.tasks_in(Y, only, f), lambda t: ip.report_family(fam[t]), folds, sites, E, C, None, False, cv.SIZES, 8, keep=keep, keep_arms=KEEP)
    print("tasks per n", r[r.arm == "E_uni"].groupby("n").task.nunique().to_dict(), "; failed draws by n", r[r.arm == "E_uni"].groupby("n").failed.mean().round(3).to_dict(), flush=True)
    return r, keep


def run(cancer):
    pd.set_option("display.width", 220, "display.max_rows", 400, "display.max_columns", 40)
    selftest()
    meta, folds, Y, fam, only, C, E = setup(cancer)
    r, keep = fit(cancer, Y, fam, only, folds, meta.site.values, E, C)
    r.to_csv(os.path.join(OUT, f"confirm_{cancer}.tsv.gz"), sep="\t", index=False)
    analyse(r, keep, meta.site.values, fam, cancer)


def qc(cancer):
    pd.set_option("display.width", 220, "display.max_rows", 400, "display.max_columns", 40)
    meta, folds, Y, fam, only, C, E = setup(cancer)
    describe(C)
    pp.fold_kernels = kernels_for(("E_uni", "E_if", "E_if3"))
    pp.checks(Y, lambda f: ip.tasks_in(Y, only, f), lambda t: ip.report_family(fam[t]), folds, meta.site.values, E, C, None, False, cancer)


def dry(cancer):
    """On a cancer already used: the rows must match the saved table, and the whole path to the verdict must run. Not evidence."""
    pd.set_option("display.width", 220, "display.max_rows", 400, "display.max_columns", 40)
    selftest()
    meta, folds, Y, fam, only, C, E, _ = nc.setup(cancer)
    describe(C)
    r, keep = fit(cancer, Y, fam, only, folds, meta.site.values, E, C, KEEP)
    old = pd.read_csv(os.path.join(OUT, f"new_{cancer}.tsv.gz"), sep="\t")
    m = r.merge(old[old.arm.isin(KEEP)], on=["fold", "task", "n", "rep", "arm"], suffixes=("", "_old"), how="inner")
    d = (m.within - m.within_old).abs()
    print(f"reproduce new_{cancer}: rows {len(r)}, matched {len(m)}, share differing {float((d > 1e-6).mean()):.5f}, largest {float(d.max()):.7f}", flush=True)
    analyse(r, keep, meta.site.values, fam, cancer)


def stability(name):
    """Post hoc description from a saved table: differences per fold, and the share of tasks with a positive difference. name is confirm_HNSC, new_LUAD and so on."""
    pd.set_option("display.width", 220, "display.max_rows", 400, "display.max_columns", 40)
    r = pp.merge_seeds(pd.read_csv(os.path.join(OUT, f"{name}.tsv.gz"), sep="\t"))
    r = r[r.arm.isin(KEEP) & r.n.isin(SIZES_NEEDED)]
    f = r.groupby(["n", "arm", "family", "task", "fold"]).within.mean().groupby(["n", "arm", "family", "fold"]).mean().unstack("arm")
    t = r.groupby(["n", "arm", "family", "task", "fold"]).within.mean().groupby(["n", "arm", "family", "task"]).mean().unstack("arm")
    for a, b in PRIMARY:
        print(f"\n{name}: {a} - {b}, family-balanced by fold\n" + (f[a] - f[b]).groupby(["n", "fold"]).mean().round(4).unstack("fold").to_string())
        d = t[a] - t[b]
        rna = d.index.get_level_values("task").str.startswith("rna")
        print("share of tasks above 0, mutation and clinical", (d[~rna] > 0).groupby(level="n").mean().round(3).to_dict(), "; RNA", (d[rna] > 0).groupby(level="n").mean().round(3).to_dict())
    print(f"\n{name}: E_if3 - E_uni, tasks other than RNA\n" + (t["E_if3"] - t["E_uni"])[~t.index.get_level_values("task").str.startswith("rna")].unstack("n").round(3).to_string(), flush=True)


if __name__ == "__main__":
    {"fetch": nc.fetch, "features": features, "qc": qc, "run": run, "dry": dry, "stability": stability}[sys.argv[1]](sys.argv[2])
