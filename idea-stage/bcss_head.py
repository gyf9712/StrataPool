#!/usr/bin/env python
"""Breast tissue classifier from BCSS (CC0) and its effect on the breast readouts (STRUCTURED_READOUT_PROTOCOL.md, part F).
Compute node only. Summaries only.

Modes
  prepare          fetch masks, label UNI2-h tiles, alignment check, grouped CV, final head, BRCA strata with both heads, purity
  run <crc|breast> part B on TCGA-BRCA without the BCSS patients, strata from the given head
  compare          paired differences breast head minus colorectal head
"""
import csv
import io
import os
import sys
import tarfile
import urllib.request

import h5py
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import classifier_purity as cpu  # noqa: E402
import compartment_features as cf  # noqa: E402
import confirm_cancer as cc  # noqa: E402
import idea_pilot as ip  # noqa: E402
import new_cancer as nc  # noqa: E402
import partition_features as pf  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
ROOT = ip.ROOT
BCSS = os.path.join(ROOT, "data/raw/bcss")
RES = os.path.join(ROOT, "results/structured/breast_head")
HEAD = os.path.join(ROOT, "results/tissue/breast_head.npz")
CRC_HEAD = os.path.join(ROOT, "results/tissue/head.npz")
GROUPS = ("tumour", "stroma", "immune", "other", "fat")
CODES = {1: 0, 19: 0, 20: 0, 2: 1, 3: 2, 10: 2, 11: 2, 4: 3, 5: 3, 6: 3, 8: 3, 12: 3, 13: 3, 14: 3, 16: 3, 17: 3, 18: 3, 21: 3, 9: 4}
CRC_TO_GROUP = {"TUM": 0, "STR": 1, "MUS": 1, "LYM": 2, "NORM": 3, "MUC": 3, "DEB": 3, "ADI": 4, "BACK": 4}
AS_CODE = ("TUM", "STR", "LYM", "NORM", "ADI")
MAJ, SHIFT_TILES, SEED = 0.6, 8, 20261113
LUT = np.full(256, -1)
for _c, _g in CODES.items():
    LUT[_c] = _g


def variant_path(k):
    return os.path.join(pf.OUTDIR, f"confirm_BRCA_nobcss_{k}.npz")


def rois():
    mags = {}
    for r in csv.DictReader(open(os.path.join(BCSS, "repo/meta/slide_magnifications.csv"))):
        mags.setdefault(r[""], []).append((r["name"].rsplit(".", 1)[0], float(r["magnification"])))
    out = {}
    for r in csv.DictReader(open(os.path.join(BCSS, "repo/meta/roiBounds.csv"))):
        key = r[""]
        cands = [s for s, _ in mags.get(key[:12], []) if key[13:] in s]
        out[key] = dict(xmin=int(float(r["xmin"])), ymin=int(float(r["ymin"])), xmax=int(float(r["xmax"])), ymax=int(float(r["ymax"])), link=r["mask_link"],
                        stem=cands[0] if len(cands) == 1 else None, mag=dict(mags.get(key[:12], [])).get(cands[0]) if len(cands) == 1 else None)
    return out


def fetch(R):
    d = os.path.join(BCSS, "masks")
    os.makedirs(d, exist_ok=True)
    for k, b in R.items():
        p = os.path.join(d, f"{k}.png")
        if not os.path.exists(p):
            urllib.request.urlretrieve(b["link"], p)
    print("masks on disk", len(os.listdir(d)), flush=True)


def load_mask(k):
    m = np.asarray(Image.open(os.path.join(BCSS, "masks", f"{k}.png")))
    return m[..., 0] if m.ndim == 3 else m


def label_tiles(mask, b, xy, P, shift=(0, 0)):
    w, h = b["xmax"] - b["xmin"], b["ymax"] - b["ymin"]
    s = mask.shape[1] / w
    assert abs(mask.shape[0] / h / s - 1) < 0.01, "mask scale differs between axes"
    x0, y0 = xy[:, 0] + shift[0] - b["xmin"], xy[:, 1] + shift[1] - b["ymin"]
    inside = (x0 >= 0) & (y0 >= 0) & (x0 + P <= w) & (y0 + P <= h)
    lab = np.full(len(xy), -1)
    for i in np.where(inside)[0]:
        a = mask[int(y0[i] * s):int((y0[i] + P) * s), int(x0[i] * s):int((x0[i] + P) * s)]
        g = LUT[a.ravel()]
        cnt = np.bincount(g[g >= 0], minlength=len(GROUPS))
        if a.size and cnt.max() >= MAJ * a.size:
            lab[i] = cnt.argmax()
    return lab


def align(R):
    crc = dict(np.load(CRC_HEAD, allow_pickle=True))
    ccls = [str(c) for c in crc["classes"]]
    by_stem = {b["stem"]: k for k, b in R.items() if b["stem"]}
    assert len(by_stem) == sum(1 for b in R.values() if b["stem"]), "two annotated regions share one slide"
    X, Y, P_, logit, checks, info = [], [], [], [], {"placed": [], "shifted": [], "swapped": []}, []
    for t in nc.CANCERS["BRCA"]["tars"]:
        with tarfile.open(os.path.join(nc.TCGA_DIR, f"{t}.tar.gz"), "r:gz") as tar:
            for m in tar:
                stem = os.path.basename(m.name)[:-3]
                if not m.name.endswith(".h5") or stem not in by_stem:
                    continue
                k = by_stem[stem]
                with h5py.File(io.BytesIO(tar.extractfile(m).read()), "r") as f:
                    x = np.squeeze(f["features"][:]).astype(np.float32)
                    xy = np.squeeze(f["coords"][:]).astype(np.float64)
                    P = int(f["coords"].attrs["patch_size_level0"])
                    l0 = int(f["coords"].attrs["level0_magnification"])
                mask, b = load_mask(k), R[k]
                z = (x - crc["mean"]) / crc["scale"] @ crc["coef"].T + crc["intercept"]
                margin = z[:, ccls.index("TUM")] - z[:, ccls.index("STR")]
                variants = {"placed": label_tiles(mask, b, xy, P), "shifted": label_tiles(mask, b, xy, P, (SHIFT_TILES * P, 0)), "swapped": label_tiles(mask, b, xy[:, ::-1], P)}
                for v, lab in variants.items():
                    keep = np.isin(lab, (0, 1))
                    checks[v] += list(zip(lab[keep], margin[keep]))
                lab = variants["placed"]
                keep = lab >= 0
                X.append(x[keep])
                Y.append(lab[keep])
                P_ += [k[:12]] * int(keep.sum())
                logit.append(z[keep])
                info.append(dict(roi=k, level0_mag=l0, bcss_mag=b["mag"], patch_level0=P, mask_scale=mask.shape[1] / (b["xmax"] - b["xmin"]),
                                 mask_scale_y=mask.shape[0] / (b["ymax"] - b["ymin"]), tiles=len(x), labelled=int(keep.sum())))
    info = pd.DataFrame(info)
    print(f"ROIs {len(R)}, matched to a feature file {len(info)}, unmatched stems {sum(b['stem'] is None for b in R.values())}", flush=True)
    print("level-0 magnification", info.level0_mag.value_counts().to_dict(), "BCSS magnification", info.bcss_mag.value_counts().to_dict(),
          "mask scale x", info.mask_scale.describe().round(3).to_dict(), "scale y/x max gap", float((info.mask_scale_y / info.mask_scale - 1).abs().max()), flush=True)
    print("labelled tiles per ROI", info.labelled.describe().round(1).to_dict(), flush=True)
    auc = {}
    for v, rows in checks.items():
        a = np.array(rows)
        auc[v] = float(roc_auc_score(a[:, 0] == 0, a[:, 1])) if len(a) and len(np.unique(a[:, 0])) == 2 else np.nan
        print(f"alignment check, {v}: tumour/stroma tiles {len(a)}, AUC of colorectal TUM-STR logit {auc[v]:.3f}", flush=True)
    ok = auc["placed"] > max(auc["shifted"], auc["swapped"])
    print("alignment check passed" if ok else "ALIGNMENT CHECK FAILED", flush=True)
    return np.concatenate(X), np.concatenate(Y), np.array(P_), np.concatenate(logit), ccls, ok


def train(X, Y, pat, logit, ccls):
    print("labelled tiles by group", dict(zip(GROUPS, np.bincount(Y, minlength=5).tolist())), "patients", len(np.unique(pat)), flush=True)
    model = lambda: LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced")
    pred = np.full(len(Y), -1)
    for tr, te in GroupKFold(5).split(X, Y, pat):
        sc = StandardScaler().fit(X[tr])
        pred[te] = model().fit(sc.transform(X[tr]), Y[tr]).predict(sc.transform(X[te]))
    present = sorted(np.unique(Y))
    names = [GROUPS[i] for i in present]
    print("\nbreast head, patient-grouped 5-fold CV\n" + classification_report(Y, pred, labels=present, target_names=names, digits=3))
    print("balanced accuracy", round(balanced_accuracy_score(Y, pred), 3), "\nconfusion (rows true)\n", confusion_matrix(Y, pred, labels=present), flush=True)
    crc_pred = np.array([CRC_TO_GROUP[ccls[i]] for i in logit.argmax(1)])
    print("\ncolorectal head on the same tiles\n" + classification_report(Y, crc_pred, labels=present, target_names=names, digits=3, zero_division=0))
    print("balanced accuracy", round(balanced_accuracy_score(Y, crc_pred), 3), "\nconfusion (rows true)\n", confusion_matrix(Y, crc_pred, labels=present), flush=True)
    sc = StandardScaler().fit(X)
    clf = model().fit(sc.transform(X), Y)
    coef, icpt = np.zeros((len(ccls), X.shape[1])), np.full(len(ccls), -1e6)
    for j, c in enumerate(ccls):
        if c in AS_CODE and AS_CODE.index(c) in clf.classes_:
            r = list(clf.classes_).index(AS_CODE.index(c))
            coef[j], icpt[j] = clf.coef_[r], clf.intercept_[r]
    np.savez(HEAD, coef=coef, intercept=icpt, mean=sc.mean_, scale=sc.scale_, classes=np.array(ccls))
    print("breast head saved under the colorectal codes", AS_CODE, flush=True)


def strata(R):
    names = []
    for t in nc.CANCERS["BRCA"]["tars"]:
        with tarfile.open(os.path.join(nc.TCGA_DIR, f"{t}.tar.gz"), "r:gz") as tar:
            names += [n for n in tar.getnames() if n.endswith(".h5")]
    t = nc.chosen_slides(names)
    bcss = {k[:12] for k in R}
    keep = {m: c for m, c in zip(t.member, t.case) if c[:12] not in bcss}
    print(f"BRCA patients {len(t)}, BCSS patients removed {len(t) - len(keep)}", flush=True)
    heads = {"crc": dict(np.load(CRC_HEAD, allow_pickle=True)), "breast": dict(np.load(HEAD, allow_pickle=True))}
    classes = [str(c) for c in heads["crc"]["classes"]]
    assert classes == [str(c) for c in heads["breast"]["classes"]]
    rngs = {k: np.random.default_rng(ip.SEED + 70) for k in heads}
    slides = {k: {} for k in heads}
    for case, x, xy in nc.stream("BRCA", keep):
        if len(x) < nc.MIN_SLIDE_TILES:
            continue
        for k, h in heads.items():
            slides[k][case] = cf.slide(x, xy, h, classes, rngs[k])
    cases = sorted(slides["crc"])
    keys = np.array([f"TCGA::{c}" for c in cases])
    for k in heads:
        s = slides[k]
        arrays = {a: np.array([s[c][a] for c in cases], np.float32) for a in ("all", "comp", "null", "iface")}
        np.savez(variant_path(k), keys=keys, classes=np.array(classes), **arrays, **{a: np.array([s[c][a] for c in cases], np.float64) for a in ("counts", "block_tiles", "iface_tiles", "step")})
        share = pd.DataFrame([s[c]["counts"] / s[c]["counts"].sum() for c in cases], columns=classes)
        print(f"{k} head: patients {len(cases)}, median class shares", share.median().round(3).to_dict(), flush=True)


def purity():
    pur = cpu.purity("BRCA")
    rng = np.random.default_rng(SEED)
    rows = []
    for k in ("crc", "breast"):
        z = np.load(variant_path(k), allow_pickle=True)
        c = pd.DataFrame(z["counts"], columns=[str(x) for x in z["classes"]], index=[str(x).split("::")[-1] for x in z["keys"]])
        common = c.index.intersection(pur.index)
        c, y = c.loc[common], pur.loc[common].values
        tissue = c.drop(columns=["ADI", "BACK"])
        share = tissue.div(tissue.sum(1).clip(lower=1), axis=0)
        grp = {g: share[[q for q in share.columns if cpu.GROUP_OF[q] == i]].sum(1).values for i, g in enumerate(cpu.GROUPS)}
        for g, v in grp.items():
            r = spearmanr(v, y)[0]
            lo, hi = cpu.boot_rho(v, y, rng) if g in ("tumour", "stroma") else (np.nan, np.nan)
            rows.append(dict(head=k, group=g, patients=len(y), median_share=float(np.median(v)), rho=float(r), lo=lo, hi=hi, missing_tumour=float((c.TUM < 10).mean())))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(RES, "purity_by_head.csv"), index=False, float_format="%.4f")
    print("\npurity proxy against group shares among tissue tiles (TCGA-BRCA without BCSS patients)\n" + t.round(3).to_string(index=False), flush=True)


def prepare():
    os.makedirs(RES, exist_ok=True)
    R = rois()
    fetch(R)
    X, Y, pat, logit, ccls, ok = align(R)
    if not ok:
        sys.exit("alignment check failed; stopping before any head is fitted")
    train(X, Y, pat, logit, ccls)
    strata(R)
    purity()


def run_variant(k):
    import cross_cancer as xc
    cc.path = lambda c: variant_path(k)
    d = os.path.join(RES, k)
    os.makedirs(d, exist_ok=True)
    xc.RES, xc.OUT = d, d
    xc.run("BRCA")


def compare():
    import compartment_vs_embedding as ce
    import partition_pilot as pp
    r = pd.concat([pd.read_csv(os.path.join(RES, k, "cross_BRCA.tsv.gz"), sep="\t").assign(arm=lambda d, k=k: d.arm + "|" + k) for k in ("crc", "breast")])
    wide = ce.family_means(r, "within")
    pairs = [(f"{a}|breast", f"{a}|crc") for a in ("E_uni", "E_std", "E_comp", "E_if3", "E_tum", "E_used")]
    pairs += [(f"{a}|{k}", f"E_uni|{k}") for k in ("crc", "breast") for a in ("E_std", "E_comp", "E_if3", "E_tum")]
    res = pp.diffs(wide, pairs, "BRCA")
    out = pd.DataFrame([dict(a=a, b=b, n=n, est=m, lo=lo, hi=hi) for (a, b, n), (m, lo, hi) in res.items()])
    out.to_csv(os.path.join(RES, "compare.csv"), index=False, float_format="%.5f")
    out["cell"] = [f"{e:+.4f} [{lo:+.4f}, {hi:+.4f}]" for e, lo, hi in zip(out.est, out.lo, out.hi)]
    pd.set_option("display.width", 250)
    print(out.pivot_table(index=["a", "b"], columns="n", values="cell", aggfunc="first").to_string())
    print("\nfamily-balanced AUC\n" + wide.groupby(level="n").mean().round(4).T.to_string(), flush=True)


def pboot(k="breast"):
    """Patient-level resampling for the breast readouts (post hoc uncertainty check): refits the arms on the draws of
    cross_cancer.run (same generator, same consumption order), keeps test scores and resamples test patients (B = 500)."""
    import cell_vs_embedding as cv
    import compartment_selection as sel
    import cross_cancer as xc
    import tile_selection as ts
    cc.path = lambda c: variant_path(k)
    meta, folds, Y, fam, only, C, E = cc.setup("BRCA")
    bt = np.load(variant_path(k), allow_pickle=True)["block_tiles"].astype(float)
    arms = ("E_uni", "E_std", "E_tum", "E_comp", "E_if3", "E_null")
    draws = np.random.default_rng(ip.SEED)
    keep = {}
    for f in np.unique(folds):
        train, test = folds != f, folds == f
        K = xc.kernels(E, C, bt, train, {})[0]
        for t in ip.tasks_in(Y, only, f):
            lab = Y[t].values
            pool = np.where(train & ~np.isnan(lab))[0]
            te = test & ~np.isnan(lab)
            if (lab[te] == 1).sum() < 8 or (lab[te] == 0).sum() < 8:
                continue
            te_i = np.where(te)[0]
            for n in cv.SIZES:
                if len(pool) < n:
                    continue
                for rep in range(cv.REPS):
                    idx = draws.choice(pool, n, replace=False)
                    if n not in xc.NS:
                        continue
                    y = lab[idx]
                    if len(np.unique(y)) < 2:
                        continue
                    for a in arms:
                        s = sel.fit(K[a], idx, te_i, y * 2 - 1)[1]
                        keep.setdefault((int(f), t, n, a), dict(te=te_i, lab=lab[te], s=[]))["s"].append(s)
        print("fold", f, "kept", len(keep), flush=True)
    pairs = [(a, "E_uni") for a in arms[1:]] + [("E_if3", "E_null"), ("E_comp", "E_std"), ("E_tum", "E_std"), ("E_tum", "E_if3")]
    pb = ts.patient_bootstrap(keep, meta.site.values, fam, pairs)
    out = pd.DataFrame([dict(a=a, b=b, n=n, lo=lo, hi=hi) for (a, b, n), (lo, hi) in pb.items()])
    out.to_csv(os.path.join(RES, "patient_bootstrap.csv"), index=False, float_format="%.5f")
    print("\npatient bootstrap (B = 500), 95% intervals\n" + out.round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "pboot":
        pboot()
    if mode == "prepare":
        prepare()
    elif mode == "run":
        run_variant(sys.argv[2])
    elif mode == "compare":
        compare()
