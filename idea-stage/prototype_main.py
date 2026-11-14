#!/usr/bin/env python
"""PROTOTYPE_MAIN_PROTOCOL.md: prototype (k-means) strata against tissue strata under the main protocol, five FMs.

coords COHORT   coordinates of the capped tile set (method benchmark cache), rebuilt from the saved sampling rule and
                checked against the cached conch_v1 tiles. CPU.
fit ENC         k-means codebooks (cohort folds, all TCGA, NCT-CRC-HE-100K without labels) and codebook diagnostics. CPU.
features ENC    per-patient prototype means, counts and co-localisation for every codebook; label-free diagnostics. CPU.
sanity          readout with labels permuted within site (repeat 0); task-averaged AUC per arm, expected near .5. CPU.
readout         scores of all arms on the saved benchmark plan. CPU.
report          primary max-T family, secondary families, single-arm AUCs, MCSE.
Outputs hold summaries only; tile features, codebooks and scores stay on HPC.
"""
import argparse
import os
import pickle
import sys
import warnings

import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import method_benchmark as mb  # noqa: E402
import review_r1 as r1  # noqa: E402
import compartment_vs_embedding as ce  # noqa: E402

fb, sel, cv, cf, hq, fx, ec, pp = mb.fb, mb.sel, mb.cv, mb.cf, mb.hq, mb.fx, mb.ec, mb.pp
ENCS = mb.ENCS
COHORTS = ("tcga", "sr386")
SETTINGS = ("tcga", "sr386", "tcga_to_sr386")
NS = (50, 100)
SEED = mb.SEED + 1300
B = 2000
SEEDS = (0, 1, 2)
K_MAIN, K_COH2, K_NCT2 = 8, 4, 9
PER_PATIENT, ITERS = 256, 50
CHUNK = 200_000
OUT = os.path.join(mb.MB, "prototype")
SCORES = os.path.join(mb.MB, "scores")
warnings.filterwarnings("ignore", message="Mean of empty slice")
warnings.filterwarnings("ignore", message="Degrees of freedom <= 0")


# ---------- shared ----------

def index_of(enc, cohort):
    z = np.load(os.path.join(mb.TILES, f"{enc}_{cohort}_index.npz"), allow_pickle=True)
    return dict(names=[str(n) for n in z["names"]], off=z["off"], g=z["g"], a=z["a"], b=z["b"], ntiles=z["ntiles"])


def tiles_of(enc, cohort):
    return np.load(os.path.join(mb.TILES, f"{enc}_{cohort}.npy"), mmap_mode="r")


def folds_of(cohort):
    names = mb.names_of(cohort)
    meta, _, folds = mb.setup(cohort)
    assert [str(n) for n in meta.index] == names, cohort
    return folds


def codebook_specs(cohort):
    """Codebooks applied to a cohort: (tag, K, seed)."""
    tags = [f"{cohort}_f{f}" for f in np.unique(folds_of(cohort))] + ["tcga_all", "nct"]
    out = []
    for t in tags:
        out += [(t, K_MAIN, s) for s in SEEDS]
        out.append((t, K_NCT2 if t == "nct" else K_COH2, 0))
    return out


def key(tag, k, s):
    return f"{tag}_K{k}_s{s}"


def nct_train(enc):
    p = os.path.join(fb.ROOT, "results/tissue/train.npz") if enc == fb.ANCHOR else os.path.join(fx.HEADS, f"{enc}_train.npz")
    z = np.load(p, allow_pickle=True)
    return z["x"].astype(np.float32), z["y"], [str(c) for c in z["classes"]]


def assign(x, c):
    d = (x * x).sum(1)[:, None] - 2 * x @ c.T + (c * c).sum(1)[None]
    return d.argmin(1)


# ---------- coords ----------

def read_xy(slide_key):
    """Coordinates exactly as external_compartments.read returns them, without the features."""
    with h5py.File(os.path.join(ec.COORD, f"{slide_key}_patches.h5"), "r") as f:
        xy = f["coords"][:].astype(np.float64)
    p = os.path.join(ec.ee.OWN, "black", f"{slide_key}.npy")
    if os.path.exists(p):
        keep = np.load(p) < ec.BLACK
        assert len(keep) == len(xy), slide_key
        xy = xy[keep]
    return xy


def capped_rows(pid, xy):
    """method_benchmark.cache: the drawn tiles, sorted by position."""
    rng = np.random.default_rng(mb.md5int(pid))
    s = rng.choice(len(xy), min(mb.CAP, len(xy)), replace=False)
    return s[np.lexsort((xy[s, 0], xy[s, 1]))]


def coords(a):
    cohort = a.arg
    ref = index_of(ENCS[0], cohort)
    for e in ENCS[1:]:
        o = index_of(e, cohort)
        assert o["names"] == ref["names"] and np.array_equal(o["off"], ref["off"]) and np.array_equal(o["ntiles"], ref["ntiles"]), (e, cohort)
    print(f"{cohort}: names, offsets and tile counts identical across {len(ENCS)} FMs", flush=True)
    names, off, nt = ref["names"], ref["off"], ref["ntiles"]
    pos = {n: i for i, n in enumerate(names)}
    xy_cap = np.full((off[-1], 2), np.nan)
    step = np.full(len(names), np.nan)
    keys = [None] * len(names)
    for r in fx.slides(cohort).itertuples():
        pid = hq.pid_of(cohort, r.slide_key)
        if pid not in pos:
            continue
        i = pos[pid]
        xy = read_xy(r.slide_key)
        assert len(xy) == nt[i], (cohort, i, len(xy), nt[i])
        s = capped_rows(pid, xy)
        assert len(s) == off[i + 1] - off[i], (cohort, i)
        xy_cap[off[i]:off[i + 1]] = xy[s]
        step[i] = np.median(cKDTree(xy).query(xy, k=2)[0][:, 1])
        keys[i] = r.slide_key
    assert np.isfinite(xy_cap).all() and np.isfinite(step).all(), f"{cohort}: patients without coordinates"
    # spot check against the cached conch_v1 tiles
    X = tiles_of("conch_v1", cohort)
    for i in (0, len(names) // 2, len(names) - 1):
        x, xy, _ = hq.read("conch_v1", keys[i])
        s = capped_rows(names[i], xy)
        gap = float(np.abs(x[s].astype(np.float16).astype(np.float32) - np.asarray(X[off[i]:off[i + 1]], np.float32)).max())
        print(f"spot check {cohort} patient {i}: tiles {len(s)}, max abs gap to cached conch_v1 tiles {gap:.1e}", flush=True)
        assert gap == 0, "rebuilt tile rows do not match the cache"
    os.makedirs(OUT, exist_ok=True)
    np.savez(os.path.join(OUT, f"xy_{cohort}.npz"), names=np.array(names), off=off, xy=xy_cap, step=step)
    print(f"{cohort}: coordinates saved, patients {len(names)}, tiles {off[-1]}, median grid step {np.median(step):.1f}", flush=True)


# ---------- fit ----------

def sample_of(enc, cohort, rng):
    X, ix = tiles_of(enc, cohort), index_of(enc, cohort)
    off = ix["off"]
    out = np.empty((len(off) - 1, PER_PATIENT, X.shape[1]), np.float32)
    for i in range(len(off) - 1):
        m = off[i + 1] - off[i]
        out[i] = X[off[i] + np.sort(rng.choice(m, PER_PATIENT, replace=m < PER_PATIENT))]
    return out


def kmeans(x, k, s):
    km = KMeans(n_clusters=k, init="k-means++", n_init=1, max_iter=ITERS, algorithm="lloyd", random_state=SEED + 100 * s + k)
    return km.fit(x).cluster_centers_.astype(np.float32)


def fit(a):
    enc = a.arg
    rng = np.random.default_rng(SEED + 7)
    centres = {}
    samples = {c: sample_of(enc, c, rng) for c in COHORTS}
    for c in COHORTS:
        folds = folds_of(c)
        for f in np.unique(folds):
            x = samples[c][folds != f].reshape(-1, samples[c].shape[-1])
            for (tag, k, s) in [(f"{c}_f{f}", K_MAIN, s) for s in SEEDS] + [(f"{c}_f{f}", K_COH2, 0)]:
                centres[key(tag, k, s)] = kmeans(x, k, s)
            print(f"{enc}: fitted {c} fold {f}, training tiles {len(x)}", flush=True)
    x_all = samples["tcga"].reshape(-1, samples["tcga"].shape[-1])
    for k, s in [(K_MAIN, s) for s in SEEDS] + [(K_COH2, 0)]:
        centres[key("tcga_all", k, s)] = kmeans(x_all, k, s)
    xn, yn, classes = nct_train(enc)
    assert xn.shape[1] == x_all.shape[1], (enc, xn.shape, x_all.shape)
    for k, s in [(K_MAIN, s) for s in SEEDS] + [(K_NCT2, 0)]:
        centres[key("nct", k, s)] = kmeans(xn, k, s)
    print(f"{enc}: fitted tcga_all ({len(x_all)} tiles) and nct ({len(xn)} tiles, labels not used)", flush=True)
    os.makedirs(OUT, exist_ok=True)
    np.savez(os.path.join(OUT, f"codebooks_{enc}.npz"), **centres)
    # diagnostics, no task labels
    for tag, x in (("nct", xn), ("tcga_all", x_all)):
        sub = x[np.random.default_rng(0).choice(len(x), min(len(x), 50_000), replace=False)]
        A = [assign(sub, centres[key(tag, K_MAIN, s)]) for s in SEEDS]
        print(f"{enc} {tag} K=8: adjusted Rand between seeds", [round(adjusted_rand_score(A[i], A[j]), 3) for i, j in ((0, 1), (0, 2), (1, 2))], flush=True)
    for k, s in ((K_MAIN, 0), (K_NCT2, 0)):
        an = assign(xn, centres[key("nct", k, s)])
        tab = pd.crosstab(an, np.asarray(classes)[yn], normalize="index")
        print(f"{enc} nct K={k}: NMI with NCT classes {normalized_mutual_info_score(yn, an):.3f}; majority class per prototype "
              + str({int(p): (tab.loc[p].idxmax(), round(float(tab.loc[p].max()), 2)) for p in tab.index}), flush=True)


# ---------- features ----------

def coloc_index(k):
    iu = np.triu_indices(k)
    lut = np.full((k, k), -1)
    lut[iu] = np.arange(len(iu[0]))
    lut[iu[1], iu[0]] = np.arange(len(iu[0]))
    return lut


def pairs_of(cohort):
    z = np.load(os.path.join(OUT, f"xy_{cohort}.npz"), allow_pickle=True)
    off, xy, step = z["off"], z["xy"], z["step"]
    P, owner = [], []
    for i in range(len(off) - 1):
        p = cKDTree(xy[off[i]:off[i + 1]]).query_pairs(cf.REACH * step[i] + 1e-6, output_type="ndarray") + off[i]
        P.append(p)
        owner.append(np.full(len(p), i))
    return [str(n) for n in z["names"]], off, np.concatenate(P), np.concatenate(owner)


def features(a):
    enc = a.arg
    C = dict(np.load(os.path.join(OUT, f"codebooks_{enc}.npz")))
    rows = []
    for cohort in COHORTS:
        X, ix = tiles_of(enc, cohort), index_of(enc, cohort)
        names, off, P, owner = pairs_of(cohort)
        assert names == ix["names"] and np.array_equal(off, ix["off"])
        n, N, d = len(names), off[-1], X.shape[1]
        pid = np.repeat(np.arange(n), np.diff(off))
        specs = codebook_specs(cohort)
        A = {key(*sp): np.empty(N, np.int8) for sp in specs}
        sums = {key(*sp): np.zeros((n * sp[1], d)) for sp in specs}
        for i in range(0, N, CHUNK):
            x = np.asarray(X[i:i + CHUNK], np.float32)
            for (tag, k, s) in specs:
                kk = key(tag, k, s)
                lab = assign(x, C[kk])
                A[kk][i:i + len(x)] = lab
                M = sparse.csr_matrix((np.ones(len(x)), (pid[i:i + len(x)] * k + lab, np.arange(len(x)))), shape=(n * k, len(x)))
                sums[kk] += M @ x
        out = dict(names=np.array(names))
        for (tag, k, s) in specs:
            kk = key(tag, k, s)
            cnt = np.bincount(pid * k + A[kk], minlength=n * k).reshape(n, k)
            mean = (sums[kk].reshape(n, k, d) / np.maximum(cnt, 1)[..., None]).astype(np.float32)
            mean[cnt < cf.MIN_TILES] = np.nan
            out[kk + "_mean"], out[kk + "_n"] = mean, cnt
            if k == K_MAIN:
                lut = coloc_index(k)
                m = k * (k + 1) // 2
                cc = np.bincount(owner * m + lut[A[kk][P[:, 0]], A[kk][P[:, 1]]], minlength=n * m).reshape(n, m).astype(np.float64)
                tot = cc.sum(1, keepdims=True)
                out[kk + "_coloc"] = cc / np.maximum(tot, 1)
                assert np.allclose(out[kk + "_coloc"][tot[:, 0] > 0].sum(1), 1)
            if s == 0:
                share = cnt.sum(0) / cnt.sum()
                r = dict(fm=enc, cohort=cohort, codebook=tag, K=k, max_share=round(float(share.max()), 3), near_empty=int((share < 1e-3).sum()),
                         missing_mean=round(float((cnt < cf.MIN_TILES).mean()), 3), NMI_tissue=round(float(normalized_mutual_info_score(ix["g"], A[kk])), 3))
                if cohort == "tcga":
                    sh = cnt / np.maximum(cnt.sum(1, keepdims=True), 1)
                    sites = mb.sites_of("tcga", names)
                    eta = pd.DataFrame(sh).groupby(sites).transform("mean").values.var(0) / (sh.var(0) + 1e-12)
                    r["site_eta2_mean"] = round(float(eta.mean()), 3)
                r["collapse"] = r["max_share"] > .5
                rows.append(r)
        np.savez(os.path.join(OUT, f"feat_{enc}_{cohort}.npz"), **out)
        print(f"{enc} {cohort}: features saved for {len(specs)} codebooks, patients {n}, tile pairs {len(P)}, "
              f"patients without pairs {int((np.bincount(owner, minlength=n) == 0).sum())}", flush=True)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print("\nLabel-free codebook diagnostics (seed 0)\n" + pd.DataFrame(rows).to_string(index=False), flush=True)


# ---------- readout ----------

ARMS = ("E_uni_cap", "T4", "T_if3", *[f"{p}_s{s}" for p in ("KMc8", "KMn8", "H2Tc8", "H2Tn8", "H2Tc8eq") for s in SEEDS], "KMc4_s0", "KMn9_s0")


def load_arm_data(enc, cohort):
    names, E, Cc = mb.load_cap(enc, cohort)
    assert names == mb.names_of(cohort), (enc, cohort)
    z = np.load(os.path.join(OUT, f"feat_{enc}_{cohort}.npz"), allow_pickle=True)
    assert [str(n) for n in z["names"]] == names, (enc, cohort)
    d = dict(E=E, C=Cc)
    for k in z.files:
        if k != "names":
            d[k] = z[k]
    return d


def join(a, b):
    """TCGA rows, then external rows. Only keys present in both (the transfer codebooks) are kept."""
    out = dict(E=np.r_[a["E"], b["E"]], C={k: np.concatenate([a["C"][k], b["C"][k]]) for k in a["C"]})
    for k in a:
        if k not in ("E", "C") and k in b and (k.startswith("tcga_all_") or k.startswith("nct_")):
            out[k] = np.concatenate([a[k], b[k]])
    return out


def proto_kernel(M, train):
    return sum((z := ce.block(M[:, j], train)) @ z.T for j in range(M.shape[1]))


def vec_kernel(V, train, eq_dim=None):
    Z = cv.scale_block(V, train)
    if eq_dim:
        Z = Z * np.sqrt(eq_dim / V.shape[1])
    return Z @ Z.T


def kernels(d, train, coh):
    base, _ = sel.kernels(d["E"], d["C"], train)
    K = {"E_uni_cap": base["all"], "T4": base["tum"] + base["str"] + base["imm"] + base["oth"], "T_if3": sum(base[b] for b in pp.IF3)}
    dim = d["E"].shape[1]
    for s in SEEDS:
        for p, tag in (("c", coh), ("n", "nct")):
            kk = key(tag, K_MAIN, s)
            Kp = proto_kernel(d[kk + "_mean"], train)
            cnt = d[kk + "_n"]
            share = cnt / np.maximum(cnt.sum(1, keepdims=True), 1)
            K[f"KM{p}8_s{s}"] = Kp
            K[f"H2T{p}8_s{s}"] = Kp + vec_kernel(share, train) + vec_kernel(d[kk + "_coloc"], train)
            if p == "c":
                K[f"H2Tc8eq_s{s}"] = Kp + vec_kernel(share, train, dim) + vec_kernel(d[kk + "_coloc"], train, dim)
    K["KMc4_s0"] = proto_kernel(d[key(coh, K_COH2, 0) + "_mean"], train)
    K["KMn9_s0"] = proto_kernel(d[key("nct", K_NCT2, 0) + "_mean"], train)
    assert set(K) == set(ARMS)
    return K


def within_site(y, s, rng):
    y = y.copy()
    for u in np.unique(s):
        i = np.where(s == u)[0]
        y[i] = rng.permutation(y[i])
    return y


def fit_setting(setting, data, shuffle=False):
    rng = np.random.default_rng(SEED + 1)
    plan = [d for d in mb.load_plan(setting) if d["idx"] is not None and d["n"] in NS and (not shuffle or d["rep"] == 0)]
    scores = {}
    if "_to_" in setting:
        x = setting.split("_to_")[1]
        Yt = mb.setup("tcga")[1]
        n_t = len(Yt)
        sites_t = mb.sites_of("tcga", mb.names_of("tcga"))
        n_x = len(mb.names_of(x))
        train = np.r_[np.ones(n_t, bool), np.zeros(n_x, bool)]
        K = {f"{e}|{a}": M for e in ENCS for a, M in kernels(join(data["tcga"][e], data[x][e]), train, "tcga_all").items()}
        for d in plan:
            y = Yt[d["task"]].values[d["idx"]].astype(int)
            if shuffle:
                y = within_site(y, sites_t[d["idx"]], rng)
            for a, M in K.items():
                scores[(a, 0, d["task"], d["n"], d["rep"])] = sel.fit(M, d["idx"], d["te"] + n_t, y * 2 - 1)[1]
    else:
        _, Y, folds = mb.setup(setting)
        sites = mb.sites_of(setting, mb.names_of(setting))
        cur = None
        for d in sorted(plan, key=lambda d: d["fold"]):
            if cur != d["fold"]:
                train = folds != d["fold"]
                K = {f"{e}|{a}": M for e in ENCS for a, M in kernels(data[setting][e], train, f"{setting}_f{d['fold']}").items()}
                cur = d["fold"]
            y = Y[d["task"]].values[d["idx"]].astype(int)
            if shuffle:
                y = within_site(y, sites[d["idx"]], rng)
            for a, M in K.items():
                scores[(a, d["fold"], d["task"], d["n"], d["rep"])] = sel.fit(M, d["idx"], d["te"], y * 2 - 1)[1]
    return scores


def all_data():
    return {c: {e: load_arm_data(e, c) for e in ENCS} for c in COHORTS}


def sanity(_):
    data = all_data()
    for s in SETTINGS:
        sh = fit_setting(s, data, shuffle=True)
        te_of, Y, _ = r1.context(s)
        auc = {}
        for (a, f, t, n, rep), v in sh.items():
            te = te_of[(f, t)]
            auc.setdefault(a.split("|")[1], []).append(roc_auc_score(Y[t].values[te], v))
        print(f"{s}: shuffled-label sanity (repeat 0, labels permuted within site), mean plain AUC per arm:",
              {k: round(float(np.mean(v)), 3) for k, v in auc.items()}, flush=True)


def readout(_):
    data = all_data()
    for s in SETTINGS:
        sc = fit_setting(s, data)
        with open(os.path.join(SCORES, f"prototype_{s}.pkl"), "wb") as f:
            pickle.dump(sc, f)
        print(s, "scores saved", len(sc), flush=True)


# ---------- report ----------

def seed_pairs(a, b, encs=ENCS):
    """(arm a, arm b) pairs averaged over FMs and, where an arm carries a seed suffix, over seeds."""
    out = []
    for e in encs:
        for s in SEEDS:
            out.append((f"{e}|{a.format(s=s)}", f"{e}|{b.format(s=s)}"))
    return out


PRIMARY = {"Pc_KMc8-T4": ("KMc8_s{s}", "T4"), "Pn_KMn8-T4": ("KMn8_s{s}", "T4"), "Ph_H2Tc8-KMc8": ("H2Tc8_s{s}", "KMc8_s{s}")}
SECONDARY = {"KMn8-KMc8": ("KMn8_s{s}", "KMc8_s{s}"), "H2Tn8-KMn8": ("H2Tn8_s{s}", "KMn8_s{s}"), "H2Tc8eq-KMc8": ("H2Tc8eq_s{s}", "KMc8_s{s}"),
             "T_if3-H2Tc8": ("T_if3", "H2Tc8_s{s}"), "KMc4-T4": ("KMc4_s0", "T4"), "KMn9-T4": ("KMn9_s0", "T4")}


def report(_):
    pd.set_option("display.width", 250, "display.max_columns", 60, "display.max_rows", 2000)
    arms = [f"{e}|{a}" for e in ENCS for a in ARMS]
    cr, est, reps = {}, {}, {}
    for j, s in enumerate(SETTINGS):
        with open(os.path.join(SCORES, f"prototype_{s}.pkl"), "rb") as f:
            sc = pickle.load(f)
        cr[s] = r1.crossed(s, sc, arms, NS)
        est[s], reps[s] = cr[s].estimate(), cr[s].replicates(B, SEED + j)

    def family(pairs, settings, title, note):
        pt, bt = {}, [dict() for _ in range(B)]
        for s in settings:
            pt.update({(c, s, n): v for (c, n), v in r1.contrast(est[s], pairs, NS).items()})
            for b in range(B):
                bt[b].update({(c, s, n): v for (c, n), v in r1.contrast(reps[s][b], pairs, NS).items()})
        return r1.boot_table(pt, bt, title, note), pt

    prim = {lab: seed_pairs(a, b) for lab, (a, b) in PRIMARY.items()}
    family(prim, SETTINGS, "PRIMARY (post hoc): 5-FM x 3-seed means of Pc, Pn, Ph", "3 contrasts x 3 settings x 2 n")
    for s in SETTINGS:
        family({f"{e}:{lab}": seed_pairs(a, b, (e,)) for e in ENCS for lab, (a, b) in PRIMARY.items()}, (s,),
               f"SECONDARY per FM, {s}", "3 contrasts x 5 FMs x 2 n")
    family({lab: seed_pairs(a, b) for lab, (a, b) in SECONDARY.items()}, SETTINGS, "SECONDARY: further contrasts, 5-FM means", "6 contrasts x 3 settings x 2 n")
    # single arms, 5-FM (and seed) means, unadjusted 95% intervals, and every arm against E_uni_cap
    groups = {"E_uni_cap": ["E_uni_cap"], "T4": ["T4"], "T_if3": ["T_if3"], **{p: [f"{p}_s{s}" for s in SEEDS] for p in ("KMc8", "KMn8", "H2Tc8", "H2Tn8", "H2Tc8eq")},
              "KMc4": ["KMc4_s0"], "KMn9": ["KMn9_s0"]}
    rows = []
    for s in SETTINGS:
        for g, members in groups.items():
            for n in NS:
                val = lambda E: float(np.mean([E[(f"{e}|{m}", n)] for e in ENCS for m in members]))
                lo, hi = r1.unadj({0: val(est[s])}, [{0: val(reps[s][b])} for b in range(B)])[0]
                base = lambda E: float(np.mean([E[(f"{e}|E_uni_cap", n)] for e in ENCS]))
                dl, dh = r1.unadj({0: 0}, [{0: val(reps[s][b]) - base(reps[s][b])} for b in range(B)])[0]
                rows.append(dict(setting=s, arm=g, n=n, AUC=round(val(est[s]), 4), ci95=(round(lo, 4), round(hi, 4)),
                                 minus_E_uni_cap=round(val(est[s]) - base(est[s]), 4), ci95_diff=(round(dl, 4), round(dh, 4))))
    print("\nTask-averaged AUC, 5-FM (and seed) means, unadjusted 95% crossed-bootstrap intervals\n" + pd.DataFrame(rows).to_string(index=False), flush=True)
    # per-task Pn at n = 100 (descriptive)
    rows = []
    for s in SETTINGS:
        with open(os.path.join(SCORES, f"prototype_{s}.pkl"), "rb") as f:
            sc = pickle.load(f)
        for t in sorted({k[2] for k in sc}):
            e_t = r1.crossed(s, sc, arms, (100,), tasks=(t,)).estimate()
            rows.append(dict(setting=s, task=t, Pn=round(r1.contrast(e_t, {"x": prim["Pn_KMn8-T4"]}, (100,))[("x", 100)], 4),
                             Pc=round(r1.contrast(e_t, {"x": prim["Pc_KMc8-T4"]}, (100,))[("x", 100)], 4)))
    print("\nPer-task Pc and Pn at n = 100 (descriptive)\n" + pd.DataFrame(rows).to_string(index=False), flush=True)
    # MCSE
    m = {}
    for s in SETTINGS:
        m.update({(lab, s, n): v for (lab, n), v in r1.mcse(cr[s], prim, NS).items()})
    print("\nMonte Carlo SE of the primary contrasts (10 repeats)\n" + pd.Series(m).unstack([1, 2]).round(4).to_string(), flush=True)
    # capped T4 against stored native E_comp (descriptive)
    rows = []
    for s in SETTINGS:
        try:
            old = r1.all_scores(s)
            e_old = r1.crossed(s, old, [f"{e}|E_comp" for e in ENCS], NS).estimate()
            for n in NS:
                rows.append(dict(setting=s, n=n, T4_capped=round(float(np.mean([est[s][(f"{e}|T4", n)] for e in ENCS])), 4),
                                 E_comp_native=round(float(np.mean([e_old[(f"{e}|E_comp", n)] for e in ENCS])), 4)))
        except (KeyError, FileNotFoundError, AttributeError) as err:
            print(s, "native E_comp not available:", repr(err)[:80], flush=True)
    if rows:
        print("\nCapped T4 against stored native E_comp, 5-FM means (descriptive)\n" + pd.DataFrame(rows).to_string(index=False), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode")
    ap.add_argument("arg", nargs="?")
    a = ap.parse_args()
    dict(coords=coords, fit=fit, features=features, sanity=sanity, readout=readout, report=report)[a.mode](a)


if __name__ == "__main__":
    main()
