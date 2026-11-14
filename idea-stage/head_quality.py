#!/usr/bin/env python
"""HEAD_QUALITY_PROTOCOL.md: block-level head metrics on CRC-VAL, agreement between heads on our tiles, and E_if3 with the
block labels swapped (leave-one-out consensus of the other four heads, the UNI2-h head, the reverse).

valblocks            CRC-VAL block metrics for every head (descriptive).
labels COHORT        one pass over the tiles: agreement statistics and block means for every feature and label set.
check                own label set against data/features/fm, missing shares and coverage. No task result.
shuffle              shuffled task labels, loo label set, n=100, three repeats.
run                  the saved ten-repeat plan, every arm, test scores saved.
report               crossed bootstrap and the verdicts.
Outputs hold summaries only; tile features and labels stay on HPC.
"""
import os
import pickle
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_stats as bs
import cell_vs_embedding as cv
import compartment_features as cf
import compartment_selection as sel
import external_compartments as ec
import fm_benchmark as fb
import fm_extract as fx
import partition_pilot as pp

ROOT = fb.ROOT
ENCS = ("uni_v2", "conch_v1", "conch_v15", "virchow2", "gigapath")
NEW = fb.NEW
GROUPS = ("tumour", "stroma", "immune", "other", "unused")
GROUP_OF = {"TUM": 0, "STR": 1, "MUS": 1, "LYM": 2, "NORM": 3, "MUC": 3, "DEB": 3, "ADI": 4, "BACK": 4}
HQ = os.path.join(fb.FM_DIR, "hq")
RES = os.path.join(ROOT, "results/head_quality")
SAMPLE = 500
SIZES, BOOT_NS, REPS = (50, 100, 200), (50, 100), 10
SEED = fb.SEED + 11
B = 2000


def group_map(head):
    return np.array([GROUP_OF[str(c)] for c in head["classes"]])


def groups(x, head):
    return group_map(head)[cf.classify(x, head)]


def label_sets(enc):
    """Feature enc with these label sets."""
    out = ["own", "own_m", "loo"]
    if enc != fb.ANCHOR:
        out.append("uni")
    else:
        out += [f"rev_{y}" for y in NEW]
    return out


def path(enc, ls, cohort):
    return os.path.join(HQ, f"{enc}__{ls}_{cohort}.npz")


# ---------- CRC-VAL ----------

def val_features(enc):
    p = os.path.join(ROOT, "results/tissue/val.npz") if enc == fb.ANCHOR else os.path.join(fx.HEADS, f"{enc}_val.npz")
    z = np.load(p, allow_pickle=True)
    return z["x"], z["y"], [str(c) for c in z["classes"]]


def block_metrics(truth, pred):
    m = np.zeros((5, 5), int)
    np.add.at(m, (truth, pred), 1)
    prec = np.diag(m) / np.maximum(m.sum(0), 1)
    rec = np.diag(m) / np.maximum(m.sum(1), 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    other_pred = pred == 3
    contam = float((truth[other_pred] == 4).mean()) if other_pred.any() else np.nan
    return m, prec, rec, float(f1[[0, 1, 3]].mean()), contam


def valblocks(_):
    rng = np.random.default_rng(SEED)
    rows = []
    for enc in ENCS:
        x, y, classes = val_features(enc)
        head = fb.head_of(enc)
        assert [str(c) for c in head["classes"]] == classes, enc
        truth = np.array([GROUP_OF[classes[i]] for i in y])
        pred = groups(x, head)
        m, prec, rec, f1, contam = block_metrics(truth, pred)
        boot = []
        for _ in range(1000):
            i = rng.integers(0, len(y), len(y))
            _, _, _, bf, bc = block_metrics(truth[i], pred[i])
            boot.append((bf, bc))
        boot = np.array(boot)
        print(f"\n== {enc}: CRC-VAL patches {len(y)}, five-group confusion (rows truth, columns predicted; {GROUPS})\n{m}")
        rows.append(dict(fm=enc, macro_f1_blocks=round(f1, 3), f1_ci=tuple(np.round(np.nanpercentile(boot[:, 0], [2.5, 97.5]), 3)),
                         other_contamination=round(contam, 3), contam_ci=tuple(np.round(np.nanpercentile(boot[:, 1], [2.5, 97.5]), 3)),
                         tumour_impurity=round(1 - prec[0], 3), **{f"prec_{g}": round(prec[i], 3) for i, g in enumerate(GROUPS)},
                         **{f"rec_{g}": round(rec[i], 3) for i, g in enumerate(GROUPS)}))
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print("\nCRC-VAL block metrics (patch bootstrap, patches not independent: descriptive)\n" + pd.DataFrame(rows).set_index("fm").T.to_string(), flush=True)


# ---------- one pass over the tiles ----------

def read(enc, key):
    ec.FEAT = os.path.join(ec.ee.OWN, "features", fx.GRID, enc)
    return ec.read(key)


def slide_groups(x, xy, g, rng):
    """compartment_features.slide with given block labels: 0 tumour, 1 stroma, 2 immune, 3 other, anything else unused."""
    idx = {b: g == i for i, b in enumerate(cf.BLOCKS)}
    comp = np.stack([cf.mean_of(x, m) for m in idx.values()])
    used = np.any(list(idx.values()), axis=0)
    label = np.full(len(x), -1)
    for i, m in enumerate(idx.values()):
        label[m] = i
    label[used] = rng.permutation(label[used])
    null = np.stack([cf.mean_of(x, label == i) for i in range(len(idx))])
    a, b, step = cf.interface(xy, idx["tumour"], idx["stroma"] | idx["immune"])
    return dict(all=x.mean(0), comp=comp, null=null, iface=np.stack([cf.mean_of(x, a), cf.mean_of(x, b)]), counts=np.array([len(x)]),
                block_tiles=[m.sum() for m in idx.values()], iface_tiles=[a.sum(), b.sum()], step=step)


def consensus(G, skip):
    """Group with at least 3 of the other heads' votes, else -1. G: heads x tiles."""
    others = np.delete(G, skip, 0)
    votes = np.stack([(others == k).sum(0) for k in range(5)])
    best = votes.argmax(0)
    return np.where(votes.max(0) >= 3, best, -1)


def pid_of(cohort, key):
    return {"tcga": lambda: f"TCGA::{key[:12]}", "cptac": lambda: f"CPTAC::{key.split('__')[0]}", "sr386": lambda: "SURGEN::SR386::" + key.split("_T")[1][:3]}[cohort]()


def labels(cohort):
    os.makedirs(HQ, exist_ok=True)
    os.makedirs(RES, exist_ok=True)
    heads = {e: fb.head_of(e) for e in ENCS}
    rng_s = np.random.default_rng(SEED + 1)
    rngs = {(e, ls): np.random.default_rng(cf.SEED) for e in ENCS for ls in label_sets(e)}
    pairs = [(i, j) for i in range(5) for j in range(i + 1, 5)]
    conf = {p: np.zeros((5, 5), int) for p in pairs}
    loo_conf = {e: np.zeros((5, 5), int) for e in ENCS}
    cover, slide_agree, share = {e: [0, 0] for e in ENCS}, {e: [] for e in ENCS}, {e: np.zeros(5, int) for e in ENCS}
    parts = {}
    t = fx.slides(cohort)
    pooled = cohort != "cptac"
    for i, r in enumerate(t.itertuples()):
        feats, xy0 = {}, None
        for e in ENCS:
            x, xy, _ = read(e, r.slide_key)
            if xy0 is None:
                xy0 = xy
            assert len(x) == len(xy0) and np.array_equal(xy, xy0), (e, r.slide_key[:30])
            feats[e] = x
        G = np.stack([groups(feats[e], heads[e]) for e in ENCS])
        loo = {e: consensus(G, k) for k, e in enumerate(ENCS)}
        s = rng_s.choice(G.shape[1], min(SAMPLE, G.shape[1]), replace=False)
        for a, b in pairs:
            np.add.at(conf[(a, b)], (G[a, s], G[b, s]), 1)
        for k, e in enumerate(ENCS):
            c = loo[e][s]
            ok = c >= 0
            np.add.at(loo_conf[e], (c[ok], G[k, s][ok]), 1)
            cover[e][0] += int(ok.sum())
            cover[e][1] += len(s)
            share[e] += np.bincount(G[k], minlength=5)
            if ok.any():
                slide_agree[e].append(float((c[ok] == G[k, s][ok]).mean()))
        if pooled:
            pid = pid_of(cohort, r.slide_key)
            for k, e in enumerate(ENCS):
                cov = loo[e] >= 0
                sets = {"own": G[k], "own_m": np.where(cov, G[k], -1), "loo": loo[e]}
                if e != fb.ANCHOR:
                    sets["uni"] = G[0]
                else:
                    sets.update({f"rev_{y}": G[ENCS.index(y)] for y in NEW})
                for ls, g in sets.items():
                    parts.setdefault((e, ls), {}).setdefault(pid, []).append(slide_groups(feats[e], xy0, g, rngs[(e, ls)]))
        if i % 50 == 0:
            print(cohort, "slide", i, "of", len(t), flush=True)
    np.savez(os.path.join(RES, f"agree_{cohort}.npz"), pairs=np.array(pairs), conf=np.stack([conf[p] for p in pairs]), loo_conf=np.stack([loo_conf[e] for e in ENCS]),
             cover=np.array([cover[e] for e in ENCS]), share=np.stack([share[e] for e in ENCS]), slide_agree=np.array([np.array(slide_agree[e]) for e in ENCS], dtype=object), encs=np.array(ENCS))
    if not pooled:
        print(cohort, "agreement saved; no block means for this cohort", flush=True)
        return
    for (e, ls), by_pid in parts.items():
        names = sorted(by_pid)
        out = [ec.pool(by_pid[p]) for p in names]
        block, iface = np.array([o["block_tiles"] for o in out]), np.array([o["iface_tiles"] for o in out])
        np.savez(path(e, ls, cohort), names=np.array(names), counts=np.array([o["counts"] for o in out]), block_tiles=block, iface_tiles=iface,
                 **{k: np.array([o[k] for o in out], np.float32) for k in ec.KEYS})
    print(cohort, "block means saved for", len(parts), "feature and label sets", flush=True)


# ---------- checks ----------

def load_set(enc, ls, cohort):
    z = np.load(path(enc, ls, cohort), allow_pickle=True)
    return [str(n) for n in z["names"]], {k: z[k].astype(np.float32) for k in ("comp", "null", "iface")}, z["block_tiles"], z["iface_tiles"]


def kappa_ac1(m):
    m = m.astype(float)
    n = m.sum()
    po = np.trace(m) / n
    pr, pc = m.sum(1) / n, m.sum(0) / n
    pe = (pr * pc).sum()
    pi = (pr + pc) / 2
    q = len(m)
    pe1 = (pi * (1 - pi)).sum() / (q - 1)
    return (po - pe) / (1 - pe), (po - pe1) / (1 - pe1), po


def check(_):
    for cohort in ("tcga", "sr386"):
        for enc in ENCS:
            names, C, block, iface = load_set(enc, "own", cohort)
            z = np.load(fb.path(enc, cohort), allow_pickle=True)
            assert names == [str(n) for n in z["names"]], (enc, cohort, "patient order")
            gap = max(float(np.nanmax(np.abs(np.nan_to_num(C[k]) - np.nan_to_num(z[k])))) for k in ("comp", "iface"))
            same_nan = all(np.array_equal(np.isnan(C[k]), np.isnan(z[k])) for k in ("comp", "iface"))
            print(f"{cohort} {enc}: own against FM_BENCHMARK block means, largest gap {gap:.2e}, same missing pattern {same_nan}", flush=True)
            assert gap < 1e-5 and same_nan, (enc, cohort)
            for ls in label_sets(enc):
                _, _, block, iface = load_set(enc, ls, cohort)
                print(f"   {ls:12s} missing share, blocks", dict(zip(cf.BLOCKS, (block < cf.MIN_TILES).mean(0).round(3).tolist())), "interface", (iface < cf.MIN_TILES).mean(0).round(3).tolist())
    for cohort in ("tcga", "sr386", "cptac"):
        a = np.load(os.path.join(RES, f"agree_{cohort}.npz"), allow_pickle=True)
        encs = [str(e) for e in a["encs"]]
        print(f"\n== agreement, {cohort} (up to {SAMPLE} tiles per slide)")
        rows = []
        for (i, j), m in zip(a["pairs"], a["conf"]):
            k, g, po = kappa_ac1(m)
            rows.append(dict(pair=f"{encs[i]}-{encs[j]}", agree=round(po, 3), kappa=round(k, 3), ac1=round(g, 3)))
        print(pd.DataFrame(rows).to_string(index=False))
        rows = []
        for k, e in enumerate(encs):
            kk, g, po = kappa_ac1(a["loo_conf"][k])
            sa = np.asarray(a["slide_agree"][k], float)
            rows.append(dict(head=e, coverage=round(a["cover"][k][0] / a["cover"][k][1], 3), agree_with_loo=round(po, 3), kappa=round(kk, 3), ac1=round(g, 3),
                             slide_agree_p10=round(float(np.nanpercentile(sa, 10)), 3), slide_agree_median=round(float(np.median(sa)), 3),
                             **{f"share_{gname}": round(float(v), 3) for gname, v in zip(GROUPS, a["share"][k] / a["share"][k].sum())}))
        print(pd.DataFrame(rows).to_string(index=False), flush=True)


# ---------- readout ----------

def setup(cohort):
    meta, _, _ = fb.load(fb.ANCHOR, cohort)
    Y = fb.tasks(meta.index)
    folds = fb.make_folds(cohort, meta, Y)
    return meta, Y, folds


def arm_names():
    return [f"{e}|{ls}" for e in ENCS for ls in label_sets(e)] + [f"{e}|E_uni" for e in ENCS]


def fold_kernels(cohort, train):
    K = {}
    for e in ENCS:
        _, E, _ = fb.load(e, cohort)
        for ls in label_sets(e):
            names, C, _, _ = load_set(e, ls, cohort)
            base, _ = sel.kernels(E, C, train)
            K[f"{e}|{ls}"] = sum(base[b] for b in pp.IF3)
        K[f"{e}|E_uni"] = base["all"]
    return K


def readout(cohort, plan, Y, shuffle=None, arms=None):
    scores, cur, K = {}, None, None
    for d in plan:
        if cur != d["fold"]:
            K = fold_kernels(cohort, setup_folds[cohort] != d["fold"])
            cur = d["fold"]
        lab = Y[d["task"]].values
        key = (d["fold"], d["task"], d["n"], d["rep"])
        idx = d["idx"]
        y = lab[idx] if shuffle is None else shuffle.permutation(lab[idx])
        for a, M in K.items():
            if arms is not None and a not in arms:
                continue
            scores[(a, *key)] = None if len(np.unique(y)) < 2 else sel.fit(M, idx, d["te"], y * 2 - 1)[1]
    return scores


setup_folds = {}


def plan_of(cohort, Y, folds):
    p = os.path.join(RES, f"plan_{cohort}.pkl")
    if os.path.exists(p):
        with open(p, "rb") as f:
            return pickle.load(f)
    plan = bs.make_plan(Y, folds, SIZES, REPS, SEED + (0 if cohort == "tcga" else 1))
    os.makedirs(RES, exist_ok=True)
    with open(p, "wb") as f:
        pickle.dump(plan, f)
    return plan


def shuffle(_):
    for cohort in ("tcga", "sr386"):
        meta, Y, folds = setup(cohort)
        setup_folds[cohort] = folds
        plan = [d for d in plan_of(cohort, Y, folds) if d["n"] == 100 and d["rep"] < 3]
        sc = readout(cohort, plan, Y, shuffle=np.random.default_rng(SEED + 5), arms=[f"{e}|loo" for e in ENCS])
        aucs = {}
        for (a, f, t, n, r), s in sc.items():
            if s is None:
                continue
            d = next(x for x in plan if (x["fold"], x["task"], x["n"], x["rep"]) == (f, t, n, r))
            aucs.setdefault(a, []).append(bs.site_centred_auc(Y[t].values[d["te"]], s, meta.site.values[d["te"]]))
        print(f"{cohort} shuffled task labels, n=100, three repeats, loo label set, site-centred AUC", {a: round(float(np.mean(v)), 4) for a, v in aucs.items()}, flush=True)


def run(_):
    for cohort in ("tcga", "sr386"):
        meta, Y, folds = setup(cohort)
        setup_folds[cohort] = folds
        plan = plan_of(cohort, Y, folds)
        cnt = pd.DataFrame([dict(task=d["task"], n=d["n"], fold=d["fold"]) for d in plan]).groupby(["task", "n"]).size().unstack("n")
        print(f"{cohort} plan draws by task and n\n{cnt}", flush=True)
        sc = readout(cohort, plan, Y)
        with open(os.path.join(RES, f"scores_{cohort}.pkl"), "wb") as f:
            pickle.dump(dict(scores=sc, plan=plan), f)
        print(cohort, "scores saved", len(sc), flush=True)


# ---------- report ----------

def verdict(d):
    """d[(cohort, n)] = dict(lo90, hi90, lo95_one, hi95_one) on the D scale."""
    if all(v["lo95_one"] > .01 for v in d.values()):
        return "consensus partition better"
    if all(v["hi95_one"] < -.01 for v in d.values()):
        return "own head better"
    if all(v["lo90"] >= -.01 and v["hi90"] <= .01 for v in d.values()):
        return "partition insensitive"
    return "uncertain"


def report(_):
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 400)
    point, boots = {}, {}
    for cohort in ("tcga", "sr386"):
        meta, Y, folds = setup(cohort)
        with open(os.path.join(RES, f"scores_{cohort}.pkl"), "rb") as f:
            z = pickle.load(f)
        te_of = {(d["fold"], d["task"]): d["te"] for d in z["plan"]}
        lab_of = lambda f, t: (te_of[(f, t)], Y[t].values[te_of[(f, t)]])
        cr = bs.Crossed(z["scores"], lab_of, meta.site.values, arm_names(), BOOT_NS + (200,))
        est = cr.estimate()
        point[cohort] = est
        tab = pd.Series(est).unstack(0)
        print(f"\n===== {cohort}: task-balanced site-centred AUC (rows n)\n" + tab.round(4).to_string(), flush=True)
        strat = {}
        for (a, f, t, n, r), s in z["scores"].items():
            if s is not None and n in BOOT_NS:
                te = te_of[(f, t)]
                strat.setdefault((a, n, t), []).append(bs.site_stratified_auc(Y[t].values[te], s, meta.site.values[te]))
        st = pd.Series({k: np.nanmean(v) for k, v in strat.items()}).groupby(level=[0, 1]).mean().unstack(0)
        print(f"{cohort}: site-stratified AUC (secondary)\n" + st.round(4).to_string(), flush=True)
        cr_b = bs.Crossed(z["scores"], lab_of, meta.site.values, arm_names(), BOOT_NS)
        boots[cohort] = cr_b.replicates(B, SEED + 7 + (cohort == "sr386"))
    rows, verdicts = [], {}
    contrasts = [(f"{e}|loo", f"{e}|own_m", e, "D primary") for e in ENCS] + [(f"{e}|uni", f"{e}|own", e, "uni - own") for e in NEW] + \
                [(f"{fb.ANCHOR}|rev_{y}", f"{fb.ANCHOR}|own", y, "UNI2-h features, other head - own") for y in NEW] + \
                [(f"{e}|own_m", f"{e}|own", e, "coverage mask - own") for e in ENCS] + [(f"{e}|loo", f"{e}|E_uni", e, "loo E_if3 - E_uni") for e in ENCS]
    for a, b, e, kind in contrasts:
        d = {}
        for cohort in ("tcga", "sr386"):
            for n in BOOT_NS:
                pt = point[cohort][(a, n)] - point[cohort][(b, n)]
                bt = np.array([r[(a, n)] - r[(b, n)] for r in boots[cohort]])
                d[(cohort, n)] = dict(D=pt, lo90=np.nanpercentile(bt, 5), hi90=np.nanpercentile(bt, 95), lo95_one=np.nanpercentile(bt, 5), hi95_one=np.nanpercentile(bt, 95),
                                      lo95=np.nanpercentile(bt, 2.5), hi95=np.nanpercentile(bt, 97.5), boot=bt)
                rows.append(dict(kind=kind, fm=e, cohort=cohort, n=n, D=round(pt, 4), ci95=(round(d[(cohort, n)]["lo95"], 4), round(d[(cohort, n)]["hi95"], 4)),
                                 ci90=(round(d[(cohort, n)]["lo90"], 4), round(d[(cohort, n)]["hi90"], 4))))
        if kind == "D primary":
            v = verdict(d)
            inter = [d[("tcga", n)]["boot"] - d[("sr386", n)]["boot"] for n in BOOT_NS]
            lo, hi = zip(*[(np.nanpercentile(x, 2.5), np.nanpercentile(x, 97.5)) for x in inter])
            if (all(l > 0 for l in lo)) or (all(h < 0 for h in hi)):
                v += " (cohort interaction)"
            verdicts[e] = v
        if kind == "loo E_if3 - E_uni":
            res = {k: (x["D"], x["lo95"], x["hi95"]) for k, x in d.items()}
            verdicts[f"{e} loo pass rule"] = fb.verdict(res)
    print("\n" + pd.DataFrame(rows).to_string(index=False))
    print("\nVERDICTS", verdicts, flush=True)
    insens = sum(verdicts[e].startswith("partition insensitive") for e in NEW)
    passing = sum(verdicts[f"{e} loo pass rule"] == "pass" for e in NEW)
    print(f"new FMs partition insensitive: {insens} of 4; new FMs passing the original rule under loo: {passing} of 4 (descriptive)", flush=True)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "labels":
        labels(sys.argv[2])
    else:
        dict(valblocks=valblocks, check=check, shuffle=shuffle, run=run, report=report)[mode](sys.argv[2] if len(sys.argv) > 2 else None)
