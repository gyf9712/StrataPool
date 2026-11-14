#!/usr/bin/env python
"""Tile choice inside compartments, TCGA Aperio, UNI2-h. Protocol: TILE_SELECTION_PROTOCOL.md, fixed before any arm ran.

Each outer fold's training sites split into source (all labels, trains the tile scorers) and support (the n target labels).
cache streams the public tile features once and stores, per patient and block, the mean of the top tiles under every source
scorer, the head-confidence and random subsets, and capped tile sets for tile_gpu.py (T_tau, ABMIL).
run fits the CPU arms with the evidence ridge on the support draws that plan() yields, which tile_gpu.py shares.
Outputs hold task-level summaries only; tile data stays under data/features.
"""
import io
import os
import sys
import tarfile

import h5py
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cell_site_check as cs
import cell_vs_embedding as cv
import compartment_features as cf
import compartment_vs_embedding as ce
import idea_pilot as ip

ROOT, SEED, OUT = ip.ROOT, ip.SEED, cv.OUT
UNI = os.path.join(ROOT, "data/features/uni2h")
CACHE = os.path.join(UNI, "tile_selection")
SIZES = (20, 50, 100)
REPS = cv.REPS
QS = (25, 10)
CONF = 0.5
CAP_BLOCK, CAP_MIL = 2048, 4096
SHUFFLED = 5
CPU_ARMS = ("E_uni", "E_if", "L_conf", "P_q25", "P_q10", "P_wrong", "R_q25")
PAIRS = (("P_q25", "E_if"), ("P_q25", "R_q25"), ("P_q25", "P_wrong"), ("P_q10", "P_q25"), ("R_q25", "E_if"), ("L_conf", "E_if"),
         ("T_tau", "E_if"), ("ABMIL", "E_if"), ("E_if", "E_uni"))


def setup():
    meta, E, _, _, _, keys = cv.load()
    C, _, _ = ce.load_compartments(keys)
    aperio = ~meta.site.isin(["AA", "AG"]).values
    m = meta[aperio]
    folds = ip.make_folds(m, 4, ())
    Y, fam, only = ip.build_tasks(m, folds)
    role = {}
    for f in np.unique(folds):
        r = np.full(len(m), -1)
        r[folds != f] = ip.make_folds(m[folds != f], 2, ())
        role[int(f)] = r
    return m, folds, Y, fam, only, keys[aperio], {k: v[aperio] for k, v in C.items()}, E[aperio], role


def direction(C, src, ok, y):
    """One unit-free direction per compartment block. Centring and the block scale do not change a tile ranking."""
    return np.stack([ip.evidence_fit(ce.block(C["comp"][:, j], src)[ok], y)[0] for j in range(len(cf.BLOCKS))])


def scorers(f, Y, fam, only, folds, role, C):
    src, test = role[f] == 0, folds == f
    rng = np.random.default_rng(SEED + 10 + f)
    cols, W = [], []
    for t in ip.tasks_in(Y, only, f):
        lab = Y[t].values
        te, ok = test & ~np.isnan(lab), src & ~np.isnan(lab)
        if min((lab[te] == 1).sum(), (lab[te] == 0).sum()) < 8 or min((lab[ok] == 1).sum(), (lab[ok] == 0).sum()) < 10:
            continue
        cols.append(t)
        W.append(direction(C, src, ok, lab[ok] * 2 - 1))
    real = list(cols)
    for t in real[:SHUFFLED]:
        ok = src & ~np.isnan(Y[t].values)
        cols.append(t + "#shuf")
        W.append(direction(C, src, ok, rng.permutation(Y[t].values[ok]) * 2 - 1))
    fams = {t: ip.report_family(fam[t]) for t in real}
    wrong = [str(rng.choice([u for u in real if fams[u] != fams[t]])) for t in real]
    return cols, np.stack(W), wrong


def probs(x, head):
    z = ((x - head["mean"]) / head["scale"]) @ head["coef"].T + head["intercept"]
    z -= z.max(1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(1, keepdims=True)


def top_mean(xb, s, k):
    return xb[np.argpartition(-s, k - 1)[:k]].mean(0)


def cache():
    m, folds, Y, fam, only, keys, C, E, role = setup()
    for f, r in role.items():
        groups = {g: set(m.site.values[r == g]) for g in (0, 1, -1)}
        print(f"fold {f}: source {int((r == 0).sum())} patients, support {int((r == 1).sum())}, test {int((r == -1).sum())}; "
              f"shared sites {len(groups[0] & groups[1]) + len(groups[0] & groups[-1]) + len(groups[1] & groups[-1])}", flush=True)
    plan_cols = {f: scorers(f, Y, fam, only, folds, role, C) for f in role}
    for f, (cols, _, _) in plan_cols.items():
        print(f"fold {f}: tasks with a source scorer {sum('#' not in c for c in cols)}, shuffled scorers {sum('#' in c for c in cols)}", flush=True)
    head = dict(np.load(os.path.join(ROOT, "results/tissue/head.npz"), allow_pickle=True))
    classes = [str(c) for c in head["classes"]]
    members = [[classes.index(c) for c in v] for v in cf.BLOCKS.values()]
    pos = {k: i for i, k in enumerate(keys)}
    n, nb, d = len(keys), len(cf.BLOCKS), C["comp"].shape[2]
    P = {(f, q): np.full((n, len(plan_cols[f][0]), nb, d), np.nan, np.float16) for f in role for q in QS}
    L = np.full((n, nb, d), np.nan, np.float32)
    R = np.full((n, REPS, nb, d), np.nan, np.float16)
    kept = np.zeros((n, nb, 3), np.int32)
    ncache = np.zeros(n, np.int64)
    rng = np.random.default_rng(SEED + 7)
    os.makedirs(os.path.join(CACHE, "tiles"), exist_ok=True)
    seen = set()
    for project in ("TCGA-READ", "TCGA-COAD"):
        with tarfile.open(os.path.join(UNI, "TCGA", f"{project}.tar.gz"), "r:gz") as tar:
            for mem in tar:
                key = os.path.basename(mem.name)[:-3].upper()
                if not mem.name.endswith(".h5") or key not in pos or key in seen:
                    continue
                i = pos[key]
                with h5py.File(io.BytesIO(tar.extractfile(mem).read()), "r") as h:
                    x = np.squeeze(h["features"][:]).astype(np.float32)
                p = probs(x, head)
                code = p.argmax(1)
                assert (code == cf.classify(x, head)).all(), key
                keep_x, keep_b = [], []
                for j, cls in enumerate(members):
                    ib = np.where(np.isin(code, cls))[0]
                    if len(ib) < cf.MIN_TILES:
                        continue
                    xb = x[ib]
                    k = {q: max(int(np.ceil(q / 100 * len(ib))), cf.MIN_TILES) for q in QS}
                    for f, (cols, W, _) in plan_cols.items():
                        S = xb @ W[:, j].T
                        for q in QS:
                            for c in range(len(cols)):
                                P[(f, q)][i, c, j] = top_mean(xb, S[:, c], k[q])
                    kc = max(int(np.ceil(CONF * len(ib))), cf.MIN_TILES)
                    L[i, j] = top_mean(xb, p[ib][:, cls].sum(1), kc)
                    for r in range(REPS):
                        R[i, r, j] = xb[rng.choice(len(ib), k[25], replace=False)].mean(0)
                    kept[i, j] = (k[25], k[25], kc)
                    s = rng.choice(len(ib), min(len(ib), CAP_BLOCK), replace=False)
                    keep_x.append(xb[s])
                    keep_b.append(np.full(len(s), j, np.int8))
                mil = rng.choice(len(x), min(len(x), CAP_MIL), replace=False)
                xs = np.concatenate(keep_x) if keep_x else np.zeros((0, d), np.float32)
                ncache[i] = len(xs)
                np.savez(os.path.join(CACHE, "tiles", f"{key}.npz"), x=xs.astype(np.float16), b=np.concatenate(keep_b) if keep_b else np.zeros(0, np.int8), mil=x[mil].astype(np.float16))
                seen.add(key)
                if len(seen) % 50 == 0:
                    print("slides", len(seen), flush=True)
    missing = [k for k in keys if k not in seen]
    assert not missing, missing[:5]
    present = kept[..., 0] > 0
    print("check 2: blocks present", int(present.sum()), "of", present.size, "; P_q25 and R_q25 tile counts equal", bool((kept[..., 0] == kept[..., 1]).all()),
          "; blocks with tiles but no P_q25 mean", int((present & np.isnan(P[(0, 25)][:, 0, :, 0])).sum()), flush=True)
    out = dict(keys=np.array(keys), L=L, R=R, kept=kept, ncache=ncache)
    for f, (cols, _, wrong) in plan_cols.items():
        out[f"cols_f{f}"], out[f"wrong_f{f}"] = np.array(cols), np.array(wrong)
        for q in QS:
            out[f"P{q}_f{f}"] = P[(f, q)]
    np.savez(os.path.join(CACHE, "selected.npz"), **out)
    print("saved", len(seen), "patients; cached tiles per patient", pd.Series(ncache).describe().round(0).to_dict(), flush=True)


def load_cache(keys):
    z = np.load(os.path.join(CACHE, "selected.npz"), allow_pickle=True)
    assert (z["keys"] == np.array(keys)).all()
    return z


def plan(Y, folds, role, z):
    """(fold, task, n, rep, support indices) in a fixed order. tile_gpu.py consumes the same sequence."""
    draws = np.random.default_rng(SEED)
    for f in np.unique(folds):
        f = int(f)
        for t in [c for c in z[f"cols_f{f}"] if "#" not in c]:
            lab = Y[t].values
            pool = np.where((role[f] == 1) & ~np.isnan(lab))[0]
            for n in SIZES:
                if len(pool) < n:
                    continue
                for rep in range(REPS):
                    yield f, str(t), n, rep, draws.choice(pool, n, replace=False)


def with_iface(comp, C, train):
    return np.c_[ce.blocks(comp, train), ce.blocks(C["iface"], train)]


def score(lab, s, sites):
    return dict(auc=roc_auc_score(lab, s), within=roc_auc_score(lab, cs.centred(s, sites)))


def run(Y, fam, folds, role, C, E, sites, z, keep=None, shuffle=None, sizes=SIZES, reps=REPS):
    """CPU arms. shuffle: an rng that permutes the support labels (check 3). sizes and reps thin the plan without changing its draws."""
    rows, cur, feats = [], None, {}
    for f, t, n, rep, idx in plan(Y, folds, role, z):
        if n not in sizes or rep >= reps:
            continue
        train, test = folds != f, folds == f
        if cur != f:
            cols = list(z[f"cols_f{f}"])
            wrong = dict(zip([c for c in cols if "#" not in c], z[f"wrong_f{f}"]))
            Pf = {q: z[f"P{q}_f{f}"] for q in QS}
            feats = dict(E_uni=cv.scale_block(E, train), E_if=with_iface(C["comp"], C, train), L_conf=with_iface(z["L"], C, train))
            Rf, Pt = {}, {}
            cur = f
        if t not in Pt:
            Pt = {t: dict(P_q25=with_iface(Pf[25][:, cols.index(t)].astype(np.float32), C, train), P_q10=with_iface(Pf[10][:, cols.index(t)].astype(np.float32), C, train),
                          P_wrong=with_iface(Pf[25][:, cols.index(wrong[t])].astype(np.float32), C, train))}
        lab = Y[t].values
        te = test & ~np.isnan(lab)
        b = dict(fold=f, family=ip.report_family(fam[t]), task=t, n=n, rep=rep)
        y = lab[idx]
        if shuffle is not None:
            y = shuffle.permutation(y)
        if len(np.unique(y)) < 2:
            rows += [dict(b, arm=a, auc=0.5, within=0.5, failed=1) for a in CPU_ARMS]
            continue
        if rep not in Rf:
            Rf[rep] = with_iface(z["R"][:, rep].astype(np.float32), C, train)
        Z = dict(feats, **Pt[t], R_q25=Rf[rep])
        for a in CPU_ARMS:
            s = Z[a][te] @ ip.evidence_fit(Z[a][idx], y * 2 - 1)[0]
            rows.append(dict(b, arm=a, failed=0, **score(lab[te], s, sites[te])))
            if keep is not None and a in ("E_if", "P_q25", "P_wrong", "R_q25"):
                keep.setdefault((f, t, n, a), dict(te=np.where(te)[0], lab=lab[te], s=[]))["s"].append(s)
        if rep == 0 and n == SIZES[0]:
            print("fold", f, "task", t, "rows", len(rows), flush=True)
    return pd.DataFrame(rows)


def checks(Y, fam, folds, role, C, E, sites, z):
    """Pre-run checks 1, 3 and 4. Prints no single arm's task-level result."""
    for f, r in role.items():
        g = {k: set(sites[r == k]) for k in (0, 1, -1)}
        print(f"check 1, fold {f}: site overlap source/support {len(g[0] & g[1])}, source/test {len(g[0] & g[-1])}, support/test {len(g[1] & g[-1])}")
    r = run(Y, fam, folds, role, C, E, sites, z, shuffle=np.random.default_rng(SEED + 2), sizes=(50, 100), reps=3)
    ok = r[(r.failed == 0) & r.n.isin([50, 100])]
    print("check 3, shuffled support labels, within-site AUC", ok.groupby(["n", "arm"]).within.mean().unstack().round(4).to_string())
    diffs = []
    for f in role:
        cols = list(z[f"cols_f{f}"])
        train, test = folds != f, folds == f
        for c in [c for c in cols if c.endswith("#shuf")]:
            t = c.split("#")[0]
            lab = Y[t].values
            te = test & ~np.isnan(lab)
            pool = np.where((role[f] == 1) & ~np.isnan(lab))[0]
            rng = np.random.default_rng(SEED + 20 + f)
            for rep in range(5):
                idx = rng.choice(pool, min(50, len(pool)), replace=False)
                y = lab[idx] * 2 - 1
                if len(np.unique(y)) < 2:
                    continue
                a = with_iface(z["P25_f%d" % f][:, cols.index(c)].astype(np.float32), C, train)
                b = with_iface(z["R"][:, rep].astype(np.float32), C, train)
                sa, sb = (Z[te] @ ip.evidence_fit(Z[idx], y)[0] for Z in (a, b))
                diffs.append(roc_auc_score(lab[te], cs.centred(sa, sites[te])) - roc_auc_score(lab[te], cs.centred(sb, sites[te])))
    print(f"check 4, source-shuffled scorer minus random subset, within-site AUC at n=50: mean {np.mean(diffs):+.4f} over {len(diffs)} draws, sd {np.std(diffs):.4f}", flush=True)


def wauc(y, s, w):
    o = np.argsort(s)
    y, w = y[o], w[o]
    pos, neg = w * (y == 1), w * (y == 0)
    d = pos.sum() * neg.sum()
    return (pos * np.cumsum(neg)).sum() / d if d > 0 else np.nan


def patient_bootstrap(keep, sites, fam, pairs, B=500):
    """Test patients resampled over the cohort; scores are centred within site before weighting."""
    boot = np.random.default_rng(SEED + 3)
    items = [(k, v, [cs.centred(s, sites[v["te"]]) for s in v["s"]]) for k, v in keep.items() if k[2] in (50, 100)]
    out = {(a, b, n): [] for a, b in pairs for n in (50, 100)}
    for _ in range(B):
        w = boot.multinomial(len(sites), np.ones(len(sites)) / len(sites)).astype(float)
        vals = {(n, a, ip.report_family(fam[t]), t, f): np.nanmean([wauc(v["lab"], s, w[v["te"]]) for s in S]) for (f, t, n, a), v, S in items}
        r = pd.Series(vals)
        r.index.names = ["n", "arm", "family", "task", "fold"]
        wide = r.groupby(["n", "arm", "family", "task"]).mean().groupby(["n", "arm", "family"]).mean().unstack("arm")
        for a, b in pairs:
            d = (wide[a] - wide[b]).groupby("n").mean()
            for n in (50, 100):
                out[(a, b, n)].append(d.get(n, np.nan))
    return {k: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))) for k, v in out.items()}


def fam_diff(wide, a, b, boot):
    res = {}
    for n, g in wide.groupby(level="n"):
        d = (g[a] - g[b]).dropna().values
        bs = [boot.choice(d, len(d)).mean() for _ in range(2000)]
        res[n] = (d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), len(d))
    return res


def verdict(wide, boot):
    main, vs_r, vs_w = (fam_diff(wide, "P_q25", b, boot) for b in ("E_if", "R_q25", "P_wrong"))
    ns = (50, 100)
    if any(n not in main for n in ns):
        return "无法判定：缺少 n=50 或 n=100"
    up = all(main[n][0] >= .01 and main[n][1] > 0 for n in ns)
    if up and all(vs_r[n][0] >= .01 and vs_w[n][0] >= .01 for n in ns):
        return "复现：公开标签选 tile 有用，且胜过随机子集和错误任务"
    if all(main[n][0] >= .01 for n in ns):
        return "增益来自少取 tile 或非任务特异的选择，不能算公开标签的贡献" if up else "分不开"
    if all(main[n][0] <= -.01 and main[n][2] < 0 for n in ns):
        return "有害"
    if all(main[n][0] < .01 for n in ns):
        return "未复现：区室内选 tile 不比等权平均好"
    return "分不开"


def summarise(r, keep, sites, fam):
    boot = np.random.default_rng(SEED)
    gpu = os.path.join(OUT, "tile_selection_gpu.tsv.gz")
    if os.path.exists(gpu):
        r = pd.concat([r, pd.read_csv(gpu, sep="\t")])
    print("tasks per n", r[r.arm == "E_if"].groupby("n").task.nunique().to_dict())
    print("tasks without n=100", sorted(set(r.task) - set(r[r.n == 100].task)))
    for kind in ("within", "auc"):
        wide = ce.family_means(r, kind)
        print(f"\n===== {kind}: family-balanced\n" + wide.groupby(level="n").mean().round(4).to_string())
        print("paired differences, family bootstrap")
        for a, b in PAIRS:
            if a in wide and b in wide:
                for n, (mu, lo, hi, k) in fam_diff(wide, a, b, boot).items():
                    print(f"  {a:7s} - {b:7s} n={n:3d}: {mu:+.4f} [{lo:+.4f}, {hi:+.4f}] over {k} families")
        print(f"\nby family at n=100, {kind}\n" + wide.xs(100, level="n").round(3).to_string())
        if kind == "within":
            print("\nVERDICT", verdict(wide, boot))
            t = r.groupby(["n", "arm", "family", "task", "fold"]).within.mean().groupby(["n", "arm", "family", "task"]).mean().unstack("arm")
            print("\ntask level: P_q25 - E_if\n" + (t["P_q25"] - t["E_if"]).unstack("n").round(3).to_string())
            for n, g in (wide["P_q25"] - wide["E_if"]).groupby(level="n"):
                if n in (50, 100):
                    for fam_out in g.index.get_level_values("family"):
                        v = g.drop(fam_out, level="family").values
                        bs = [boot.choice(v, len(v)).mean() for _ in range(2000)]
                        print(f"  leave out {fam_out:11s} n={n}: {v.mean():+.4f} [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]")
    pb = patient_bootstrap(keep, sites, fam, (("P_q25", "E_if"), ("P_q25", "R_q25"), ("P_q25", "P_wrong")))
    print("\npatient bootstrap, within-site", {f"{a}-{b} n={n}": (round(lo, 4), round(hi, 4)) for (a, b, n), (lo, hi) in pb.items()})
    ff = r.groupby(["n", "arm", "family", "task", "fold"]).within.mean().groupby(["n", "arm", "family", "fold"]).mean().unstack("arm")
    print("\nfold level: P_q25 - E_if\n" + (ff["P_q25"] - ff["E_if"]).groupby(["n", "fold"]).mean().round(4).unstack("fold").to_string())
    print("\nfailed draws by n", r[r.arm == "E_if"].groupby("n").failed.mean().round(3).to_dict())


def main():
    pd.set_option("display.width", 220, "display.max_rows", 400, "display.max_columns", 40)
    mode = sys.argv[1] if len(sys.argv) > 1 else "run"
    if mode == "cache":
        return cache()
    m, folds, Y, fam, only, keys, C, E, role = setup()
    z = load_cache(keys)
    z = {k: z[k] for k in z.files}
    if mode == "qc":
        return checks(Y, fam, folds, role, C, E, m.site.values, z)
    keep = {}
    r = run(Y, fam, folds, role, C, E, m.site.values, z, keep)
    r.to_csv(os.path.join(OUT, "tile_selection_cpu.tsv.gz"), sep="\t", index=False)
    summarise(r, keep, m.site.values, fam)


if __name__ == "__main__":
    main()
