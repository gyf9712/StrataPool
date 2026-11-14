#!/usr/bin/env python
"""SUPERVISED_MIL_PROTOCOL.md (review W3): ABMIL given the tissue-head block labels and interface flags that E_if3 uses, with
block-balanced tiles. Same draws, inner validation split, tile set and recipe as the method-benchmark ABMIL.

selftest            model forward, loss, backward on random data. Any node.
smoke               timing, memory, epochs, training-part AUC, bag sizes on 3 SR386 MSI draws per FM; no test AUC. GPU.
work [--shuffle]    claim-based worker over (FM, setting) units; --short exits when nothing is free. GPU.
shufsummary         shuffled-label dry run: site-centred test AUC per setting, pass band .45-.55, failures.
report              primary and secondary families (crossed bootstrap, max-T), absolute AUC, per task, run statistics.
Outputs hold summaries only; tile features, models and scores stay on HPC.
"""
import argparse
import copy
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import method_benchmark as mb  # noqa: E402

FMS = ("uni_v2", "gigapath")
ARM = "ABMIL_T"
K = 512                       # tiles per block per bag
NB = 4                        # tumour, stroma, immune, other; group 4 (fat, background) is dropped
OUT = os.path.join(mb.MB, "scores", "mil_t")
SHUF = os.path.join(mb.MB, "shuffle", "mil_t")
SEED = mb.SEED + 900
B = 2000
NS = mb.MIL_SIZES


class ABMILT(nn.Module):
    """mil_models.ABMIL with h = Dropout(ReLU(W x + E[g] + a u_a + b u_b)); E, u_a, u_b initialised N(0, 1)."""

    def __init__(self, d, hidden=256, dropout=.25):
        super().__init__()
        self.lin = nn.Linear(d, hidden)
        self.emb = nn.Embedding(NB, hidden)
        self.ua, self.ub = nn.Parameter(torch.randn(hidden)), nn.Parameter(torch.randn(hidden))
        self.drop = nn.Dropout(dropout)
        self.v, self.u, self.w = nn.Linear(hidden, hidden), nn.Linear(hidden, hidden), nn.Linear(hidden, 1)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x, g, a, b):
        h = self.drop(torch.relu(self.lin(x) + self.emb(g) + a[:, None] * self.ua + b[:, None] * self.ub))
        att = torch.softmax(self.w(torch.tanh(self.v(h)) * torch.sigmoid(self.u(h))).squeeze(1), 0)
        return self.out(att @ h).squeeze()

    @staticmethod
    def loss(s, y, ratio):
        return F.binary_cross_entropy_with_logits(s, y.float(), pos_weight=ratio)


class TBags:
    """Fixed tile set of method_benchmark.cache with block labels and interface flags; block-balanced draws."""

    def __init__(self, enc, cohort, dev):
        z = np.load(os.path.join(mb.TILES, f"{enc}_{cohort}_index.npz"), allow_pickle=True)
        self.names, off = [str(n) for n in z["names"]], z["off"]
        assert self.names == mb.names_of(cohort), (enc, cohort)
        g = z["g"].astype(np.int64)
        self.X = torch.from_numpy(np.load(os.path.join(mb.TILES, f"{enc}_{cohort}.npy"))).to(dev)
        assert len(self.X) == len(g) == off[-1], (enc, cohort)
        self.G = torch.from_numpy(np.clip(g, 0, NB - 1)).to(dev)
        self.A = torch.from_numpy(z["a"].astype(np.float32)).to(dev)
        self.B = torch.from_numpy(z["b"].astype(np.float32)).to(dev)
        self.dev, self.blocks, self.fixed, self.fallback = dev, [], [], 0
        for i, pid in enumerate(self.names):
            gi = g[off[i]:off[i + 1]]
            bl = [np.flatnonzero(gi == k) + off[i] for k in range(NB)]
            if sum(map(len, bl)) == 0:
                # Protocol: a patient without tissue tiles keeps all its tiles, uncapped; group 4 is then labelled "other" (clip above).
                self.fallback += 1
                self.blocks.append(None)
                self.fixed.append(torch.arange(off[i], off[i + 1], device=dev))
                continue
            self.blocks.append(bl)
            self.fixed.append(torch.from_numpy(self.draw(bl, np.random.default_rng(mb.md5int(pid)))).to(dev))
        sizes = np.array([len(f) for f in self.fixed])
        print(f"{enc} {cohort}: patients {len(self.names)}, fixed bag size median {int(np.median(sizes))} (min {sizes.min()}, max {sizes.max()}), "
              f"patients without tissue tiles {self.fallback}", flush=True)

    @staticmethod
    def draw(bl, rng):
        return np.sort(np.concatenate([rng.choice(x, min(K, len(x)), replace=False) for x in bl if len(x)]))

    def get(self, i, rng=None):
        idx = self.fixed[i] if rng is None or self.blocks[i] is None else torch.from_numpy(self.draw(self.blocks[i], rng)).to(self.dev)
        return self.X[idx].float(), self.G[idx], self.A[idx], self.B[idx]


def train_predict(bags_tr, ids, y, val, bags_te, te, seed, dev):
    """method_benchmark.train_predict, ABMIL branch: inner 80/20 split, Adam 2e-4, wd 1e-5, up to 200 epochs, patience 20 after
    epoch 50, validation loss, best checkpoint. Training visits draw a fresh block-balanced bag; validation and test use the fixed one."""
    from sklearn.metrics import roc_auc_score
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr, va = ids[~val], ids[val]
    ytr, yva = y[~val], y[val]
    ratio = torch.tensor(float((ytr == 0).sum() / max((ytr == 1).sum(), 1)), device=dev)
    model = ABMILT(bags_tr.X.shape[1]).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=2e-4, weight_decay=1e-5)
    max_ep, patience, stop_ep = 200, 20, 50
    yt = torch.as_tensor(ytr, dtype=torch.float32, device=dev)

    def evaluate(bags, which, yy=None):
        model.eval()
        s, losses = [], []
        with torch.no_grad():
            for j, i in enumerate(which):
                sc = model(*bags.get(i))
                s.append(float(sc))
                if yy is not None:
                    losses.append(float(model.loss(sc, torch.tensor(float(yy[j]), device=dev), ratio)))
        return np.array(s), (float(np.mean(losses)) if losses else None)

    best, best_state, best_ep, wait, ep = None, None, 0, 0, 0
    for ep in range(1, max_ep + 1):
        model.train()
        for j in rng.permutation(len(tr)):
            loss = model.loss(model(*bags_tr.get(tr[j], rng)), yt[j], ratio)
            if not torch.isfinite(loss):
                return None, dict(failed=1, epoch=ep)
            opt.zero_grad()
            loss.backward()
            opt.step()
        _, lv = evaluate(bags_tr, va, yva)
        if best is None or -lv > best:
            best, best_ep, wait = -lv, ep, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= patience and ep > stop_ep:
                break
    model.load_state_dict(best_state)
    s_te, _ = evaluate(bags_te, te)
    s_tr, _ = evaluate(bags_tr, tr)
    return s_te, dict(failed=0, best_epoch=best_ep, epochs=ep, train_auc=float(roc_auc_score(ytr, s_tr)), n_fit=len(tr), n_val=len(va))


# ---------- checks ----------

def selftest(_=None):
    torch.manual_seed(0)
    m = ABMILT(64)
    x, g = torch.randn(700, 64), torch.randint(0, NB, (700,))
    a, b = (torch.rand(700) < .1).float(), (torch.rand(700) < .1).float()
    s = m(x, g, a, b)
    assert s.dim() == 0 and torch.isfinite(s)
    m.loss(s, torch.tensor(1.), torch.tensor(3.)).backward()
    assert m.emb.weight.grad is not None and m.ua.grad is not None and m.lin.weight.grad is not None
    bl = [np.arange(0, 1000), np.arange(1000, 1100), np.array([], int), np.arange(1100, 1105)]
    d = TBags.draw(bl, np.random.default_rng(0))
    assert len(d) == K + 100 + 5 and len(set(d)) == len(d) and (d[:K] < 1000).all()
    import tempfile
    draws = [dict(fold=0, task="t", n=50, rep=r, te=np.arange(3)) for r in range(3)]
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "x.pkl")
        with open(p, "ab") as f:
            pickle.dump(dict(key=(0, "t", 50, 0), s=np.ones(3), failed=0), f)
            pickle.dump(dict(key=(0, "t", 50, 1), s=None, failed=1), f)
            pickle.dump(dict(key=(0, "t", 50, 2), s=None, failed=1), f)
            pickle.dump(dict(key=(0, "t", 50, 2), s=None, failed=1), f)
            f.write(b"\x80\x04garbage")
        done, fails = state(p, draws, repair=True)
        assert set(done) == {(0, "t", 50, 0), (0, "t", 50, 2)} and done[(0, "t", 50, 2)]["s"] is None and fails == {(0, "t", 50, 1): 1}
        with open(p, "ab") as f:
            pickle.dump(dict(key=(0, "t", 50, 1), s=np.zeros(3), failed=0), f)
        assert len(state(p, draws)[0]) == 3, "a record appended after the repaired tail must be visible"
    y = np.arange(20)
    assert (shuffled(y, "tcga", draws[0]) == shuffled(y, "tcga", draws[0])).all()
    print("supervised_mil self test passed", flush=True)


def smoke(_):
    dev = "cuda"
    labels = mb.setup("sr386")[1]
    plan = [d for d in mb.load_plan("sr386") if d["idx"] is not None and d["n"] == 100 and d["task"] == "MSI_or_dMMR"][:3]
    rows = []
    for e in FMS:
        bags = TBags(e, "sr386", dev)
        for d in plan:
            torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            y = labels[d["task"]].values[d["idx"]].astype(int)
            _, info = train_predict(bags, d["idx"], y, d["val"], bags, d["te"], 1, dev)
            rows.append(dict(fm=e, seconds=round(time.time() - t0, 1), gpu_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2), **info))
            print(rows[-1], flush=True)
        del bags
        torch.cuda.empty_cache()
    print("\nsmoke summary (training-part AUC only)\n" + pd.DataFrame(rows).groupby("fm")[["seconds", "gpu_gb", "best_epoch", "epochs", "train_auc"]].mean().round(2).to_string(), flush=True)


# ---------- worker ----------

def units(shuffle):
    return [(mb.fb.ANCHOR, s) for s in ("tcga", "sr386")] if shuffle else [(e, s) for e in FMS for s in mb.SETTINGS]


def out_path(unit, shuffle):
    e, s = unit
    return os.path.join(SHUF if shuffle else OUT, f"{s}__{e}__{ARM}.pkl")


def records(p, repair=False):
    """Appended records up to the last complete one. With repair (only under the unit lock) a damaged tail is truncated."""
    recs, good = [], 0
    if os.path.exists(p):
        with open(p, "rb") as f:
            while True:
                try:
                    recs.append(pickle.load(f))
                    good = f.tell()
                except Exception:
                    break
        if repair and good < os.path.getsize(p):
            print(f"{os.path.basename(p)}: truncating damaged tail ({os.path.getsize(p) - good} bytes)", flush=True)
            with open(p, "r+b") as f:
                f.truncate(good)
    return recs


def valid(r, n_te):
    return not r.get("failed") and r.get("s") is not None and len(r["s"]) == n_te and np.isfinite(r["s"]).all()


def state(p, draws, repair=False):
    """{key: record} of finished draws: a valid score vector, or two failed attempts (then scored None, counted as .5).
    Also the number of failed attempts per unfinished key."""
    n_te = {(d["fold"], d["task"], d["n"], d["rep"]): len(d["te"]) for d in draws}
    done, fails = {}, {}
    for r in records(p, repair):
        k = r["key"]
        if k in n_te and valid(r, n_te[k]):
            done[k] = r
        elif k in n_te:
            fails[k] = fails.get(k, 0) + 1
    for k, c in fails.items():
        if k not in done and c >= 2:
            done[k] = dict(key=k, s=None, failed=1)
    return done, {k: c for k, c in fails.items() if k not in done}


def shuffled(y, setting, d):
    """Training-label permutation fixed by setting and draw key, so it does not depend on interruptions."""
    return np.random.default_rng(SEED + mb.md5int(f"shuffle|{setting}|{d['fold']}|{d['task']}|{d['n']}|{d['rep']}")).permutation(y)


def work(a):
    dev = "cuda"
    start = time.time()
    tag = os.environ.get("LSB_JOBID", "local") + "_" + os.environ.get("LSB_JOBINDEX", "0")
    print("GPU", torch.cuda.get_device_name(0), "tag", tag, flush=True)
    U = units(a.shuffle)
    order = np.random.default_rng(mb.md5int(tag)).permutation(len(U))
    cache_b, labels = {}, {c: mb.setup(c)[1] for c in ("tcga", "sr386")}
    os.makedirs(mb.LOCKS, exist_ok=True)

    def out_of_time():
        return (time.time() - start) / 60 > a.max_minutes

    while True:
        took, left = False, 0
        for unit in [U[i] for i in order]:
            if out_of_time():
                print("time limit, stopping cleanly", flush=True)
                sys.exit(3)
            e, setting = unit
            p = out_path(unit, a.shuffle)
            draws = mb.draws_of(setting, a.shuffle)
            if len(state(p, draws)[0]) == len(draws):
                continue
            left += 1
            lock = os.path.join(mb.LOCKS, ("shuf__" if a.shuffle else "") + os.path.basename(p) + ".lock")
            os.makedirs(os.path.dirname(p), exist_ok=True)
            if not mb.fx.claim(lock):
                continue
            took = True
            try:
                done, fails = state(p, draws, repair=True)  # re-read under the lock
                rest = [d for d in draws if (d["fold"], d["task"], d["n"], d["rep"]) not in done]
                if not rest:
                    continue
                src, dst = ("tcga", setting.split("_to_")[1]) if "_to_" in setting else (setting, setting)
                for c in {src, dst}:
                    if (e, c) not in cache_b:
                        cache_b = {k: v for k, v in cache_b.items() if k[0] == e}
                        torch.cuda.empty_cache()
                        cache_b[(e, c)] = TBags(e, c, dev)
                for d in rest:
                    if out_of_time():
                        print("time limit, stopping cleanly", flush=True)
                        sys.exit(3)
                    key = (d["fold"], d["task"], d["n"], d["rep"])
                    y = labels[src][d["task"]].values[d["idx"]].astype(int)
                    if a.shuffle:
                        y = shuffled(y, setting, d)
                    t0 = time.time()
                    # Same seed formula as the benchmark ABMIL; a retry after a failed attempt adds the attempt number.
                    seed = mb.SEED + mb.md5int(f"{d['fold']}|{d['task']}|{d['n']}|{d['rep']}") + fails.get(key, 0)
                    s, info = train_predict(cache_b[(e, src)], d["idx"], y, d["val"], cache_b[(e, dst)], d["te"], seed % 2 ** 31, dev)
                    with open(p, "ab") as f:
                        pickle.dump(dict(key=key, s=s, seconds=round(time.time() - t0, 1), attempt=fails.get(key, 0), **info), f)
                    os.utime(lock)
                print(unit, "pass finished", flush=True)
            finally:
                mb.fx.release(lock)
        if left == 0:
            print("all units complete", flush=True)
            sys.exit(0)
        if not took:
            if a.short:
                print("nothing free", flush=True)
                sys.exit(0)
            if out_of_time():
                sys.exit(3)
            time.sleep(120)


def shufsummary(_):
    """Pass: site-centred test AUC within .45-.55 in each setting and no failed draw."""
    ok = True
    for unit in units(True):
        e, setting = unit
        draws = mb.draws_of(setting, True)
        recs, _ = state(out_path(unit, True), draws)
        failed = sum(1 for r in recs.values() if r.get("failed"))
        sc = {(ARM, d["fold"], d["task"], d["n"], d["rep"]): (recs[k]["s"] if (k := (d["fold"], d["task"], d["n"], d["rep"])) in recs else None) for d in draws}
        c = setting
        names = mb.names_of(c)
        Y, sites = mb.fb.tasks(pd.Index(names, name="patient_id")), mb.sites_of(c, names)
        te_of = {(d["fold"], d["task"]): d["te"] for d in draws}
        auc = [mb.bs.site_centred_auc(Y[t].values[te_of[(f, t)]], s, sites[te_of[(f, t)]]) for (_, f, t, n, r), s in sc.items() if s is not None]
        m = float(np.mean(auc)) if auc else np.nan
        good = len(recs) == len(draws) and failed == 0 and .45 <= m <= .55
        ok &= good
        print(f"{unit}: records {len(recs)} of {len(draws)}, failed {failed}, median best epoch {np.median([r['best_epoch'] for r in recs.values() if not r.get('failed')])}, "
              f"mean site-centred test AUC with shuffled labels {m:.4f} -> {'PASS' if good else 'FAIL'}", flush=True)
    print("SHUFFLE CHECK", "PASS" if ok else "FAIL", flush=True)
    if not ok:
        sys.exit(1)


# ---------- report ----------

def t_scores(setting):
    """Every expected draw must be finished: a valid score vector, or two failed attempts (None, counted as .5 and reported)."""
    out, draws = {}, mb.draws_of(setting, False)
    for e in FMS:
        done, _ = state(out_path((e, setting), False), draws)
        assert len(done) == len(draws), f"{setting} {e}: {len(draws) - len(done)} ABMIL_T draws unfinished"
        print(f"{setting} {e}: draws {len(draws)}, scored None after two failed attempts {sum(r['s'] is None for r in done.values())}", flush=True)
        out.update({(f"{e}|{ARM}", *k): r["s"] for k, r in done.items()})
    return out


def pairs2(name, a, b):
    out = {f"{e}:{name}": (f"{e}|{a}", f"{e}|{b}") for e in FMS}
    out[f"mean2:{name}"] = [(f"{e}|{a}", f"{e}|{b}") for e in FMS]
    return out


def verdict(iv, pt, keys):
    lo, hi = zip(*[iv[k] for k in keys])
    p = [pt[k] for k in keys]
    if all(l > 0 for l in lo) and all(x >= .01 for x in p):
        return "E_if3 better"
    if all(l > -.01 for l in lo):
        return "not worse"
    if all(h < 0 for h in hi) and all(x <= -.01 for x in p):
        return "ABMIL_T better"
    return "uncertain"


def report(_):
    import review_r1 as r1
    import review_r2 as r2
    pd.set_option("display.width", 250, "display.max_columns", 60, "display.max_rows", 2000)
    arms = [f"{e}|{a}" for e in FMS for a in ("E_uni_cap", "E_comp_cap", "E_if3_cap", "ABMIL", ARM)]
    est, reps = {}, {}
    for j, s in enumerate(mb.SETTINGS):
        sc = r2.scores_of(s, mil=True)
        sc.update(t_scores(s))
        cr = r1.crossed(s, sc, arms, NS)
        est[s], reps[s] = cr.estimate(), cr.replicates(B, SEED + j)
        print(f"\n===== {s}: task-balanced AUC (site-centred on TCGA), columns n\n" + pd.Series(est[s]).unstack(1).round(4).to_string(), flush=True)
        te_of, _, _ = r1.context(s)
        tasks = sorted({t for (_, t) in te_of})
        rows = {}
        for t in tasks:
            et = r1.crossed(s, sc, arms, NS, tasks=[t]).estimate()
            for e in FMS:
                for n in NS:
                    rows[(e, t, n)] = et[(f"{e}|E_if3_cap", n)] - et[(f"{e}|{ARM}", n)]
        print(f"\n{s}: per task E_if3_cap - ABMIL_T (point estimates)\n" + pd.Series(rows).unstack([0, 2]).round(4).to_string(), flush=True)

    def fam(pairs, settings):
        pt, bt = {}, [dict() for _ in range(B)]
        for s in settings:
            pt.update({(c, s, n): v for (c, n), v in r1.contrast(est[s], pairs, NS).items()})
            for b in range(B):
                bt[b].update({(c, s, n): v for (c, n), v in r1.contrast(reps[s][b], pairs, NS).items()})
        return pt, bt

    within = ("tcga", "sr386")
    pt, bt = fam(pairs2("if3cap-ABMIL_T", "E_if3_cap", ARM), within)
    iv = r1.boot_table(pt, bt, "PRIMARY: E_if3_cap - ABMIL_T", "UNI2-h, Prov-GigaPath, their mean x TCGA, SR386 x n = 50, 100")
    for lab in [f"{e}:if3cap-ABMIL_T" for e in FMS] + ["mean2:if3cap-ABMIL_T"]:
        print("PRIMARY verdict", lab, "->", verdict(iv, pt, [(lab, s, n) for s in within for n in NS]), flush=True)
    r1.boot_table(*fam(pairs2("ABMIL_T-ABMIL", ARM, "ABMIL"), within), "SECONDARY a: ABMIL_T - ABMIL", "own family")
    r1.boot_table(*fam(pairs2("compcap-ABMIL_T", "E_comp_cap", ARM), within), "SECONDARY b: E_comp_cap - ABMIL_T", "own family")
    p3 = {**pairs2("if3cap-ABMIL_T", "E_if3_cap", ARM), **pairs2("ABMIL_T-ABMIL", ARM, "ABMIL")}
    r1.boot_table(*fam(p3, ("tcga_to_sr386",)), "SECONDARY c: TCGA -> SR386", "own family")
    stats = []
    for s in mb.SETTINGS:
        for e in FMS:
            r = pd.DataFrame(records(out_path((e, s), False)))
            ok = r[r.failed == 0]
            stats.append(dict(setting=s, fm=e, records=len(r), failed_attempts=int(r.failed.sum()), n_fit=sorted(ok.n_fit.unique().tolist()),
                              best_epoch_median=ok.best_epoch.median(), epochs_median=ok.epochs.median(), train_auc_median=round(ok.train_auc.median(), 3),
                              seconds_median=r.seconds.median()))
    print("\nABMIL_T runs\n" + pd.DataFrame(stats).to_string(index=False), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode")
    ap.add_argument("--shuffle", action="store_true")
    ap.add_argument("--short", action="store_true")
    ap.add_argument("--max-minutes", type=float, default=22)
    a = ap.parse_args()
    dict(selftest=selftest, smoke=smoke, work=work, shufsummary=shufsummary, report=report)[a.mode](a)


if __name__ == "__main__":
    main()
