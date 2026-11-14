#!/usr/bin/env python
"""K-means partitions of UNI2-h tiles without any tissue label. Protocol: PARTITION_PRIOR_PROTOCOL.md, fixed before any arm ran.

Fits centres on tiles of training patients, then streams every slide once and stores per-patient cluster means.
Writes data/features/uni2h/partition/{tcga,sr386}.npz, one array per fit and qc lines with no task labels. No task result is computed here.
"""
import io
import os
import sys
import tarfile

import h5py
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import adjusted_rand_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compartment_features as cf
import external_compartments as ec
import external_extract as ee
import external_validation as ev
import idea_pilot as ip
import tile_selection as ts

SEED, UNI = ip.SEED, ts.UNI
OUTDIR = os.path.join(UNI, "partition")
KS, SEEDS, PER_PATIENT, ITERS = (4, 8, 16), (0, 1, 2), 256, 50
REFIT_K = 8
DEV = torch.device("cuda")
CHUNK = 65536


def kmeans(x, k, seed):
    """Lloyd on the GPU with k-means++ starts. x is float32 on the device."""
    g = torch.Generator(device=DEV).manual_seed(SEED + 100 * seed + k)
    c = x[torch.randint(len(x), (1,), generator=g, device=DEV)]
    d = torch.cdist(x, c).squeeze(1) ** 2
    for _ in range(k - 1):
        c = torch.cat([c, x[torch.multinomial(d / d.sum(), 1, generator=g)]])
        d = torch.minimum(d, torch.cdist(x, c[-1:]).squeeze(1) ** 2)
    for _ in range(ITERS):
        a = assign(x, c)
        n = torch.bincount(a, minlength=k).float()
        s = torch.zeros_like(c).index_add_(0, a, x)
        c = torch.where(n[:, None] > 0, s / n.clamp_min(1)[:, None], c)
    return c


def assign(x, c):
    return torch.cat([torch.cdist(x[i:i + CHUNK], c).argmin(1) for i in range(0, len(x), CHUNK)])


def means(x, a, k):
    n = torch.bincount(a, minlength=k).float()
    m = torch.zeros((k, x.shape[1]), device=DEV).index_add_(0, a, x) / n.clamp_min(1)[:, None]
    m[n < cf.MIN_TILES] = float("nan")
    return m.cpu().numpy(), n.cpu().numpy()


def fit_all(tiles, plan):
    """plan: {tag: boolean patient mask}. Returns {(tag, K, seed): centres}."""
    centres = {}
    for tag, mask in plan.items():
        x = torch.from_numpy(tiles[mask].reshape(-1, tiles.shape[-1])).float().to(DEV)
        for k in (KS if not tag.startswith("sr") else (REFIT_K,)):
            for s in SEEDS:
                centres[(tag, k, s)] = kmeans(x, k, s)
        print("fitted", tag, "patients", int(mask.sum()), "tiles", len(x), flush=True)
    return centres


class Store:
    def __init__(self, centres, n, d):
        self.c = centres
        self.m = {key: np.full((n, key[1], d), np.nan, np.float32) for key in centres}
        self.n = {key: np.zeros((n, key[1]), np.int32) for key in centres}
        self.null = {key: np.full((n, key[1], d), np.nan, np.float32) for key in centres if key[2] == 0}

    def add(self, i, x, rng):
        t = torch.from_numpy(x).to(DEV)
        for key, c in self.c.items():
            a = assign(t, c)
            self.m[key][i], self.n[key][i] = means(t, a, key[1])
            if key in self.null:
                self.null[key][i] = means(t, a[torch.from_numpy(rng.permutation(len(x))).to(DEV)], key[1])[0]

    def save(self, name, keys, extra):
        out = dict(keys=np.array(keys), **extra)
        for (tag, k, s), v in self.m.items():
            out[f"{tag}_K{k}_s{s}"], out[f"{tag}_K{k}_s{s}_n"] = v, self.n[(tag, k, s)]
        for (tag, k, s), v in self.null.items():
            out[f"{tag}_K{k}_null"] = v
        os.makedirs(OUTDIR, exist_ok=True)
        np.savez(os.path.join(OUTDIR, f"{name}.npz"), **out)
        print("saved", name, len(keys), flush=True)


def qc_store(store, name, sites):
    for (tag, k, s), n in store.n.items():
        if s != 0 or tag not in ("f0", "all", "sr0"):
            continue
        share = n / np.maximum(n.sum(1, keepdims=True), 1)
        between = np.zeros(k)
        if len(np.unique(sites)) > 1:
            between = pd.DataFrame(share).groupby(sites).transform("mean").values.var(0) / (share.var(0) + 1e-12)
        print(f"{name} {tag} K={k}: tile share {np.round(n.sum(0) / n.sum(), 3).tolist()}, missing share {np.round((n < cf.MIN_TILES).mean(0), 3).tolist()}, site eta2 {np.round(between, 2).tolist()}", flush=True)


def seed_agreement(tiles, centres):
    x = torch.from_numpy(tiles[:: 8].reshape(-1, tiles.shape[-1])).float().to(DEV)
    for k in KS:
        a = [assign(x, centres[("all", k, s)]).cpu().numpy() for s in SEEDS]
        print(f"adjusted Rand between seeds, K={k}", [round(adjusted_rand_score(a[i], a[j]), 3) for i, j in ((0, 1), (0, 2), (1, 2))], flush=True)


def head_crosstab(tiles, centres, head, classes):
    x = tiles.reshape(-1, tiles.shape[-1]).astype(np.float32)
    code = cf.classify(x, head)
    t = torch.from_numpy(x).to(DEV)
    for k in KS:
        a = assign(t, centres[("all", k, 0)]).cpu().numpy()
        tab = np.zeros((k, len(classes)))
        np.add.at(tab, (a, code), 1)
        print(f"K={k}: head class share per cluster\n" + pd.DataFrame(tab / np.maximum(tab.sum(1, keepdims=True), 1), columns=classes).round(2).to_string(), flush=True)


def main():
    pd.set_option("display.width", 220, "display.max_columns", 40)
    m, folds, _, _, _, keys, C, _, _ = ts.setup()
    d = C["comp"].shape[2]
    tiles = np.empty((len(keys), PER_PATIENT, d), np.float16)
    rng = np.random.default_rng(SEED + 40)
    for i, k in enumerate(keys):
        with np.load(os.path.join(ts.CACHE, "tiles", f"{k}.npz")) as a:
            mil = a["mil"]
        tiles[i] = mil[rng.choice(len(mil), PER_PATIENT, replace=len(mil) < PER_PATIENT)]
    plan = {f"f{f}": folds != f for f in np.unique(folds)}
    plan["all"] = np.ones(len(keys), bool)
    centres = fit_all(tiles.astype(np.float32), plan)
    head = dict(np.load(os.path.join(ts.ROOT, "results/tissue/head.npz"), allow_pickle=True))
    seed_agreement(tiles.astype(np.float32), centres)
    head_crosstab(tiles, centres, head, [str(c) for c in head["classes"]])

    tcga = {key: c for key, c in centres.items() if key[0] != "all"}
    store = Store(tcga, len(keys), d)
    pos = {k: i for i, k in enumerate(keys)}
    seen = set()
    for project in ("TCGA-READ", "TCGA-COAD"):
        with tarfile.open(os.path.join(UNI, "TCGA", f"{project}.tar.gz"), "r:gz") as tar:
            for mem in tar:
                key = os.path.basename(mem.name)[:-3].upper()
                if not mem.name.endswith(".h5") or key not in pos or key in seen:
                    continue
                with h5py.File(io.BytesIO(tar.extractfile(mem).read()), "r") as h:
                    x = np.squeeze(h["features"][:]).astype(np.float32)
                store.add(pos[key], x, rng)
                seen.add(key)
                if len(seen) % 50 == 0:
                    print("TCGA slides", len(seen), flush=True)
    assert len(seen) == len(keys)
    qc_store(store, "TCGA", m.site.values)
    store.save("tcga", list(keys), {})
    del store

    meta, _, _ = ev.load_external("sr386")
    names = list(meta.index)
    Y = ev.static_tasks(meta.index)
    strat = Y["MSI_or_dMMR"].fillna(-1).values
    fx = np.zeros(len(meta), int)
    for i, (_, te) in enumerate(StratifiedKFold(4, shuffle=True, random_state=SEED).split(strat, strat)):
        fx[te] = i
    px = {n: i for i, n in enumerate(names)}
    t = ee.slides("sr386")
    sample = np.empty((len(names), PER_PATIENT, d), np.float32)
    pid = lambda key: "SURGEN::SR386::" + key.split("_T")[1][:3]
    for r in t.itertuples():
        x = ec.read(r.slide_key)[0]
        sample[px[pid(r.slide_key)]] = x[rng.choice(len(x), PER_PATIENT, replace=len(x) < PER_PATIENT)]
    print("SR386 tiles sampled", flush=True)
    refit = fit_all(sample, {f"sr{f}": fx != f for f in range(4)})
    frozen = {key: c for key, c in centres.items() if key[0] == "all"}
    store = Store({**frozen, **refit}, len(names), d)
    for j, r in enumerate(t.itertuples()):
        store.add(px[pid(r.slide_key)], ec.read(r.slide_key)[0], rng)
        if (j + 1) % 50 == 0:
            print("SR386 slides", j + 1, flush=True)
    qc_store(store, "SR386", np.array(["SR386"] * len(names)))
    store.save("sr386", names, {})


if __name__ == "__main__":
    main()
