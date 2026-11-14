#!/usr/bin/env python
"""GPU arms of TILE_SELECTION_PROTOCOL.md on the support draws of tile_selection.plan: T_tau and ABMIL.

T_tau scores cached block tiles with the block parts of the E_if ridge weights from the n support labels, scales scores by
their spread over the support patients' tiles, pools with softmax(score / tau) per block, and picks tau by evidence; tau=inf
is E_if itself. ABMIL is gated attention on up to 4096 random tiles per slide with fixed literature settings, no tuning.
smoke runs a few draws and prints timing only. Outputs hold task-level summaries only.
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compartment_features as cf
import idea_pilot as ip
import tile_selection as ts

TAUS = (1.0, 0.5, 0.25)
MIL_SIZES, MIL_REPS = (50, 100), 10
HIDDEN, DROPOUT, LR, WD, EPOCHS = 256, 0.25, 1e-4, 1e-4, 20
CHUNK = 131072
DEV = torch.device("cuda")


def load_tiles(keys, z):
    d = z["L"].shape[2]
    N = int(z["ncache"].sum())
    T, blk, pat, mil = np.empty((N, d), np.float16), np.empty(N, np.int64), np.empty(N, np.int64), []
    o = 0
    for i, k in enumerate(keys):
        a = np.load(os.path.join(ts.CACHE, "tiles", f"{k}.npz"))
        x = a["x"]
        assert len(x) == z["ncache"][i], k
        T[o:o + len(x)], blk[o:o + len(x)], pat[o:o + len(x)] = x, a["b"], i
        mil.append(torch.from_numpy(a["mil"]).to(DEV))
        o += len(x)
    return torch.from_numpy(T).to(DEV), torch.from_numpy(blk).to(DEV), torch.from_numpy(pat).to(DEV), mil


class Tiles:
    def __init__(self, T, blk, pat, n_pat):
        self.T, self.blk, self.pat, self.n_pat = T, blk, pat, n_pat
        self.nb = len(cf.BLOCKS)
        self.seg = pat * self.nb + blk
        self.nseg = n_pat * self.nb

    def pooled(self, W4, idx, taus):
        """{tau: (patients, blocks, d)} softmax-weighted block means of the cached tiles."""
        a = (self.T @ torch.as_tensor(W4.T, dtype=torch.float16, device=DEV)).float().gather(1, self.blk[:, None]).squeeze(1)
        sup = torch.isin(self.pat, torch.as_tensor(idx, device=DEV))
        sd = torch.stack([a[sup & (self.blk == j)].std() for j in range(self.nb)]).clamp_min(1e-9)
        a = a / sd[self.blk]
        out = {}
        for tau in taus:
            e = a / tau
            top = torch.full((self.nseg,), -torch.inf, device=DEV).scatter_reduce(0, self.seg, e, "amax")
            e = torch.exp(e - top[self.seg])
            w = e / torch.zeros(self.nseg, device=DEV).index_add_(0, self.seg, e)[self.seg]
            acc = torch.zeros((self.nseg, self.T.shape[1]), device=DEV)
            for s in range(0, len(w), CHUNK):
                acc.index_add_(0, self.seg[s:s + CHUNK], self.T[s:s + CHUNK].float() * w[s:s + CHUNK, None])
            out[tau] = acc.reshape(self.n_pat, self.nb, -1).cpu().numpy()
        return out


class ABMIL(torch.nn.Module):
    def __init__(self, d):
        super().__init__()
        self.fc = torch.nn.Sequential(torch.nn.Linear(d, HIDDEN), torch.nn.ReLU(), torch.nn.Dropout(DROPOUT))
        self.v, self.u, self.w = torch.nn.Linear(HIDDEN, HIDDEN), torch.nn.Linear(HIDDEN, HIDDEN), torch.nn.Linear(HIDDEN, 1)
        self.out = torch.nn.Linear(HIDDEN, 1)

    def forward(self, x):
        h = self.fc(x)
        a = torch.softmax(self.w(torch.tanh(self.v(h)) * torch.sigmoid(self.u(h))).squeeze(1), 0)
        return self.out(a @ h).squeeze()


def abmil_scores(mil, idx, y, te, seed):
    torch.manual_seed(seed)
    net = ABMIL(mil[0].shape[1]).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WD)
    lab = torch.as_tensor((y > 0).astype(np.float32), device=DEV)
    order = np.random.default_rng(seed)
    for _ in range(EPOCHS):
        net.train()
        for j in order.permutation(len(idx)):
            loss = torch.nn.functional.binary_cross_entropy_with_logits(net(mil[idx[j]].float()), lab[j])
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.eval()
    with torch.no_grad():
        return np.array([float(net(mil[i].float())) for i in te])


def run(limit=None):
    m, folds, Y, fam, only, keys, C, E, role = ts.setup()
    z = ts.load_cache(keys)
    z = {k: z[k] for k in z.files}
    T, blk, pat, mil = load_tiles(keys, z)
    tiles = Tiles(T, blk, pat, len(keys))
    missing = np.isnan(C["comp"][:, :, 0])
    sites = m.site.values
    rows, cur, start, done = [], None, time.time(), 0
    for f, t, n, rep, idx in ts.plan(Y, folds, role, z):
        if limit is not None and done >= limit:
            break
        if limit is not None and not (n in MIL_SIZES and rep < MIL_REPS):
            continue
        train, test = folds != f, folds == f
        if cur != f:
            Zif, cur = ts.with_iface(C["comp"], C, train), f
        lab = Y[t].values
        te = test & ~np.isnan(lab)
        te_i = np.where(te)[0]
        b = dict(fold=f, family=ip.report_family(fam[t]), task=t, n=n, rep=rep)
        mil_draw = n in MIL_SIZES and rep < MIL_REPS
        y = lab[idx] * 2 - 1
        if len(np.unique(y)) < 2:
            rows += [dict(b, arm=a, auc=0.5, within=0.5, failed=1) for a in (("T_tau", "ABMIL") if mil_draw else ("T_tau",))]
            continue
        w, best = ip.evidence_fit(Zif[idx], y)
        s, pick = Zif[te] @ w, np.inf
        d = C["comp"].shape[2]
        for tau, comp in tiles.pooled(w[:len(cf.BLOCKS) * d].reshape(len(cf.BLOCKS), d), idx, TAUS).items():
            comp[missing] = np.nan
            Z = ts.with_iface(comp, C, train)
            wt, ev = ip.evidence_fit(Z[idx], y)
            if ev > best:
                best, s, pick = ev, Z[te] @ wt, tau
        rows.append(dict(b, arm="T_tau", failed=0, choice=pick, **ts.score(lab[te], s, sites[te])))
        if mil_draw:
            rows.append(dict(b, arm="ABMIL", failed=0, **ts.score(lab[te], abmil_scores(mil, idx, y, te_i, ip.SEED + done), sites[te])))
        done += 1
        if done % 200 == 0 or limit is not None:
            print("draws", done, "seconds per draw", round((time.time() - start) / done, 2), flush=True)
    return pd.DataFrame(rows)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "smoke":
        r = run(limit=4)
        print("smoke rows", len(r), "arms", r.arm.value_counts().to_dict(), "GPU memory GB", round(torch.cuda.max_memory_allocated() / 1e9, 2))
        return
    r = run()
    r.to_csv(os.path.join(ts.OUT, "tile_selection_gpu.tsv.gz"), sep="\t", index=False)
    print("saved", len(r), "rows; T_tau chosen tau share", r[r.arm == "T_tau"].choice.value_counts(normalize=True).round(3).to_dict())


if __name__ == "__main__":
    main()
