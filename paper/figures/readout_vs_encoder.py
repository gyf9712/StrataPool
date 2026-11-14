#!/usr/bin/env python
"""Readout effect against encoder effect, from saved scores (compute node only; summaries only).

Fixed tile set, 10 draws, n = 50 and 100; TCGA, SR386, TCGA -> SR386. Readouts: mean pooling, ABMIL, CLAM-SB, TransMIL,
STAMP-style transformer, tissue-stratified readout. Encoders: the five foundation models.
Reported per setting and budget, with the crossed bootstrap (B = 2000):
  readout gain      mean over encoders of AUC(stratified) - AUC(mean pooling)
  encoder range     max - min over encoders of AUC under mean pooling; also the SD and the mean absolute pairwise difference
  gain - range, gain - mean pairwise difference, with 95% intervals
  share of the variance of the 5 x 6 table of task-averaged AUCs due to readout, encoder and their interaction
  whether the weakest encoder with the stratified readout exceeds the strongest encoder with mean pooling
  rank agreement of encoders between mean pooling and the stratified readout
Task level: the same gain and range per task (point estimates).
Writes results/figures/readout_encoder/*.csv and paper/figures/fig5_readout_encoder.{pdf,png}.
"""
import itertools
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "idea-stage"))
import method_benchmark as mb  # noqa: E402
import review_r1 as r1  # noqa: E402

ENCS, NS, B = mb.ENCS, (50, 100), 2000
SEED = mb.SEED + 2700
READ = ("E_uni_cap", "ABMIL", "CLAM_SB", "TransMIL", "STAMP", "E_if3_cap")
NAME = {"E_uni_cap": "Mean pooling", "ABMIL": "ABMIL", "CLAM_SB": "CLAM-SB", "TransMIL": "TransMIL", "STAMP": "STAMP-style", "E_if3_cap": "Tissue-stratified"}
ENC_NAME = {"uni_v2": "UNI2-h", "conch_v1": "CONCH v1", "conch_v15": "CONCH v1.5", "virchow2": "Virchow2", "gigapath": "Prov-GigaPath"}
SET_NAME = {"tcga": "TCGA", "sr386": "SR386", "tcga_to_sr386": "TCGA → SR386"}
OUT = os.path.join(mb.ROOT, "results/figures/readout_encoder")


def stats(est, n):
    T = np.array([[est[(f"{e}|{a}", n)] for a in READ] for e in ENCS])       # encoders x readouts
    mean, strat = T[:, 0], T[:, -1]
    pair = np.mean([abs(a - b) for a, b in itertools.combinations(mean, 2)])
    g = T.mean()
    ss_r, ss_e = len(ENCS) * ((T.mean(0) - g) ** 2).sum(), len(READ) * ((T.mean(1) - g) ** 2).sum()
    ss_t = ((T - g) ** 2).sum()
    T2 = T[:, [0, -1]]                                                        # mean pooling and stratified only
    g2 = T2.mean()
    r2, e2, t2 = len(ENCS) * ((T2.mean(0) - g2) ** 2).sum(), 2 * ((T2.mean(1) - g2) ** 2).sum(), ((T2 - g2) ** 2).sum()
    return dict(gain=float((strat - mean).mean()), enc_range=float(mean.max() - mean.min()), enc_sd=float(mean.std(ddof=1)), enc_pair=float(pair),
                gain_minus_range=float((strat - mean).mean() - (mean.max() - mean.min())), gain_minus_pair=float((strat - mean).mean() - pair),
                worst_strat_minus_best_mean=float(strat.min() - mean.max()), min_gain=float((strat - mean).min()),
                share_readout=float(ss_r / ss_t), share_encoder=float(ss_e / ss_t), share_inter=float(1 - (ss_r + ss_e) / ss_t),
                share2_readout=float(r2 / t2), share2_encoder=float(e2 / t2),
                enc_range_strat=float(strat.max() - strat.min()), tau=float(kendalltau(mean, strat)[0])), T


def main():
    os.makedirs(OUT, exist_ok=True)
    pd.set_option("display.width", 250, "display.max_columns", 60, "display.max_rows", 500)
    arms = [f"{e}|{a}" for e in ENCS for a in READ]
    rows, tables, task_rows = [], {}, []
    for j, s in enumerate(mb.SETTINGS):
        sc = r1.all_scores(s, mil=True)
        cr = r1.crossed(s, sc, arms, NS)
        est, reps = cr.estimate(), cr.replicates(B, SEED + j)
        for n in NS:
            pt, T = stats(est, n)
            tables[(s, n)] = T
            bt = pd.DataFrame([stats(b, n)[0] for b in reps])
            for k, v in pt.items():
                lo, hi = np.nanpercentile(bt[k], [2.5, 97.5])
                rows.append(dict(setting=s, n=n, quantity=k, est=v, lo=lo, hi=hi, p_gt0=float((bt[k] > 0).mean())))
        te_of, _, _ = r1.context(s)
        for t in sorted({t for (_, t) in te_of}):
            e_ = r1.crossed(s, sc, arms, NS, tasks={t}).estimate()
            for n in NS:
                p, _ = stats(e_, n)
                task_rows.append(dict(setting=s, task=t, n=n, **{k: p[k] for k in ("gain", "enc_range", "enc_pair", "gain_minus_pair", "share2_readout", "share2_encoder", "tau")}))
    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(OUT, "summary.csv"), index=False, float_format="%.5f")
    r["cell"] = [f"{e:+.3f} [{lo:+.3f}, {hi:+.3f}]" for e, lo, hi in zip(r.est, r.lo, r.hi)]
    print(r.pivot_table(index="quantity", columns=["setting", "n"], values="cell", aggfunc="first").to_string())
    t = pd.DataFrame(task_rows)
    t.to_csv(os.path.join(OUT, "task_level.csv"), index=False, float_format="%.5f")
    print("\ntask level\n" + t.round(3).to_string(index=False))
    print("\ntasks in which the readout gain exceeds the mean pairwise encoder difference:", t.groupby(["setting", "n"]).apply(lambda g: f"{int((g.gain_minus_pair > 0).sum())}/{len(g)}").to_dict())
    full = pd.DataFrame([dict(setting=s, n=n, encoder=e, readout=a, auc=tables[(s, n)][i, k]) for (s, n) in tables for i, e in enumerate(ENCS) for k, a in enumerate(READ)])
    full.to_csv(os.path.join(OUT, "auc_table.csv"), index=False, float_format="%.5f")
    figure(tables, r)


def figure(tables, r):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import figstyle as S
    S.apply()
    fig = plt.figure(figsize=(S.FULL_W, 3.05))
    W, H = S.FULL_W, 3.05
    short = {"E_uni_cap": "Mean pooling", "ABMIL": "ABMIL", "CLAM_SB": "CLAM-SB", "TransMIL": "TransMIL",
             "STAMP": "STAMP-style", "E_if3_cap": "Tissue-stratified"}
    axes = []
    for j, s in enumerate(mb.SETTINGS):
        a = fig.add_axes([(0.5 + j * 1.38) / W, 0.86 / H, 1.15 / W, 1.5 / H])
        T = tables[(s, 100)]
        a.axvspan(len(READ) - 1.45, len(READ) - 0.55, color="#F3ECF3", zorder=0, lw=0)
        for i, e in enumerate(ENCS):
            a.plot(range(len(READ)), T[i], "-", lw=0.9, color=S.ENC_COL[e], alpha=0.9)
            a.plot(range(len(READ)), T[i], "o", ms=2.4, color=S.ENC_COL[e], mec="white", mew=0.3)
        a.set_xticks(range(len(READ)))
        a.set_xticklabels([short[x] for x in READ], rotation=55, ha="right", rotation_mode="anchor", fontsize=5.2)
        a.get_xticklabels()[-1].set_color(S.PLUM)
        a.get_xticklabels()[-1].set_fontweight("bold")
        a.yaxis.set_major_formatter(plt.FuncFormatter(S.fmt_tick))
        a.set_title(SET_NAME[s], fontsize=S.FS_TITLE, pad=3)
        if j == 0:
            a.set_ylabel("Task-averaged AUC (n = 100)")
        axes.append(a)
    fig.legend(handles=[Line2D([], [], color=S.ENC_COL[e], marker="o", ms=2.4, lw=0.9, label=ENC_NAME[e]) for e in ENCS],
               loc="upper left", bbox_to_anchor=(0.45 / W, 1.0), ncol=5, fontsize=5.4, columnspacing=0.9)
    a = fig.add_axes([4.8 / W, 0.86 / H, 1.62 / W, 1.5 / H])
    Q = [("gain", "Readout gain", S.PLUM), ("enc_range", "Encoder range", "#5E5E62"),
         ("enc_pair", "Mean pairwise\nencoder difference", "#B4B4B8")]
    for i, s in enumerate(mb.SETTINGS):
        for k, (q, lab, col) in enumerate(Q):
            for n, dy in ((50, -0.06), (100, 0.06)):
                rr = r[(r.setting == s) & (r.quantity == q) & (r.n == n)].iloc[0]
                S.pointci(a, rr.est, i + (k - 1) * 0.27 + dy, rr.lo, rr.hi, col, filled=n == 100, ms=3.0, lw=0.9, alpha_ci=0.5)
    S.zero(a, "x")
    a.set_yticks(range(3))
    a.set_yticklabels([SET_NAME[s].replace(" → ", " →\n") for s in mb.SETTINGS], fontsize=5.4)
    a.tick_params(axis="y", length=0)
    a.spines["left"].set_visible(False)
    a.set_ylim(2.5, -0.5)
    a.set_xlim(-0.002, 0.11)
    a.set_xticks([0, 0.05, 0.10])
    a.xaxis.set_major_formatter(plt.FuncFormatter(S.fmt_tick))
    a.set_xlabel("AUC difference")
    a.set_title("Readout vs encoder effect", fontsize=S.FS_TITLE, pad=3)
    a.legend(handles=[Line2D([], [], marker="o", color=c, ms=3, lw=0.9, label=l) for _, l, c in Q] + S.nhandles(S.SOFT),
             loc="lower left", bbox_to_anchor=(-0.3, 1.12), ncol=3, fontsize=5.0, handlelength=1.1, columnspacing=0.6)
    for ax_, lab in zip(axes + [a], "abcd"):
        S.letter(fig, ax_, lab, dx=-0.035 if lab != "d" else -0.08, dy=0.03)
    S.save(fig, os.path.dirname(os.path.abspath(__file__)), "figS3_readout_encoder")
    print("figure written", flush=True)


def figure_from_saved():
    """Redraws the figure from the saved CSVs without recomputing the bootstrap."""
    full = pd.read_csv(os.path.join(OUT, "auc_table.csv"))
    tables = {}
    for (s, n), g in full.groupby(["setting", "n"]):
        p = g.pivot(index="encoder", columns="readout", values="auc").loc[list(ENCS), list(READ)]
        tables[(s, int(n))] = p.values
    figure(tables, pd.read_csv(os.path.join(OUT, "summary.csv")))


if __name__ == "__main__":
    figure_from_saved() if sys.argv[1:] == ["fig"] else main()
