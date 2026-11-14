#!/usr/bin/env python
"""MIL_REPEATS_ADDENDUM.md, step 2: repeats 22..29 at n = 50 for the six E_if3_cap - ABMIL cells whose MCSE exceeded .005 at 22
repeats (TCGA: UNI2-h, CONCH v1, CONCH v1.5, Virchow2; SR386: UNI2-h, CONCH v1).

plan     make plan_ext2_{setting}.pkl once (never regenerated), check test sets, then score E_if3_cap (ridge) on its draws. CPU.
work     claim-based gpu_short worker for the six ABMIL units (reuses mil_ext.work with this step's units, plan and outputs).
report   per cohort: six contrasts at 22 and 30 repeats, max-T over the six at 30 repeats, MCSE at 22 and 30.
Outputs hold summaries only; scores stay on HPC.
"""
import argparse
import os
import pickle
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import method_benchmark as mb  # noqa: E402
import mil_ext as mx  # noqa: E402

N = 50
REPS2 = tuple(range(22, 30))
CELLS = {"tcga": ("uni_v2", "conch_v1", "conch_v15", "virchow2"), "sr386": ("uni_v2", "conch_v1")}
OUT2 = os.path.join(mb.MB, "scores", "mil_ext2")
UNITS2 = [("ABMIL", e, s) for s, es in CELLS.items() for e in es]
B = 2000
SEED = mb.SEED + 1100


def plan_path(s):
    return os.path.join(mx.PLAN, f"plan_ext2_{s}.pkl")


def draws2(s):
    p = plan_path(s)
    assert os.path.exists(p), f"{p} missing: run the plan step first"
    with open(p, "rb") as f:
        plan = pickle.load(f)
    return [d for d in plan if d["idx"] is not None and d["n"] == N]


def out2(unit):
    arm, e, s = unit
    return os.path.join(OUT2, f"x2_{s}__{e}__{arm}.pkl")


def ridge_path(s):
    return os.path.join(OUT2, f"ridge_{s}.pkl")


def plan(_):
    import review_r2 as r2
    os.makedirs(OUT2, exist_ok=True)
    for i, s in enumerate(mx.SETS):
        p = plan_path(s)
        if not os.path.exists(p):
            _, Y, folds = mb.setup(s)
            pl = mb.bs.make_plan(Y, folds, (N,), len(REPS2), r2.SEED + 100 + i, min_class=mb.MIN_CLASS, inner=True)
            for d in pl:
                d["rep"] += REPS2[0]
            with open(p, "wb") as f:
                pickle.dump(pl, f)
            print(s, "plan_ext2 written", flush=True)
        else:
            print(s, "plan_ext2 exists, reused", flush=True)
        with open(p, "rb") as f:
            pl = pickle.load(f)
        base = {(d["fold"], d["task"]): d["te"] for d in mb.load_plan(s)}
        assert all(np.array_equal(base[(d["fold"], d["task"])], d["te"]) for d in pl), "test sets must match the saved plan"
        assert {d["rep"] for d in pl} == set(REPS2) and {d["n"] for d in pl} == {N}, s
        ds = draws2(s)
        assert all("val" in d and len(d["val"]) == len(d["idx"]) for d in ds), s
        prev = {(d["fold"], d["task"], d["n"], d["rep"]) for d in mb.draws_of(s, False)} | {(d["fold"], d["task"], d["n"], d["rep"]) for d in mx.draws_of(s)}
        assert not prev & {(d["fold"], d["task"], d["n"], d["rep"]) for d in ds}, s
        print(f"{s}: usable draws {len(ds)} of {len(pl)}\n" + pd.Series([d["task"] for d in ds]).value_counts().sort_index().to_string(), flush=True)
        # ridge readout E_if3_cap on the new draws, same kernels as review_r2
        _, Y, folds = mb.setup(s)
        data = r2.arm_data(s)
        K_of = lambda tr: {f"{e}|E_if3_cap": r2.kernels(data[e], tr, ext=True)["E_if3_cap"] for e in CELLS[s]}
        sc = r2.score_plan(ds, K_of, Y, folds=folds)
        with open(ridge_path(s), "wb") as f:
            pickle.dump(sc, f)
        print(s, "ridge E_if3_cap scores", len(sc), flush=True)
    print("mil_ext2 plan step passed", flush=True)


def work(a):
    mx.UNITS, mx.OUT = UNITS2, OUT2
    mx.draws_of = draws2
    mx.out_path = out2
    mx.work(a)


def scores2(s):
    out = {}
    for unit in UNITS2:
        if unit[2] != s:
            continue
        done, _ = mb_state(out2(unit), draws2(s))
        assert len(done) == len(draws2(s)), f"{unit}: {len(draws2(s)) - len(done)} draws unfinished"
        print(f"{unit}: draws {len(done)}, scored None after two failed attempts {sum(r['s'] is None for r in done.values())}", flush=True)
        out.update({(f"{unit[1]}|ABMIL", *k): r["s"] for k, r in done.items()})
    with open(ridge_path(s), "rb") as f:
        out.update(pickle.load(f))
    return out


def mb_state(p, draws):
    return mx.sm.state(p, draws)


def report(_):
    import review_r1 as r1
    import review_r2 as r2
    pd.set_option("display.width", 250, "display.max_columns", 60, "display.max_rows", 500)
    rows, mrows = [], []
    for j, s in enumerate(mx.SETS):
        pairs = {f"{e}:if3cap-ABMIL": (f"{e}|E_if3_cap", f"{e}|ABMIL") for e in CELLS[s]}
        arms = sorted({x for ab in pairs.values() for x in ab})
        sc = r2.scores_of(s, mil=True, ext=True)
        sc.update(mx.ext_scores(s))
        sc.update(scores2(s))
        sc = {k: v for k, v in sc.items() if k[0] in arms and k[3] == N}
        cr = {}
        for R in (22, 30):
            cr[R] = r1.crossed(s, {k: v for k, v in sc.items() if k[4] < R}, arms, (N,))
            reps = sorted({r for v in cr[R].cells.values() for r in v})
            assert len(reps) == R, (s, R, reps)
        for R in (22, 30):
            est, bt = cr[R].estimate(), cr[R].replicates(B, SEED + j + R)
            pt = {(c, s, n): v for (c, n), v in r1.contrast(est, pairs, (N,)).items()}
            bts = [{(c, s, n): v for (c, n), v in r1.contrast(bt[b], pairs, (N,)).items()} for b in range(B)]
            r1.boot_table(pt, bts, f"{s}, n = 50, {R} repeats", f"the {len(pairs)} cells above .005 at 22 repeats")
            mrows += [dict(contrast=lab, cohort=s, repeats=R, MCSE=round(v, 4)) for (lab, n), v in r1.mcse(cr[R], pairs, (N,)).items()]
    m = pd.DataFrame(mrows)
    print("\nMonte Carlo SE\n" + m.pivot_table(index=["cohort", "contrast"], columns="repeats", values="MCSE").to_string(), flush=True)
    print("max MCSE at 30 repeats:", float(m[m.repeats == 30].MCSE.max()), "(target <= .005)", flush=True)
    stats = []
    for unit in UNITS2:
        r = pd.DataFrame(mx.sm.records(out2(unit)))
        ok = r[r.failed == 0]
        stats.append(dict(fm=unit[1], setting=unit[2], records=len(r), failed_attempts=int(r.failed.sum()), best_epoch_median=ok.best_epoch.median(), seconds_median=r.seconds.median()))
    print("\nstep-2 runs\n" + pd.DataFrame(stats).to_string(index=False), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode")
    ap.add_argument("--max-minutes", type=float, default=22)
    a = ap.parse_args()
    dict(plan=plan, work=work, report=report)[a.mode](a)


if __name__ == "__main__":
    main()
