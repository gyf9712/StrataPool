#!/usr/bin/env python
"""MIL_REPEATS_ADDENDUM.md (review round 2, blocking item): twelve extra repeats at n = 50 (repeats 10..21) for ABMIL (five FMs)
and ABMIL_T (UNI2-h, Prov-GigaPath) in TCGA and SR386, on the saved extra-repeat plan already used by the ridge arms
(results/review_r2/plan_ext_{setting}.pkl). Same models, recipes, inner validation split, tile set and seed formula.

check     plan checks: the plan exists, test sets equal the saved benchmark plan, repeats 10..21, n = 50, inner split present. CPU.
work      claim-based gpu_short worker over (arm, FM, setting) units; exits when nothing is free.
report    E_if3_cap - ABMIL (5 FMs, 5-FM mean) and E_if3_cap - ABMIL_T (2 FMs, 2-FM mean), TCGA and SR386, n = 50:
          10-repeat and 22-repeat estimates, max-T family over 18 contrasts, MCSE at 10 and 22 repeats, run statistics.
Outputs hold summaries only; scores stay on HPC.
"""
import argparse
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import method_benchmark as mb  # noqa: E402
import supervised_mil as sm  # noqa: E402

SETS = ("tcga", "sr386")
N = 50
REPS_EXT = tuple(range(10, 22))
OUT = os.path.join(mb.MB, "scores", "mil_ext")
PLAN = os.path.join(mb.fb.ROOT, "results/review_r2")
SEED = mb.SEED + 1000
B = 2000
UNITS = [("ABMIL", e, s) for e in mb.ENCS for s in SETS] + [(sm.ARM, e, s) for e in sm.FMS for s in SETS]


def draws_of(setting):
    p = os.path.join(PLAN, f"plan_ext_{setting}.pkl")
    assert os.path.exists(p), f"{p} missing: the extra-repeat plan must already exist (it is never regenerated here)"
    with open(p, "rb") as f:
        plan = pickle.load(f)
    return [d for d in plan if d["idx"] is not None and d["n"] == N]


def out_path(unit):
    arm, e, s = unit
    return os.path.join(OUT, f"{s}__{e}__{arm}.pkl")


def check(_=None):
    for s in SETS:
        with open(os.path.join(PLAN, f"plan_ext_{s}.pkl"), "rb") as f:
            plan = pickle.load(f)
        base = {(d["fold"], d["task"]): d["te"] for d in mb.load_plan(s)}
        assert all(np.array_equal(base[(d["fold"], d["task"])], d["te"]) for d in plan), s
        assert {d["rep"] for d in plan} == set(REPS_EXT) and {d["n"] for d in plan} == {N}, s
        ds = draws_of(s)
        assert all("val" in d and d["val"].dtype == bool and len(d["val"]) == len(d["idx"]) for d in ds), s
        fit = sorted({int((~d["val"]).sum()) for d in ds})
        orig = {(d["fold"], d["task"], d["n"], d["rep"]) for d in mb.draws_of(s, False)}
        assert not orig & {(d["fold"], d["task"], d["n"], d["rep"]) for d in ds}, s
        cells = pd.Series([d["task"] for d in ds]).value_counts().sort_index()
        print(f"{s}: usable extra draws {len(ds)} of {len(plan)}, fitting patients {fit}, cells {len(cells)}\n{cells.to_string()}", flush=True)
    print("mil_ext check passed", flush=True)


def work(a):
    import torch
    dev = "cuda"
    start = time.time()
    tag = os.environ.get("LSB_JOBID", "local") + "_" + os.environ.get("LSB_JOBINDEX", "0")
    print("GPU", torch.cuda.get_device_name(0), "tag", tag, flush=True)
    order = np.random.default_rng(mb.md5int(tag)).permutation(len(UNITS))
    labels = {c: mb.setup(c)[1] for c in SETS}
    draws = {s: draws_of(s) for s in SETS}
    os.makedirs(mb.LOCKS, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    cache = {}

    def out_of_time():
        return (time.time() - start) / 60 > a.max_minutes

    while True:
        took, left = False, 0
        for unit in [UNITS[i] for i in order]:
            if out_of_time():
                print("time limit, stopping cleanly", flush=True)
                sys.exit(3)
            arm, e, s = unit
            p = out_path(unit)
            if len(sm.state(p, draws[s])[0]) == len(draws[s]):
                continue
            left += 1
            lock = os.path.join(mb.LOCKS, "ext__" + os.path.basename(p) + ".lock")
            if not mb.fx.claim(lock):
                continue
            took = True
            try:
                done, fails = sm.state(p, draws[s], repair=True)  # re-read under the lock
                rest = [d for d in draws[s] if (d["fold"], d["task"], d["n"], d["rep"]) not in done]
                if not rest:
                    continue
                if (arm, e, s) not in cache:
                    cache.clear()
                    torch.cuda.empty_cache()
                    cache[(arm, e, s)] = sm.TBags(e, s, dev) if arm == sm.ARM else mb.Bags(e, s, dev)
                bags = cache[(arm, e, s)]
                for d in rest:
                    if out_of_time():
                        print("time limit, stopping cleanly", flush=True)
                        sys.exit(3)
                    key = (d["fold"], d["task"], d["n"], d["rep"])
                    y = labels[s][d["task"]].values[d["idx"]].astype(int)
                    t0 = time.time()
                    # Benchmark seed formula; a retry after a failed attempt adds the attempt number.
                    seed = (mb.SEED + mb.md5int(f"{d['fold']}|{d['task']}|{d['n']}|{d['rep']}") + fails.get(key, 0)) % 2 ** 31
                    if arm == sm.ARM:
                        sc, info = sm.train_predict(bags, d["idx"], y, d["val"], bags, d["te"], seed, dev)
                    else:
                        sc, info = mb.train_predict("ABMIL", bags, d["idx"], y, d["val"], bags, d["te"], seed, dev)
                    with open(p, "ab") as f:
                        pickle.dump(dict(key=key, s=sc, seconds=round(time.time() - t0, 1), attempt=fails.get(key, 0), **info), f)
                    os.utime(lock)
                print(unit, "pass finished", flush=True)
            finally:
                mb.fx.release(lock)
        if left == 0:
            print("all units complete", flush=True)
            sys.exit(0)
        if not took:
            # Units remain but all are claimed: wait instead of exiting, so the tail is not left to a worker about to time out.
            if out_of_time():
                sys.exit(3)
            time.sleep(60)


def ext_scores(s):
    out = {}
    for unit in UNITS:
        arm, e, s_ = unit
        if s_ != s:
            continue
        done, _ = sm.state(out_path(unit), draws_of(s))
        assert len(done) == len(draws_of(s)), f"{unit}: {len(draws_of(s)) - len(done)} draws unfinished"
        print(f"{unit}: draws {len(done)}, scored None after two failed attempts {sum(r['s'] is None for r in done.values())}", flush=True)
        out.update({(f"{e}|{arm}", *k): r["s"] for k, r in done.items()})
    return out


def report(_):
    import review_r1 as r1
    import review_r2 as r2
    pd.set_option("display.width", 250, "display.max_columns", 60, "display.max_rows", 2000)
    pairs = {**r2.per_fm("if3cap-ABMIL", "E_if3_cap", "ABMIL"), **sm.pairs2("if3cap-ABMIL_T", "E_if3_cap", sm.ARM)}
    arms = sorted({x for p in pairs.values() for ab in (p if isinstance(p, list) else [p]) for x in ab})
    cr = {}
    for s in SETS:
        sc = r2.scores_of(s, mil=True, ext=True)
        sc.update(sm.t_scores(s))
        sc.update(ext_scores(s))
        sc = {k: v for k, v in sc.items() if k[0] in arms and k[3] == N}
        cr[(s, 10)] = r1.crossed(s, {k: v for k, v in sc.items() if k[4] < 10}, arms, (N,))
        cr[(s, 22)] = r1.crossed(s, sc, arms, (N,))
        for R in (10, 22):
            reps = sorted({r for v in cr[(s, R)].cells.values() for r in v})
            assert len(reps) == R, (s, R, reps)
    for R in (10, 22):
        pt, bt = {}, [dict() for _ in range(B)]
        for j, s in enumerate(SETS):
            est, reps = cr[(s, R)].estimate(), cr[(s, R)].replicates(B, SEED + j)
            pt.update({(c, s, n): v for (c, n), v in r1.contrast(est, pairs, (N,)).items()})
            for b in range(B):
                bt[b].update({(c, s, n): v for (c, n), v in r1.contrast(reps[b], pairs, (N,)).items()})
        r1.boot_table(pt, bt, f"n = 50 with {R} repeats", "E_if3_cap - ABMIL per FM and 5-FM mean, E_if3_cap - ABMIL_T per FM and 2-FM mean, x TCGA, SR386")
    m = {(lab, s, R): v for s in SETS for R in (10, 22) for (lab, n), v in r1.mcse(cr[(s, R)], pairs, (N,)).items()}
    t = pd.Series(m).unstack([1, 2]).round(4)
    print("\nMonte Carlo SE at n = 50 (columns: cohort, repeats)\n" + t.to_string(), flush=True)
    print("max MCSE at 22 repeats:", round(float(t.xs(22, axis=1, level=1).max().max()), 4), "(target <= .005)", flush=True)
    stats = []
    for unit in UNITS:
        r = pd.DataFrame(sm.records(out_path(unit)))
        ok = r[r.failed == 0]
        stats.append(dict(arm=unit[0], fm=unit[1], setting=unit[2], records=len(r), failed_attempts=int(r.failed.sum()),
                          best_epoch_median=ok.best_epoch.median(), epochs_median=ok.epochs.median(), seconds_median=r.seconds.median()))
    print("\nextra-repeat runs\n" + pd.DataFrame(stats).to_string(index=False), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode")
    ap.add_argument("--max-minutes", type=float, default=22)
    a = ap.parse_args()
    dict(check=check, work=work, report=report)[a.mode](a)


if __name__ == "__main__":
    main()
