#!/usr/bin/env python
"""Share of unscanned black pixels in every SR386 tile, from full-resolution reads. Label-free. Protocol: EXTERNAL_PROTOCOL.md.

extract writes own/black/<key>.npy, one share per tile in coordinate order; external_compartments.read drops tiles at or above ec.BLACK.
A 1/32 read missed most black tiles (own/black_lowres, kept for the comparison below), so these are the pixels the encoder saw.
summary reports dropped shares and compares them with the earlier sample in EXTERNAL_BLACK.txt and the 1/32 estimate.
"""
import argparse
import hashlib
import multiprocessing as mp
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import compartment_features as cf
import external_compartments as ec
import external_extract as ee

OUT = os.path.join(ee.OWN, "black")
LOW = os.path.join(ee.OWN, "black_lowres")


def one(r):
    """A CZI decode error (WMP_errFail) killed whole shards at random slides, so a tile is retried on a reopened
    slide and left NaN if it still fails. NaN is never >= ec.BLACK, so such a tile is kept; summary counts them."""
    key, kind, path = r
    p = os.path.join(OUT, f"{key}.npy")
    if os.path.exists(p):
        return key, 0.0, 0
    _, xy, lv0 = ec.read(key, mask=False)
    meta = pd.Series(dict(slide_key=key, kind=kind, path=path))
    wsi = ee.open_slide(meta)
    b = np.full(len(xy), np.nan, np.float32)
    for j, (x, y) in enumerate(xy):
        for attempt in range(3):
            try:
                tile = np.asarray(wsi.read_region((int(x), int(y)), 0, (lv0, lv0), read_as="numpy"))
                b[j] = (tile[..., :3].max(-1) == 0).mean()
                break
            except RuntimeError as e:
                print(key, "tile", j, "attempt", attempt + 1, e, flush=True)
                wsi.release()
                wsi = ee.open_slide(meta)
    wsi.release()
    tmp = p + f".{os.getpid()}.tmp"
    with open(tmp, "wb") as f:
        np.save(f, b)
    os.replace(tmp, p)
    return key, float((b >= ec.BLACK).mean()), int(np.isnan(b).sum())


def extract(shard, shards, workers):
    os.makedirs(OUT, exist_ok=True)
    t = ee.slides("sr386")
    rows = [(r.slide_key, r.kind, r.path) for r in t.itertuples() if int(hashlib.md5(r.slide_key.encode()).hexdigest(), 16) % shards == shard]
    print("shard", shard, "slides", len(rows), flush=True)
    with mp.get_context("fork").Pool(workers) as pool:
        for i, (key, share, unread) in enumerate(pool.imap_unordered(one, rows)):
            print(i + 1, "of", len(rows), "dropped share", round(share, 4), "unread tiles", unread, flush=True)


def summary():
    head = dict(np.load(os.path.join(cf.ROOT, "results/tissue/head.npz"), allow_pickle=True))
    classes = [str(c) for c in head["classes"]]
    rows, cmp = [], []
    missing = []
    for r in ee.slides("sr386").itertuples():
        p = os.path.join(OUT, f"{r.slide_key}.npy")
        if not os.path.exists(p):
            missing.append(r.slide_key)
            continue
        x, _, _ = ec.read(r.slide_key, mask=False)
        b = np.load(p)
        assert len(b) == len(x), r.slide_key
        rows.append(pd.DataFrame(dict(slide=r.slide_key, cls=np.array(classes)[cf.classify(x, head)], black=b)).groupby(["slide", "cls"]).black.agg(n="size", some=lambda v: (v >= ec.BLACK).sum()).reset_index())
        cmp.append(dict(unread=int(np.isnan(b).sum()), full=float((b >= ec.BLACK).mean()), low=float((np.load(os.path.join(LOW, f"{r.slide_key}.npy")) >= ec.BLACK).mean())))
    print("slides without a mask", len(missing), missing[:5])
    d = pd.concat(rows)
    tab = d.groupby("cls")[["n", "some"]].sum()
    tab["share"] = tab.some / tab.n
    print(f"threshold {ec.BLACK}, slides {d.slide.nunique()}, tiles {int(tab.n.sum())}, dropped {int(tab.some.sum())} ({tab.some.sum() / tab.n.sum():.4f})")
    print(tab.round(4).to_string())
    blocks = {"tumour": ["TUM"], "stroma": ["STR", "MUS"], "immune": ["LYM"], "other": ["NORM", "MUC", "DEB"]}
    print("dropped share by block", {k: round(float(tab.loc[v, "some"].sum() / tab.loc[v, "n"].sum()), 4) for k, v in blocks.items()})
    per = d.groupby("slide")[["n", "some"]].sum()
    print("dropped share per slide, quantiles", (per.some / per.n).quantile([0, .5, .9, 1]).round(4).to_dict())
    c = pd.DataFrame(cmp)
    print("tiles unread after retries", int(c.unread.sum()), "on slides", int((c.unread > 0).sum()))
    print("dropped share per slide, median: full", round(float(c.full.median()), 4), "1/32", round(float(c.low.median()), 4), "spearman", round(float(c.full.corr(c.low, method="spearman")), 3))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("mode", choices=["extract", "summary"])
    a.add_argument("--shard", type=int, default=0)
    a.add_argument("--shards", type=int, default=1)
    a.add_argument("--workers", type=int, default=16)
    k = a.parse_args()
    if k.mode == "extract":
        extract(k.shard, k.shards, k.workers)
    else:
        summary()
