#!/usr/bin/env python
"""How many extracted tiles are unscanned black pixels, per predicted class. Label-free, reads no task data.

Samples tiles by predicted class from a random set of slides, measures the share of exactly-black pixels, and asks whether black tiles can be
found from the embedding alone (cosine to the mean embedding of fully black tiles), so that a full-cohort count needs no further pixel reads.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import compartment_features as cf
import external_compartments as ec
import external_extract as ee

N_SLIDES, PER_CLASS = 60, 40
FULL, SOME = .99, .05


def black_share(tile):
    return float((np.asarray(tile.convert("RGB")).max(-1) == 0).mean())


def main():
    head = dict(np.load(os.path.join(cf.ROOT, "results/tissue/head.npz"), allow_pickle=True))
    classes = [str(c) for c in head["classes"]]
    rng = np.random.default_rng(cf.SEED)
    for cohort in ("sr386", "cptac"):
        t = ee.slides(cohort)
        t = t.iloc[rng.permutation(len(t))[:N_SLIDES]]
        rows, full_vecs = [], []
        for r in t.itertuples():
            x, xy, lv0 = ec.read(r.slide_key)
            code = cf.classify(x, head)
            wsi = ee.open_slide(pd.Series(dict(slide_key=r.slide_key, kind=r.kind, path=r.path)))
            for i, c in enumerate(classes):
                w = np.where(code == i)[0]
                for j in rng.permutation(w)[:PER_CLASS]:
                    tile = wsi.read_region((int(xy[j][0]), int(xy[j][1])), 0, (lv0, lv0), read_as="pil")
                    b = black_share(tile)
                    rows.append(dict(slide=r.slide_key, cls=c, black=b, tiles_in_class=len(w), j=int(j)))
                    if b >= FULL:
                        full_vecs.append(x[j])
            wsi.release()
        d = pd.DataFrame(rows)
        print(f"\n##### {cohort}: slides {d.slide.nunique()} tiles read {len(d)}", flush=True)
        tab = d.groupby("cls").agg(read=("black", "size"), some=("black", lambda v: (v >= SOME).mean()), half=("black", lambda v: (v >= .5).mean()), full=("black", lambda v: (v >= FULL).mean()))
        print(tab.round(4).to_string())
        by = d.assign(some=d.black >= SOME).groupby("slide").some.mean()
        print("slides with any black tile in the sample", int((by > 0).sum()), "of", len(by), "share among them, quantiles", by[by > 0].quantile([.5, .9, 1]).round(3).to_dict())
        if not full_vecs:
            print("no fully black tile sampled")
            continue
        v = np.array(full_vecs)
        ref = v.mean(0)
        ref /= np.linalg.norm(ref)
        print("fully black tiles", len(v), "cosine to their mean: min", round(float((v @ ref / np.linalg.norm(v, axis=1)).min()), 5))
        np.save(os.path.join(cf.ROOT, f"results/qc/black_embedding_{cohort}.npy"), ref)
        cos = []
        for s, g in d.groupby("slide"):
            x, _, _ = ec.read(s)
            cos.append(pd.DataFrame(dict(black=g.black.values, cos=x[g.j.values] @ ref / np.linalg.norm(x[g.j.values], axis=1))))
        cos = pd.concat(cos)
        bins = pd.cut(cos.black, [-.001, 0, .05, .25, .5, .99, 1], labels=["0", "<5%", "5-25%", "25-50%", "50-99%", ">=99%"])
        print("cosine to black embedding by black share\n" + cos.groupby(bins, observed=True).cos.describe()[["count", "min", "50%", "max"]].round(3).to_string())


if __name__ == "__main__":
    main()
