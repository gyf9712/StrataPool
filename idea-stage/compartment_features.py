#!/usr/bin/env python
"""UNI2-h means per tissue compartment, from public tile features and the NCT head. Protocol: COMPARTMENT_PROTOCOL.md.

Reads the tars without unpacking. Writes data/features/uni2h/compartments.npz: one row per slide, with the mean of all tiles, the four
compartment means, the same means after shuffling labels within the slide, two interface means, class counts and tile counts per block.
"""
import io
import os
import tarfile

import h5py
import numpy as np
from scipy.spatial import cKDTree

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UNI = os.path.join(ROOT, "data/features/uni2h")
SEED = 20261103
MIN_TILES = 10
BLOCKS = {"tumour": ["TUM"], "stroma": ["STR", "MUS"], "immune": ["LYM"], "other": ["NORM", "MUC", "DEB"]}
REACH = 1.5


def classify(x, head):
    z = (x - head["mean"]) / head["scale"]
    return (z @ head["coef"].T + head["intercept"]).argmax(1)


def mean_of(x, mask):
    return x[mask].mean(0) if mask.sum() >= MIN_TILES else np.full(x.shape[1], np.nan)


def interface(xy, tum, host):
    """Tumour tiles near stroma or immune tiles, and the reverse. Neighbours by distance, because tissue pieces need not share a grid."""
    a, b = np.zeros(len(xy), bool), np.zeros(len(xy), bool)
    if not (tum.any() and host.any()):
        return a, b, np.nan
    d = cKDTree(xy).query(xy, k=2)[0][:, 1]
    step = np.median(d)
    a[tum] = cKDTree(xy[host]).query(xy[tum])[0] <= REACH * step
    b[host] = cKDTree(xy[tum]).query(xy[host])[0] <= REACH * step
    return a, b, step


def slide(x, xy, head, classes, rng):
    code = classify(x, head)
    idx = {b: np.isin(code, [classes.index(c) for c in cs]) for b, cs in BLOCKS.items()}
    comp = np.stack([mean_of(x, m) for m in idx.values()])
    used = np.any(list(idx.values()), axis=0)
    # Same tiles and block sizes, labels shuffled among the tiles the blocks use.
    label = np.full(len(x), -1)
    for i, m in enumerate(idx.values()):
        label[m] = i
    label[used] = rng.permutation(label[used])
    null = np.stack([mean_of(x, label == i) for i in range(len(idx))])
    a, b, step = interface(xy, idx["tumour"], idx["stroma"] | idx["immune"])
    return dict(all=x.mean(0), comp=comp, null=null, iface=np.stack([mean_of(x, a), mean_of(x, b)]), counts=np.bincount(code, minlength=len(classes)), block_tiles=[m.sum() for m in idx.values()], iface_tiles=[a.sum(), b.sum()], step=step)


def main():
    head = dict(np.load(os.path.join(ROOT, "results/tissue/head.npz"), allow_pickle=True))
    classes = [str(c) for c in head["classes"]]
    rng = np.random.default_rng(SEED)
    names, out, shown = [], [], False
    for project in ("TCGA-READ", "TCGA-COAD"):
        with tarfile.open(os.path.join(UNI, "TCGA", f"{project}.tar.gz"), "r:gz") as tar:
            for m in tar:
                if not m.name.endswith(".h5"):
                    continue
                with h5py.File(io.BytesIO(tar.extractfile(m).read()), "r") as f:
                    if not shown:
                        print("h5 keys", {k: f[k].shape for k in f}, "coords attrs", {k: v for k, v in f["coords"].attrs.items() if k != "name"}, "annots values", np.unique(f["annots"][:])[:10], flush=True)
                        shown = True
                    x, xy = np.squeeze(f["features"][:]).astype(np.float32), np.squeeze(f["coords"][:]).astype(np.float64)
                assert len(x) == len(xy), m.name
                names.append(os.path.basename(m.name)[:-3])
                out.append(slide(x, xy, head, classes, rng))
                if len(names) % 100 == 0:
                    print(project, len(names), flush=True)
    np.savez(os.path.join(UNI, "compartments.npz"), names=np.array(names), classes=np.array(classes), blocks=np.array(list(BLOCKS)), **{k: np.array([o[k] for o in out], np.float32 if k in ("all", "comp", "null", "iface") else np.float64) for k in out[0]})
    print("saved", len(names))


if __name__ == "__main__":
    main()
