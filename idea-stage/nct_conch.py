#!/usr/bin/env python
"""CONCH v1.5 concept directions from NCT-CRC tile labels, which come from no TCGA patient or report.

NCT tiles are 224 px at 0.5 um/px, half the field of our 512 px tiles. Four tiles of one class are joined
into a 448 px mosaic, so the scale matches at the cost of visible seams. Directions come from
Sigma^-1 (mu_class - mu_rest), fit on the 100k set; the 7k set from other patients checks them.
Writes results/idea_pilot/nct_directions.npz.
"""
import os

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset
from trident.patch_encoder_models.load import encoder_factory

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data/raw/nct_crc")
OUT = os.path.join(ROOT, "results/idea_pilot")
PER_CLASS = {"train": 2000, "val": 300}
SEED = 20261103


class Mosaics(Dataset):
    def __init__(self, root, n, transform, seed):
        rng = np.random.default_rng(seed)
        self.classes = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
        self.items, self.transform = [], transform
        for c, name in enumerate(self.classes):
            files = sorted(os.path.join(root, name, f) for f in os.listdir(os.path.join(root, name)))
            for _ in range(n):
                self.items.append((c, rng.choice(files, 4, replace=len(files) < 4)))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        c, files = self.items[i]
        canvas = Image.new("RGB", (448, 448))
        for k, f in enumerate(files):
            canvas.paste(Image.open(f).convert("RGB").resize((224, 224)), ((k % 2) * 224, (k // 2) * 224))
        return self.transform(canvas), c


@torch.inference_mode()
def encode(enc, root, n, device, seed):
    data = Mosaics(root, n, enc.eval_transforms, seed)
    xs, ys = [], []
    for img, y in DataLoader(data, batch_size=128, num_workers=7, pin_memory=True):
        with torch.autocast("cuda", dtype=torch.float16):
            xs.append(enc(img.to(device)).float().cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(xs), np.concatenate(ys), data.classes


def main():
    device = "cuda:0"
    enc = encoder_factory("conch_v15", weights_path=hf_hub_download("MahmoodLab/TITAN", "conch_v1_5_pytorch_model.bin")).to(device).eval()
    xtr, ytr, classes = encode(enc, os.path.join(RAW, "NCT-CRC-HE-100K-NONORM"), PER_CLASS["train"], device, SEED)
    xva, yva, cv = encode(enc, os.path.join(RAW, "CRC-VAL-HE-7K"), PER_CLASS["val"], device, SEED + 1)
    assert classes == cv
    mu, sd = xtr.mean(0), xtr.std(0).mean()
    Z, Zv = (xtr - mu) / sd, (xva - mu) / sd
    S = np.cov(Z.T) + 0.1 * np.eye(Z.shape[1])
    W = []
    for c, name in enumerate(classes):
        w = np.linalg.solve(S, Z[ytr == c].mean(0) - Z[ytr != c].mean(0))
        w /= np.linalg.norm(w)
        W.append(w)
        print(f"{name}: AUC on other patients {roc_auc_score(yva == c, Zv @ w):.3f}", flush=True)
    W = np.array(W)
    keep = [c for c, n in enumerate(classes) if n != "BACK"]
    print("direction cosine matrix without BACK\n", classes, "\n", np.round(W[keep] @ W[keep].T, 2))
    # W_all, mu and sd let build-time tile labels be computed for the spatial pilot.
    np.savez(os.path.join(OUT, "nct_directions.npz"), W=W[keep], classes=np.array(classes)[keep], W_all=W, classes_all=np.array(classes), mu=mu, sd=sd)


if __name__ == "__main__":
    main()
