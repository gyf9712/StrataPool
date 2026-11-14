#!/usr/bin/env python
"""Nine-class CRC tissue head on UNI2-h: trained on NCT-CRC-HE-100K-NONORM, tested on CRC-VAL-HE-7K.

Both are 224 px tiles at 0.5 um/px, the scale of our 256 grid. The test set comes from other
patients but is colour-normalised, so its score does not cover stain shift; check slides by eye.
Writes results/tissue/head.npz for build_spatial.py.
"""
import os

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from trident.patch_encoder_models.load import encoder_factory

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data/raw/nct_crc")
OUT = os.path.join(ROOT, "results/tissue")


@torch.inference_mode()
def encode(enc, folder, name, device):
    cache = os.path.join(OUT, f"{name}.npz")
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        return z["x"], z["y"], list(z["classes"])
    data = ImageFolder(folder, transform=enc.eval_transforms)
    loader = DataLoader(data, batch_size=256, num_workers=7, pin_memory=True)
    xs, ys = [], []
    for i, (img, y) in enumerate(loader):
        with torch.autocast("cuda", dtype=torch.float16):
            xs.append(enc(img.to(device)).float().cpu().numpy())
        ys.append(y.numpy())
        if i % 50 == 0:
            print(name, i * 256, "of", len(data), flush=True)
    x, y = np.concatenate(xs), np.concatenate(ys)
    np.savez(cache, x=x, y=y, classes=np.array(data.classes))
    return x, y, data.classes


def main():
    os.makedirs(OUT, exist_ok=True)
    device = "cuda:0"
    enc = encoder_factory("uni_v2").to(device).eval()
    xtr, ytr, classes = encode(enc, os.path.join(RAW, "NCT-CRC-HE-100K-NONORM"), "train", device)
    xva, yva, val_classes = encode(enc, os.path.join(RAW, "CRC-VAL-HE-7K"), "val", device)
    assert classes == val_classes, (classes, val_classes)
    print("train", xtr.shape, "val", xva.shape, classes, flush=True)
    scaler = StandardScaler().fit(xtr)
    clf = LogisticRegression(C=0.1, max_iter=500).fit(scaler.transform(xtr), ytr)
    pred = clf.predict(scaler.transform(xva))
    print(classification_report(yva, pred, target_names=classes, digits=3))
    print("rows true, columns predicted\n", classes, "\n", confusion_matrix(yva, pred))
    np.savez(os.path.join(OUT, "head.npz"), coef=clf.coef_, intercept=clf.intercept_, mean=scaler.mean_, scale=scaler.scale_, classes=np.array(classes))
    print("head saved")


if __name__ == "__main__":
    main()
