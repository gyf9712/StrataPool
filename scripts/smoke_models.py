#!/usr/bin/env python
"""Run real weights through every model on GPU and check output shapes.

Writes docs/MODEL_SMOKE.tsv. Patch encoders go through TRIDENT, the path feature
extraction will use. The GigaPath slide encoder is also compared with its checkpoint,
because a failed load there can leave random weights without raising.
"""
import csv
import os
import sys
import traceback

import h5py
import numpy as np
import timm
import torch
from huggingface_hub import hf_hub_download
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GIGAPATH = "prov-gigapath/prov-gigapath"
TITAN = "MahmoodLab/TITAN"
DEMO = "TCGA_demo_features/TCGA-PC-A5DK-01Z-00-DX1.C2D3BC09-411F-46CF-811B-FDBA7C2A295B.h5"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def revision(repo):
    with open(os.path.join(ROOT, "models", "MANIFEST.tsv"), newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["repo"] == repo and r["status"] == "READY":
                return r["revision"]
    raise RuntimeError(f"{repo} is not READY in models/MANIFEST.tsv")


def check_shape(t, dim):
    if t.shape[-1] != dim or not torch.isfinite(t).all():
        raise RuntimeError(f"shape {tuple(t.shape)}, expected last dim {dim}, or non-finite values")
    return f"shape {tuple(t.shape)}"


def trident_encoder(name, patch_px, dim):
    from trident.patch_encoder_models.load import encoder_factory
    enc = encoder_factory(name).to(device).eval()
    pixels = np.random.randint(0, 255, (patch_px, patch_px, 3), dtype=np.uint8)
    x = torch.stack([enc.eval_transforms(Image.fromarray(pixels))] * 2).to(device)
    with torch.autocast("cuda", dtype=enc.precision, enabled=enc.precision != torch.float32), torch.inference_mode():
        return check_shape(enc(x).float(), dim)


def feather(name, dim, feat_dim):
    from trident.slide_encoder_models.load import encoder_factory
    enc = encoder_factory(name).to(device).eval()
    with torch.inference_mode():
        return check_shape(enc({"features": torch.randn(1, 500, feat_dim, device=device)}, device=device), dim)


def conch15_paths_agree():
    """TITAN needs features from the same CONCH v1.5 weights that TRIDENT's conch_v15 loads."""
    from transformers import AutoModel
    from trident.patch_encoder_models.load import encoder_factory
    titan_model = AutoModel.from_pretrained(TITAN, trust_remote_code=True, revision=revision(TITAN))
    bundled, _ = titan_model.return_conch()
    bundled = bundled.to(device).eval()
    # conchv1_5 itself is still gated for this account, so TRIDENT loads the copy bundled with TITAN.
    weights = hf_hub_download(TITAN, "conch_v1_5_pytorch_model.bin", revision=revision(TITAN))
    enc = encoder_factory("conch_v15", weights_path=weights).to(device).eval()
    pixels = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
    x = enc.eval_transforms(Image.fromarray(pixels))[None].to(device)
    with torch.inference_mode():
        a, b = bundled(x).float(), enc(x).float()
    gap = (a - b).abs().max().item()
    if gap > 1e-3:
        raise RuntimeError(f"bundled and TRIDENT CONCH v1.5 differ, max abs diff {gap:.4g}")
    return f"max abs diff {gap:.2e}, " + check_shape(b, 768)


def gigapath_tile():
    m = timm.create_model(f"hf_hub:{GIGAPATH}", pretrained=True).to(device).eval()
    with torch.inference_mode():
        return check_shape(m(torch.rand(2, 3, 224, 224, device=device)), 1536)


def gigapath_slide():
    import gigapath.slide_encoder as se
    m = se.create_model(f"hf_hub:{GIGAPATH}", "gigapath_slide_enc12l768d", 1536).to(device).eval()
    ckpt = torch.load(hf_hub_download(GIGAPATH, "slide_encoder.pth", revision=revision(GIGAPATH)),
                      map_location="cpu", weights_only=True)["model"]
    own = m.state_dict()
    shared = [k for k in ckpt if k in own and own[k].shape == ckpt[k].shape]
    same = sum(torch.equal(own[k].cpu(), ckpt[k]) for k in shared)
    if not shared or same < 0.9 * len(ckpt):
        raise RuntimeError(f"only {same} of {len(ckpt)} checkpoint tensors match the loaded model")
    xy = torch.stack(torch.meshgrid(torch.arange(32), torch.arange(32), indexing="ij"), -1).reshape(-1, 2) * 256
    with torch.autocast("cuda", dtype=torch.float16), torch.inference_mode():
        out = m(torch.randn(1, xy.shape[0], 1536, device=device), xy[None].float().to(device))
    out = out[0] if isinstance(out, (list, tuple)) else out
    return f"{same}/{len(ckpt)} tensors match, " + check_shape(out, 768)


def titan():
    from transformers import AutoModel
    rev = revision(TITAN)
    m = AutoModel.from_pretrained(TITAN, trust_remote_code=True, revision=rev).to(device).eval()
    conch, _ = m.return_conch()
    conch = conch.to(device).eval()
    with torch.inference_mode():
        patch = check_shape(conch(torch.rand(2, 3, 448, 448, device=device)), 768)
    with h5py.File(hf_hub_download(TITAN, DEMO, revision=rev), "r") as f:
        feats = torch.from_numpy(f["features"][:]).to(device)
        coords = torch.from_numpy(f["coords"][:]).to(device)
        lv0 = f["coords"].attrs["patch_size_level0"]
    with torch.autocast("cuda", dtype=torch.float16), torch.inference_mode():
        slide = m.encode_slide_from_patch_features(feats, coords, lv0)
    if feats.reshape(-1, 768).shape[0] < 2:
        raise RuntimeError(f"demo features look empty: {tuple(feats.shape)}")
    return f"conch_v1_5 {patch}; demo features {tuple(feats.shape)}, lv0 {lv0}, slide " + check_shape(slide, 768)


rows, failed = [], 0
print("device", device, torch.cuda.get_device_name(0) if torch.cuda.is_available() else "", flush=True)
if not torch.cuda.is_available():
    sys.exit("no GPU visible to this job")
for name, fn in (("UNI2-h", lambda: trident_encoder("uni_v2", 256, 1536)),
                 ("Virchow2", lambda: trident_encoder("virchow2", 224, 2560)),
                 ("CONCH v1", lambda: trident_encoder("conch_v1", 512, 512)),
                 ("GigaPath tile (TRIDENT)", lambda: trident_encoder("gigapath", 256, 1536)),
                 ("CONCH v1.5 TRIDENT vs TITAN bundle", conch15_paths_agree),
                 ("FEATHER CONCH v1.5", lambda: feather("feather", 512, 768)),
                 ("FEATHER UNI2-h", lambda: feather("feather_uni_v2", 512, 1536)),
                 ("GigaPath tile", gigapath_tile), ("GigaPath slide", gigapath_slide), ("TITAN", titan)):
    try:
        rows.append((name, "PASS", fn()))
    except Exception as e:
        traceback.print_exc()
        failed += 1
        rows.append((name, "FAIL", repr(e)[:300].replace("\n", " ")))
    print(*rows[-1], sep="\t", flush=True)
with open(os.path.join(ROOT, "docs", "MODEL_SMOKE.tsv"), "w", newline="") as f:
    w = csv.writer(f, delimiter="\t")
    w.writerow(["model", "status", "detail"])
    w.writerows(rows)
sys.exit(1 if failed else 0)
