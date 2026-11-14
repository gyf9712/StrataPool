#!/usr/bin/env python
"""Fail loudly if a package the pipeline needs cannot be imported."""
import importlib
import sys

failed = []
for name in ["torch", "torchvision", "timm", "transformers", "huggingface_hub", "h5py", "pandas", "sklearn",
             "openslide", "pylibCZIrw.czi", "trident", "conch.open_clip_custom", "gigapath.slide_encoder", "idc_index"]:
    try:
        m = importlib.import_module(name)
        print(f"ok   {name} {getattr(m, '__version__', '')}", flush=True)
    except Exception as e:
        failed.append(name)
        print(f"FAIL {name}: {e!r}", flush=True)
import openslide
print("openslide library", openslide.__library_version__)
print("python", sys.version.split()[0])
sys.exit(1 if failed else 0)
