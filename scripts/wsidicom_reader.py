#!/usr/bin/env python
"""TRIDENT WSI backend for CPTAC DICOM series, which OpenSlide cannot decode.

wsidicom takes a location in the pixels of the requested level, while TRIDENT passes
level-0 coordinates, so read_region converts. Levels are the pyramid levels actually
stored in the series; resampled levels are not synthesized.

wsidicom raises on a region past the level edge, where segmentation tiles routinely end, so the
part outside is filled white. Handles are per process: a forked DataLoader worker reopens the
series rather than sharing the parent's file offset.
"""
import os
from typing import Any, Tuple

import numpy as np
from PIL import Image
from trident.wsi_objects.CZIWSI import CZIWSI
from trident.wsi_objects.WSI import WSI, ReadMode
from wsidicom import WsiDicom


class ForkSafeCZIWSI(CZIWSI):
    """CZIWSI that reopens its file in a forked DataLoader worker."""

    def __init__(self, slide_path: str, **kwargs: Any) -> None:
        self._pid = os.getpid()
        super().__init__(slide_path, **kwargs)

    def read_region(self, location, level, size, read_as: ReadMode = "pil"):
        if self._pid != os.getpid():
            # Drop without closing: the handle belongs to the parent process.
            self._ctx, self.img, self._initialized = None, None, False
            self._pid = os.getpid()
        return super().read_region(location, level, size, read_as)


class WsiDicomWSI(WSI):
    def __init__(self, slide_path: str, **kwargs: Any) -> None:
        self.img = None
        self._pid = None
        super().__init__(slide_path, **kwargs)

    def release(self) -> None:
        if self.img is not None:
            try:
                self.img.close()
            except Exception:
                pass
            self.img = None
        self._initialized = False

    def _lazy_initialize(self) -> None:
        super()._lazy_initialize()
        if self._initialized:
            return
        self.img = WsiDicom.open(self.slide_path)
        self.dimensions = (int(self.img.size.width), int(self.img.size.height))
        self.width, self.height = self.dimensions
        sizes = {int(l.level): (int(l.size.width), int(l.size.height)) for l in self.img.levels}
        self._levels = sorted(sizes)
        self.level_downsamples = tuple(float(2 ** l) for l in self._levels)
        self.level_count = len(self._levels)
        self.level_dimensions = tuple(sizes[l] for l in self._levels)
        self._pid = os.getpid()
        self.properties = None
        if self.mpp is None:
            self.mpp = float(self.img.mpp.width)
        self.mag = self._fetch_magnification()
        self._initialized = True

    def _fetch_mpp(self, custom_mpp_keys=None) -> float:
        self._ensure_open()
        return float(self.img.mpp.width)

    def read_region(self, location: Tuple[int, int], level: int, size: Tuple[int, int], read_as: ReadMode = "pil"):
        if self._pid != os.getpid():
            self.img, self._initialized = None, False
        self._ensure_open()
        if level < 0 or level >= self.level_count:
            raise ValueError(f"Invalid level={level}. Must be in [0, {self.level_count - 1}].")
        d = self.level_downsamples[level]
        x, y = int(location[0] / d), int(location[1] / d)
        w, h = int(size[0]), int(size[1])
        level_w, level_h = self.level_dimensions[level]
        x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, level_w), min(y + h, level_h)
        im = Image.new("RGB", (w, h), "white")
        if x1 > x0 and y1 > y0:
            im.paste(self.img.read_region((x0, y0), self._levels[level], (x1 - x0, y1 - y0)).convert("RGB"), (x0 - x, y0 - y))
        if read_as == "pil":
            return im
        if read_as == "numpy":
            return np.asarray(im)
        raise ValueError(f"Invalid `read_as` value: {read_as}. Must be 'pil' or 'numpy'.")

    def get_dimensions(self) -> Tuple[int, int]:
        self._ensure_open()
        return self.dimensions

    def get_thumbnail(self, size: Tuple[int, int]) -> Image.Image:
        self._ensure_open()
        return self.img.read_thumbnail(tuple(int(s) for s in size)).convert("RGB")
