"""Sky-imager preprocessing from solar all-sky-imager practice.

SkyClean: fills pixels of FIXED obstructions (lightning rod, camera housing,
dark spot) from the nearest real sky pixel, so the network sees sky there
instead of the same objects in every frame. The obstruction mask is computed
from the data itself (runs/prep/obstruction_mask_256.png): pixels whose edges
are strong and present in almost every image.

Picklable (macOS DataLoader workers use spawn): only stores the mask path and
builds index tables lazily per image size.
"""
from __future__ import annotations

import numpy as np
from PIL import Image


class SkyClean:
    def __init__(self, mask_path: str, feather: float = 1.0):
        self.mask_path, self.feather = str(mask_path), feather
        self._cache = {}

    def __getstate__(self):
        return {"mask_path": self.mask_path, "feather": self.feather, "_cache": {}}

    def _tables(self, size):
        if size not in self._cache:
            from scipy import ndimage as ndi
            m = Image.open(self.mask_path).convert("L").resize(size, Image.NEAREST)
            m = np.asarray(m) > 127
            # nearest real-sky pixel for every masked one (the black border outside the circle is no source)
            h, w = m.shape; yy, xx = np.mgrid[0:h, 0:w]
            outside = np.hypot(yy - (h - 1) / 2, xx - (w - 1) / 2) > 0.97 * min(h, w) / 2
            _, (iy, ix) = ndi.distance_transform_edt(m | outside, return_indices=True)
            soft = ndi.gaussian_filter(m.astype(np.float32), self.feather)[..., None] if self.feather else m[..., None]
            self._cache[size] = (m, iy, ix, np.clip(soft * 1.5, 0, 1))
        return self._cache[size]

    def __call__(self, img: Image.Image) -> Image.Image:
        m, iy, ix, soft = self._tables(img.size)
        a = np.asarray(img)
        filled = a[iy, ix]
        out = (a * (1 - soft) + filled * soft).astype(np.uint8)
        return Image.fromarray(out)


class ZenithZoom:
    """Crop the central part of the sky disc (fraction `frac` of the diameter) and scale it back up.

    Meteorological cue: Altocumulus cloudlets span 1-5 deg of sky, Stratocumulus > 5 deg (WMO cloud atlas).
    At 288 px a 2-deg cloudlet is only ~6 px across the full disc, so a zoomed zenith view gives the
    network ~1/frac more pixels per cloudlet where the fisheye distortion is smallest. Apply AFTER
    SkyClean (its mask is in full-disc coordinates)."""
    def __init__(self, frac: float = 0.62):
        self.frac = frac

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        cw, ch = w * self.frac, h * self.frac
        box = ((w - cw) / 2, (h - ch) / 2, (w + cw) / 2, (h + ch) / 2)
        return img.resize((w, h), Image.BICUBIC, box=box)
