"""DAPI preprocessing for segmentation: one parameterised recipe, identical for every embryo.

Order: optional per-plane haze removal (gaussian background, sigma >> nucleus so packed nuclei survive) ->
window [a x Otsu, b x Otsu] of the resulting volume -> optional per-plane CLAHE.
Why Otsu-relative: on these stacks Otsu separates background from nuclei, and the hand-set windows that the
earlier masks used sat at ~0.5-0.6 x Otsu (low) and ~2.6-3.1 x Otsu (high).  A quantile window taken inside the
Otsu mask instead starts at the median of the brightest 1-5% of voxels and blacks out dim, densely packed nuclei.
Used for the masks only; every intensity measurement uses the raw volume.
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from scipy import ndimage
from skimage.exposure import equalize_adapthist
from skimage.filters import threshold_otsu

from .config import SegmentationConfig


def preprocess_dapi(d: np.ndarray, cfg: SegmentationConfig) -> Tuple[np.ndarray, Dict[str, float]]:
    """``(Z, Y, X)`` normalised DAPI -> float32 image for Cellpose, plus the values used (for the sidecar)."""
    x = d.astype(np.float32)
    if cfg.haze_sigma_px:
        x = np.stack([np.clip(s - ndimage.gaussian_filter(s, cfg.haze_sigma_px), 0, None) for s in x])
    otsu = float(threshold_otsu(x[::2, ::4, ::4]))
    lo, hi = cfg.window_otsu_mult[0] * otsu, min(cfg.window_otsu_mult[1] * otsu, float(x.max()))
    x = np.clip((x - lo) / max(hi - lo, 1e-9), 0, 1)
    if cfg.clahe:
        k, clip = cfg.clahe
        x = np.stack([equalize_adapthist(s, kernel_size=int(k), clip_limit=float(clip)) for s in x])
    return x.astype(np.float32), {"otsu": otsu, "window_lo": lo, "window_hi": hi}
