"""Step ``measure``: per-nucleus gene intensity, one rule for every embryo.

Reads the raw ND2 (never the DAPI recipe), the segment step's masks and its orientation, and writes
``<out>/measure/<embryo_id>.csv.gz`` (one row per nucleus) plus ``<embryo_id>.json`` (every value used).

Per gene g (window and territory rules: :class:`~.config.MeasureConfig`):
  ``<g>``           mean windowed intensity over g's own signal voxels in the nucleus's territory, 0 if none
                    -- the value positivity calls are made on.  Scale: each embryo's own window (option B).
  ``<g>_px``        number of g signal voxels in the territory (how much signal, not how bright)
  ``<g>_raw``       mean RAW intensity inside the nuclear mask (no window).  Only comparable between embryos
                    whose ``<g>`` acquisition settings_key matches (see the sidecar).
The window and tissue use the embryo body only (:func:`body_tissue`); genes with > 0.1% of tissue voxels at the
detector maximum are flagged ``saturated`` in the sidecar (window then cannot recover the top of the range).
Also ``dapi_raw``, centroid (px and um, oriented frame), ``n_voxels``, ``z_bin``.
"""
from __future__ import annotations

import json
import time
from importlib.metadata import version as _v
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from scipy import ndimage
from skimage.filters import threshold_otsu
from skimage.measure import block_reduce

from ..assignment import assign_signal_pixels_2d
from ..imaging import load_embryo
from ..naming import parse_embryo_name
from ..orientation import OrientationSet, apply_orientation
from .acquisition import read_acquisition, settings_key
from .config import PipelineConfig
from .sources import resolve


def panel_of(embryo_id: str) -> list:
    """Genes in channel order (channel i+1 = gene i; channel 0 = DAPI), from the contract name."""
    parts = embryo_id.split("_")
    return parts[parts.index("20X") + 1:]


SATURATION_FLAG = 0.001   # flag a gene when more than this fraction of tissue voxels sit at the detector maximum


def body_tissue(dapi: np.ndarray):
    """DAPI > Otsu, restricted to the embryo body: the largest connected component of the closed tissue MIP.

    Debris outside the embryo can be DAPI-bright and, in a gene channel, saturated; left in, a few dozen specks
    set the top of that gene's window (20261110_4.2v2 tbx5a: q0.999 4091 with debris, 988 without).
    Returns the mask and the fraction of Otsu-tissue voxels kept.
    """
    otsu = dapi > threshold_otsu(dapi[::2, ::4, ::4])
    lab, n = ndimage.label(ndimage.binary_closing(otsu.max(0), iterations=5))
    if n == 0:
        return otsu, 1.0
    sizes = np.bincount(lab.ravel()); sizes[0] = 0
    keep = otsu & (lab == sizes.argmax())[None]
    return keep, float(keep.sum() / max(otsu.sum(), 1))


def _per_label(labels: np.ndarray, values: np.ndarray, n: int):
    """Sum and count of ``values`` per label id (0..n-1) over a flat selection."""
    return (np.bincount(labels, weights=values.astype(np.float64), minlength=n),
            np.bincount(labels, minlength=n))


def measure_one(cfg: PipelineConfig, short_id: str) -> dict:
    mc, sc = cfg.measure, cfg.segmentation
    src = resolve(cfg, short_id)
    out = cfg.out / "measure"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    seg_meta = json.load(open(cfg.out / "segment" / f"{src.embryo_id}.json"))
    ori = OrientationSet.load(cfg.out / "orientation.json")[src.embryo_id]
    if str(ori) != seg_meta["orientation"]:
        raise RuntimeError(f"{short_id}: masks made under {seg_meta['orientation']}, orientation.json now says {ori}; "
                           f"re-run segment")
    masks = np.load(cfg.out / "segment" / f"{src.embryo_id}.npz")["masks"]

    vol = load_embryo(src.nd2, bin_size=sc.bin_size, normalize=False, verbose=False, position=src.position,
                      expected_xy=None, name=parse_embryo_name(Path(f"{src.embryo_id}.nd2")))
    vol = apply_orientation(vol, ori, verbose=False)
    ch = vol.binned_channels
    if ch[sc.nuclei_channel].shape != masks.shape:
        raise RuntimeError(f"{short_id}: volume {ch[sc.nuclei_channel].shape} != masks {masks.shape}")
    genes = panel_of(src.embryo_id)
    missing = [g for i, g in enumerate(genes) if i + 1 not in ch]
    if missing:
        raise RuntimeError(f"{short_id}: panel {genes} but channels {sorted(ch)}")
    xy_um, z_um = vol.binned_voxel.xy_um, vol.binned_voxel.z_um
    acq = read_acquisition(src.nd2)

    dapi = ch[sc.nuclei_channel].astype(np.float32)
    tissue, body_frac = body_tissue(dapi)

    # nucleus geometry (labels are z-consistent after 2d+link + relink)
    lab = masks.ravel()
    sel = np.flatnonzero(lab)
    L = lab[sel].astype(np.intp)
    n = int(L.max()) + 1
    nvox = np.bincount(L, minlength=n)
    ids = np.flatnonzero(nvox)
    zz, yy, xx = np.unravel_index(sel, masks.shape)
    cen = {a: np.bincount(L, weights=c, minlength=n)[ids] / nvox[ids] for a, c in (("z", zz), ("y", yy), ("x", xx))}
    del zz, yy, xx
    t = pd.DataFrame({"embryo_id": src.embryo_id, "short_id": short_id, "nucleus_id": ids,
                      "x": cen["x"], "y": cen["y"], "z_bin": cen["z"], "n_voxels": nvox[ids],
                      "x_um": cen["x"] * xy_um, "y_um": cen["y"] * xy_um, "z_um": cen["z"] * z_um})
    s, c = _per_label(L, dapi.ravel()[sel], n)
    t["dapi_raw"] = s[ids] / c[ids]

    windowed: Dict[str, np.ndarray] = {}
    gmeta = {}
    for i, g in enumerate(genes):
        a = ch[i + 1].astype(np.float32)
        qlo, qhi = mc.window_for(g)
        lo, hi = (float(x) for x in np.quantile(a[tissue], [qlo, qhi]))
        w = np.clip((a - lo) / max(hi - lo, 1e-9), 0, 1).astype(np.float32)
        windowed[g] = w
        s, c = _per_label(L, a.ravel()[sel], n)
        t[f"{g}_raw"] = s[ids] / c[ids]
        sat_level = 4095.0 if a.max() <= 4095 else 65535.0
        sat_frac = float((a[tissue] >= sat_level).mean())
        ak = acq.get(i + 1, {})
        gmeta[g] = dict(channel=i + 1, window_q=[qlo, qhi], window_raw=[lo, hi], dark_q01=float(np.percentile(a, 1)),
                        tissue_q50=float(np.median(a[tissue])), saturated_frac_tissue=sat_frac,
                        saturated=sat_frac > SATURATION_FLAG, acquisition=ak,
                        settings_key=settings_key(ak) if ak else None)
        del a

    def territory_values(sig: np.ndarray, values: Dict[str, np.ndarray]):
        asg = assign_signal_pixels_2d(masks, sig, xy_um=xy_um, max_distance=mc.max_distance_um, verbose=False)
        flat = np.flatnonzero((asg.ravel() > 0) & sig.ravel())
        la = asg.ravel()[flat].astype(np.intp)
        res = {}
        for g, w in values.items():
            s, c = _per_label(la, w.ravel()[flat], n)
            res[g] = (s, c)
        return res, int(sig.sum()), int(flat.size)

    if mc.territory == "per_gene":
        for g, w in windowed.items():
            sig = w > mc.signal_threshold
            res, n_sig, n_kept = territory_values(sig, {g: w})
            s, c = res[g]
            t[g] = np.divide(s[ids], c[ids], out=np.zeros(len(ids)), where=c[ids] > 0)
            t[f"{g}_px"] = c[ids]
            gmeta[g].update(signal_voxels=n_sig, signal_voxels_assigned=n_kept,
                            signal_frac_of_tissue=float((sig & tissue).sum() / tissue.sum()))
    else:  # legacy union: every gene averaged over voxels where ANY gene has signal
        sig = np.zeros(masks.shape, bool)
        for w in windowed.values():
            sig |= w > mc.signal_threshold
        res, n_sig, n_kept = territory_values(sig, windowed)
        for g in genes:
            s, c = res[g]
            t[g] = np.divide(s[ids], c[ids], out=np.zeros(len(ids)), where=c[ids] > 0)
            t[f"{g}_px"] = c[ids]
            gmeta[g].update(signal_voxels=n_sig, signal_voxels_assigned=n_kept)

    t.to_csv(out / f"{src.embryo_id}.csv.gz", index=False)
    ds = lambda x: block_reduce(x.max(0), (2, 2), np.mean).astype(np.float32)  # noqa: E731
    d_lo, d_hi = np.quantile(dapi[tissue], [0.01, 0.999])
    np.savez_compressed(out / f"{src.embryo_id}_mip.npz", dapi=ds(np.clip((dapi - d_lo) / (d_hi - d_lo), 0, 1)),
                        **{g: ds(w) for g, w in windowed.items()}, xy_um=xy_um * 2)
    meta = dict(short_id=short_id, embryo_id=src.embryo_id, version=cfg.version, orientation=str(ori),
                genes=genes, n_nuclei=int(len(t)), shape=list(masks.shape), voxel_um=[xy_um, z_um],
                tissue_frac=float(tissue.mean()), body_frac_of_otsu=body_frac, dapi_acquisition=acq.get(0),
                measure={k: getattr(mc, k) for k in mc.__dataclass_fields__}, gene=gmeta,
                register_embryos=_v("register_embryos"), minutes=round((time.time() - t0) / 60, 1))
    json.dump(meta, open(out / f"{src.embryo_id}.json", "w"), indent=1, default=str)
    return meta
