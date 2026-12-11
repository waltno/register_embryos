"""Step ``segment``: DAPI recipe -> Cellpose (2d+link) -> uniform re-linking, for one embryo.

Writes ``<out>/segment/<embryo_id>.npz`` (masks uint32, (Z, Y, X) at the config bin size) and
``<out>/segment/<embryo_id>.json`` (every value used, package version, Cellpose version, counts).
Orientation comes from ``<out>/orientation.json`` (written by the orient step), never from the caller.
"""
from __future__ import annotations

import json
import time
from importlib.metadata import version as _v

import numpy as np

from pathlib import Path

from ..imaging import load_embryo
from ..naming import parse_embryo_name
from ..orientation import OrientationSet, apply_orientation
from ..segmentation import segment_embryo
from .config import PipelineConfig
from .preprocess import preprocess_dapi
from .relink import relink
from .sources import resolve


def segment_one(cfg: PipelineConfig, short_id: str, gpu: bool = True) -> dict:
    sc = cfg.segmentation
    src = resolve(cfg, short_id)
    out = cfg.out / "segment"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ori = OrientationSet.load(cfg.out / "orientation.json")[src.embryo_id]
    # name from the pipeline's contract id, never the raw file name (multi-position files are not on the spec)
    vol = load_embryo(src.nd2, bin_size=sc.bin_size, normalize=True, verbose=False, position=src.position,
                      expected_xy=None, name=parse_embryo_name(Path(f"{src.embryo_id}.nd2")))
    vol = apply_orientation(vol, ori, verbose=False)
    pre, used = preprocess_dapi(vol.binned_channels[sc.nuclei_channel], sc)
    vc = vol.replace_channels({**vol.binned_channels, sc.nuclei_channel: pre}, note=f"pipeline {cfg.version} DAPI recipe")
    seg = segment_embryo(vc, mode="2d+link", nuclei_channel=sc.nuclei_channel, gpu=gpu, diameter=sc.diameter,
                         save_masks=False, verbose=False)
    masks, rl = relink(seg.nuclear_masks, sc.relink_overlap)
    np.savez_compressed(out / f"{src.embryo_id}.npz", masks=masks.astype(np.uint32))
    meta = dict(short_id=short_id, embryo_id=src.embryo_id, version=cfg.version, orientation=str(ori),
                bin_size=sc.bin_size, voxel_um=[vol.binned_voxel.xy_um, vol.binned_voxel.z_um], shape=list(masks.shape),
                **used, segmentation={k: getattr(sc, k) for k in sc.__dataclass_fields__},
                n_nuclei_2dlink=rl["n_before"], relink_pairs=rl["n_pairs"], n_nuclei=rl["n_after"],
                register_embryos=_v("register_embryos"), cellpose=_v("cellpose"), minutes=round((time.time() - t0) / 60, 1))
    json.dump(meta, open(out / f"{src.embryo_id}.json", "w"), indent=1, default=str)
    return meta
