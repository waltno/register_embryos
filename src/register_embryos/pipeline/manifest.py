"""Step ``manifest``: one row per embryo -- ND2, stage position, cohort, gene panel, voxel size, frame, depth."""
from __future__ import annotations

import pandas as pd

from .config import PipelineConfig
from .sources import resolve


def build_manifest(cfg: PipelineConfig) -> pd.DataFrame:
    from nd2reader import ND2Reader
    rows = []
    for s in cfg.embryos:
        src = resolve(cfg, s)
        with ND2Reader(str(src.nd2)) as r:
            sz, md = r.sizes, r.metadata
            zs = [z for z in (md.get("z_coordinates") or [])][: sz.get("z", 1)]
        import numpy as np
        steps = np.abs(np.diff(np.asarray(zs, float)))
        z_um = float(np.median(steps[steps > 0])) if steps.size and (steps > 0).any() else float("nan")
        parts = src.embryo_id.split("_")
        genes = parts[parts.index("20X") + 1:]
        flags = []
        if sz["x"] != 1024 or sz["y"] != 1024:
            flags.append(f"frame {sz['x']}x{sz['y']}")
        if sz.get("c", 1) != len(genes) + 1:
            flags.append(f"{sz.get('c', 1)} channels vs {len(genes)} genes + DAPI")
        rows.append(dict(short_id=s, embryo_id=src.embryo_id, cohort=parts[2], date=parts[0], nd2=str(src.nd2),
                         position=src.position, genes="|".join(genes), n_channels=sz.get("c", 1),
                         frame_px=sz["x"], px_um=float(md["pixel_microns"]), z_um=round(z_um, 4), n_z=sz.get("z", 1),
                         depth_um=round(sz.get("z", 1) * z_um, 1), flags="; ".join(flags)))
    df = pd.DataFrame(rows)
    cfg.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(cfg.out / "manifest.csv", index=False)
    return df
