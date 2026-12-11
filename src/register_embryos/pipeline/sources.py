"""Resolve a short embryo id (``20260505_1.5``, ``20261110_4.2v1``) to its ND2 file, stage position and contract name."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .config import PipelineConfig


@dataclass(frozen=True)
class EmbryoSource:
    short_id: str
    embryo_id: str          # register_embryos contract name (keys every table)
    nd2: Path
    position: Optional[int]  # stage position in a multi-position ND2, else None


def resolve(cfg: PipelineConfig, short_id: str) -> EmbryoSource:
    mp = cfg.multi_position
    if mp and short_id.startswith(f"{mp.date}_{mp.embryo_num}v"):
        v = short_id[len(f"{mp.date}_{mp.embryo_num}"):]
        if v not in mp.positions:
            raise KeyError(f"{short_id}: position {v} not in config multi_position.positions")
        eid = f"{short_id}_{mp.positions[v]}_12s_dorsal_20X_{'_'.join(mp.channels)}"
        return EmbryoSource(short_id, eid, Path(mp.nd2), int(v[1:]))
    hits = sorted(p for d in cfg.nd2_dirs.values() for p in Path(d).glob(f"{short_id}_*.nd2"))
    if len(hits) != 1:
        raise FileNotFoundError(f"{short_id}: expected exactly one ND2 in nd2_dirs, found {[h.name for h in hits]}")
    return EmbryoSource(short_id, hits[0].stem, hits[0], None)
