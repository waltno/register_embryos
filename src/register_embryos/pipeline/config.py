"""Pipeline configuration: one JSON file, one frozen set of rules for every embryo."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class MultiPosition:
    """A multi-position ND2 whose stage positions are separate embryos (``<date>_<num>v<k>``)."""
    nd2: str
    date: str
    embryo_num: str
    channels: Tuple[str, ...]
    positions: Dict[str, str]  # "v0" -> genotype


@dataclass(frozen=True)
class SegmentationConfig:
    nuclei_channel: int = 0
    bin_size: int = 3
    haze_sigma_px: Optional[float] = 60.0      # per-plane gaussian background removed before windowing; None = off
    window_otsu_mult: Tuple[float, float] = (0.5, 3.0)  # DAPI window = mult x Otsu of the (haze-removed) volume
    clahe: Optional[Tuple[int, float]] = (64, 0.01)    # (kernel px, clip limit); None = off
    diameter: Optional[float] = None           # Cellpose diameter (px); None = model default
    link_iou: float = 0.25                     # 2d+link IoU threshold (register_embryos default)
    relink_overlap: float = 0.5                # merge unlinked labels in adjacent bins overlapping >= this of the smaller


@dataclass(frozen=True)
class MeasureConfig:
    """Gene intensity, identical for every embryo (decided 2026-12-10: option B, each embryo's own window).

    Window: per embryo and gene, quantiles of the raw binned channel inside the tissue (DAPI > Otsu); voxels are
    mapped to [0, 1] by it, so everything below the lower quantile is 0 before any averaging.  Raw brightness is
    not comparable across embryos (acquisition settings differ), so no cross-embryo window is used.
    Territory: per gene -- a voxel counts for gene g only where g itself clears signal_threshold, and is given
    to the nearest nucleus in its z-bin within max_distance_um.  No coupling between channels or panels.
    """
    window_q: Tuple[float, float] = (0.90, 0.999)
    window_q_gene: Dict[str, Tuple[float, float]] = field(default_factory=lambda: {"pax2a": (0.80, 0.995)})
    signal_threshold: float = 0.05
    territory: str = "per_gene"                  # "per_gene" | "union" (legacy, couples channels)
    max_distance_um: Optional[float] = 15.0      # signal further than this from any nucleus in its bin is dropped

    def window_for(self, gene: str) -> Tuple[float, float]:
        return tuple(self.window_q_gene.get(gene, self.window_q))


@dataclass(frozen=True)
class RegisterConfig:
    """Registration (see pipeline/register.py).  User 2026-12-10: OT default, no rotation cap, R4 WT only.
    Default fit is ``ot_midlock`` (DAPI midline sets rotation + left-right; OT solves AP + depth): it ties the old
    locked ICP on held-out genes across 14 references x 13 embryos (median rho +0.005, 119/222), while free OT
    ("rot") and the top-15% R4 both lost.  R4 is therefore off by default (``refine_cohorts=()``) until the
    feature-augmented redesign beats it; set ``refine_cohorts=("wt",)`` to turn the current version on."""
    reference: str = "20260505_1.5"
    mip_ds: int = 3
    surface_side: str = "all"                # "all" (alpha-shape surface) | "dorsal" (upper face only)
    surface_um: float = 15.0
    surface_alpha: float = 1.0 / 500.0
    surface_voxel_um: float = 15.0
    method: str = "ot_midlock"                    # "rot" (free robust OT) | "ot_midlock" (OT, midline-locked) | "icp_midlock" (previous rule, baseline)
    inplane_only: bool = True
    with_scale: bool = False
    max_scale: float = 1.15
    ot_max_points: int = 1500
    icp_corr_um: float = 80.0
    refine_channels: Tuple[str, ...] = ("wt1a", "hand2")
    refine_cohorts: Tuple[str, ...] = ()
    refine_top_frac: float = 0.15
    ap_genes: Tuple[str, ...] = ("wt1a", "tbx1", "tbx5a", "tcf21")   # AP-asymmetric genes for the R1 check


@dataclass(frozen=True)
class PipelineConfig:
    version: str
    out_root: Path
    fig_root: Path
    nd2_dirs: Dict[str, str]
    embryos: List[str]
    multi_position: Optional[MultiPosition] = None
    segmentation: SegmentationConfig = field(default_factory=SegmentationConfig)
    measure: MeasureConfig = field(default_factory=MeasureConfig)
    register: RegisterConfig = field(default_factory=RegisterConfig)
    source: Optional[Path] = None

    @property
    def out(self) -> Path:
        return Path(self.out_root) / self.version

    @property
    def figs(self) -> Path:
        return Path(self.fig_root) / self.version


def load_config(path: str | Path) -> PipelineConfig:
    path = Path(path)
    raw = json.load(open(path))
    mp = raw.get("multi_position")
    seg = {k: v for k, v in raw.get("segmentation", {}).items() if not k.startswith("_")}
    for k in ("window_otsu_mult", "clahe"):
        if seg.get(k) is not None:
            seg[k] = tuple(seg[k])
    unknown = set(seg) - set(SegmentationConfig.__dataclass_fields__)
    if unknown:
        raise ValueError(f"{path}: unknown segmentation keys {sorted(unknown)}")
    mc = {k: v for k, v in raw.get("measure", {}).items() if not k.startswith("_")}
    if "window_q" in mc:
        mc["window_q"] = tuple(mc["window_q"])
    if "window_q_gene" in mc:
        mc["window_q_gene"] = {g: tuple(q) for g, q in mc["window_q_gene"].items()}
    unknown = set(mc) - set(MeasureConfig.__dataclass_fields__)
    if unknown:
        raise ValueError(f"{path}: unknown measure keys {sorted(unknown)}")
    if mc.get("territory", "per_gene") not in ("per_gene", "union"):
        raise ValueError(f"{path}: measure.territory must be 'per_gene' or 'union'")
    rg = {k: v for k, v in raw.get("register", {}).items() if not k.startswith("_")}
    for k in ("refine_channels", "refine_cohorts", "ap_genes"):
        if k in rg:
            rg[k] = tuple(rg[k])
    unknown = set(rg) - set(RegisterConfig.__dataclass_fields__)
    if unknown:
        raise ValueError(f"{path}: unknown register keys {sorted(unknown)}")
    return PipelineConfig(
        version=raw["version"], out_root=Path(raw["out_root"]), fig_root=Path(raw["fig_root"]),
        nd2_dirs=raw["nd2_dirs"], embryos=list(raw["embryos"]),
        multi_position=MultiPosition(nd2=mp["nd2"], date=mp["date"], embryo_num=mp["embryo_num"],
                                     channels=tuple(mp["channels"]), positions=dict(mp["positions"])) if mp else None,
        segmentation=SegmentationConfig(**seg), measure=MeasureConfig(**mc), register=RegisterConfig(**rg), source=path,
    )
