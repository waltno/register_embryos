"""Uniform, config-driven HCR pipeline: every embryo processed by exactly the same rules.

One JSON config (see ``config.PipelineConfig``) fixes every parameter; no step accepts a per-embryo
or per-cohort override.  Steps, each re-runnable on its own and writing under ``<out_root>/<version>``:

    manifest   -> manifest.csv                  embryo list, ND2 / stage position, panel, voxel size
    segment    -> masks/<embryo>.npz + seg.csv  DAPI recipe + Cellpose 2d+link + uniform re-linking
    (measure, register, qc, calls, atlas follow)

CLI: ``register-embryos pipeline <step> CONFIG [--embryo ID]``.
"""
from .config import PipelineConfig, load_config  # noqa: F401
