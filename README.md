# register_embryos
<img width="1052" height="315" alt="image" src="https://github.com/user-attachments/assets/85e17895-2682-4919-bf63-4a751020c978" />

Turn a folder of multiplexed HCR `.nd2` z-stacks into per-nucleus gene-intensity
tables, register the embryos into a common space, and build a composite "atlas"
embryo — as an interactive Python package or a command-line workflow.

Built for zebrafish lateral plate mesoderm HCR (DAPI + three gene channels at 20×,
1024×1024), but nothing in it is specific to that panel.

```
ND2 files → cohorts → load + z-bin → WIDGET: rotate + contrast → Cellpose nuclei
         → assign signal pixels to nearest nucleus → per-nucleus table
         → ICP onto a reference → kNN consensus atlas → 2D/3D figures, day & night
```

## Install

```bash
git clone https://github.com/waltno/register_embryos.git
cd register_embryos
pip install -e ".[widgets]"          # add ,open3d for the faster ICP backend
```

Python 3.10+. Cellpose brings in PyTorch; a GPU is optional and mainly matters for 3D.

## The filename contract

```
{date}_{id}_{genotype}_{timepoint}_{view}_{magnification}_{ch1}_{ch2}_{ch3}.nd2
20260410_1.5_wt_12s_dorsal_20X_hand2_tbx5a_wt1a.nd2
```

Channel 0 is always the nuclear stain; `ch1..ch3` name the gene channels in
acquisition order. **Embryos are processed together when they share
`(genotype, timepoint, view, magnification)`** — that 4-tuple is the *cohort* and it
names the output directory. Gene panel is deliberately not part of the key, so a
"wt1a plus a rotating partner" design lands in one registered space.

`20X_dorsal` and `dorsal_20X` both parse. Migrating older names is reversible, and
`rename` refuses the whole batch rather than half-renaming a cohort:

```bash
register-embryos rename <dir> --timepoint 12s            # dry run
register-embryos rename <dir> --timepoint 12s --apply
register-embryos undo-rename <dir>/rename_manifest.csv --apply
```

## Interactive use

```python
from register_embryos import CohortWorkflow

wf = CohortWorkflow.from_directory("<nd2_dir>", output_root="out/hcr",
                                   cohort="wt_12s_dorsal_20X")
wf.load(bin_size=7)          # slow: reads every ND2, bins z, reads voxel size
config = wf.prepare()        # ← widget: rotate each embryo, set per-channel contrast
wf.apply_prep(config)
wf.segment(mode="2d+link")   # or "2d" / "3d"
wf.build_tables(max_assign_distance_um=20.0)
wf.register()
wf.build_atlas()
wf.plot_all()                # both themes
wf.save_manifest()
```

Each step stores its result on the instance, so `build_atlas` with a different `k`
or `register` with a different reference costs seconds — no reload, no re-segment.

**The widget** sets xy rotation (±90° nudges, x/y/z flips, clipping warning) and
per-channel contrast over the live image, showing the clipped result — what
segmentation actually sees. It writes `orientation.json` and `contrast_limits.json`
to the cohort directory; every later run reads them, so the decision is made once.
`PrepConfig.load(cohort_dir)` resumes. Without ipywidgets, `auto_contrast_limits()`
and `OrientationSet.from_angles()` cover the same ground.

`preview_contrast(volume, config)` is the QC view — pass the whole `config`, not
`config.contrast`, or you get contrast on an unrotated embryo and a wrong rotation
passes unnoticed.

## Command line

```bash
register-embryos scan  <nd2_dir>                                   # what cohorts are here?
register-embryos run   <nd2_dir> -o out --all --mode 2d+link
register-embryos atlas out/<cohort>/combined_nucleus_table.csv -o out/retry --k 6
register-embryos plot  out/<cohort>/<cohort>_atlas.csv -o figs
```

`atlas` re-registers and re-atlases an existing table with no images involved — a
different `k`, a dropped embryo (`--exclude`), or tables from before this package.

## Output layout

```
out/wt_12s_dorsal_20X/
├── orientation.json  contrast_limits.json    # accepted rotations and windows
├── combined_nucleus_table.csv                # every nucleus, every embryo
├── registered_nucleus_table.csv              # + x_reg, y_reg, z_reg
├── registration_residuals.csv  registration_transforms.npz
├── wt_12s_dorsal_20X_atlas.csv               # the composite embryo
├── atlas_diagnostics.csv                     # neighbour radius, embryos per point
├── run_manifest.json                         # inputs, parameters, versions
├── embryos/<embryo_id>/                      # masks, per-embryo table, gene map
└── figures/                                  # *_dark and *_light
```

## Segmentation modes

| mode | z input | Cellpose runs | one nucleus becomes | assignment |
|---|---|---|---|---|
| `2d` | binned (7) | per z-plane | one row **per plane**, ids unrelated between planes | within each plane |
| `2d+link` | binned (7) | per z-plane (identical to `2d`) | one row, true 3D centroid | within each plane |
| `3d` | **unbinned** | once over the volume (`do_3D`) | one row, true 3D centroid | through the volume, in µm |

`2d` and `2d+link` run *exactly the same segmentation*; `2d+link` then merges labels
across z by pixel IoU. Without it a nucleus spanning two planes becomes two points
stacked in z, which ICP fits as real structure. It cannot split a blob 2D already
merged. **Default to `2d+link`.**

`3d` takes the unbinned stack and this is enforced — z-binning max-projects away
exactly the information `do_3D` works from (at `bin_size=7` a 6 µm nucleus spans 0.57
planes, so `do_3D` degenerates into a slow 2D run).

Two knobs that get confused: **`anisotropy`** is the z:xy voxel ratio, read from the
ND2 — too low splits nuclei along z, too high merges them. **`diameter`** is nucleus
size in xy pixels; `None` lets Cellpose estimate it.

## Running 3D segmentation on a GPU

3D CPSAM over a 1024×1024 stack is minutes per z-bin on CPU. `docs/qsub_gpu_segmentation.sh`
is a ready SGE script for the UW GS cluster that **fails fast if CUDA is not visible**
rather than falling back to CPU and looking like a hung job:

```bash
qsub -q trapnell-short.q docs/qsub_gpu_segmentation.sh <ND2_DIR> <OUT_DIR> [COHORT]

# which nodes have a free device right now:
qstat -F gpgpu,cuda.devices | awk '/\.q@/{q=$1} /cuda.devices=[1-9]/{print q,$0}'
```

Run the widget once first — the job reads the two JSONs from the cohort directory, so
the GPU run reproduces your accepted rotation and contrast instead of percentiles.

## Tests

```bash
pytest                       # synthetic data only; no ND2 files needed
```

## License

MIT
