"""Step ``register``: every embryo into the reference embryo's frame, one rule for all.

  R0  inputs   nuclei from ``measure`` (oriented um frame) + oriented raw DAPI MIP (block-mean ``mip_ds``)
  R1  AP check per AP-asymmetric gene the embryo carries (``ap_genes``), its mean-value profile along the oriented
               x axis (20 bins) is correlated with the pooled profile of the OTHER WT embryos, as-is and reversed;
               margin = r(as-is) - r(reversed).  ``ap_flag`` when the summed margin is < 0.  Image-based checks
               (whole-MIP NCC, along-midline DAPI profile, anterior-half NCC) got 15-16/25 confirmed embryos right
               (2026-12-10) -- a 12s dorsal DAPI MIP is near AP-symmetric -- so DAPI is not used.  QC only.
  R2  init     DAPI-only: ridge midline -> rotation + left-right offset onto the reference ridge; AP from the
               anterior tissue edge along the midline; z from the median nucleus depth.  (Ported unchanged from
               scripts/pbx/hcr_abundance/mip_registration_test: mipreg_02 ridge/symmetry, mipreg_03 mip_init.)
  R3  fit      ``method="rot"`` (default): robust unbalanced OT (:func:`~register_embryos.registration.robot_refine`)
               of the surface nuclei onto the reference surface, NO rotation cap (R1 guards against AP flips);
               ``inplane_only`` / ``with_scale`` from the config.  ``method="icp_midlock"``: the previous rule
               (rotation and y locked by the midline, ICP solves x and z), kept as a baseline.
  R4  refine   WT only (crispants stop at R3 so a real pattern change is not registered away): RobOT on the
               nuclei in the top ``refine_top_frac`` of the first available ``refine_channels`` gene, moving vs
               reference, starting from R3.
  R5  QC       surface NN residual, motion of R3/R4 away from the R2 init, ridge confidence, z extent.

Transform convention: 4x4, ``p_ref = A[:3,:3] @ p + A[:3,3]`` on (x_um, y_um, z_um) of the measure table.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.filters import gaussian, threshold_otsu
from skimage.measure import block_reduce, label

from ..imaging import load_embryo
from ..naming import parse_embryo_name
from ..orientation import OrientationSet, apply_orientation
from ..registration import HAS_TORCH_GEOMLOSS, _geomloss_plan_stats, robot_refine, rotation_angles
from .config import PipelineConfig
from .sources import resolve

X0 = 442.0  # um; x at which a midline line's offset y0 is quoted (reference frame centre)


# ----------------------------------------------------------------------------- 2D transforms (theta, tx, ty, tz)
def rot(th):
    c, s = np.cos(np.radians(th)), np.sin(np.radians(th))
    return np.array([[c, -s], [s, c]])


def apply4(T, xyz):
    out = xyz.copy().astype(float)
    out[:, :2] = xyz[:, :2] @ rot(T[0]).T + T[1:3]
    out[:, 2] = xyz[:, 2] + T[3]
    return out


def to_matrix(T) -> np.ndarray:
    A = np.eye(4)
    A[:2, :2] = rot(T[0]); A[0, 3], A[1, 3], A[2, 3] = T[1], T[2], T[3]
    return A


def apply_matrix(A, xyz):
    return xyz @ A[:3, :3].T + A[:3, 3]


# ----------------------------------------------------------------------------- MIP + midline (ported)
def tissue_mask(dapi):
    sm = gaussian(np.log1p(dapi / max(np.percentile(dapi, 50), 1e-6)), 2)
    m = sm > threshold_otsu(sm)
    lab = label(m)
    if lab.max():
        m = lab == np.argmax(np.bincount(lab.ravel())[1:]) + 1
    m = ndi.binary_closing(m, iterations=3)
    return ndi.binary_fill_holes(m)


def mip_image(ch0):
    """``(I, m, In)``: clipped log-DAPI, tissue mask, and I rescaled to [0, 1] inside the mask (0 outside)."""
    m = tissue_mask(ch0)
    I = np.log(np.maximum(ch0, 1e-6) / np.median(ch0[m]))
    lo, hi = np.percentile(I[m], [1, 99.5]); I = np.clip(I, lo, hi)
    return I, m, np.where(m, (I - lo) / (hi - lo), 0)


def ridge(I, m, px, rng=None):
    rng = np.random.default_rng(0) if rng is None else rng
    er = ndi.binary_erosion(m, iterations=int(round(40 / px)))
    S = ndi.gaussian_filter(np.where(m, I, np.median(I[m])), (4.0, 8.0))
    cols = np.where(er.any(0))[0]
    c0, c1 = np.quantile(cols, [0.15, 0.85]).astype(int)
    xs, ys, prom = [], [], []
    for c in range(c0, c1 + 1):
        rows = np.where(er[:, c])[0]
        if len(rows) < 30:
            continue
        p = S[rows, c]
        k = int(np.argmax(p)); base = np.median(p); half = p[k] - 0.5 * (p[k] - base)
        a = k
        while a > 0 and p[a - 1] >= half:
            a -= 1
        b = k
        while b < len(p) - 1 and p[b + 1] >= half:
            b += 1
        xs.append(c * px); ys.append(rows[(a + b) // 2] * px + (0.5 * ((a + b) % 2)) * px); prom.append(p[k] - base)
    x, y = np.array(xs), np.array(ys)

    def fit(x, y):
        w = np.ones_like(x)
        for _ in range(30):
            A = np.c_[np.ones_like(x), x - X0] * np.sqrt(w)[:, None]
            coef = np.linalg.lstsq(A, y * np.sqrt(w), rcond=None)[0]
            r = y - coef[0] - coef[1] * (x - X0)
            s = 1.4826 * np.median(np.abs(r)) + 1e-6
            w = np.minimum(1, 1.345 * s / np.maximum(np.abs(r), 1e-9))
        return coef, r
    coef, r = fit(x, y)
    inl = np.abs(r) <= 15
    boot = np.array([fit(x[i], y[i])[0] for i in (rng.integers(0, len(x), len(x)) for _ in range(200))])
    return dict(y0=coef[0], angle=np.degrees(np.arctan(coef[1])), inlier_frac=inl.mean(),
                inlier_rms=np.sqrt(np.mean(r[inl] ** 2)), boot_sd_y0=boot[:, 0].std(),
                boot_sd_angle=np.degrees(np.arctan(boot[:, 1])).std(), prominence=np.median(prom), n_cols=len(x))


def warp_to_ref(img, px_m, T, shape, px_r, order=1):
    """Sample a moving image (own frame) on the reference grid through the inverse of the 2D part of T."""
    H, W = shape
    yy, xx = np.mgrid[0:H, 0:W]
    X = np.c_[(xx.ravel() + 0.5) * px_r, (yy.ravel() + 0.5) * px_r]
    raw = (X - T[1:3]) @ rot(T[0])
    return ndi.map_coordinates(img, [raw[:, 1] / px_m - 0.5, raw[:, 0] / px_m - 0.5], order=order,
                               cval=0.0).reshape(H, W)


def anterior_edge(m, px, y0, ang, T=None):
    xs = np.arange(0, m.shape[1] * px, px / 2)
    hits = []
    for off in np.arange(-25, 26, 5):
        ys = y0 + off + np.tan(np.radians(ang)) * (xs - X0)
        r, c = (ys / px).astype(int), (xs / px).astype(int)
        ok = (r >= 0) & (r < m.shape[0]) & (c >= 0) & (c < m.shape[1])
        inside = np.zeros(len(xs), bool); inside[ok] = m[r[ok], c[ok]]
        if inside.any():
            p = np.c_[xs[inside.argmax()], ys[inside.argmax()]]
            hits.append(p[0] if T is None else (p @ rot(T[0]).T + T[1:3])[0])
    return float(np.median([h[0] for h in hits]))


def along_profile(img, px, y0, ang, xs):
    vals = []
    for off in np.arange(-40, 41, 4):
        ys = y0 + off + np.tan(np.radians(ang)) * (xs - X0)
        vals.append(ndi.map_coordinates(img, [ys / px - 0.5, xs / px - 0.5], order=1, cval=0))
    return np.mean(vals, 0)


def midline_init(ref: dict, mov: dict, z_med_ref: float, z_med_mov: float):
    """R2.  ``ref``/``mov``: dict(In, m, px, ridge).  Returns T (theta, tx, ty, tz) and diagnostics."""
    r, rr = mov["ridge"], ref["ridge"]
    th = rr["angle"] - r["angle"]
    p = np.array([X0, r["y0"]]); q = np.array([X0, rr["y0"]])
    t = q - rot(th) @ p
    T = np.array([th, t[0], t[1], 0.0])
    a_ref = anterior_edge(ref["m"], ref["px"], rr["y0"], rr["angle"])
    a_mov = anterior_edge(mov["m"], mov["px"], r["y0"], r["angle"], T)
    dx = a_ref - a_mov
    dirv = np.array([1.0, np.tan(np.radians(rr["angle"]))])
    T[1:3] += dx * dirv
    xs = np.arange(60, 820, 2.0)
    pr = along_profile(ref["In"], ref["px"], rr["y0"], rr["angle"], xs)
    wm = warp_to_ref(mov["In"], mov["px"], T, ref["In"].shape, ref["px"])
    pm = along_profile(wm, ref["px"], rr["y0"], rr["angle"], xs)
    best = max((np.corrcoef(pr[max(0, s):len(xs) + min(0, s)], pm[max(0, -s):len(xs) - max(0, s)])[0, 1], s)
               for s in range(-60, 61))
    T[3] = z_med_ref - z_med_mov
    return T, dict(ap_shift_from_edge=dx, xcorr_ap_residual_um=best[1] * 2.0, xcorr_r=best[0])


def mip_ncc(ref: dict, mov: dict, T) -> float:
    """Masked NCC of the warped moving MIP on the reference MIP, penalised by non-overlap (as ncc_refine)."""
    w = warp_to_ref(mov["In"], mov["px"], T, ref["In"].shape, ref["px"])
    wm = warp_to_ref(mov["m"].astype(float), mov["px"], T, ref["In"].shape, ref["px"], order=0) > 0.5
    ok = wm & ref["m"]
    if ok.sum() < 100:
        return float("nan")
    return float(np.corrcoef(ref["In"][ok], w[ok])[0, 1] * ok.sum() / (wm | ref["m"]).sum())


AP_BINS = 20


def ap_profile(tab: pd.DataFrame, gene: str) -> np.ndarray:
    x = tab.x_um.to_numpy(); lo, hi = np.quantile(x, [0.02, 0.98])
    k = np.clip(np.digitize((x - lo) / (hi - lo), np.linspace(0, 1, AP_BINS + 1)) - 1, 0, AP_BINS - 1)
    v = tab[gene].to_numpy(float)
    return np.array([v[k == i].mean() if (k == i).sum() > 20 else np.nan for i in range(AP_BINS)])


def _corr(a, b):
    ok = ~np.isnan(a) & ~np.isnan(b)
    return float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 5 else np.nan


def ap_check(emb: dict, wt_inputs: Dict[str, dict], genes) -> dict:
    """R1 (gene-based): see module docstring.  ``wt_inputs``: WT embryos' inputs (self excluded here)."""
    margins = {}
    for g in genes:
        if g not in emb["tab"].columns:
            continue
        refs = [ap_profile(w["tab"], g) for s, w in wt_inputs.items() if s != emb["short_id"] and g in w["tab"].columns]
        if not refs:
            continue
        R = np.nanmean(refs, 0); P = ap_profile(emb["tab"], g)
        margins[g] = round(_corr(P, R) - _corr(P[::-1], R), 3)
    tot = float(np.nansum(list(margins.values()))) if margins else np.nan
    return dict(ap_margins=json.dumps(margins), ap_margin_sum=tot, ap_flag=bool(margins) and tot < 0,
                ap_checked=bool(margins))


# ----------------------------------------------------------------------------- surface nuclei (ported)
def surface(coords, voxel_um=15.0, alpha=1.0 / 500.0, surface_um=15.0):
    import alphashape
    import open3d as o3d
    pcd = o3d.geometry.PointCloud(); pcd.points = o3d.utility.Vector3dVector(coords.astype(float))
    hull = alphashape.alphashape(np.asarray(pcd.voxel_down_sample(voxel_um).points), alpha)
    _, dist, _ = hull.nearest.on_surface(coords)
    return dist <= surface_um, dist


def dorsal_face(coords, cell_um=20.0, depth_um=15.0):
    """Nuclei within ``depth_um`` of the shallowest nucleus in their ``cell_um`` xy column.  Low z is the side
    nearest the objective (dorsal in these mounts; DAPI is 2-3x brighter there), so this is the imaged upper face,
    excluding the ventral cut-off face whose depth depends on how far each stack reached."""
    k = np.floor(coords[:, :2] / cell_um).astype(int)
    key = k[:, 0] * 100000 + k[:, 1]
    zmin = pd.Series(coords[:, 2]).groupby(key).transform("min").to_numpy()
    return coords[:, 2] <= zmin + depth_um


# ----------------------------------------------------------------------------- R3 / R4 fits
def icp_midlock(src, dst, T0, corr_um=80.0, iters=80):
    """Baseline: theta and ty fixed (midline), tx and tz by ICP (mipreg_03 icp(lock=True))."""
    tree = cKDTree(dst)
    T = np.array(T0, float); prev = np.inf
    for _ in range(iters):
        cur = apply4(T, src)
        d, i = tree.query(cur)
        keep = np.linalg.norm(cur - dst[i], axis=1) <= corr_um
        P, Q = src[keep], dst[i[keep]]
        Rp = P[:, :2] @ rot(T[0]).T
        T = np.array([T[0], np.mean(Q[:, 0] - Rp[:, 0]), T[2], np.mean(Q[:, 2] - P[:, 2])])
        err = float(d[keep].mean())
        if abs(prev - err) < 1e-4:
            break
        prev = err
    return to_matrix(T)


def ot_fit(src, dst, A0, inplane_only=True, with_scale=False, max_scale=1.15, max_points=1500, seed=42):
    """R3/R4: RobOT from the current transform ``A0``; no rotation cap.  Returns the composed 4x4."""
    _, step = robot_refine(apply_matrix(A0, src), dst, with_scale=with_scale, max_scale=max_scale,
                           max_points=max_points, inplane_only=inplane_only, max_rotation_deg=None,
                           seed=seed, verbose=False)
    return step @ A0


def ot_midlock(src, dst, A0, ref_ridge, with_scale=False, max_scale=1.15, max_points=1500, n_outer=20, seed=42):
    """R3 with the midline lock kept: unbalanced OT (geomloss, RobOT's blur/reach defaults) supplies the
    correspondences (barycentric projection, mass-weighted), but only the AP shift, the depth shift and optionally
    one isotropic scale are solved.  Rotation and left-right position stay at the midline values: the scale is
    anchored on the reference midline, so the midline maps onto itself.  Returns the composed 4x4."""
    if not HAS_TORCH_GEOMLOSS:
        raise RuntimeError("ot_midlock needs torch + geomloss")
    rng = np.random.default_rng(seed)
    sub = lambda P: P if len(P) <= max_points else P[rng.choice(len(P), max_points, replace=False)]
    S, D = sub(src), sub(dst)
    diam = float(np.linalg.norm(np.ptp(np.vstack([apply_matrix(A0, S), D]), axis=0)))
    ws, wt = np.full(len(S), 1 / len(S)), np.full(len(D), 1 / len(D))
    tan = np.tan(np.radians(ref_ridge["angle"]))
    A = A0.copy()
    for _ in range(n_outer):
        M = apply_matrix(A, S)
        mass, proj = _geomloss_plan_stats(M, D, ws, wt, blur=0.02 * diam, reach=0.20 * diam, scaling=0.9)
        w = mass / ws; keep = w > 1e-6
        M, P, w = M[keep], proj[keep], w[keep] / w[keep].sum()
        mx, mz = float(w @ M[:, 0]), float(w @ M[:, 2])
        m = np.array([mx, ref_ridge["y0"] + tan * (mx - X0), mz])      # a point on the reference midline
        q, t = M - m, P - m
        if with_scale:   # t ~ s*q + (dx, 0, dz): x and z residuals are centred, so s is a weighted ratio
            qc = q - np.array([w @ q[:, 0], 0, w @ q[:, 2]]); tc = t - np.array([w @ t[:, 0], 0, w @ t[:, 2]])
            s_now = float(np.cbrt(np.linalg.det(A[:3, :3])))      # cap the cumulative scale, not each step
            sc = float(np.clip((w @ (qc * tc).sum(1)) / (w @ (qc * qc).sum(1)), 1 / (max_scale * s_now), max_scale / s_now))
        else:
            sc = 1.0
        dx, dz = float(w @ (t[:, 0] - sc * q[:, 0])), float(w @ (t[:, 2] - sc * q[:, 2]))
        step = np.eye(4); step[:3, :3] *= sc; step[:3, 3] = m - sc * m + np.array([dx, 0.0, dz])
        A = step @ A
        if abs(sc - 1) < 1e-4 and np.hypot(dx, dz) < 0.05:
            break
    return A


def motion(A, B, pts) -> float:
    """Mean distance (um) between where A and B put the same points."""
    return float(np.linalg.norm(apply_matrix(A, pts) - apply_matrix(B, pts), axis=1).mean())


# ----------------------------------------------------------------------------- per-embryo inputs
def embryo_inputs(cfg: PipelineConfig, short_id: str) -> dict:
    """Nuclei table + oriented DAPI MIP (cached under <out>/register/cache)."""
    rc = cfg.register
    src = resolve(cfg, short_id)
    cache = cfg.out / "register" / "cache" / f"{src.embryo_id}_mip.npz"
    if cache.exists():
        z = np.load(cache); ch0, px = z["ch0"].astype(float), float(z["px"])
    else:
        ori = OrientationSet.load(cfg.out / "orientation.json")[src.embryo_id]
        vol = load_embryo(src.nd2, bin_size=cfg.segmentation.bin_size, normalize=False, verbose=False,
                          position=src.position, expected_xy=None, name=parse_embryo_name(Path(f"{src.embryo_id}.nd2")))
        vol = apply_orientation(vol, ori, verbose=False)
        full = vol.binned_channels[cfg.segmentation.nuclei_channel].max(0).astype(np.float32)
        ch0 = block_reduce(full, (rc.mip_ds, rc.mip_ds), np.mean).astype(float)
        px = vol.binned_voxel.xy_um * rc.mip_ds
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, ch0=ch0.astype(np.float32), px=px)
    I, m, In = mip_image(ch0)
    tab = pd.read_csv(cfg.out / "measure" / f"{src.embryo_id}.csv.gz")
    xyz = tab[["x_um", "y_um", "z_um"]].to_numpy(float)
    is_s, dist = surface(xyz, rc.surface_voxel_um, rc.surface_alpha, rc.surface_um)
    return dict(short_id=short_id, embryo_id=src.embryo_id, tab=tab, xyz=xyz, is_surface=is_s, surface_dist=dist,
                is_dorsal=is_s & dorsal_face(xyz, depth_um=rc.surface_um),
                I=I, m=m, In=In, px=px, ridge=ridge(I, m, px))


def refine_channel(cfg: PipelineConfig, emb: dict, ref: dict) -> Optional[str]:
    for g in cfg.register.refine_channels:
        if g in emb["tab"].columns and g in ref["tab"].columns:
            return g
    return None


def top_nuclei(tab: pd.DataFrame, gene: str, frac: float) -> np.ndarray:
    v = tab[gene].to_numpy(float)
    return v >= np.quantile(v, 1 - frac)


def register_one(cfg: PipelineConfig, emb: dict, ref: dict, cohort: str, variant: Optional[dict] = None,
                 ap: Optional[dict] = None) -> dict:
    """R1-R5 for one embryo.  ``variant`` overrides RegisterConfig fields (for method comparisons)."""
    rc = cfg.register if variant is None else type(cfg.register)(**{**asdict(cfg.register), **variant})
    side = "is_dorsal" if rc.surface_side == "dorsal" else "is_surface"
    ref_surf = ref["xyz"][ref[side]]
    if emb["embryo_id"] == ref["embryo_id"]:
        A = np.eye(4)
        return dict(A=A, A_init=A, A_fit=A, qc=dict(is_reference=True, **(ap or {}), refine_gene=None))
    ap = ap or {}
    T0, info = midline_init(ref, emb, float(np.median(ref["xyz"][:, 2])), float(np.median(emb["xyz"][:, 2])))
    A0 = to_matrix(T0)
    src = emb["xyz"][emb[side]]
    if rc.method == "icp_midlock":
        A3 = icp_midlock(src, ref_surf, T0, rc.icp_corr_um)
    elif rc.method == "ot_midlock":
        A3 = ot_midlock(src, ref_surf, A0, ref["ridge"], rc.with_scale, rc.max_scale, rc.ot_max_points)
    elif rc.method == "rot":
        A3 = ot_fit(src, ref_surf, A0, rc.inplane_only, rc.with_scale, rc.max_scale, rc.ot_max_points)
    else:
        raise ValueError(f"register.method {rc.method!r}")
    A, gene = A3, None
    if cohort in rc.refine_cohorts:
        gene = refine_channel(cfg, emb, ref)
        if gene is not None:
            sm, sr = top_nuclei(emb["tab"], gene, rc.refine_top_frac), top_nuclei(ref["tab"], gene, rc.refine_top_frac)
            A = ot_fit(emb["xyz"][sm], ref["xyz"][sr], A3, rc.inplane_only, rc.with_scale, rc.max_scale, rc.ot_max_points)
    tree = cKDTree(ref_surf)
    inplane, tilt = rotation_angles(A)
    sv = np.linalg.svd(A[:3, :3], compute_uv=False)
    qc = dict(is_reference=False, **ap, **info, ridge_inlier_frac=emb["ridge"]["inlier_frac"],
              z_extent_um=float(np.ptp(emb["xyz"][:, 2])), n_nuclei=len(emb["xyz"]), n_surface=int(emb["is_surface"].sum()),
              surf_nn_init=float(tree.query(apply_matrix(A0, src))[0].mean()),
              surf_nn_fit=float(tree.query(apply_matrix(A3, src))[0].mean()),
              surf_nn_final=float(tree.query(apply_matrix(A, src))[0].mean()),
              move_fit_from_init_um=motion(A3, A0, emb["xyz"]), move_refine_um=motion(A, A3, emb["xyz"]),
              refine_gene=gene, inplane_deg=inplane, tilt_deg=tilt, scale_min=float(sv.min()), scale_max=float(sv.max()))
    return dict(A=A, A_init=A0, A_fit=A3, qc=qc)


def register_all(cfg: PipelineConfig, embryos=None, variants: Optional[Dict[str, dict]] = None,
                 inputs: Optional[dict] = None, out_root: Optional[Path] = None):
    """Register every embryo; writes <out>/register/{nuclei_ref_frame.csv.gz, transforms.json, qc.csv}.
    With ``variants`` ({name: RegisterConfig overrides}) writes one set per variant under register/variants/<name>/."""
    t0 = time.time()
    man = pd.read_csv(cfg.out / "manifest.csv").set_index("short_id")
    embryos = list(embryos or cfg.embryos)
    ref_id = cfg.register.reference
    if ref_id not in embryos:
        embryos = [ref_id] + embryos
    inputs = {**(inputs or {}), **{s: embryo_inputs(cfg, s) for s in embryos if s not in (inputs or {})}}
    inputs = {s: inputs[s] for s in embryos}
    ref = inputs[ref_id]
    wt_in = {s: e for s, e in inputs.items() if man.loc[s, "cohort"] == "wt"}
    aps = {s: ap_check(e, wt_in, cfg.register.ap_genes) for s, e in inputs.items()}
    runs = variants or {"": {}}
    for name, var in runs.items():
        out = (out_root or cfg.out / "register") / ("variants/" + name if name else "")
        out.mkdir(parents=True, exist_ok=True)
        coords, qcs, trans = [], [], {}
        for s, emb in inputs.items():
            cohort = man.loc[s, "cohort"]
            r = register_one(cfg, emb, ref, cohort, var, aps[s])
            p = apply_matrix(r["A"], emb["xyz"]); p3 = apply_matrix(r["A_fit"], emb["xyz"])
            coords.append(pd.DataFrame(dict(embryo_id=emb["embryo_id"], short_id=s, cohort=cohort,
                                            nucleus_id=emb["tab"].nucleus_id, x_ref=p[:, 0], y_ref=p[:, 1], z_ref=p[:, 2],
                                            x_fit=p3[:, 0], y_fit=p3[:, 1], z_fit=p3[:, 2],
                                            is_surface=emb["is_surface"], surface_dist_um=emb["surface_dist"])))
            qcs.append(dict(short_id=s, embryo_id=emb["embryo_id"], cohort=cohort, **r["qc"]))
            trans[emb["embryo_id"]] = dict(final=r["A"].tolist(), fit=r["A_fit"].tolist(), init=r["A_init"].tolist())
            print(f"[REG{'/' + name if name else ''}] {s}: " + ", ".join(
                f"{k} {v:.2f}" if isinstance(v, float) else f"{k} {v}" for k, v in r["qc"].items()
                if k in ("ap_flag", "surf_nn_init", "surf_nn_final", "move_fit_from_init_um", "move_refine_um", "refine_gene",
                         "inplane_deg", "scale_max")), flush=True)
        pd.concat(coords, ignore_index=True).to_csv(out / "nuclei_ref_frame.csv.gz", index=False)
        pd.DataFrame(qcs).to_csv(out / "qc.csv", index=False)
        json.dump(dict(reference=ref["embryo_id"], convention="p_ref = A[:3,:3] @ (x_um,y_um,z_um) + A[:3,3]",
                       config={**asdict(cfg.register), **var}, transforms=trans,
                       minutes=round((time.time() - t0) / 60, 1)), open(out / "transforms.json", "w"), indent=1)
    return inputs


# ----------------------------------------------------------------------------- group template
def build_template(inputs: Dict[str, dict], transforms: Dict[str, np.ndarray], frame: dict, cfg: PipelineConfig,
                   voxel_um: float = 10.0, closing: int = 2) -> dict:
    """A consensus "embryo" from WT embryos already registered into one frame.

    Geometry: each embryo's nuclei are voxelised (``voxel_um``) in the common frame and made solid (closing by
    ``closing`` voxels, holes filled per z-plane).  Voxels are ranked by how many embryos occupy them, and the
    vote threshold is the highest one whose consensus volume still reaches the median embryo volume -- the usual
    mean-shape rule.  A fixed 50% vote shrinks the shape here: embryo extents, and especially the ventral cut-off
    depth, vary so much that it kept only 35-55% of a typical embryo's volume.  The consensus voxels' alpha-shape
    surface is the template surface.
    Midline: the embryos' normalised DAPI MIPs are warped onto ``frame``'s grid and averaged; the tissue mask is the
    majority vote; the ridge is re-fitted on the average.  Rigid in-plane transforms only (the default fit has
    no scale).  Gene values are not used, so the template carries no genes."""
    rc = cfg.register
    ids = list(transforms)
    pts = {s: apply_matrix(transforms[s], inputs[s]["xyz"]) for s in ids}
    allp = np.vstack(list(pts.values()))
    lo = allp.min(0) - 4 * voxel_um
    shape = tuple(np.ceil((allp.max(0) + 4 * voxel_um - lo) / voxel_um).astype(int) + 1)
    count = np.zeros(shape, np.int16); vols = []
    for s in ids:
        occ = np.zeros(shape, bool)
        k = np.floor((pts[s] - lo) / voxel_um).astype(int)
        occ[k[:, 0], k[:, 1], k[:, 2]] = True
        occ = ndi.binary_closing(occ, iterations=closing)
        occ = np.stack([ndi.binary_fill_holes(occ[:, :, z]) for z in range(shape[2])], 2)
        count += occ; vols.append(int(occ.sum()))
    target_vox = np.median(vols)
    vote = max(t for t in range(1, len(ids) + 1) if (count >= t).sum() >= target_vox)
    keep = count >= vote
    xyz = (np.argwhere(keep) + 0.5) * voxel_um + lo
    is_s, dist = surface(xyz, rc.surface_voxel_um, rc.surface_alpha, rc.surface_um)
    H, W = frame["In"].shape; px = frame["px"]
    stackI, stackM = [], []
    for s in ids:
        A = transforms[s]
        T = (np.degrees(np.arctan2(A[1, 0], A[0, 0])), A[0, 3], A[1, 3], A[2, 3])
        e = inputs[s]
        stackI.append(warp_to_ref(e["In"], e["px"], T, (H, W), px))
        stackM.append(warp_to_ref(e["m"].astype(float), e["px"], T, (H, W), px, order=0))
    m = ndi.binary_fill_holes(np.mean(stackM, 0) >= 0.5)
    In = np.where(m, np.mean(stackI, 0), 0.0)
    I = np.where(m, In, 0.0)
    return dict(short_id="template", embryo_id="template", xyz=xyz, is_surface=is_s, surface_dist=dist,
                is_dorsal=is_s & dorsal_face(xyz, depth_um=rc.surface_um), I=I, m=m, In=In, px=px,
                ridge=ridge(I, m, px), tab=pd.DataFrame(), n_embryos=len(ids), vote=vote)


def register_group(cfg: PipelineConfig, embryos=None, n_iter: int = 3, out_root: Optional[Path] = None,
                   inputs: Optional[dict] = None):
    """Group-template registration.  Iteration 0 registers every WT embryo to the single reference
    (``cfg.register.reference``, which only fixes the frame); each later iteration builds a template from the
    previous WT fits and re-registers every WT embryo (the starting reference included) to it.  Non-WT embryos are
    registered to the final template only, so they never shape it.  Writes, per iteration,
    ``<out>/iter<k>/{nuclei_ref_frame.csv.gz, qc.csv, transforms.json}`` and ``template_iter<k>.npz``."""
    t0 = time.time()
    man = pd.read_csv(cfg.out / "manifest.csv").set_index("short_id")
    embryos = list(embryos or cfg.embryos)
    ref_id = cfg.register.reference
    if ref_id not in embryos:
        embryos = [ref_id] + embryos
    inputs = {**(inputs or {}), **{s: embryo_inputs(cfg, s) for s in embryos if s not in (inputs or {})}}
    wt = [s for s in embryos if man.loc[s, "cohort"] == "wt"]
    out_root = out_root or cfg.out / "register" / "group"
    frame = inputs[ref_id]
    target = frame
    for it in range(n_iter + 1):
        last = it == n_iter
        todo = embryos if last else wt
        res = {s: register_one(cfg, inputs[s], target, man.loc[s, "cohort"]) for s in todo}
        out = out_root / f"iter{it}"; out.mkdir(parents=True, exist_ok=True)
        coords, qcs = [], []
        for s in todo:
            r, e = res[s], inputs[s]
            p = apply_matrix(r["A"], e["xyz"])
            coords.append(pd.DataFrame(dict(embryo_id=e["embryo_id"], short_id=s, cohort=man.loc[s, "cohort"],
                                            nucleus_id=e["tab"].nucleus_id, x_ref=p[:, 0], y_ref=p[:, 1], z_ref=p[:, 2],
                                            x_fit=p[:, 0], y_fit=p[:, 1], z_fit=p[:, 2], is_surface=e["is_surface"])))
            qcs.append(dict(short_id=s, embryo_id=e["embryo_id"], cohort=man.loc[s, "cohort"], iteration=it, **r["qc"]))
        pd.concat(coords, ignore_index=True).to_csv(out / "nuclei_ref_frame.csv.gz", index=False)
        pd.DataFrame(qcs).to_csv(out / "qc.csv", index=False)
        json.dump(dict(reference=target["embryo_id"], frame=ref_id, iteration=it,
                       convention="p_ref = A[:3,:3] @ (x_um,y_um,z_um) + A[:3,3]", config=asdict(cfg.register),
                       transforms={inputs[s]["embryo_id"]: res[s]["A"].tolist() for s in todo},
                       minutes=round((time.time() - t0) / 60, 1)), open(out / "transforms.json", "w"), indent=1)
        print(f"[GROUP] iter {it} -> {target['embryo_id']}: mean surf NN "
              f"{np.mean([res[s]['qc'].get('surf_nn_final', np.nan) for s in todo if not res[s]['qc']['is_reference']]):.2f}",
              flush=True)
        if last:
            break
        target = build_template(inputs, {s: res[s]["A"] for s in wt}, frame, cfg)
        np.savez_compressed(out_root / f"template_iter{it + 1}.npz", xyz=target["xyz"], is_surface=target["is_surface"],
                            In=target["In"], m=target["m"], px=target["px"],
                            ridge=json.dumps({k: float(v) for k, v in target["ridge"].items()}))
        print(f"[GROUP] template {it + 1}: {len(target['xyz'])} voxels, {int(target['is_surface'].sum())} surface, vote {target['vote']}/{target['n_embryos']}, "
              f"ridge inliers {target['ridge']['inlier_frac']:.2f}", flush=True)
    return inputs
