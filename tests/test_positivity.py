"""Thresholding a nucleus table, and the additive figure that draws the result.

The pipeline's constant 0.05 was set when a panel held three genes.  These tests pin
the three things that broke once panels started rotating across a cohort and the
atlas started carrying eight channels: which nuclei a cut keeps, that an atlas
intensity stays on the same scale as the per-embryo intensity it came from, and that
only the genes a nucleus is positive for tint it.
"""

import json

import matplotlib
import numpy as np
import pandas as pd
import pytest
from scipy.spatial import cKDTree

matplotlib.use("Agg")

from register_embryos.atlas import build_atlas
from register_embryos.plotting import (
    DARK,
    _category_color,
    _combo_color,
    _combo_qualitative_color,
    _positivity_categories,
    additive_style,
    gene_color,
    plot_additive_2d,
    plot_additive_gene_2d,
    plot_gene_positivity_status_2d,
)
from register_embryos.thresholds import (
    DEFAULT_THRESHOLD,
    ThresholdResult,
    as_frames,
    gene_columns,
    positive_calls,
    positive_fraction,
    resolve_gene_cuts,
)


@pytest.fixture
def cohort():
    """Two embryos with overlapping-but-different panels, as the real cohort has.

    ``hand2`` is in both; ``tbx1`` only in e0 and ``pax2a`` only in e1, so the other
    embryo's column is all-NaN -- the shape that makes "not measured" and "measured
    as zero" easy to confuse.
    """
    rng = np.random.default_rng(0)
    frames = []
    for embryo_id, own_gene in (("e0", "tbx1"), ("e1", "pax2a")):
        df = pd.DataFrame(rng.uniform(0, 100, (120, 3)), columns=["x_reg", "y_reg", "z_reg"])
        df["embryo_id"] = embryo_id
        df["nucleus_id"] = np.arange(len(df))
        df["hand2"] = np.where(df["x_reg"] > 50, 0.8, 0.01)
        df[own_gene] = np.where(df["y_reg"] > 50, 0.6, 0.0)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


# -- resolving a spec into cuts ------------------------------------------------

def test_gene_columns_skips_bookkeeping(cohort):
    genes = gene_columns(cohort)
    assert set(genes) == {"hand2", "tbx1", "pax2a"}
    assert "nucleus_id" not in genes and "x_reg" not in genes


def test_scalar_spec_applies_to_every_gene(cohort):
    cuts = resolve_gene_cuts(cohort, ["hand2", "tbx1"], 0.2)
    assert cuts == {"hand2": 0.2, "tbx1": 0.2}


def test_mapping_spec_falls_back_for_unnamed_genes(cohort):
    cuts = resolve_gene_cuts(cohort, ["hand2", "tbx1"], {"hand2": 0.3})
    assert cuts["hand2"] == 0.3
    assert cuts["tbx1"] == DEFAULT_THRESHOLD


def test_call_thresholds_results_are_accepted_per_embryo(cohort):
    results = {
        ("e0", "hand2"): ThresholdResult(
            embryo_id="e0", gene="hand2", threshold=0.44, method="otsu", n=10,
            positive_fraction=0.5, separation=0.9,
        ),
        ("hand2"): 0.11,
    }
    assert resolve_gene_cuts(cohort, ["hand2"], results, embryo_id="e0")["hand2"] == 0.44
    # No entry for this embryo: the plain gene key is the next thing tried.
    assert resolve_gene_cuts(cohort, ["hand2"], results, embryo_id="e9")["hand2"] == 0.11


def test_quantile_spec_hits_the_requested_rate():
    # A graded channel, which is what real HCR intensity looks like -- the two-level
    # fixture would put the quantile on a mass point, where no cut gives that rate.
    graded = pd.DataFrame({"hand2": np.linspace(0, 1, 1000)})
    cuts = resolve_gene_cuts(graded, ["hand2"], "q0.8")
    assert (graded["hand2"] >= cuts["hand2"]).mean() == pytest.approx(0.2, abs=0.01)


def test_otsu_spec_separates_the_two_levels(cohort):
    e0 = cohort[cohort["embryo_id"] == "e0"]
    cut = resolve_gene_cuts(e0, ["hand2"], "otsu")["hand2"]
    assert 0.01 < cut < 0.8


def test_unknown_spec_names_the_alternatives(cohort):
    with pytest.raises(ValueError, match="expected a number"):
        resolve_gene_cuts(cohort, ["hand2"], "kmeans")


# -- who counts as positive ---------------------------------------------------

def test_unmeasured_gene_is_excluded_not_called_negative(cohort):
    """A gene missing from an embryo's panel must not dilute that embryo's rate."""
    e0 = cohort[cohort["embryo_id"] == "e0"]
    _, per_gene, measured = positive_calls(e0, ["hand2", "tbx1", "pax2a"], {}, require="any")
    assert measured == ["hand2", "tbx1"]
    assert per_gene.shape == (len(e0), 2)


def test_require_any_versus_all(cohort):
    e0 = cohort[cohort["embryo_id"] == "e0"]
    cuts = {"hand2": 0.05, "tbx1": 0.05}
    any_keep, _, _ = positive_calls(e0, ["hand2", "tbx1"], cuts, require="any")
    all_keep, _, _ = positive_calls(e0, ["hand2", "tbx1"], cuts, require="all")
    assert all_keep.sum() < any_keep.sum()
    # "all" is the co-expressing core, so it must be a subset of "any".
    assert not (all_keep & ~any_keep).any()


def test_require_rejects_other_words(cohort):
    with pytest.raises(ValueError, match="'any' or 'all'"):
        positive_calls(cohort, ["hand2"], {"hand2": 0.05}, require="some")


def test_raising_the_cut_can_only_shrink_the_kept_set(cohort):
    kept = [
        positive_fraction(cohort, threshold=cut)
        .query("gene == '<kept>'")["n_positive"].sum()
        for cut in (0.005, 0.05, 0.5, 0.9)
    ]
    assert kept == sorted(kept, reverse=True)


def test_positive_fraction_reports_per_embryo_and_a_kept_row(cohort):
    table = positive_fraction(cohort, threshold=0.05)
    assert set(table["label"]) == {"e0", "e1"}
    kept = table[table["gene"] == "<kept>"]
    assert len(kept) == 2
    for _, row in kept.iterrows():
        assert 0.0 <= row["positive_fraction"] <= 1.0


# -- shapes in, frames out ----------------------------------------------------

def test_as_frames_splits_a_cohort_and_keeps_one_frame_whole(cohort):
    assert [label for label, _ in as_frames(cohort)] == ["e0", "e1"]
    one = cohort[cohort["embryo_id"] == "e0"]
    assert [label for label, _ in as_frames(one)] == ["e0"]


def test_as_frames_takes_an_atlas_by_its_points(cohort):
    atlas = build_atlas(cohort, reference_embryo_id="e0", k_neighbors=3, verbose=False)
    frames = as_frames(atlas)
    assert len(frames) == 1 and frames[0][0] == "atlas"
    assert frames[0][1] is atlas.points


# -- the atlas keeps the per-embryo intensity scale ---------------------------

def test_masked_average_does_not_dilute_a_gene_carried_by_one_embryo(cohort):
    """The reason the atlas needed its own threshold: unmeasured counted as zero.

    ``pax2a`` is in one of two embryos here. Averaging over every neighbour drags its
    atlas value toward zero by roughly the fraction of neighbours that never imaged
    it; averaging over the measuring neighbours only leaves it on its original scale.
    """
    rng = np.random.default_rng(1)
    frames = []
    for index in range(4):
        df = pd.DataFrame(rng.uniform(0, 100, (150, 3)),
                          columns=["x_reg", "y_reg", "z_reg"])
        df["embryo_id"] = f"e{index}"
        df["hand2"] = np.where(df["x_reg"] > 50, 0.8, 0.01)
        # Only e0 carries pax2a: 1 embryo in 4, as osr1 is 1 in 7 in the real cohort.
        df["pax2a"] = np.where(df["y_reg"] > 50, 0.6, 0.0) if index == 0 else np.nan
        frames.append(df)
    rotating = pd.concat(frames, ignore_index=True)

    kwargs = dict(reference_embryo_id="e1", k_neighbors=8, verbose=False)
    masked = build_atlas(rotating, mask_unmeasured=True, **kwargs).points
    naive = build_atlas(rotating, mask_unmeasured=False, **kwargs).points
    source_p90 = rotating.loc[rotating["pax2a"].notna(), "pax2a"].quantile(0.9)

    assert naive["pax2a"].quantile(0.9) < 0.5 * masked["pax2a"].quantile(0.9)
    assert masked["pax2a"].quantile(0.9) == pytest.approx(source_p90, rel=0.25)


def test_support_is_recorded_off_to_the_side(cohort):
    """Per-gene support must not land in ``points``, where it would look like a gene."""
    atlas = build_atlas(cohort, reference_embryo_id="e0", k_neighbors=4, verbose=False)
    assert "support_pax2a" in atlas.diagnostics.columns
    assert "support_pax2a" not in atlas.points.columns
    assert "support_pax2a" not in gene_columns(atlas.points)


def test_a_point_with_no_measuring_neighbour_is_nan_not_zero(cohort):
    """Unknown and absent are different answers, and only NaN says unknown."""
    far = cohort.copy()
    # Push e1 (the only pax2a embryo) far away so e0's anchors never reach it.
    far.loc[far["embryo_id"] == "e1", ["x_reg", "y_reg", "z_reg"]] += 10_000
    atlas = build_atlas(far, reference_embryo_id="e0", k_neighbors=3, verbose=False)
    assert atlas.points["pax2a"].isna().all()


# -- the figure ---------------------------------------------------------------

def test_gating_keeps_a_single_positive_gene_pure(cohort):
    """Sub-threshold channels must not tint a nucleus once gating is on."""
    df = pd.DataFrame({
        "x": [0.0], "y": [0.0], "z": [0.0],
        "hand2": [0.8],     # cyan  (0, 1, 1)
        "wt1a": [0.04],     # magenta, below the cut
    })
    # color_scale="full" isolates hue from intensity, which is what this asserts.
    style = dict(threshold=0.05, quantile_clip=1.0, color_scale="full")
    ungated = additive_style(df, ["hand2", "wt1a"], **style)["rgb"][0]
    gated = additive_style(df, ["hand2", "wt1a"], gate_below_threshold=True,
                           **style)["rgb"][0]
    assert ungated[0] > 0.0          # red channel picked up from sub-threshold wt1a
    assert gated[0] == pytest.approx(0.0)
    assert gated[1] == pytest.approx(1.0) and gated[2] == pytest.approx(1.0)


def test_hue_follows_whichever_gene_is_stronger():
    """Two positive genes must not average to the midpoint regardless of level."""
    df = pd.DataFrame({"hand2": [0.9, 0.1], "wt1a": [0.1, 0.9]})
    rgb = additive_style(df, ["hand2", "wt1a"], quantile_clip=1.0,
                         color_scale="full")["rgb"]
    hand2_led, wt1a_led = rgb[0], rgb[1]
    assert hand2_led[1] > hand2_led[0]   # green channel (cyan) leads
    assert wt1a_led[0] > wt1a_led[1]     # red channel (magenta) leads


def test_dim_positives_are_paler_and_smaller_than_bright_ones():
    """The point of color_scale="intensity": magnitude visible in the colour."""
    df = pd.DataFrame({"hand2": [0.06, 0.9]})
    theme_grey = DARK.silent_rgb
    style = additive_style(df, ["hand2"], mode="dark", quantile_clip=1.0)
    dim, bright = style["rgb"][0], style["rgb"][1]

    # "Paler" means nearer the silent grey and further from the pure hue.
    assert np.linalg.norm(dim - theme_grey) < np.linalg.norm(bright - theme_grey)
    assert bright == pytest.approx(gene_color("hand2", 0), abs=1e-6)
    assert style["sizes"][0] < style["sizes"][1]


def test_full_scale_draws_a_dim_positive_exactly_like_a_bright_one():
    df = pd.DataFrame({"hand2": [0.06, 0.9]})
    rgb = additive_style(df, ["hand2"], quantile_clip=1.0, color_scale="full")["rgb"]
    assert rgb[0] == pytest.approx(rgb[1])


def test_min_saturation_keeps_the_palest_positive_off_the_silent_grey():
    df = pd.DataFrame({"hand2": [1e-4, 1.0]})
    for floor in (0.05, 0.4):
        rgb = additive_style(df, ["hand2"], mode="dark", quantile_clip=1.0,
                             threshold=1e-5, min_saturation=floor)["rgb"]
        assert np.linalg.norm(rgb[0] - DARK.silent_rgb) > 0.0
    tight = additive_style(df, ["hand2"], mode="dark", quantile_clip=1.0,
                           threshold=1e-5, min_saturation=0.05)["rgb"][0]
    loose = additive_style(df, ["hand2"], mode="dark", quantile_clip=1.0,
                           threshold=1e-5, min_saturation=0.4)["rgb"][0]
    assert np.linalg.norm(loose - DARK.silent_rgb) > np.linalg.norm(tight - DARK.silent_rgb)


def test_unknown_color_scale_is_refused():
    with pytest.raises(ValueError, match="'intensity' or 'full'"):
        additive_style(pd.DataFrame({"hand2": [0.5]}), ["hand2"], color_scale="hsv")


def _panel_axes(fig):
    """This module's own panels, excluding the per-gene colorbar axes matplotlib
    appends alongside them -- a colorbar's own colour patches are a collection
    too, and would otherwise inflate a "how many points got drawn" count."""
    return [ax for ax in fig.axes if ax.get_label() != "<colorbar>"]


def test_silent_nuclei_are_kept_by_default_and_can_be_dropped(cohort, tmp_path):
    """Grey context by default; ``keep_silent=False`` is the strict view."""
    default = plot_additive_gene_2d(
        cohort, threshold=0.05, verbose=False, save_path=tmp_path / "default.png")
    drawn_by_default = sum(
        int(c.get_offsets().shape[0]) for ax in _panel_axes(default) for c in ax.collections)
    matplotlib.pyplot.close(default)
    assert drawn_by_default == len(cohort)

    drawn = {}
    for keep_silent in (False, True):
        fig = plot_additive_gene_2d(
            cohort, threshold=0.05, keep_silent=keep_silent, verbose=False,
            save_path=tmp_path / f"keep{keep_silent}.png",
        )
        drawn[keep_silent] = sum(
            int(collection.get_offsets().shape[0])
            for ax in _panel_axes(fig) for collection in ax.collections
        )
        matplotlib.pyplot.close(fig)
    assert drawn[False] < drawn[True] == len(cohort)


def test_one_projection_reflows_into_a_grid(cohort, tmp_path):
    fig = plot_additive_gene_2d(
        cohort, n_cols=2, verbose=False, save_path=tmp_path / "grid.png",
    )
    visible = [ax for ax in _panel_axes(fig) if ax.get_visible()]
    assert len(visible) == 2          # two embryos, one projection, two columns
    matplotlib.pyplot.close(fig)


def test_n_cols_is_refused_with_several_projections(cohort):
    with pytest.raises(ValueError, match="exactly one projection"):
        plot_additive_gene_2d(
            cohort, projections=("XY", "XZ"), n_cols=2, verbose=False,
        )


def test_an_atlas_plots_from_the_same_call(cohort, tmp_path):
    atlas = build_atlas(cohort, reference_embryo_id="e0", k_neighbors=3, verbose=False)
    fig = plot_additive_gene_2d(
        atlas, threshold="q0.9", verbose=False, save_path=tmp_path / "atlas.png",
    )
    assert (tmp_path / "atlas.png").exists()
    matplotlib.pyplot.close(fig)


def test_unmatched_projection_names_are_an_error_not_an_empty_figure(cohort):
    with pytest.raises(ValueError, match="no panels left"):
        plot_additive_gene_2d(cohort, projections=("saggital",), verbose=False)


# -- discrete positivity status, as opposed to a continuous additive blend ----

def test_negative_nucleus_gets_the_theme_silent_grey():
    assert np.allclose(_category_color((), DARK), DARK.silent_rgb)


def test_single_positive_nucleus_gets_its_own_gene_colour():
    assert np.allclose(_category_color(("hand2",), DARK), gene_color("hand2"))


def test_double_positive_nucleus_gets_the_qualitative_combo_colour():
    """Categorical, not additive: a double must not reproduce _combo_color's mix."""
    combo = ("hand2", "tbx1")
    assert np.allclose(_category_color(combo, DARK), _combo_qualitative_color(combo))
    # And it must genuinely be a different recipe from the old (buggy) behaviour,
    # not coincidentally the same swatch by chance of the palette.
    assert not np.allclose(_category_color(combo, DARK), _combo_color(combo))

    # Category tuples are still built in gene_list order (positivity_categories'
    # job), but the qualitative colour itself must be order-independent -- the
    # same biological combo, met via either gene ordering, is one status.
    reversed_combo = ("tbx1", "hand2")
    assert np.allclose(
        _combo_qualitative_color(combo), _combo_qualitative_color(reversed_combo)
    )
    cuts = {"hand2": 0.05, "tbx1": 0.05}
    df = pd.DataFrame({"hand2": [0.8], "tbx1": [0.6]})
    _, categories, _ = _positivity_categories(df, ["hand2", "tbx1"], cuts)
    assert categories == [("hand2", "tbx1")]
    _, categories_reordered, _ = _positivity_categories(df, ["tbx1", "hand2"], cuts)
    assert categories_reordered == [("tbx1", "hand2")]


def test_combo_qualitative_color_is_deterministic_across_calls():
    combo = ("hand2", "tbx5a")
    first = _combo_qualitative_color(combo)
    second = _combo_qualitative_color(combo)
    assert np.array_equal(first, second)
    # A fresh categorisation run (a new frame, new df) must land on the same
    # colour too -- it must not depend on call order or what else was plotted.
    cuts = {"hand2": 0.05, "tbx5a": 0.05}
    df = pd.DataFrame({"hand2": [0.9], "tbx5a": [0.7]})
    _, categories, _ = _positivity_categories(df, ["hand2", "tbx5a"], cuts)
    assert np.array_equal(_combo_qualitative_color(categories[0]), first)


def test_different_combos_get_different_qualitative_colours():
    # Picked to land in different COMBO_RGB slots (checked directly against the
    # crc32 hash rather than assumed) -- with only 8 palette entries some other
    # combo triple would be a genuine, expected hash collision, not a bug.
    a = _combo_qualitative_color(("hand2", "tbx1"))
    b = _combo_qualitative_color(("hand2", "wt1a"))
    c = _combo_qualitative_color(("wt1a", "osr1"))
    assert not np.allclose(a, b)
    assert not np.allclose(a, c)
    assert not np.allclose(b, c)


def test_combo_qualitative_color_is_unrelated_to_its_constituent_genes():
    """The whole point: a combo swatch must not reproduce either gene's own hue."""
    combo = ("hand2", "tbx1")
    combo_rgb = _combo_qualitative_color(combo)
    assert not np.allclose(combo_rgb, gene_color("hand2"))
    assert not np.allclose(combo_rgb, gene_color("tbx1"))
    # Nor the old additive mix of the two, which is the bug this replaces.
    assert not np.allclose(combo_rgb, _combo_color(combo))


def test_an_unmeasured_gene_is_dropped_from_the_category_not_called_negative(cohort):
    """The rotating-panel case: e0 never carries pax2a, e1 never carries tbx1."""
    e0 = cohort[cohort["embryo_id"] == "e0"].reset_index(drop=True)
    cuts = {"hand2": 0.05, "tbx1": 0.05, "pax2a": 0.05}
    _, categories, measured = _positivity_categories(
        e0, ["hand2", "tbx1", "pax2a"], cuts
    )
    assert measured == ["hand2", "tbx1"]
    # No category ever names pax2a for e0 -- neither positive nor (implicitly)
    # negative, because it was never measured here.
    assert all("pax2a" not in cat for cat in categories)
    # And a nucleus positive for both of e0's real genes is a double, not a triple
    # padded out with an unmeasured one.
    both = e0.index[(e0["hand2"] >= 0.05) & (e0["tbx1"] >= 0.05)]
    assert len(both) > 0
    assert categories[both[0]] == ("hand2", "tbx1")


def test_positivity_status_runs_on_a_plain_dataframe(cohort, tmp_path):
    e0 = cohort[cohort["embryo_id"] == "e0"]
    fig = plot_gene_positivity_status_2d(
        e0, threshold=0.05, verbose=False, save_path=tmp_path / "single_frame.png",
    )
    assert (tmp_path / "single_frame.png").exists()
    matplotlib.pyplot.close(fig)


def test_positivity_status_runs_on_a_list_of_labelled_frames(cohort, tmp_path):
    e0 = cohort[cohort["embryo_id"] == "e0"]
    e1 = cohort[cohort["embryo_id"] == "e1"]
    fig = plot_gene_positivity_status_2d(
        [("e0", e0), ("e1", e1)], threshold=0.05, genes=["hand2"], verbose=False,
        save_path=tmp_path / "two_frames.png",
    )
    assert (tmp_path / "two_frames.png").exists()
    # Two embryos, one XY projection each, drawn one row apiece.
    visible = [ax for ax in fig.axes if ax.get_visible()]
    assert len(visible) == 2
    matplotlib.pyplot.close(fig)


def test_positivity_status_keeps_or_drops_negative_nuclei(cohort, tmp_path):
    e0 = cohort[cohort["embryo_id"] == "e0"]
    kept = plot_gene_positivity_status_2d(
        e0, threshold=0.05, keep_silent=True, verbose=False,
        save_path=tmp_path / "kept.png",
    )
    drawn_kept = sum(int(c.get_offsets().shape[0]) for ax in kept.axes for c in ax.collections)
    matplotlib.pyplot.close(kept)
    assert drawn_kept == len(e0)

    dropped = plot_gene_positivity_status_2d(
        e0, threshold=0.05, keep_silent=False, verbose=False,
        save_path=tmp_path / "dropped.png",
    )
    drawn_dropped = sum(
        int(c.get_offsets().shape[0]) for ax in dropped.axes for c in ax.collections
    )
    matplotlib.pyplot.close(dropped)
    assert drawn_dropped < drawn_kept


def test_positivity_status_plots_from_an_atlas(cohort, tmp_path):
    atlas = build_atlas(cohort, reference_embryo_id="e0", k_neighbors=3, verbose=False)
    fig = plot_gene_positivity_status_2d(
        atlas, threshold="q0.9", verbose=False, save_path=tmp_path / "atlas.png",
    )
    assert (tmp_path / "atlas.png").exists()
    matplotlib.pyplot.close(fig)


# -- plot_additive_gene_2d's legend reads as a colour key, not a frequency table --

def test_additive_gene_2d_combo_legend_has_no_count(cohort, tmp_path):
    fig = plot_additive_gene_2d(
        cohort, threshold=0.05, verbose=False, save_path=tmp_path / "gene2d.png",
    )
    legend = next(ax.get_legend() for ax in fig.axes if ax.get_legend() is not None)
    labels = [text.get_text() for text in legend.get_texts()]
    matplotlib.pyplot.close(fig)
    assert labels  # something is in the legend
    assert not any("n=" in label for label in labels)


def test_plot_additive_2d_combo_legend_keeps_its_count_by_default(cohort, tmp_path):
    fig = plot_additive_2d(cohort, genes=["hand2", "tbx1"], mode="dark",
                           save_path=tmp_path / "additive2d.png")
    legend = next(ax.get_legend() for ax in fig.axes if ax.get_legend() is not None)
    labels = [text.get_text() for text in legend.get_texts()]
    matplotlib.pyplot.close(fig)
    combo_labels = [label for label in labels if "+" in label]
    assert combo_labels, "expected at least one combo swatch in this fixture"
    assert all("n=" in label for label in combo_labels)


def test_additive_gene_2d_can_still_ask_for_counts_via_plot_kwargs(cohort, tmp_path):
    fig = plot_additive_gene_2d(
        cohort, threshold=0.05, verbose=False, legend_counts=True,
        save_path=tmp_path / "gene2d_counts.png",
    )
    legend = next(ax.get_legend() for ax in fig.axes if ax.get_legend() is not None)
    labels = [text.get_text() for text in legend.get_texts()]
    matplotlib.pyplot.close(fig)
    combo_labels = [label for label in labels if "+" in label]
    assert combo_labels and all("n=" in label for label in combo_labels)


# -- finding masks from an earlier run ----------------------------------------

def _fake_run(root, cohort="wt_12s_dorsal_20X", embryos=("a", "b")):
    embryos_dir = root / cohort / "embryos"
    for embryo_id in embryos:
        (embryos_dir / embryo_id).mkdir(parents=True)
        (embryos_dir / embryo_id / f"{embryo_id}_nuclear_masks.npy").write_bytes(b"")
    return embryos_dir


@pytest.mark.parametrize("how", ["run_root", "cohort_dir", "embryos_dir"])
def test_masks_are_found_from_any_level_of_a_previous_run(tmp_path, how):
    """Segmentation is the expensive step; naming its output must not be fiddly."""
    from register_embryos.workflow import find_masks_dir

    embryos_dir = _fake_run(tmp_path / "20260831")
    given = {
        "run_root": tmp_path / "20260831",
        "cohort_dir": embryos_dir.parent,
        "embryos_dir": embryos_dir,
    }[how]
    assert find_masks_dir(given, cohort_name="wt_12s_dorsal_20X") == embryos_dir


def test_a_run_root_without_the_cohort_name_still_resolves(tmp_path):
    from register_embryos.workflow import find_masks_dir

    embryos_dir = _fake_run(tmp_path / "20260831")
    assert find_masks_dir(embryos_dir.parent) == embryos_dir


def test_an_empty_run_lists_what_was_tried(tmp_path):
    """A wrong path must not look like missing masks."""
    from register_embryos.workflow import find_masks_dir

    (tmp_path / "20260901").mkdir()
    with pytest.raises(FileNotFoundError, match="Tried:"):
        find_masks_dir(tmp_path / "20260901", cohort_name="wt_12s_dorsal_20X")


# -- keeping debris out of the nucleus table ----------------------------------

def test_2d_assignment_cap_drops_debris_far_from_any_nucleus():
    """Unbounded nearest-nucleus assignment measures a distant speck as expression."""
    from register_embryos.assignment import assign_signal_pixels_2d

    masks = np.zeros((1, 64, 64), dtype=int)
    masks[0, 2:6, 2:6] = 1                 # one nucleus in the corner
    signal = np.zeros((1, 64, 64), dtype=bool)
    signal[0, 7, 7] = True                 # genuine perinuclear signal, ~2 px away
    signal[0, 60, 60] = True               # debris, most of the frame away

    unbounded = assign_signal_pixels_2d(masks, signal, xy_um=1.0, verbose=False)
    assert unbounded[0, 7, 7] == 1
    assert unbounded[0, 60, 60] == 1       # handed to the only nucleus there is

    capped = assign_signal_pixels_2d(masks, signal, xy_um=1.0, max_distance=10.0,
                                     verbose=False)
    assert capped[0, 7, 7] == 1            # near signal survives
    assert capped[0, 60, 60] == 0          # debris does not


def test_2d_assignment_cap_is_in_micrometres_not_pixels():
    """A cap stated in um must not change meaning when the binning does."""
    from register_embryos.assignment import assign_signal_pixels_2d

    masks = np.zeros((1, 32, 32), dtype=int)
    masks[0, 0, 0] = 1
    signal = np.zeros((1, 32, 32), dtype=bool)
    signal[0, 0, 10] = True                # 10 px from the nucleus

    # 10 px at 0.5 um/px is 5 um -> inside a 6 um cap; at 2 um/px it is 20 um -> out.
    assert assign_signal_pixels_2d(masks, signal, xy_um=0.5, max_distance=6.0,
                                   verbose=False)[0, 0, 10] == 1
    assert assign_signal_pixels_2d(masks, signal, xy_um=2.0, max_distance=6.0,
                                   verbose=False)[0, 0, 10] == 0


# -- resuming from finished tables --------------------------------------------

def test_cohort_dir_resolves_from_the_run_root_or_the_file(tmp_path):
    from register_embryos.workflow import find_cohort_dir

    cohort_dir = tmp_path / "20260831" / "wt_12s_dorsal_20X"
    cohort_dir.mkdir(parents=True)
    table = cohort_dir / "combined_nucleus_table.csv"
    table.write_text("embryo_id\n")

    for given in (tmp_path / "20260831", cohort_dir, table):
        assert find_cohort_dir(given, cohort_name="wt_12s_dorsal_20X") == cohort_dir


def test_missing_table_names_the_paths_tried(tmp_path):
    from register_embryos.workflow import find_cohort_dir

    with pytest.raises(FileNotFoundError, match="combined_nucleus_table.csv"):
        find_cohort_dir(tmp_path, cohort_name="wt_12s_dorsal_20X")


def test_load_registration_takes_the_reference_from_the_residuals(tmp_path):
    """Which embryo everything was aligned to is not recoverable from coordinates."""
    from register_embryos.naming import CohortKey
    from register_embryos.workflow import CohortWorkflow

    cohort_dir = tmp_path / "run" / "wt_12s_dorsal_20X"
    cohort_dir.mkdir(parents=True)
    registered = pd.DataFrame({
        "embryo_id": ["a"] * 3 + ["b"] * 3,
        "x": range(6), "y": range(6), "z": [0] * 6,
        "x_reg": range(6), "y_reg": range(6), "z_reg": [0] * 6,
        "hand2": [0.5] * 6,
    })
    registered.to_csv(cohort_dir / "registered_nucleus_table.csv", index=False)
    # "b" is the reference even though "a" comes first in the table.
    pd.DataFrame([{"embryo_id": "a", "reference_embryo_id": "b", "mean_before": 9.0,
                   "mean_after": 3.0}]).to_csv(
        cohort_dir / "registration_residuals.csv", index=False)

    wf = CohortWorkflow(
        cohort=CohortKey("wt", "12s", "dorsal", "20X"), embryos=[],
        output_root=tmp_path / "out",
    )
    result = wf.load_registration(cohort_dir, verbose=False)
    assert result.reference_embryo_id == "b"
    assert sorted(result.embryo_ids) == ["a", "b"]
    assert not wf.combined.empty        # standing in for the un-run build_tables


# -- per-gene panels on a rotating panel --------------------------------------

def test_gene_panels_leave_out_unmeasured_nuclei(cohort, tmp_path):
    """NaN is "not measured here", and drawing it grey asserts an unobserved negative."""
    from register_embryos.plotting import plot_gene_panels_2d

    dropped = plot_gene_panels_2d(cohort, threshold=0.05,
                                  save_path=tmp_path / "dropped.png")
    kept = plot_gene_panels_2d(cohort, threshold=0.05, drop_unmeasured=False,
                               save_path=tmp_path / "kept.png")

    def drawn(fig, gene):
        ax = next(a for a in fig.axes if gene in a.get_title())
        return sum(int(c.get_offsets().shape[0]) for c in ax.collections)

    # pax2a is in e1 only, so its panel should show half the cohort, not all of it.
    assert drawn(dropped, "pax2a") == (cohort["pax2a"].notna()).sum()
    assert drawn(kept, "pax2a") == len(cohort)
    assert "1 of 2 embryos" in next(
        a.get_title() for a in dropped.axes if "pax2a" in a.get_title())
    matplotlib.pyplot.close(dropped)
    matplotlib.pyplot.close(kept)


# -- the rotation cap has to bind during the fit ------------------------------

def _rotated(points, degrees):
    angle = np.radians(degrees)
    rotation = np.array([[np.cos(angle), -np.sin(angle), 0.0],
                         [np.sin(angle), np.cos(angle), 0.0],
                         [0.0, 0.0, 1.0]])
    return points @ rotation.T


@pytest.fixture
def slab():
    """A cloud shaped like a dorsal embryo: wide, thin in z, mildly elongated.

    Mildly elongated on purpose. An isotropic blob fits equally well at *any*
    rotation, so it cannot tell a good fit from a bad one and any residual
    comparison on it is noise -- which is close to the real problem (in-plane aspect
    1.18) but useless as a test.
    """
    rng = np.random.default_rng(3)
    xy = rng.normal(0, 1, (900, 2)) * np.array([110.0, 70.0])
    z = rng.normal(0, 2, (900, 1))
    return np.hstack([xy, z])


def test_constrained_fit_stays_inside_the_cap_when_the_free_fit_wants_a_flip(slab):
    from register_embryos.registration import icp_point_to_point, rotation_angles

    target = _rotated(slab, 170.0)
    _, transform = icp_point_to_point(
        slab, target, pca_init=True, inplane_only=True, max_rotation_deg=30.0)
    # The free fit would take the 170 degrees; the cap must hold anyway.
    in_plane, tilt = rotation_angles(transform)
    assert abs(in_plane) <= 30.0 + 1e-6
    assert tilt == pytest.approx(0.0, abs=1e-6)


def test_the_cap_does_not_become_the_answer(slab):
    """Clamping a flipped fit returns the cap; projecting each iteration does not.

    The truth here is a small rotation. An unconstrained fit on a near-symmetric
    cloud can instead land ~180 degrees away, and clamping *that* to a 30 degree cap
    yields exactly 30 -- a rotation nobody asked for, reached by truncating a wrong
    answer. Measured on the real cohort, that left an embryo worse aligned than the
    flip it came from (mean NN 8.09 -> 10.88) where the projected fit reached
    -7.4 degrees at 8.02.
    """
    from register_embryos.registration import (
        _apply_transform, _constrain_rotation, icp_point_to_point, rotation_angles,
    )

    target = _rotated(slab, 8.0)
    # What an unconstrained fit produces on this data: the small true rotation, ~180
    # degrees out. Constructed rather than fitted so the test pins the clamping
    # behaviour and not PCA's choice on one particular fixture.
    flipped = np.eye(4)
    flipped[:3, :3] = _rotated(np.eye(3), 8.0 - 180.0)

    clamped = _constrain_rotation(flipped, slab.mean(axis=0), 30.0, True)
    projected_points, projected = icp_point_to_point(
        slab, target, pca_init=False, inplane_only=True, max_rotation_deg=30.0)

    # Clamping saturates: the answer is the boundary, whatever the data said.
    assert abs(abs(rotation_angles(clamped)[0]) - 30.0) < 1e-6
    # Projecting finds the real 8 degrees instead.
    assert rotation_angles(projected)[0] == pytest.approx(8.0, abs=2.0)

    tree = cKDTree(target)
    clamped_nn = tree.query(_apply_transform(slab, clamped))[0].mean()
    projected_nn = tree.query(projected_points)[0].mean()
    assert projected_nn < clamped_nn


def test_a_constrained_fit_still_recovers_a_real_small_rotation(slab):
    """The cap must not flatten a genuine correction to zero."""
    from register_embryos.registration import icp_point_to_point, rotation_angles

    target = _rotated(slab, 12.0)
    _, transform = icp_point_to_point(
        slab, target, pca_init=False, inplane_only=True, max_rotation_deg=30.0)
    assert rotation_angles(transform)[0] == pytest.approx(12.0, abs=2.0)


def test_load_tables_recovers_the_orientations_that_gate_the_cap(tmp_path):
    """The resume path lost them, and register() then silently ran unconstrained."""
    from register_embryos.naming import CohortKey
    from register_embryos.orientation import OrientationSet
    from register_embryos.workflow import CohortWorkflow

    cohort_dir = tmp_path / "20260831" / "wt_12s_dorsal_20X"
    cohort_dir.mkdir(parents=True)
    pd.DataFrame({"embryo_id": ["a", "b"], "x": [0.0, 1.0], "y": [0.0, 1.0],
                  "z": [0.0, 0.0], "hand2": [0.5, 0.5]}).to_csv(
        cohort_dir / "combined_nucleus_table.csv", index=False)
    OrientationSet.from_angles(["a", "b"], [153.0, 29.0]).save(
        cohort_dir / "orientation.json")

    wf = CohortWorkflow(cohort=CohortKey("wt", "12s", "dorsal", "20X"), embryos=[],
                        output_root=tmp_path / "out")
    assert len(wf.orientations) == 0
    wf.load_tables(cohort_dir, verbose=False)
    assert len(wf.orientations) == 2


# -- masks must not outlive the orientation they were made at ------------------

def _volume(embryo_id="e0", orientation="identity", shape=(2, 8, 8)):
    from register_embryos.imaging import EmbryoVolume, VoxelSize
    from register_embryos.naming import EmbryoName

    name = EmbryoName(
        date="20260101", embryo_num="1.1", genotype="wt", timepoint="12s",
        view="dorsal", magnification="20X", channels=("hand2",), path=None,
    )
    return EmbryoVolume(
        name=name,
        binned_channels={0: np.zeros(shape, dtype=np.float32),
                         1: np.zeros(shape, dtype=np.float32)},
        voxel=VoxelSize(xy_um=0.86, z_um=1.5), bin_size=7, c_size=2, z_size=14,
        orientation=orientation,
    )


def test_masks_from_a_different_rotation_are_refused(tmp_path):
    """A rotation in a fixed canvas leaves the shape identical, so shape cannot tell."""
    from register_embryos.segmentation import load_segmented

    volume = _volume(orientation="xy 153 deg")
    embryo_dir = tmp_path / volume.embryo_id
    embryo_dir.mkdir(parents=True)
    np.save(embryo_dir / f"{volume.embryo_id}_nuclear_masks.npy",
            np.zeros((2, 8, 8), dtype=int))
    (embryo_dir / f"{volume.embryo_id}_gene_map.json").write_text(json.dumps({
        "gene_map": {"1": "hand2"}, "mode": "2d+link", "anisotropy": 1.0,
        "bin_size": 7, "orientation": "xy 29 deg, flip x",
    }))

    with pytest.raises(ValueError, match="does not change the array shape"):
        load_segmented(embryo_dir, volume, verbose=False)

    # Same masks, matching orientation: fine.
    matching = _volume(orientation="xy 29 deg, flip x")
    assert load_segmented(embryo_dir, matching, verbose=False).mode == "2d+link"


def test_apply_orientation_stamps_what_it_did():
    from register_embryos.orientation import Orientation, apply_orientation

    volume = _volume()
    assert volume.orientation == "identity"
    rotated = apply_orientation(volume, Orientation(xy_rotation=30.0), verbose=False)
    assert rotated.orientation == Orientation(xy_rotation=30.0).describe()
    # An identity orientation returns the volume untouched, so the stamp stays.
    assert apply_orientation(volume, Orientation(), verbose=False).orientation == "identity"


# -- a check that can see what the residual cannot -----------------------------

@pytest.fixture
def two_embryo_domains():
    """Two embryos, each with a compact wt1a domain at one end of the cloud."""
    rng = np.random.default_rng(7)
    frames = []
    for embryo_id in ("a", "b"):
        xy = rng.normal(0, 1, (600, 2)) * np.array([100.0, 70.0])
        df = pd.DataFrame({"embryo_id": embryo_id,
                           "x": xy[:, 0], "y": xy[:, 1], "z": rng.normal(0, 2, 600)})
        # wt1a lives at positive x in both embryos, i.e. they agree once aligned.
        df["wt1a"] = np.where(df["x"] > 60, 0.8, 0.0)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def test_gene_domains_expose_a_flip_the_residual_cannot(two_embryo_domains):
    """The whole reason this check exists."""
    from register_embryos.registration import gene_domain_agreement

    aligned = two_embryo_domains.copy()
    aligned[["x_reg", "y_reg", "z_reg"]] = aligned[["x", "y", "z"]].to_numpy()

    flipped = two_embryo_domains.copy()
    coords = np.array(flipped[["x", "y", "z"]], dtype=float)
    is_b = (flipped["embryo_id"] == "b").to_numpy()
    coords[is_b, :2] *= -1                      # embryo b rotated 180 degrees
    flipped[["x_reg", "y_reg", "z_reg"]] = coords

    good = gene_domain_agreement(aligned, verbose=False)
    bad = gene_domain_agreement(flipped, verbose=False)
    assert good.loc[0, "gene"] == "wt1a" and good.loc[0, "n_embryos"] == 2
    assert good.loc[0, "spread_after"] < bad.loc[0, "spread_after"] / 5


def test_a_gene_in_one_embryo_is_skipped_not_reported_as_perfect(two_embryo_domains):
    """A single embryo has zero spread by definition, which would read as ideal."""
    from register_embryos.registration import gene_domain_agreement

    df = two_embryo_domains.copy()
    df[["x_reg", "y_reg", "z_reg"]] = df[["x", "y", "z"]].to_numpy()
    df["osr1"] = np.where((df["embryo_id"] == "a") & (df["x"] > 60), 0.8, np.nan)

    table = gene_domain_agreement(df, verbose=False)
    assert "wt1a" in set(table["gene"])
    assert "osr1" not in set(table["gene"])


def test_registration_report_warns_on_a_reversing_rotation(two_embryo_domains):
    from register_embryos.registration import RegistrationResult, registration_report

    df = two_embryo_domains.copy()
    df[["x_reg", "y_reg", "z_reg"]] = df[["x", "y", "z"]].to_numpy()
    flip = np.eye(4)
    flip[0, 0] = flip[1, 1] = -1.0              # 180 degrees about z
    result = RegistrationResult(
        registered=df, stats=pd.DataFrame(), reference_embryo_id="a",
        transforms={"a": np.eye(4), "b": flip},
    )
    report = registration_report(result, verbose=False)
    assert any("reverses anterior-posterior" in w for w in report["warnings"])
    assert list(report["rotations"]["embryo_id"]) == ["b"]


# -- choosing which genes to draw ----------------------------------------------

def test_one_gene_can_be_named_as_a_bare_string(cohort, tmp_path):
    """`genes="wt1a"` is the obvious call; iterating a string matched nothing."""
    from register_embryos.plotting import _resolve_genes, plot_additive_gene_2d

    assert _resolve_genes(cohort, "hand2") == ["hand2"]
    fig = plot_additive_gene_2d(cohort, genes="hand2", verbose=False,
                                save_path=tmp_path / "one.png")
    matplotlib.pyplot.close(fig)


def test_a_misspelled_gene_is_an_error_not_a_blank_panel(cohort):
    from register_embryos.plotting import _resolve_genes

    with pytest.raises(ValueError, match="not in the table"):
        _resolve_genes(cohort, ["hand2", "hand3"])
    with pytest.raises(ValueError, match="Available"):
        _resolve_genes(cohort, "wt1a")          # not in this cohort's panel


def test_a_gene_keeps_its_colour_whatever_else_is_plotted():
    """Two figures of one cohort have to be readable together."""
    from register_embryos.plotting import gene_color

    # Position-based fallbacks made this fail for genes outside GENE_RGB.
    for gene in ("hand2", "some_new_gene", "another"):
        assert np.allclose(gene_color(gene, 0), gene_color(gene, 4))


def test_gene_colours_are_stable_between_processes():
    """A salted hash would repaint every figure on restart."""
    import subprocess
    import sys

    code = (
        "from register_embryos.plotting import gene_color;"
        "print(list(gene_color('some_new_gene')))"
    )
    runs = {
        subprocess.run([sys.executable, "-c", code], capture_output=True,
                       text=True, check=True).stdout.strip()
        for _ in range(2)
    }
    assert len(runs) == 1


@pytest.mark.parametrize("selection", [None, "hand2", ["hand2"], ["hand2", "tbx1"]])
def test_every_2d_plot_takes_a_gene_selection(cohort, tmp_path, selection):
    from register_embryos.plotting import (
        plot_additive_2d, plot_additive_gene_2d, plot_gene_by_embryo,
        plot_gene_panels_2d,
    )

    e0 = cohort[cohort["embryo_id"] == "e0"]          # panel is hand2 + tbx1
    for plotter, frame in ((plot_additive_2d, e0), (plot_additive_gene_2d, e0),
                           (plot_gene_panels_2d, e0), (plot_gene_by_embryo, e0)):
        fig = plotter(frame, genes=selection,
                      save_path=tmp_path / f"{plotter.__name__}.png")
        matplotlib.pyplot.close(fig)


# -- per-gene intensity colorbars on plot_additive_gene_2d --------------------

def test_additive_style_exposes_the_ceiling_and_cuts_it_used(cohort):
    """A colorbar has to redraw this exact ramp, so the numbers must be reachable."""
    e0 = cohort[cohort["embryo_id"] == "e0"]
    style = additive_style(e0, ["hand2", "tbx1"], threshold=0.05, quantile_clip=0.9)

    summed = e0[["hand2", "tbx1"]].fillna(0).to_numpy().sum(axis=1)
    assert style["ceiling"] == pytest.approx(np.quantile(summed, 0.9))
    assert style["cuts"] == resolve_gene_cuts(e0, ["hand2", "tbx1"], 0.05)


def test_additive_style_still_returns_ceiling_and_cuts_with_no_genes():
    """The empty-panel early return must not drop the new keys either."""
    style = additive_style(pd.DataFrame({"x": [0.0]}), [])
    assert style["ceiling"] == 0.0
    assert style["cuts"] == {}


def test_gene_colorbars_are_on_by_default_and_add_one_axes_per_gene(cohort, tmp_path):
    without = plot_additive_gene_2d(
        cohort, threshold=0.05, genes=["hand2", "tbx1"], verbose=False,
        show_gene_colorbars=False, save_path=tmp_path / "no_cbar.png",
    )
    n_without = len(without.axes)
    matplotlib.pyplot.close(without)

    with_cbar = plot_additive_gene_2d(
        cohort, threshold=0.05, genes=["hand2", "tbx1"], verbose=False,
        save_path=tmp_path / "with_cbar.png",   # show_gene_colorbars defaults True
    )
    n_with = len(with_cbar.axes)
    matplotlib.pyplot.close(with_cbar)

    assert n_with - n_without == 2   # one colorbar per gene in gene_list order


def test_gene_colorbar_marks_the_threshold(cohort, tmp_path):
    fig = plot_additive_gene_2d(
        cohort, threshold=0.05, genes=["hand2"], verbose=False,
        save_path=tmp_path / "one_gene_cbar.png",
    )
    # The colorbar axes is the last one matplotlib appends to fig.axes -- created
    # after every panel axes, and there is only one gene here to make one of.
    cbar_ax = fig.axes[-1]
    tick_labels = [t.get_text() for t in cbar_ax.get_yticklabels()]
    assert any("(thr)" in t for t in tick_labels)
    matplotlib.pyplot.close(fig)


def test_gene_colorbars_are_skipped_for_full_color_scale(cohort, tmp_path):
    """The flat-then-ramp shape does not exist under color_scale="full"."""
    plain = plot_additive_gene_2d(
        cohort, threshold=0.05, genes=["hand2", "tbx1"], verbose=False,
        show_gene_colorbars=False, save_path=tmp_path / "plain.png",
    )
    n_plain = len(plain.axes)
    matplotlib.pyplot.close(plain)

    full_scale = plot_additive_gene_2d(
        cohort, threshold=0.05, genes=["hand2", "tbx1"], verbose=False,
        style_kwargs={"color_scale": "full"}, save_path=tmp_path / "full.png",
    )
    matplotlib.pyplot.close(full_scale)
    assert len(full_scale.axes) == n_plain
