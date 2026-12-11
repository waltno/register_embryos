"""Unit tests for the uniform pipeline's pure functions (no ND2 / GPU needed)."""
import numpy as np

from register_embryos.pipeline.config import SegmentationConfig
from register_embryos.pipeline.preprocess import preprocess_dapi
from register_embryos.pipeline.relink import relink


def test_relink_merges_unlinked_split_nucleus():
    m = np.zeros((3, 20, 20), np.uint32)
    m[0, 5:10, 5:10] = 1          # nucleus A, plane 0
    m[1, 5:9, 5:9] = 2            # same nucleus, left split by 2d+link (different id)
    m[1, 12:16, 12:16] = 3        # separate nucleus
    m[2, 12:16, 12:16] = 3        # already linked
    out, info = relink(m, 0.5)
    assert info == {"n_before": 3, "n_pairs": 1, "n_after": 2}
    assert out[0, 6, 6] == out[1, 6, 6] != out[1, 13, 13]


def test_relink_keeps_weak_overlap_apart():
    m = np.zeros((2, 20, 20), np.uint32)
    m[0, 0:10, 0:10] = 1
    m[1, 8:18, 8:18] = 2          # 4 px overlap of 100: < 0.5
    _, info = relink(m, 0.5)
    assert info["n_after"] == 2


def test_preprocess_window_is_otsu_relative_and_bounded():
    rng = np.random.default_rng(0)
    d = rng.uniform(0, 0.05, (4, 64, 64)).astype(np.float32)
    d[:, 20:30, 20:30] = 0.6
    x, used = preprocess_dapi(d, SegmentationConfig(haze_sigma_px=None, clahe=None))
    assert used["window_lo"] == 0.5 * used["otsu"]
    assert 0 <= x.min() and x.max() <= 1 and x[0, 25, 25] == 1


def test_panel_of_reads_channel_order():
    from register_embryos.pipeline.measure import panel_of
    assert panel_of("20260505_1.6_wt_12s_dorsal_20X_hand2_tbx1_wt1a") == ["hand2", "tbx1", "wt1a"]


def test_measure_config_gene_window_override():
    from register_embryos.pipeline.config import MeasureConfig
    mc = MeasureConfig()
    assert mc.window_for("pax2a") == (0.80, 0.995)
    assert mc.window_for("hand2") == (0.90, 0.999)
