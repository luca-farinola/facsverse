import warnings

import matplotlib.pyplot as plt
import numpy as np
import pytest

from facsverse import abundance, qc
from facsverse.config import load_config
from facsverse.plotting import style as S


def test_sample_pca_per_group_and_combined(synthetic_adata):
    a = synthetic_adata
    res = qc.sample_pca(a, ["BM"], sample_unit="MouseID")
    assert res["scores"].shape[0] == 4                 # one point per mouse
    assert set(res["scores"]["label"]) == {"1", "2", "3", "4"}
    # A vs B mice differ by a shift in every marker -> PC1 separates them
    s = res["scores"]
    assert np.sign(s.loc[s["Group"] == "A", "PC1"]).nunique() == 1
    res_all = qc.sample_pca(a, ["BM", "Blood"], sample_unit="MouseID", min_shared_markers=10)
    assert res_all["scores"].shape[0] == 8


def test_sample_pca_requires_shared_markers(synthetic_adata):
    a = synthetic_adata.copy()
    a.X[(a.obs["wsp_group"] == "Blood").to_numpy(), :5] = np.nan   # Blood lacks 5 markers
    assert len(qc.shared_markers(a, ["BM", "Blood"])) == 7
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        assert qc.sample_pca(a, ["BM", "Blood"], min_shared_markers=10) is None
    assert qc.sample_pca(a, ["BM", "Blood"], min_shared_markers=5) is not None


def test_frequencies_and_stats(synthetic_adata):
    f = abundance.frequencies(synthetic_adata, "flowjo_population")
    tot = f.groupby("sample_id", observed=True)["percent"].sum()
    assert np.allclose(tot, 100)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        st = abundance.compare_groups(f, "Group", within="wsp_group")
    assert st["low_n"].all()                            # 2 vs 2 mice
    assert st["p_adj"].between(0, 1).all()


def test_bh_adjustment():
    p = np.array([0.01, 0.04, 0.03, 0.2])
    q = abundance._bh(p)
    assert np.all(q >= p)
    assert q[np.argmin(p)] == pytest.approx(0.04)


def test_style_palette_and_detached_axes(tmp_path):
    S.set_style()
    assert S.categorical_colors(3) == S.CATEGORICAL[:3]
    many = S.categorical_colors(20)
    assert len(set(many)) == 20
    cmap = S.color_map(["ungated", "A", "B"])
    assert cmap["ungated"] == S.NEUTRAL and cmap["A"] == S.CATEGORICAL[0]
    fig, ax = S.figure("single", 50)
    ax.plot([0, 1, 2], [0, 1, 4])
    ax.set_xticks([0, 1, 2], ["a", "b", "c"], rotation=45)
    S.detach_axes(ax, offset=5)
    assert not ax.spines["top"].get_visible()
    assert ax.spines["left"].get_position() == ("outward", 5)
    assert ax.get_xticklabels()[0].get_rotation() == 45   # rotation survives the spine move
    paths = S.save_figure(fig, "t", tmp_path, formats=["png", "pdf"])
    assert all(p.exists() for p in paths)
    plt.close(fig)


def test_example_config_loads():
    from conftest import CONFIG
    cfg = load_config(CONFIG)
    assert cfg.analysis.sample_unit == "MouseID"
    assert cfg.import_.population_names == {}
    assert cfg.paths.wsp.endswith("FlowjoSession.wsp")


def test_unknown_config_key_rejected(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("paths: {wsp: a.wsp, fcs_dir: .}\nanalysis: {sampel_unit: x}\n")
    with pytest.raises(ValueError, match="sampel_unit"):
        load_config(p)


def test_population_profile_and_heatmap(synthetic_adata):
    import matplotlib
    matplotlib.use("Agg")
    from facsverse import qc as _qc
    from facsverse.plotting import expression as _px

    a = synthetic_adata[synthetic_adata.obs["wsp_group"] == "Blood"].copy()
    prof = _qc.population_profile(a, ["Cells", "Pos"], markers=list(a.var_names[:5]), sample_unit="MouseID", compare_by="Group")
    assert prof["matrix"].shape == (4, 5)
    assert list(prof["labels"]) == ["1", "2", "3", "4"]
    assert prof["ari"] == 1.0                      # the fixture shifts mice 3+4 (Group B) up
    assert abs(prof["p_perm"] - 1 / 3) < 1e-9     # 2 vs 2: a perfect split by chance 1 in 3
    _px.plot_population_heatmap(prof, cluster_markers=True, show_values=True)
    # both tissues: labels made unique with the tissue; too-small samples are dropped with a warning
    with pytest.warns(UserWarning):
        p2 = _qc.population_profile(synthetic_adata, "Pos", sample_unit="MouseID", min_cells=200)
    assert p2["dropped"] and len(p2["matrix"]) < 8
    p3 = _qc.population_profile(synthetic_adata, ["Cells", "Pos"], sample_unit="MouseID")
    assert p3["labels"].is_unique and p3["labels"].str.contains("Blood").any()
    with pytest.raises(KeyError):
        _qc.population_profile(a, "nope")
