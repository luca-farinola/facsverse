"""Figure options: chosen colours, and labels/legends that do not overlap the data."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_hex

from facsverse.plotting import style as S


@pytest.fixture(autouse=True)
def _reset_colors():
    S.set_style()
    S.set_colors(reset=True)
    yield
    S.set_colors(reset=True)
    plt.close("all")


def _boxes_overlap(a, b) -> bool:
    return not (a.x1 <= b.x0 or b.x1 <= a.x0 or a.y1 <= b.y0 or b.y1 <= a.y0)


# ---------------------------------------------------------------- colour API
def test_set_colors_applies_everywhere_and_merge_ignores_unknown(synthetic_adata):
    auto = S.color_map(["A", "B", "C"])
    S.set_colors({"B": "red"})
    assert S.color_map(["A", "B", "C"])["B"] == to_hex("red")
    assert S.color_map(["A", "B", "C"])["A"] == auto["A"]              # others keep their colour
    assert S.colors_for(synthetic_adata, "Group")["B"] == to_hex("red")  # adata-based figures too
    merged = S.merge_colors({"1": "#000000", "2": "#111111"}, {1: "blue", "typo": "green"})
    assert merged == {"1": to_hex("blue"), "2": "#111111"}             # matched as text, typos ignored
    S.set_colors(reset=True)
    assert S.color_map(["A", "B"])["B"] == auto["B"]


def test_set_obs_colors_is_stored(synthetic_adata):
    a = synthetic_adata.copy()
    S.set_obs_colors(a, "Group", {"A": "#123456"})
    assert list(a.uns["Group_colors"])[0] == "#123456"
    assert S.colors_for(a, "Group")["A"] == "#123456"


def test_figures_take_colors(synthetic_adata):
    from facsverse import abundance, qc
    from facsverse.plotting import abundance as pa
    from facsverse.plotting import embedding as pe
    from facsverse.plotting import qc as pq

    a = synthetic_adata.copy()
    res = qc.sample_pca(a, ["BM"], sample_unit="MouseID")
    fig = pq.plot_sample_pca(res, color_by="Group", colors={"B": "#d03b3b"})
    dots = {c.get_label(): to_hex(c.get_facecolor()[0]) for c in fig.axes[0].collections if c.get_label() in "AB"}
    assert dots["B"] == "#d03b3b" and dots["A"] == S.CATEGORICAL[0]
    a.obsm["X_umap"] = np.asarray(a.X[:, :2])
    ax = pe.plot_embedding(a, "umap", "Group", colors={"A": "#00ff00"})
    assert "#00ff00" in {to_hex(c) for c in ax.collections[0].get_facecolors()}
    f = abundance.frequencies(a, "flowjo_population")
    fig = pa.plot_stacked_bars(f, colors={"Pos": "#abcdef"})
    assert "#abcdef" in {to_hex(p.get_facecolor()) for p in fig.axes[0].patches}


# ---------------------------------------------------------------- layout
def test_event_count_legends_sit_above_the_data(synthetic_adata):
    from facsverse.plotting import qc as pq

    a = synthetic_adata.copy()
    a.uns["gate_counts"] = pd.DataFrame([
        {"sample_id": s, "wsp_group": g, "gate_key": k, "name": k.split(" > ")[-1], "total_events": 300,
         "pct_total": p}
        for s, g in a.obs.groupby("sample_id", observed=True)["wsp_group"].first().items()
        for k, p in (("Cells", 100.0), ("Cells > Pos", 40.0))])
    fig = pq.plot_event_counts(a, gates=["Cells", "Pos"])
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    for ax in fig.axes:
        leg = ax.get_legend()
        assert leg is not None and leg.get_window_extent(r).y0 >= ax.get_window_extent(r).y1 - 1
    labels = [t.get_text() for t in fig.axes[0].get_xticklabels() if t.get_text()]
    assert len(labels) == len(set(labels))                             # no "0K 0K 1K 2K 2K"


def test_population_heatmap_title_and_no_overlaps(synthetic_adata):
    from facsverse import qc
    from facsverse.plotting import expression as px

    prof = qc.population_profile(synthetic_adata, ["Cells", "Pos"], markers=list(synthetic_adata.var_names[:8]),
                                 sample_unit="MouseID", compare_by="Group")
    fig = px.plot_population_heatmap(prof, colors={"A": "#8a8985"})
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    assert [t.get_text() for t in fig.texts] == ["Cells + Pos"]          # title = the population only
    heat = next(ax for ax in fig.axes if ax.images and ax.get_yticklabels() and ax.get_xticklabels()
                and len(ax.get_xticklabels()) == 8)
    others = [ax for ax in fig.axes if ax is not heat]
    labels = [t.get_window_extent(r) for t in heat.get_yticklabels() + heat.get_xticklabels() if t.get_text()]
    for ax in others:
        box = ax.get_window_extent(r)
        if ax.patches or ax.images:                                     # bars, strip, colour bar
            assert not any(_boxes_overlap(lb, box) for lb in labels)
    xt = [t.get_window_extent(r) for t in heat.get_xticklabels()]
    assert not any(_boxes_overlap(xt[i], xt[i + 1]) for i in range(len(xt) - 1))


def test_density_plot_style(synthetic_adata):
    from facsverse.plotting import embedding as pe

    a = synthetic_adata.copy()
    a.obsm["X_umap"] = np.asarray(a.X[:, :2])
    fig = pe.plot_density_by(a, "umap", "Group")
    axes = [ax for ax in fig.axes if ax.get_visible()]
    assert len(axes[0].collections) == 1                               # no grey background by default
    assert len(pe.plot_density_by(a, "umap", "Group", background="#ecebe7").axes[0].collections) == 2
    assert any(line.get_transform() == axes[0].transAxes for line in axes[0].lines)   # divider
