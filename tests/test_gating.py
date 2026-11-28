import numpy as np
import pandas as pd
import pytest

from facsverse import gating as G
from facsverse.plotting.gating import tree_layout


def test_gate_key_and_helpers():
    full = ("root", "Lymphocytes", "Single Cells", "CD45, SSC-A subset")
    key = G.gate_key(full)
    assert key == "Lymphocytes > Single Cells > CD45, SSC-A subset"
    assert G.parent_key(key) == "Lymphocytes > Single Cells"
    assert G.key_name(key) == "CD45, SSC-A subset"
    assert G.key_depth(key) == 3
    assert G.parent_key("Lymphocytes") is None
    assert G.gate_key(("root", "a/b")) == "a_b"   # '/' is not allowed in HDF5 names


def test_display_path_renaming():
    full = ("root", "Lymphocytes", "Single Cells", "CD45, SSC-A subset", "NK1.1+")
    assert G.display_path(full, None) == full
    assert G.display_path(full, {}) == full
    renamed = G.display_path(full, {"CD45, SSC-A subset": "CD45+", "NK1.1+": "NK cells"})
    assert renamed == ("root", "Lymphocytes", "Single Cells", "CD45+", "NK cells")
    # path keys win over name keys
    by_path = G.display_path(full, {"NK1.1+": "x", "Lymphocytes/Single Cells/CD45, SSC-A subset/NK1.1+": "NK"})
    assert by_path[-1] == "NK"


def test_leaf_labels_with_overlap(tiny_tree):
    labels, paths = G.assign_leaf_labels(tiny_tree)
    assert list(labels) == ["A1", "A2", "A", "A", "B", "B", "ungated", "A1 & A2"]
    assert paths[0] == "A > A1"
    assert paths[2] == "A"
    assert paths[6] == "ungated"
    assert "A > A1" in paths[7] and "A > A2" in paths[7]


def test_resolve_and_mask(synthetic_adata):
    a = synthetic_adata
    assert G.resolve_gates(a, "Pos") == ["Cells > Pos"]
    assert G.resolve_gates(a, "Cells/Pos") == ["Cells > Pos"]
    assert G.resolve_gates(a, ["Pos", "Cells"]) == ["Cells > Pos", "Cells"]
    m = G.gate_mask(a, "Pos")
    assert m.sum() == a.obsm["gates"]["Cells > Pos"].sum()
    with pytest.raises(KeyError):
        G.resolve_gates(a, "does-not-exist")


def test_tree_layout_one_row_per_gate():
    keys = ["A", "A > A1", "A > A1 > x", "A > A2", "B"]
    pos = tree_layout(keys)
    rows = sorted(r for _, r in pos.values())
    assert rows == list(range(len(keys)))            # each gate has its own row
    assert pos["A"][0] == 1 and pos["A > A1 > x"][0] == 3
    assert pos["A > A1"][1] < pos["A > A1 > x"][1] < pos["A > A2"][1]   # depth-first order


def test_drop_populations_keeps_colours(synthetic_adata):
    from facsverse.plotting.style import colors_for

    a = synthetic_adata
    cats = list(a.obs["flowjo_population"].cat.categories)
    before = colors_for(a, "flowjo_population")
    drop = cats[0]
    sub = G.drop_populations(a, [drop])
    assert drop not in set(sub.obs["flowjo_population"])
    assert drop not in sub.obs["flowjo_population"].cat.categories
    assert sub.n_obs == int((a.obs["flowjo_population"] != drop).sum())
    after = colors_for(sub, "flowjo_population")
    assert all(after[c] == before[c] for c in after)   # remaining populations keep their colour
    assert G.drop_populations(a, []) is a
    with pytest.raises(KeyError):
        G.drop_populations(a, ["not a population"])



def test_same_name_in_one_tree_gets_a_longer_label():
    keys = ["L", "L > T", "L > T > CD4+", "L > NKT", "L > NKT > CD4+", "M", "M > T", "M > T > CD4+"]
    groups = {k: {"BM"} for k in keys[:5]} | {k: {"Blood"} for k in keys[5:]}
    lab = G.unique_labels(keys, groups)
    assert lab["L > T > CD4+"] == "T > CD4+" and lab["L > NKT > CD4+"] == "NKT > CD4+"
    assert lab["M > T > CD4+"] == "T > CD4+"           # same population in the other group: same label
    assert lab["L > T"] == "T" and G.name_collisions(lab) == {"CD4+": ["NKT > CD4+", "T > CD4+"]}
    # the same name in two groups only (e.g. two tissues) is not a collision
    assert G.unique_labels(["A > X", "B > X"], {"A > X": {"g1"}, "B > X": {"g2"}}) == {"A > X": "X", "B > X": "X"}
    m = pd.DataFrame({k: [True] * 2 for k in ["L", "L > T", "L > T > CD4+"]})
    assert list(G.assign_leaf_labels(m, labels_for={"L > T > CD4+": "T > CD4+"})[0]) == ["T > CD4+"] * 2


def test_resolve_by_path_end_and_warn_on_ambiguous_name():
    import anndata as ad
    keys = ["L", "L > T", "L > T > CD4+", "L > NKT", "L > NKT > CD4+"]
    a = ad.AnnData(np.zeros((3, 1), np.float32))
    a.obsm["gates"] = pd.DataFrame(np.ones((3, len(keys)), bool), columns=keys, index=a.obs_names)
    a.uns["gating_nodes"] = pd.DataFrame({"gate_key": keys, "groups": "BM"})
    assert G.resolve_gates(a, "T/CD4+") == ["L > T > CD4+"]
    assert G.resolve_gates(a, "NKT > CD4+") == ["L > NKT > CD4+"]
    with pytest.warns(UserWarning, match="several gates of the same tree"):
        assert len(G.resolve_gates(a, "CD4+")) == 2
    assert G.lineage("L > T > CD4+") == ["L", "L > T", "L > T > CD4+"]


def _tree_adata():
    """Group g1: Cells > {T > {CD4+}, B}; group g2: Cells > T (T is terminal in g2)."""
    import anndata as ad
    paths = ["Cells > T > CD4+", "Cells > T", "Cells > B", "Cells", "ungated", "Cells > T"]
    groups = ["g1", "g1", "g1", "g1", "g1", "g2"]
    a = ad.AnnData(np.zeros((6, 1), np.float32))
    a.obs["wsp_group"] = pd.Categorical(groups)
    a.obs["flowjo_population_path"] = pd.Categorical(paths)
    a.obs["flowjo_population"] = pd.Categorical([p.split(" > ")[-1] for p in paths])
    a.uns["gating_nodes"] = pd.DataFrame({
        "gate_key": ["Cells", "Cells > T", "Cells > T > CD4+", "Cells > B"],
        "parent_key": ["", "Cells", "Cells > T", "Cells"],
        "groups": ["g1;g2", "g1;g2", "g1", "g1"]})
    return a


def test_terminal_mask_per_group():
    a = _tree_adata()
    # CD4+ and B are terminal; T is a parent in g1 but terminal in g2; Cells and ungated are not terminal
    assert list(G.terminal_mask(a)) == [True, False, True, False, False, True]
    kept = G.drop_non_terminal(a)
    assert kept.n_obs == 3 and "ungated" not in set(kept.obs["flowjo_population"])
    assert G.drop_non_terminal(a, ungated=False).n_obs == 4


def test_filter_populations_is_recorded_and_replayed():
    a = _tree_adata()
    f = G.filter_populations(a, ["B"], terminal_only=True)
    assert set(f.obs["flowjo_population"]) == {"CD4+", "T"}
    assert G.population_filters(f) == {"exclude_populations": ["B"], "terminal_only": True}
    again = G.filter_populations(a, like=f)                  # what notebook 04 does with notebook 03's subsample
    assert list(again.obs_names) == list(f.obs_names)
    assert G.filter_populations(a) is a                      # nothing to do
    with pytest.raises(KeyError):
        G.filter_populations(a, ["typo"])
