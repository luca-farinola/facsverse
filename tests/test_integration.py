"""End-to-end check on the example data set (skipped when Data/ is absent,
e.g. on GitHub, because the FCS files are not part of the repository)."""
import numpy as np
import pytest

from conftest import CONFIG, DATA

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not (DATA / "FlowjoSession.wsp").exists(), reason="example data not available"),
]


@pytest.fixture(scope="module")
def adata():
    import facsverse as fv
    cfg = fv.load_config(CONFIG)
    cfg.import_.max_events_per_sample = 20000   # fast; counts are computed before downsampling
    cfg.import_.groups = ["BM", "Blood"]         # independent of what the user imports in the config
    return fv.wsp_to_anndata_from_config(cfg, verbose=False)


def test_samples_and_metadata(adata):
    assert adata.obs["sample_id"].nunique() == 8
    assert set(adata.obs["wsp_group"].unique()) == {"BM", "Blood"}
    for kw in ("Group", "MouseID"):        # WSP keywords under their original names
        assert kw in adata.obs.columns
    assert set(adata.obs["Group"].astype(str)) == {"ConditionA", "ConditionB"}
    assert adata.n_obs == 8 * 20000


def test_counts_match_flowjo(adata):
    c = adata.uns["gate_counts"]
    big = c[c["flowjo_count"] >= 2000]      # small gates are more sensitive to edge events
    assert (big["rel_diff"] <= 0.01).all(), big.sort_values("rel_diff").tail()
    assert (c["rel_diff"] <= 0.05).all()


def test_data_model(adata):
    assert adata.X.dtype == np.float32
    assert "compensated" in adata.layers
    assert adata.obsm["gates"].shape[1] == adata.uns["gating_nodes"].shape[0]
    assert "flowjo_population" in adata.obs and "flowjo_population_detailed" in adata.obs
    assert adata.var["use_for_dr"].sum() == 15


def test_mouse_level_pca(adata):
    from facsverse import qc
    gate = ["CD45+"]
    for g in ("BM", "Blood"):
        res = qc.sample_pca(adata, [g], gate=gate, sample_unit="MouseID")
        assert len(res["scores"]) == 4
    res = qc.sample_pca(adata, ["BM", "Blood"], gate=gate, sample_unit="MouseID")
    assert len(res["scores"]) == 8 and len(res["features"]) >= 10
