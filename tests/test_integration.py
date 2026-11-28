"""End-to-end import of a real workspace, checked against its own config.

Runs on synthetic data built for the tests (``tests/synthetic_data.py``,
always) and on the example data set (``config/Configuration.yaml``) when it
has been downloaded into ``Data/`` (``python tools/download_data.py``).
Every expected value (samples, groups, keywords, markers, the analysis gate)
is read from the config and the workspace, not hard-coded, so another data
set only needs another config here.
"""
import numpy as np
import pytest

from conftest import CONFIG, DATA

pytestmark = pytest.mark.integration
MAX_EVENTS = 20000


@pytest.fixture(scope="module", params=[
    "synthetic",
    pytest.param("example", marks=pytest.mark.skipif(not (DATA / "FlowjoSession.wsp").exists(),
                                                     reason="example data not downloaded (tools/download_data.py)")),
])
def case(request):
    import facsverse as fv
    from facsverse.io import _assign_groups
    from facsverse.wsp_xml import parse_wsp

    path = request.getfixturevalue("synthetic").config if request.param == "synthetic" else CONFIG
    cfg = fv.load_config(path)
    cfg.import_.max_events_per_sample = MAX_EVENTS   # fast; counts are computed before downsampling
    info = parse_wsp(cfg.paths.wsp)
    expected, _ = _assign_groups(info, cfg.import_.groups, set(info["samples"]), cfg.import_.exclude_groups)
    adata = fv.wsp_to_anndata_from_config(cfg, verbose=False)
    return cfg, info, expected, adata


def test_samples_groups_and_metadata(case):
    cfg, info, expected, adata = case
    assert set(adata.obs["sample_id"].astype(str)) == set(expected)
    assert set(adata.obs["wsp_group"].astype(str)) == set(expected.values())
    for col in (cfg.analysis.sample_unit, cfg.analysis.compare_by):   # keywords under their own names
        assert col in adata.obs.columns
        assert adata.obs[col].notna().all()
    n_kept = {s: min(info["samples"][s]["event_count"], MAX_EVENTS) for s in expected}
    assert adata.n_obs == sum(n_kept.values())
    assert fv_problems(cfg, adata) == []


def fv_problems(cfg, adata):
    import facsverse as fv
    return fv.validate_against_adata(cfg, adata)


def test_counts_match_flowjo(case):
    _, _, _, adata = case
    c = adata.uns["gate_counts"]
    assert set(c["status"]) <= {"concordant", "differs", "no FlowJo count"}
    big = c[c["flowjo_count"] >= 2000]      # small gates are more sensitive to edge events
    assert (big["rel_diff"] <= 0.01).all(), big.sort_values("rel_diff").tail()
    checked = c[c["flowjo_count"] >= 0]
    assert (checked["rel_diff"] <= 0.05).all()


def test_data_model(case):
    from facsverse.check import _is_fluorescence, _stain_names

    _, info, expected, adata = case
    assert adata.X.dtype == np.float32
    assert "compensated" in adata.layers
    assert adata.obsm["gates"].shape[1] == adata.uns["gating_nodes"].shape[0]
    for col in ("flowjo_population", "flowjo_population_detailed", "flowjo_population_path"):
        assert col in adata.obs
    named = {mk for s in expected for ch, mk in _stain_names(info["samples"][s]["keywords"]).items()
             if mk and _is_fluorescence(ch) and not ch.startswith("Comp-")}
    assert set(adata.var_names[adata.var["use_for_dr"]]) == named


def test_sample_level_pca(case):
    from facsverse import qc

    cfg, _, expected, adata = case
    groups = sorted(set(expected.values()))
    gate = cfg.analysis.analysis_gate
    for g in groups:
        n = sum(v == g for v in expected.values())
        res = qc.sample_pca(adata, [g], gate=gate, sample_unit=cfg.analysis.sample_unit)
        if n >= 3:
            assert len(res["scores"]) == n
    if len(groups) > 1:
        res = qc.sample_pca(adata, groups, gate=gate, sample_unit=cfg.analysis.sample_unit,
                            min_shared_markers=cfg.analysis.min_shared_markers)
        assert res is not None and len(res["scores"]) == len(expected)


def test_provenance_matches_config(case):
    import facsverse as fv

    cfg, _, _, adata = case
    assert fv.check_provenance(adata, cfg)


def test_terminal_populations_only(case):
    import facsverse as fv
    from facsverse import gating as G

    _, _, _, adata = case
    kept = fv.drop_non_terminal(adata)
    parents = set(adata.uns["gating_nodes"]["parent_key"].astype(str)) - {""}
    paths = kept.obs["flowjo_population_path"].astype(str)
    assert "ungated" not in set(paths)
    assert all(any(k not in parents for k in p.split(" | ")) for p in set(paths))
    assert G.population_filters(fv.filter_populations(adata, terminal_only=True))["terminal_only"]
