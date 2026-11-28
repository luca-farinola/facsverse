"""Smoke test: run notebooks 01-05 in order on the example data with papermill.

    pytest -m notebooks

Runs on the synthetic data of the tests (``tests/synthetic_data.py``) with
small DR subsamples and a temporary results folder, so it takes about a
minute and writes nothing into the repository. Needs the ``dr``,
``clustering`` and ``notebooks`` extras.
"""
import os

import pytest

from conftest import ROOT

pytestmark = pytest.mark.notebooks

NOTEBOOKS = ["01_wsp_to_anndata", "02_quality_control", "03_dimensionality_reduction",
             "04_clustering", "05_differential_abundance"]


@pytest.fixture(scope="module")
def smoke_config(tmp_path_factory, synthetic):
    for mod in ("papermill", "ipykernel", "umap", "openTSNE", "flowsom", "leidenalg"):
        pytest.importorskip(mod)
    from synthetic_data import write_config

    tmp = tmp_path_factory.mktemp("smoke")
    path = write_config(tmp / "smoke.yaml", synthetic.wsp, synthetic.fcs_dir, tmp / "results",
                        dr="dr: {n_cells_per_sample: 400, n_cells_per_sample_slow: 150}\n",
                        clustering="clustering: {kmeans_k: 6, kmeans_k_range: [4, 6, 8], flowsom_xdim: 5, "
                                   "flowsom_ydim: 5, flowsom_n_metaclusters: 6}\n",
                        figures="figures: {formats: [png], dpi: 72}\n")
    return path, tmp


def test_notebooks_run_in_order(smoke_config, monkeypatch):
    import papermill as pm

    path, tmp = smoke_config
    # the kernel must import this checkout of facsverse even when it is not pip-installed
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(ROOT / "src"), os.environ.get("PYTHONPATH", "")]))
    monkeypatch.setenv("PYTHONIOENCODING", "utf-8")
    monkeypatch.setenv("MPLBACKEND", "Agg")
    for name in NOTEBOOKS:
        pm.execute_notebook(ROOT / "notebooks" / f"{name}.ipynb", tmp / f"{name}.ipynb",
                            parameters={"config_path": str(path)}, cwd=str(ROOT / "notebooks"),
                            kernel_name="python3", progress_bar=False)
    results = tmp / "results"
    for f in ("adata_all.h5ad", "adata_dr.h5ad", "adata_dr_slow.h5ad", "adata_analysis.h5ad",
              "frequencies_flowjo_population.csv", "stats_flowjo_population.csv"):
        assert (results / f).exists(), f
    assert any((results / "figures" / "03_dr").glob("umap_density_*.png"))
