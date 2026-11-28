"""The committed notebooks must be exactly what tools/build_notebooks.py writes.

They are examples for other users: hand edits (study-specific gates, groups,
overrides) or saved outputs (study results, sample names) must not end up in
the repository. Regenerate with ``python tools/build_notebooks.py``.
"""
import importlib.util
import json

import pytest

from conftest import ROOT

pytest.importorskip("nbformat")


def _builder():
    spec = importlib.util.spec_from_file_location("build_notebooks", ROOT / "tools" / "build_notebooks.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


B = _builder()
NOTEBOOKS = {
    "01_wsp_to_anndata.ipynb": B.nb1,
    "02_quality_control.ipynb": B.nb2,
    "03_dimensionality_reduction.ipynb": B.nb3,
    "04_clustering.ipynb": B.nb4,
    "05_differential_abundance.ipynb": B.nb5,
}


def _cells(cells):
    return [(c["cell_type"], c["source"] if isinstance(c["source"], str) else "".join(c["source"]),
             list(c.get("metadata", {}).get("tags", []))) for c in cells]


@pytest.mark.parametrize("name", sorted(NOTEBOOKS))
def test_committed_notebook_matches_builder(name):
    nb = json.loads((ROOT / "notebooks" / name).read_text(encoding="utf-8"))
    assert _cells(nb["cells"]) == _cells(NOTEBOOKS[name]), (
        f"notebooks/{name} differs from tools/build_notebooks.py: edit the builder and run it")


@pytest.mark.parametrize("name", sorted(NOTEBOOKS))
def test_committed_notebook_has_no_outputs(name):
    nb = json.loads((ROOT / "notebooks" / name).read_text(encoding="utf-8"))
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert all(not c.get("outputs") and c.get("execution_count") is None for c in code), (
        f"notebooks/{name} contains outputs: regenerate it with tools/build_notebooks.py")
