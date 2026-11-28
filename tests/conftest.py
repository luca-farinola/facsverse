import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from facsverse import gating as G  # noqa: E402

DATA = ROOT / "Data"
CONFIG = ROOT / "config" / "Configuration.yaml"          # the example data set (Zenodo, downloaded into Data/)


@pytest.fixture(scope="session")
def synthetic(tmp_path_factory):
    """Synthetic workspace + FCS files + config, built once per test session (tests/synthetic_data.py)."""
    from types import SimpleNamespace

    from synthetic_data import make_dataset, write_config

    d = tmp_path_factory.mktemp("synthetic")
    wsp, fcs_dir = make_dataset(d)
    config = write_config(d / "synthetic.yaml", wsp, fcs_dir, d / "results")
    return SimpleNamespace(dir=d, wsp=wsp, fcs_dir=fcs_dir, config=config)


@pytest.fixture
def tiny_tree():
    """root > A > {A1, A2}; root > B. Membership for 8 events."""
    keys = ["A", "A > A1", "A > A2", "B"]
    m = pd.DataFrame(
        {
            "A":      [1, 1, 1, 1, 0, 0, 0, 1],
            "A > A1": [1, 0, 0, 0, 0, 0, 0, 1],
            "A > A2": [0, 1, 0, 0, 0, 0, 0, 1],   # event 7 in both A1 and A2 (overlap)
            "B":      [0, 0, 0, 0, 1, 1, 0, 0],
        },
        dtype=bool,
    )[keys]
    return m


@pytest.fixture
def synthetic_adata():
    """Small AnnData that mimics the facsverse data model (2 groups x 4 samples)."""
    import anndata as ad

    rng = np.random.default_rng(0)
    markers = [f"M{i}" for i in range(12)]
    rows, obs = [], []
    for g_i, group in enumerate(["BM", "Blood"]):
        for m_i in range(4):
            n = 300
            shift = (1.0 if m_i >= 2 else 0.0) + 3 * g_i
            rows.append(rng.normal(shift, 1, size=(n, len(markers))))
            obs.append(pd.DataFrame({
                "sample_id": f"{group}_{m_i}", "wsp_group": group,
                "MouseID": str(m_i + 1), "Group": "A" if m_i < 2 else "B",
            }, index=[f"{group}{m_i}_{j}" for j in range(n)]))
    X = np.vstack(rows).astype(np.float32)
    obs = pd.concat(obs)
    for c in obs:
        obs[c] = obs[c].astype("category")
    var = pd.DataFrame({"channel": markers, "marker": markers, "fluorochrome": markers,
                        "type": "fluorescence", "use_for_dr": True}, index=markers)
    a = ad.AnnData(X, obs=obs, var=var)
    gate = pd.DataFrame({"Cells": np.ones(a.n_obs, bool), "Cells > Pos": X[:, 0] > 1.5}, index=a.obs_names)
    a.obsm["gates"] = gate
    labels, _ = G.assign_leaf_labels(gate)
    a.obs["flowjo_population"] = pd.Categorical(labels)
    return a
