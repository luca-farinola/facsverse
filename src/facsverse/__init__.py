"""facsverse: FlowJo workspaces -> AnnData -> scverse analysis of flow cytometry data."""
from __future__ import annotations

__version__ = "0.1.0"

from .config import Config, load_config  # noqa: F401
from .io import (  # noqa: F401
    load_workspace,
    read_h5ad,
    write_h5ad,
    wsp_to_anndata,
    wsp_to_anndata_from_config,
)
from .gating import drop_populations, gate_mask, resolve_gates, subset_to_gate, subset_to_groups  # noqa: F401

__all__ = [
    "Config", "load_config", "load_workspace", "wsp_to_anndata", "wsp_to_anndata_from_config",
    "read_h5ad", "write_h5ad", "gate_mask", "resolve_gates", "subset_to_gate", "subset_to_groups",
    "drop_populations",
]
