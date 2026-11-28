"""facsverse: FlowJo workspaces -> AnnData -> scverse analysis of flow cytometry data."""
from __future__ import annotations

__version__ = "0.1.0"

from .config import Config, load_config, validate_against_adata  # noqa: F401
from .io import (  # noqa: F401
    check_provenance,
    load_workspace,
    read_h5ad,
    read_sample_sheet,
    write_h5ad,
    wsp_to_anndata,
    wsp_to_anndata_from_config,
)
from .gating import (  # noqa: F401
    drop_non_terminal,
    drop_populations,
    filter_populations,
    gate_mask,
    resolve_gates,
    subset_to_gate,
    subset_to_groups,
)

__all__ = [
    "Config", "load_config", "validate_against_adata", "load_workspace", "wsp_to_anndata",
    "wsp_to_anndata_from_config", "read_sample_sheet", "check_provenance", "read_h5ad", "write_h5ad",
    "gate_mask", "resolve_gates", "subset_to_gate", "subset_to_groups", "drop_populations",
    "drop_non_terminal", "filter_populations",
]
