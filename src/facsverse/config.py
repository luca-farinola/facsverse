"""YAML configuration for a facsverse analysis.

A config file has six sections: ``paths``, ``import``, ``analysis``, ``dr``,
``clustering`` and ``figures``. Every field has a default except the input
paths. Unknown keys raise an error so typos are caught early.

Relative paths are resolved against the directory that contains the YAML
file, so a config in ``config/`` can point to ``../Data/...``.
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass, asdict
from pathlib import Path
from typing import Any

import yaml


@dataclass
class PathsConfig:
    wsp: str = ""                       # FlowJo workspace (.wsp)
    fcs_dir: str = ""                   # folder searched (recursively) for the FCS files
    fcs_glob: str = "**/*.fcs"          # glob used inside fcs_dir
    results_dir: str = "results"        # h5ad files and tables
    figures_dir: str = "results/figures"


@dataclass
class ImportConfig:
    groups: list[str] | None = None     # WSP groups to import (None = all except "All Samples")
    transform: str = "flowjo"           # "flowjo" (workspace biex/linear) or "arcsinh"
    arcsinh_cofactor: float | dict = 5000.0  # number or {channel: cofactor}
    layers: list[str] = field(default_factory=lambda: ["raw", "compensated"])
    max_events_per_sample: int | None = None  # random downsampling at import (None = keep all)
    population_names: dict[str, str] = field(default_factory=dict)  # gate renaming; normally set in notebook 01
    keywords_include: list[str] | None = None  # None = every user keyword
    keywords_exclude: list[str] = field(default_factory=list)  # extra keywords to drop
    keywords_as_category: list[str] = field(default_factory=list)  # keep these as text
    concordance_tolerance: float = 0.01  # max relative FlowKit vs FlowJo count difference
    strict_concordance: bool = False    # raise instead of warn when tolerance is exceeded
    pool_overlaps: str | None = "overlapping gates"  # label for events in overlapping gates (None = keep "A & B")
    use_mp: bool = False                # FlowKit multiprocessing (off: safer on Windows/Jupyter)
    seed: int = 0


@dataclass
class AnalysisConfig:
    groups: list[str] | None = None     # WSP groups used in the analysis (None = all imported)
    analysis_gate: str | list[str] = ""  # gate (name or path) defining the cells to analyse
    sample_unit: str = "sample_id"      # obs column = one biological unit (e.g. MouseID)
    compare_by: str | None = None       # obs column with the conditions to compare (e.g. Group)
    dr_markers: list[str] | str = "auto"  # "auto" = all fluorescent markers with a name
    exclude_markers: list[str] = field(default_factory=list)
    min_shared_markers: int = 10        # min shared markers for a combined (cross-group) analysis
    annotation_key: str = "flowjo_population"  # or "flowsom", "kmeans", "leiden"
    sample_pca_features: str = "median"  # "median" or "frequency"


@dataclass
class DRConfig:
    n_cells_per_sample: int = 20000     # subsample for PCA / UMAP
    n_cells_per_sample_slow: int = 5000  # subsample for t-SNE / PHATE
    scale: bool = True                  # z-score markers before PCA
    n_pcs: int | None = None            # None = all PCs (n_markers - 1)
    n_neighbors: int = 15
    umap_min_dist: float = 0.3
    tsne_perplexity: float = 30.0
    phate_knn: int = 5
    harmony_key: str | None = None      # e.g. "sample_id" to integrate; None = off
    seed: int = 0


@dataclass
class ClusteringConfig:
    kmeans_k: int = 12
    kmeans_k_range: list[int] = field(default_factory=lambda: list(range(4, 21, 2)))
    flowsom_xdim: int = 10
    flowsom_ydim: int = 10
    flowsom_n_metaclusters: int = 12
    flowsom_max_cells: int | None = 500000  # cap of cells used to train the SOM (None = all)
    leiden_resolution: float = 1.0
    seed: int = 0


@dataclass
class FiguresConfig:
    formats: list[str] = field(default_factory=lambda: ["pdf", "png"])
    dpi: int = 300
    font: str = "Arial"
    fontsize: float = 7.0


@dataclass
class Config:
    paths: PathsConfig = field(default_factory=PathsConfig)
    import_: ImportConfig = field(default_factory=ImportConfig)
    analysis: AnalysisConfig = field(default_factory=AnalysisConfig)
    dr: DRConfig = field(default_factory=DRConfig)
    clustering: ClusteringConfig = field(default_factory=ClusteringConfig)
    figures: FiguresConfig = field(default_factory=FiguresConfig)
    source: str | None = None           # path of the YAML file

    # ------------------------------------------------------------------
    @property
    def results_dir(self) -> Path:
        return Path(self.paths.results_dir)

    @property
    def figures_dir(self) -> Path:
        return Path(self.paths.figures_dir)

    @property
    def h5ad_all(self) -> Path:
        return self.results_dir / "adata_all.h5ad"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["import"] = d.pop("import_")
        return d


_SECTIONS = {
    "paths": PathsConfig,
    "import": ImportConfig,
    "analysis": AnalysisConfig,
    "dr": DRConfig,
    "clustering": ClusteringConfig,
    "figures": FiguresConfig,
}


def _build(cls, data: dict | None, section: str):
    data = data or {}
    valid = {f.name for f in fields(cls)}
    unknown = set(data) - valid
    if unknown:
        raise ValueError(
            f"Unknown key(s) in config section '{section}': {sorted(unknown)}. "
            f"Valid keys: {sorted(valid)}"
        )
    return cls(**data)


def load_config(path: str | Path) -> Config:
    """Read a YAML config and resolve relative paths against its folder."""
    path = Path(path).resolve()
    with open(path, encoding="utf-8") as fh:
        raw: dict[str, Any] = yaml.safe_load(fh) or {}
    unknown = set(raw) - set(_SECTIONS)
    if unknown:
        raise ValueError(f"Unknown config section(s): {sorted(unknown)}. Valid: {sorted(_SECTIONS)}")
    kwargs = {}
    for section, cls in _SECTIONS.items():
        key = "import_" if section == "import" else section
        kwargs[key] = _build(cls, raw.get(section), section)
    cfg = Config(**kwargs, source=str(path))

    base = path.parent
    for name in ("wsp", "fcs_dir", "results_dir", "figures_dir"):
        value = getattr(cfg.paths, name)
        if value and not Path(value).is_absolute():
            setattr(cfg.paths, name, str((base / value).resolve()))
    _validate(cfg)
    return cfg


def _validate(cfg: Config) -> None:
    if not cfg.paths.wsp:
        raise ValueError("paths.wsp is required")
    if not cfg.paths.fcs_dir:
        raise ValueError("paths.fcs_dir is required")
    if cfg.import_.transform not in ("flowjo", "arcsinh"):
        raise ValueError("import.transform must be 'flowjo' or 'arcsinh'")
    if cfg.analysis.sample_pca_features not in ("median", "frequency"):
        raise ValueError("analysis.sample_pca_features must be 'median' or 'frequency'")
    bad =set(cfg.import_.layers) - {"raw", "compensated"}
    if bad:
        raise ValueError(f"import.layers may only contain 'raw' and 'compensated', got {sorted(bad)}")


def validate_against_adata(cfg: Config, adata) -> list[str]:
    """Check that the analysis section refers to things that exist in ``adata``.

    Returns a list of human-readable problems (empty list = all good).
    """
    problems = []
    for col in (cfg.analysis.sample_unit, cfg.analysis.compare_by):
        if col and col not in adata.obs.columns:
            problems.append(
                f"obs column '{col}' not found. Available keyword columns: "
                f"{list(adata.uns.get('keyword_columns', []))}"
            )
    groups = cfg.analysis.groups or []
    present = set(adata.obs["wsp_group"].astype(str).unique())
    for g in groups:
        if g not in present:
            problems.append(f"WSP group '{g}' not in the data (have {sorted(present)})")
    return problems
