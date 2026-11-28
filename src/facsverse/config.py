"""YAML configuration for a facsverse analysis.

A config file has six sections: ``paths``, ``import``, ``analysis``, ``dr``,
``clustering`` and ``figures``. Every field has a default except the input
paths. Unknown keys raise an error so typos are caught early.

Relative paths are resolved against the directory that contains the YAML
file, so a config in ``config/`` can point to ``../Data/...``. In every
path, ``{experiment}`` is replaced by the YAML file name without extension,
so that each config writes to its own results folder by default.
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass, asdict
from pathlib import Path
from typing import Any

import yaml


EXPERIMENT = "{experiment}"            # placeholder in paths: the YAML file name without extension
TESTS = ("mannwhitney", "ttest")
P_COLUMNS = ("p_adj", "p_value")


@dataclass
class PathsConfig:
    wsp: str = ""                       # FlowJo workspace (.wsp)
    fcs_dir: str = ""                   # folder searched (recursively) for the FCS files
    fcs_glob: str = "**/*.fcs"          # glob used inside fcs_dir
    results_dir: str = "results/{experiment}"  # h5ad files and tables (one folder per config)
    figures_dir: str = ""               # "" = <results_dir>/figures
    sample_sheet: str = ""              # optional CSV with per-sample metadata ("" = keywords only)


@dataclass
class ImportConfig:
    groups: list[str] | None = None     # WSP groups to import (None = all except "All Samples" and exclude_groups)
    exclude_groups: list[str] = field(default_factory=lambda: ["Compensation"])  # skipped when groups is None
    require_all_samples: bool = True    # error (not a warning) if a sample of the imported groups has no FCS file
    transform: str = "flowjo"           # "flowjo" (workspace biex/linear) or "arcsinh"
    arcsinh_cofactor: float | dict = 5000.0  # number or {channel: cofactor}
    layers: list[str] = field(default_factory=lambda: ["raw", "compensated"])
    max_events_per_sample: int | None = None  # random downsampling at import (None = keep all)
    population_names: dict[str, str] = field(default_factory=dict)  # gate renaming; notebook 01 can add to it
    keywords_include: list[str] | None = None  # None = every user keyword
    keywords_exclude: list[str] = field(default_factory=list)  # extra keywords to drop
    keywords_as_category: list[str] = field(default_factory=list)  # keep these as text (IDs: "07" stays "07")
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
    exclude_populations: list[str] = field(default_factory=list)  # flowjo_population labels left out from notebook 03 on
    min_shared_markers: int = 10        # min shared markers for a combined (cross-group) analysis
    annotation_key: str = "flowjo_population"  # or "flowsom", "kmeans", "leiden"
    sample_pca_features: str = "median"  # "median" or "frequency"
    test: str = "mannwhitney"           # notebook 05: "mannwhitney" or "ttest" (Welch on logit frequencies)
    p_column: str = "p_adj"             # p value shown in figures: "p_adj" (Benjamini-Hochberg) or "p_value"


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
    def experiment(self) -> str:
        """Name of the experiment: the YAML file name without extension."""
        return Path(self.source).stem if self.source else "experiment"

    @property
    def results_dir(self) -> Path:
        return Path(self.paths.results_dir.replace(EXPERIMENT, self.experiment))

    @property
    def figures_dir(self) -> Path:
        if not self.paths.figures_dir:
            return self.results_dir / "figures"
        return Path(self.paths.figures_dir.replace(EXPERIMENT, self.experiment))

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
    if not path.is_file():
        here = sorted(p.name for p in path.parent.glob("*.yaml")) if path.parent.is_dir() else []
        raise FileNotFoundError(
            f"Config file not found: {path}. Configs in {path.parent}: {here or 'none'} "
            "(the example config is config/Configuration.yaml). In a notebook, check config_path in the "
            "first code cell and restart the kernel.")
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
    for name in ("wsp", "fcs_dir", "results_dir", "figures_dir", "sample_sheet"):
        value = getattr(cfg.paths, name).replace(EXPERIMENT, cfg.experiment)
        if value and not Path(value).is_absolute():
            value = str((base / value).resolve())
        setattr(cfg.paths, name, value)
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
    if cfg.analysis.test not in TESTS:
        raise ValueError(f"analysis.test must be one of {list(TESTS)}, got {cfg.analysis.test!r}")
    if cfg.analysis.p_column not in P_COLUMNS:
        raise ValueError(f"analysis.p_column must be one of {list(P_COLUMNS)}, got {cfg.analysis.p_column!r}")
    bad =set(cfg.import_.layers) - {"raw", "compensated"}
    if bad:
        raise ValueError(f"import.layers may only contain 'raw' and 'compensated', got {sorted(bad)}")


def analysis_gates(cfg: Config) -> list[str]:
    """``analysis.analysis_gate`` as a list (it may be written as one name or a list)."""
    g = cfg.analysis.analysis_gate
    return [g] if isinstance(g, str) and g else list(g or [])


def validate_against_adata(cfg: Config, adata) -> list[str]:
    """Check that the analysis section refers to things that exist in ``adata``.

    Checks that ``sample_unit`` and ``compare_by`` exist and have a value for
    every sample, and that the analysis groups, gate and excluded populations
    exist. A ``sample_unit`` with several FCS files in one WSP group is not a
    problem but gives a warning: QC and DR show each file, and the
    frequencies of notebook 05 pool the files of one unit (P4).

    Returns a list of human-readable problems (empty list = all good).
    """
    import warnings

    from . import gating as G
    from .qc import sample_metadata

    problems = []
    obs = adata.obs
    meta = sample_metadata(adata)
    for col in dict.fromkeys(c for c in (cfg.analysis.sample_unit, cfg.analysis.compare_by) if c):
        if col not in obs.columns:
            problems.append(
                f"obs column '{col}' not found. Available keyword columns: "
                f"{list(adata.uns.get('keyword_columns', []))}"
            )
            continue
        if col in meta and meta[col].isna().any():
            missing = sorted(map(str, meta.index[meta[col].isna()]))
            problems.append(f"{len(missing)} sample(s) have no value for '{col}': {missing}")
    groups = cfg.analysis.groups or []
    present = set(obs["wsp_group"].astype(str).unique())
    for g in groups:
        if g not in present:
            problems.append(f"WSP group '{g}' not in the data (have {sorted(present)})")
    gates = analysis_gates(cfg)
    if not gates:
        problems.append("analysis.analysis_gate is not set (the gate with the cells to analyse)")
    for g in gates:
        try:
            G.resolve_gates(adata, g)
        except KeyError as exc:
            problems.append(str(exc.args[0]))
    if cfg.analysis.exclude_populations and "flowjo_population" in obs:
        known = set(obs["flowjo_population"].astype(str))
        unknown = [p for p in cfg.analysis.exclude_populations if p not in known]
        if unknown:
            problems.append(f"analysis.exclude_populations {unknown} are not flowjo_population labels "
                            f"(known: {sorted(known)})")
    unit = cfg.analysis.sample_unit
    if unit and unit != "sample_id" and unit in meta and "wsp_group" in meta:
        files = meta.reset_index().groupby(["wsp_group", unit], observed=True)["sample_id"].nunique()
        multi = files[files > 1]
        if len(multi):
            listed = ", ".join(f"{g}/{u} ({n} files)" for (g, u), n in multi.items())
            warnings.warn(
                f"{len(multi)} '{unit}' value(s) have several FCS files in one group: {listed}. "
                "QC and DR show each file, and notebook 05 pools the files of one unit into one replicate. "
                "If they are different animals, give them different sample_unit values.", stacklevel=2)
    return problems
