% facsverse developer reference
% Modules, functions, inputs, outputs and the data contract between them
% facsverse 0.1 · November 2026

# About this reference

This document is for people who call facsverse from their own code, or change and extend it. It lists every public module and function: what it takes, what it returns, and what it changes in the objects it is given. The concepts behind the steps (why compensation, why the mouse is the replicate, how UMAP works) are explained in the user guide, `FACS_computational_guide.pdf`. The intended behaviour of the whole pipeline is specified in `ANALYSIS_SPEC.md`. If this reference and the code disagree, the code's docstrings are the source of truth for signatures, and the spec for intent.

## Installation for development

```
git clone https://github.com/luca-farinola/facsverse.git
cd facsverse
conda env create -f environment.yml        # or: pip install -e ".[all]"
conda activate facsverse
pip install -e .                           # editable install of src/facsverse
pytest -m "not notebooks"                  # unit tests + import of synthetic data
```

Python 3.12. Core dependencies: numpy, pandas, scipy, scikit-learn, matplotlib, anndata ≥ 0.10, scanpy ≥ 1.10, flowkit, pyyaml. Optional, imported only when used: `umap-learn`, `openTSNE` (t-SNE; scanpy is the fallback), `phate`, `flowsom`, `igraph` + `leidenalg` (Leiden), `harmonypy` (Harmony), `reportlab` (documentation PDFs).

## Import conventions

All examples in this reference use these names:

```
import facsverse as fv                                    # config, I/O, gate selection
from facsverse import qc, dr, clustering, abundance       # computations
from facsverse.plotting import style as S                 # figure style and colours
from facsverse.plotting import gating as pg, qc as pq     # gating / QC figures
from facsverse.plotting import embedding as pe            # PCA / UMAP / t-SNE / PHATE plots
from facsverse.plotting import expression as px           # heatmaps, dot plots, confusion
from facsverse.plotting import abundance as pa            # composition and abundance plots
```

`facsverse/__init__.py` re-exports: `Config`, `load_config`, `validate_against_adata`, `load_workspace`, `wsp_to_anndata`, `wsp_to_anndata_from_config`, `read_sample_sheet`, `check_provenance`, `read_h5ad`, `write_h5ad`, `gate_mask`, `resolve_gates`, `subset_to_gate`, `subset_to_groups`, `drop_populations`, `drop_non_terminal`, `filter_populations`.

# 1. Architecture

## 1.1 Package layout

| module | role | main dependencies |
|---|---|---|
| `config` | YAML → typed dataclasses, path resolution, validation | pyyaml |
| `wsp_xml` | dependency-free reader of the `.wsp` XML: groups, keywords, FCS URIs, FlowJo counts | xml.etree |
| `metadata` | keyword selection (which keywords become obs columns) and dtype casting | pandas |
| `io` | workspace + FCS → one AnnData (FCS matching, sample sheet); provenance check; `.h5ad` read/write | flowkit, anndata |
| `check`, `cli` | `check_config` and the `facsverse check --config` command: problems found before the import | `wsp_xml`, `io` |
| `gating` | gate keys, leaf labels, gate geometry, gate selection on an AnnData | numpy, pandas |
| `scales` | axis ticks in intensity units, rebuilt from the workspace transforms | flowkit |
| `qc` | marker selection, per-sample summaries, sample-level PCA, population profiles, time binning | scikit-learn, scipy |
| `dr` | subsampling, scaling, PCA, Harmony, kNN graph, UMAP, t-SNE, PHATE | scanpy, openTSNE, phate |
| `clustering` | KMeans, FlowSOM, Leiden, label transfer, agreement with gates, cluster summaries | scikit-learn, flowsom, scanpy |
| `abundance` | per-sample frequencies, condition tests with BH adjustment | scipy |
| `plotting.style` | rcParams, palettes, detached axes, mm-sized figures, saving | matplotlib |
| `plotting.*` | figures for gating, QC, embeddings, expression and abundance | matplotlib, `style` |

## 1.2 Data flow

```
config/*.yaml ──load_config──► Config
                                 │
.wsp + FCS ──wsp_to_anndata_from_config──► adata_all.h5ad   (all events, all gates)       notebook 01
                                 │
              subset_to_groups ─┤ qc.* + plotting.gating / plotting.qc                       notebook 02
                                 │
   subset_to_gate(analysis_gate) ┤ dr.run_all ──► adata_dr.h5ad, adata_dr_slow.h5ad          notebook 03
                                 │
                                 ├ clustering.* ──► adata_analysis.h5ad (+ clusters in DR files) notebook 04
                                 │
                                 └ abundance.* ──► frequencies_<key>.csv, stats_<key>.csv     notebook 05
```

Every step reads and writes plain AnnData objects. Nothing is held in hidden global state, so any step can be run on an object produced elsewhere, as long as it follows the contract in chapter 2.

## 1.3 Conventions used everywhere

* **In place or returned.** Functions named `run_*` write their result into the AnnData they receive (`obs`, `obsm`, `uns`) and return it (or a helper object) for chaining. Functions that select cells (`subset_to_gate`, `subset_to_groups`, `drop_populations`, `dr.subsample`, `dr.prepare`) return a **new** object and leave the input unchanged. Computations that summarise (`qc.*`, `abundance.*`, `clustering.compare_to_gates` …) return DataFrames or dicts and do not modify their input.
* **Figures.** Every plotting function returns a matplotlib `Figure`, except `pe.plot_embedding`, `pe.plot_pca_variance` and `pe.plot_pca_loadings`, which return an `Axes` (they can draw into an existing axes). `S.save_figure` accepts either. Call `S.set_style()` once before plotting.
* **Colours.** The colours of a categorical obs column are stored in `adata.uns[f"{key}_colors"]` (scanpy's convention) the first time a function needs them, so a category has the same colour in every figure, including `sc.pl.*`. Subsetting helpers keep the colours of the categories that remain.
* **Seeds.** Every random step takes `seed` (default 0). The config passes `import.seed`, `dr.seed` and `clustering.seed`.
* **Names.** Gate names, group names and keyword names are used exactly as in the workspace. Gates are addressed by *gate key* (section 2.4); functions that take a gate also accept a plain gate name or a `/`-separated path.
* **Categoricals.** Text columns in `obs` are pandas categoricals. Cluster labels are strings `"1"`, `"2"`, … (1-based) in a categorical with a fixed category order.

# 2. The data contract

## 2.1 The AnnData produced by the import

One AnnData per import (`results/adata_all.h5ad`): `n_obs` = events, `n_vars` = FCS channels. `obs_names` are `S<sample index>_<event index>`.

| slot | content |
|---|---|
| `X` | float32, compensated and transformed values. With `transform="flowjo"`: FlowJo display scale (biex channels 0–4096, linear channels 0–1). With `"arcsinh"`: `arcsinh(compensated / cofactor)` for fluorescence, FlowJo's linear scale for scatter and time. Channels absent from a sample are NaN. |
| `layers["compensated"]` | float32, linear compensated values |
| `layers["raw"]` | float32, linear uncompensated values (only if requested in `import.layers`) |
| `obsm["gates"]` | boolean DataFrame, events × gate keys, in tree order (parents before children) |

## 2.2 obs and var columns

| obs column | content |
|---|---|
| `sample_id` | FlowKit sample id (the FCS file name) |
| `wsp_group` | the FlowJo group the sample was imported from |
| `file` | FCS file name |
| `event_index` | row of the event in its FCS file |
| *every kept keyword* | original name, original value; numbers cast to numeric (integers as nullable `Int64`) unless listed in `import.keywords_as_category`; a sample without the keyword has a missing value (NaN) |
| *sample-sheet columns* | as keywords (source `sample_sheet`), when `paths.sample_sheet` is set |
| `flowjo_population` | leaf label: the deepest gate containing the event, `ungated`, or `import.pool_overlaps` (default `overlapping gates`). Gate names used twice in one tree are labelled with the shortest unique path end (`T > CD4+`). |
| `flowjo_population_detailed` | like `flowjo_population`, but overlaps kept as `"A & B"` |
| `flowjo_population_path` | gate key(s) of the leaf label |

Keywords whose name clashes with a reserved column are stored as `kw_<name>`, with a warning.

| var column | content |
|---|---|
| index (`var_names`) | marker name (`$PnS`) if set, else the channel name; made unique (`"CD3 (BV421-A)"`) |
| `channel` | `$PnN`, e.g. `PE-Cy7-A` |
| `marker` | `$PnS`, may be empty |
| `fluorochrome` | channel name without the `-A`/`-H`/`-W` suffix |
| `type` | `time`, `scatter`, `fluorescence` or `autofluorescence` |
| `use_for_dr` | True for fluorescence channels with a marker name |

## 2.3 uns entries

| key | type | content |
|---|---|---|
| `gating_nodes` | DataFrame | one row per gate key: `gate_key`, `name`, `label` (its leaf label), `original_name`, `original_path`, `parent_key`, `depth`, `gate_type`, `x_dim`, `y_dim`, `groups` (`;`-joined) |
| `gate_counts` | DataFrame | one row per (sample, gate): `sample_id`, `wsp_group`, `gate_key`, `name`, `flowjo_count` (−1 = not saved in the workspace), `flowkit_count`, `parent_count`, `total_events`, `pct_parent`, `pct_total`, `rel_diff`, `status` (`concordant`/`differs`/`no FlowJo count`), `concordant` (`status == "concordant"`) |
| `gate_geometry` | DataFrame | `sample_id`, `gate_key`, `geometry_json` (gate type, dimensions with channel/compensation/transform, vertices or ellipse parameters) |
| `transforms` | DataFrame | `sample_id`, channel, transform class and `params_json`, used to rebuild FlowKit transforms |
| `spillover` | dict | `{sample_id: {"detectors": [...], "matrix": [...]}}` |
| `samples` | DataFrame | one row per sample: group, file, `n_events`, `n_events_kept`, keywords |
| `keyword_columns` | array | names of the obs columns that came from keywords |
| `keyword_sources` | dict | `{keyword: "workspace", "fcs" or "sample_sheet"}` |
| `facsverse` | dict | transform mode, cofactor, renaming map (JSON), description of the X scale, samples without an FCS file (JSON), sample sheet path |
| `population_filters` | str (JSON) | `{"exclude_populations": [...], "terminal_only": bool}` applied so far by `gating.filter_populations`; copied with the data into the DR and analysis objects |
| `provenance` | dict | creation time (UTC), WSP file name and SHA-256, FlowJo version, package versions |
| `<key>_colors` | array | colours of a categorical obs column (added by plotting / subsetting helpers) |

## 2.4 Gate keys

A **gate key** is the gate's display path without `root`, joined by `" > "`, for example `Lymphocytes > Single Cells > CD45+`. The display path applies the optional renaming (`population_names`); without renaming it is the WSP path. `/` in a gate name is replaced by `_` because HDF5 does not allow it; everything else (commas, `?`, `+`, spaces) is kept. Keys are the column names of `obsm["gates"]` and the `gate_key` values of the `uns` tables. Gates that do not exist in a sample's tree are False for all events of that sample.

## 2.5 Objects written by the notebooks

| file | written by | content |
|---|---|---|
| `adata_all.h5ad` | 01 | all events, section 2.1 |
| `adata_dr.h5ad` | 03, 04 | stratified subsample of the analysis gate, DR markers only. `X` z-scored, `layers["transformed"]` = transformed values, `uns["dr_markers"]`, `obsm["X_pca"]`, `obsm["X_umap"]`, neighbour graph in `obsp`; after 04: obs `kmeans`, `leiden`, `flowsom` |
| `adata_dr_slow.h5ad` | 03, 04 | subset of the former with `obsm["X_tsne"]`, `obsm["X_phate"]`; after 04: `flowsom` |
| `adata_analysis.h5ad` | 04 | **all** cells of the analysis gate with obs `flowsom`, `flowsom_som` (and any named-cluster column) |
| `frequencies_<key>.csv`, `stats_<key>.csv` | 05 | outputs of `abundance.frequencies` and `abundance.compare_groups` |

All paths are inside `paths.results_dir` (default `results/<experiment>/`).
| `figures/0X_*/<name>.pdf/.png` | all | every figure, via `S.save_figure` |

# 3. Configuration (`facsverse.config`)

### load_config

```
load_config(path: str | Path) -> Config
```

Reads a YAML file and returns a `Config`. Unknown sections or keys raise `ValueError` (with the list of valid keys), so typos fail immediately. In every path, `{experiment}` is replaced by the YAML file name without extension; relative paths are then resolved against the folder that contains the YAML file. Validates that `paths.wsp` and `paths.fcs_dir` are set, `import.transform` is `flowjo` or `arcsinh`, `analysis.sample_pca_features` is `median` or `frequency`, `analysis.test` is `mannwhitney` or `ttest`, `analysis.p_column` is `p_adj` or `p_value`, and `import.layers` only contains `raw`/`compensated`.

### Config

```
@dataclass Config:
    paths: PathsConfig;  import_: ImportConfig;  analysis: AnalysisConfig
    dr: DRConfig;  clustering: ClusteringConfig;  figures: FiguresConfig
    source: str | None                         # path of the YAML file
    experiment -> str   results_dir -> Path   figures_dir -> Path   h5ad_all -> Path   # properties
    to_dict() -> dict                          # "import_" written back as "import"
```

The YAML section `import` is the attribute `import_` (because `import` is a Python keyword). `experiment` is the YAML file name without extension; `figures_dir` is `results_dir / "figures"` when `paths.figures_dir` is empty; `h5ad_all` is `results_dir / "adata_all.h5ad"`. `config.analysis_gates(cfg)` returns `analysis.analysis_gate` as a list.

### validate_against_adata

```
validate_against_adata(cfg: Config, adata) -> list[str]
```

Checks that `analysis.sample_unit` and `analysis.compare_by` are obs columns with a value for every sample, that every group in `analysis.groups` exists, that `analysis.analysis_gate` is set and resolves, and that `analysis.exclude_populations` are `flowjo_population` labels. Returns human-readable problems; an empty list means all good. Warns (not a problem) when one `sample_unit` has several FCS files in one group. Raises nothing. Also exported as `fv.validate_against_adata`.

## 3.1 Sections and fields

| field | default | meaning |
|---|---|---|
| `paths.wsp` | required | FlowJo workspace |
| `paths.fcs_dir` | required | folder searched recursively for FCS files |
| `paths.fcs_glob` | `**/*.fcs` | glob inside `fcs_dir` (extension case-insensitive) |
| `paths.results_dir`, `paths.figures_dir` | `results/{experiment}`, `""` | output folders (`""` = `<results_dir>/figures`) |
| `paths.sample_sheet` | `""` | optional per-sample metadata CSV (`io.read_sample_sheet`) |
| `import.groups` | `null` | WSP groups to import; `null` = every non-empty group except `All Samples` and `exclude_groups` |
| `import.exclude_groups` | `[Compensation]` | groups skipped when `groups` is `null` |
| `import.require_all_samples` | `true` | missing FCS files of imported samples: error (`true`) or warning |
| `import.transform` | `flowjo` | `flowjo` or `arcsinh` |
| `import.arcsinh_cofactor` | `5000` | number or `{channel: cofactor}`; used only with `arcsinh` |
| `import.layers` | `[raw, compensated]` | linear layers kept next to X |
| `import.max_events_per_sample` | `null` | random downsampling at import (gate counts use all events) |
| `import.population_names` | `{}` | gate renaming; notebook 01's dictionary is added to it (and wins on the same key) |
| `import.keywords_include` | `null` | keep exactly these keywords; `null` = automatic selection |
| `import.keywords_exclude` | `[]` | extra keywords to drop |
| `import.keywords_as_category` | `[]` | numeric-looking keywords kept as text categories: list every ID (`"07"` ≠ `"7"`) |
| `import.concordance_tolerance` | `0.01` | max relative FlowKit/FlowJo count difference |
| `import.strict_concordance` | `false` | raise instead of warn |
| `import.pool_overlaps` | `overlapping gates` | label for events terminal in several gates; `null` keeps `"A & B"` |
| `import.use_mp`, `import.seed` | `false`, `0` | FlowKit multiprocessing; downsampling seed |
| `analysis.groups` | `null` | groups analysed in notebooks 02–05 |
| `analysis.analysis_gate` | `""` | gate name, path or list (union) defining the analysed cells |
| `analysis.sample_unit` | `sample_id` | obs column identifying one biological unit |
| `analysis.compare_by` | `null` | obs column with the conditions |
| `analysis.dr_markers` | `auto` | `auto` or an explicit list |
| `analysis.exclude_markers` | `[]` | markers removed from DR and clustering |
| `analysis.exclude_populations` | `[]` | `flowjo_population` labels left out from notebook 03 on |
| `analysis.min_shared_markers` | `10` | minimum shared markers for a cross-group analysis |
| `analysis.annotation_key` | `flowjo_population` | annotation used in notebook 05 |
| `analysis.sample_pca_features` | `median` | `median` or `frequency` |
| `analysis.test`, `analysis.p_column` | `mannwhitney`, `p_adj` | notebook 05: test, and p value shown in figures |
| `dr.n_cells_per_sample` | `20000` | subsample for PCA/UMAP |
| `dr.n_cells_per_sample_slow` | `5000` | subsample for t-SNE/PHATE (subset of the former) |
| `dr.scale`, `dr.n_pcs` | `true`, `null` | z-score markers; number of PCs (`null` = all) |
| `dr.n_neighbors`, `dr.umap_min_dist` | `15`, `0.3` | kNN graph and UMAP |
| `dr.tsne_perplexity`, `dr.phate_knn` | `30`, `5` | t-SNE and PHATE |
| `dr.harmony_key`, `dr.seed` | `null`, `0` | Harmony integration key; seed |
| `clustering.kmeans_k`, `clustering.kmeans_k_range` | `12`, `4..20 step 2` | KMeans |
| `clustering.flowsom_xdim`, `flowsom_ydim`, `flowsom_n_metaclusters` | `10`, `10`, `12` | FlowSOM |
| `clustering.flowsom_max_cells` | `500000` | SOM training cells (all cells are then mapped) |
| `clustering.leiden_resolution`, `clustering.seed` | `1.0`, `0` | Leiden; seed |
| `figures.formats`, `dpi`, `font`, `fontsize` | `[pdf, png]`, `300`, `Arial`, `7` | figure output |

Choices that depend on looking at the data are made in the notebooks: gate renaming (notebook 01, `population_names` argument, added to `import.population_names`), keeping only terminal gates (`TERMINAL_ONLY` switch in notebooks 01, 02, 03 and 05), cluster names (notebook 04, a dictionary). Populations to remove are the config field `analysis.exclude_populations`. Any config value may also be overridden in a notebook after `load_config` (the YAML is not modified).

# 4. Import: workspace to AnnData

## 4.1 `facsverse.io`

### wsp_to_anndata_from_config

```
wsp_to_anndata_from_config(cfg: Config, population_names: dict[str, str] | None = None,
                           verbose: bool = True) -> AnnData
```

Runs `wsp_to_anndata` with the `paths` and `import` sections of `cfg` (including `paths.sample_sheet`, `import.exclude_groups` and `import.require_all_samples`). `population_names` renames gates (`{WSP gate name or "A/B/C" path: new name}`) and is added to `cfg.import_.population_names`; on the same key the argument wins. This is the entry point used by notebook 01.

### wsp_to_anndata

```
wsp_to_anndata(wsp, fcs_dir, *, fcs_glob="**/*.fcs", groups=None, exclude_groups=("Compensation",),
               require_all_samples=True, sample_sheet=None, transform="flowjo",
               arcsinh_cofactor=5000.0, layers=("raw", "compensated"), max_events_per_sample=None,
               population_names=None, keywords_include=None, keywords_exclude=None,
               keywords_as_category=None, concordance_tolerance=0.01, strict_concordance=False,
               pool_overlaps="overlapping gates", use_mp=False, seed=0, verbose=True) -> AnnData
```

Builds the object of chapter 2. Steps: parse the WSP XML (`wsp_xml.parse_wsp`); select the samples of `groups` (a sample in two selected groups goes to the first, with a warning; `exclude_groups` are skipped when `groups` is `None`); locate their FCS files (`load_workspace`); for each sample let FlowKit apply compensation, transforms and gates; take marker names from the workspace's `$PnS` keywords (`wsp_stain_names`); collect events, gate membership, geometry and transforms; select and type keywords (`metadata`) and add the sample sheet; compute leaf labels (`gating.unique_labels`, `gating.assign_leaf_labels`); build the gate-count table and compare FlowKit with FlowJo (`concordance_status`).

* **Raises**: `FileNotFoundError` (FCS folder missing, no WSP sample found, or a sample without a file when `require_all_samples`), `ValueError` (unknown group, ambiguous FCS files, nothing to import, bad `transform`, bad sample sheet; concordance failure when `strict_concordance=True`).
* **Warns**: samples without an FCS file (when not required); samples in two groups; a channel with different marker names in one group; keyword names clashing with reserved columns; gate names used twice in one tree (their labels get the parent gate); gates without a FlowJo count; gates whose relative count difference exceeds `concordance_tolerance` (listed with both counts); sample-sheet rows and samples that do not match.

### load_workspace

```
load_workspace(wsp, fcs_dir, pattern="**/*.fcs", samples=None, require_all=False, info=None)
    -> (flowkit.Workspace, wsp_info: dict, missing: list[str])
match_fcs_files(info, files, samples=None) -> ({sample: Path}, missing: list[str])
```

`load_workspace` opens the workspace with FlowKit for `samples` (`None` = all), with the FCS files found by `match_fcs_files` under `fcs_dir`; each `flowkit.Sample` gets the WSP sample name as its id. `wsp_info` is the output of `wsp_xml.parse_wsp`; `missing` lists samples without a file (an error with `require_all`, else a warning). `match_fcs_files` looks a file up by the FlowJo sample name, then the file name of the saved URI, then `$FIL`; files with the same name in several folders are told apart by the folders of the saved URI (a tie raises `ValueError`).

### read_sample_sheet, check_provenance, concordance_status, wsp_stain_names

```
read_sample_sheet(sheet: str | Path | DataFrame) -> DataFrame       # index = sample, columns = metadata
check_provenance(adata, cfg, what="this object") -> bool            # warns on a workspace hash mismatch
concordance_status(counts: DataFrame, tolerance: float) -> ndarray  # "concordant" | "differs" | "no FlowJo count"
wsp_stain_names(pnn, pns, wsp_keywords) -> list[str]                # $PnS from the workspace wins over the FCS
```

`read_sample_sheet` needs a column `sample`, `sample_id` or `file` (FlowJo sample or FCS file name); every other column becomes an `obs` column (source `sample_sheet`), read as text and typed like keywords. `check_provenance` compares `uns["provenance"]["wsp_sha256"]` with `cfg.paths.wsp` (notebooks 02–05 call it).

### find_fcs_files, channel_type, channel_table

```
find_fcs_files(fcs_dir, pattern="**/*.fcs") -> list[Path]    # sorted; duplicate names allowed (see match_fcs_files)
channel_type(pnn: str) -> str              # "time" | "scatter" | "autofluorescence" | "fluorescence"
channel_table(pnn: list[str], pns: list[str]) -> DataFrame    # var_name, channel, marker, fluorochrome, type
```

### read_h5ad, write_h5ad, uns_safe

```
read_h5ad(path, backed: str | None = None) -> AnnData
write_h5ad(adata, path, compression: str | None = "lzf") -> Path   # creates parent folders
uns_safe(df: DataFrame) -> DataFrame                               # missing values in text columns become "" 
```

## 4.2 `facsverse.wsp_xml`

### parse_wsp

```
parse_wsp(path) -> dict
```

Reads a FlowJo 10 workspace without FlowKit. Returns `{"flowjo_version": str, "groups": {group: [sample names]}, "samples": {sample name: {"sample_id_xml", "uri", "keywords", "counts", "event_count"}}}`, where `keywords` holds every keyword FlowJo stores for the sample and `counts` FlowJo's saved event count per gate path.

### file_sha256

```
file_sha256(path, chunk=1 << 20) -> str          # hex digest, stored in uns["provenance"]
```

## 4.3 `facsverse.metadata`

### select_keywords

```
select_keywords(wsp_keywords: dict[str, str], fcs_keywords: dict[str, str] | None = None,
                include: list[str] | None = None, exclude: list[str] | None = None)
    -> dict[str, tuple[value: str, source: str]]
```

Chooses which keywords become obs columns. A keyword in `wsp_keywords` but not in `fcs_keywords` was added in FlowJo (source `"workspace"`), the others come from the file (`"fcs"`). Dropped by default: names matching `DEFAULT_EXCLUDE_PATTERNS` (`$…`, `P<n><X>`, `LASER<n>…`, `FJ_…`, `FLOWJO…`, `CST …`, `SPILL…`, `COMP…`) or listed in `DEFAULT_EXCLUDE`. `include` keeps exactly the listed names (missing ones become NA); `exclude` adds names to drop.

### keyword_table, is_excluded

```
keyword_table(per_sample: dict[str, dict[str, tuple[str, str]]], as_category: list[str] | None = None)
    -> (DataFrame samples × keywords, {keyword: source})
is_excluded(name: str, extra: set[str] | None = None) -> bool
```

`keyword_table` casts numeric-looking keywords to numbers (integers to `Int64`) unless listed in `as_category`; text becomes categorical.

## 4.4 `facsverse.check`

```
check_config(cfg: Config) -> CheckReport        # .problems, .notes, .info, .ok
facsverse check --config <yaml>                 # command line (also: python -m facsverse check ...)
```

Checks a config before the import, reading only the workspace XML, the list of FCS files and the sample sheet (seconds). **Problems** (`.ok` is False, exit code 1): missing paths, a workspace not saved by FlowJo 10, unknown groups, samples without an FCS file (with `require_all_samples`), ambiguous files, samples without a `sample_unit`/`compare_by` value, an unset or unknown analysis gate, unknown `exclude_populations`, a group without named fluorescence markers. **Notes**: groups skipped, several files per unit, ID-like keywords with leading zeros not in `keywords_as_category`, gates without a FlowJo count, gate names used twice in one tree, unknown markers in `dr_markers`/`exclude_markers`, results of another workspace in `results_dir`. Notebook 01 runs it first.

# 5. Gates: `facsverse.gating`

## 5.1 Selecting cells

### resolve_gates

```
resolve_gates(adata, gate: str | list[str]) -> list[str]
```

Turns gate names or paths into gate keys of `obsm["gates"]`. A string can be a full key, a `/`-separated path, the end of a path (`"T/CD4+"` or `"T > CD4+"`), or a gate name; a name matches every gate with that name, in any group, and warns if two of them belong to the same tree. A list returns the union of all matches, in order. Raises `KeyError` listing the known gate names if nothing matches. `match_gate_keys(keys, gate)` is the same lookup on a plain list of keys.

### gate_mask, subset_to_gate

```
gate_mask(adata, gate: str | list[str]) -> np.ndarray[bool]          # union of the resolved gates
subset_to_gate(adata, gate: str | list[str], copy: bool = True) -> AnnData
```

`subset_to_gate(adata, ["CD45+", "CD45, SSC-A subset"])` returns the events in either gate, which is how one analysis gate is defined across groups with differently named trees.

### subset_to_groups

```
subset_to_groups(adata, groups: str | list[str] | None) -> AnnData
```

Keeps the samples of the given WSP groups (`None`/empty returns `adata` unchanged). Also filters `uns["gate_counts"]` so that every gating and QC figure shows the same samples, drops unused categories of `wsp_group` and `sample_id`, and keeps each remaining group's colour.

### drop_populations

```
drop_populations(adata, populations: str | list[str] | None, key: str = "flowjo_population") -> AnnData
```

Removes events whose `obs[key]` is one of `populations`. With leaf labels, dropping `"CD3+"` removes only CD3⁺ events in none of its child gates, not the CD4⁺/CD8⁺ cells below it. Raises `KeyError` for unknown labels; keeps the colours of the remaining populations; `None`/`[]` is a no-op.

### terminal_mask, drop_non_terminal, filter_populations, population_filters

```
terminal_mask(adata, path_key="flowjo_population_path") -> np.ndarray[bool]
drop_non_terminal(adata, ungated=True, path_key="flowjo_population_path") -> AnnData
filter_populations(adata, exclude_populations=None, terminal_only=False, like=None,
                   key="flowjo_population") -> AnnData
population_filters(adata) -> {"exclude_populations": list, "terminal_only": bool}
```

`terminal_mask` is True for events whose leaf gate has no child gates **in the event's WSP group** (so a gate that ends the tree in one group but not in another is handled per group); `ungated` events and events that stop at a gate with children are False, and an overlap event is True if one of its gates is terminal. `drop_non_terminal` keeps those events (and, with `ungated=False`, the `ungated` ones too). `filter_populations` applies `drop_populations` and optionally `drop_non_terminal`, and records the result in `uns["population_filters"]`; with `like=<object>` it applies that object's recorded filters instead, which is how notebook 04 keeps the populations of notebook 03. Exported as `fv.drop_non_terminal` and `fv.filter_populations`.

## 5.2 Keys, tree and labels

```
display_path(full_path: tuple[str, ...], population_names: dict | None) -> tuple[str, ...]
gate_key(display_full_path: tuple[str, ...]) -> str        # ("root","A","B") -> "A > B"
parent_key(key: str) -> str | None                          # "A > B" -> "A";  "A" -> None
key_name(key: str) -> str                                   # "A > B" -> "B"
key_depth(key: str) -> int                                  # "A > B" -> 2
lineage(key: str) -> list[str]                              # "A > B" -> ["A", "A > B"]
unique_labels(keys, key_groups=None) -> {key: label}        # gate name, or a longer path end if ambiguous in a tree
name_collisions(labels) -> {name: [labels]}                 # names that unique_labels had to lengthen
gate_nodes(adata, group: str | None = None) -> DataFrame    # uns["gating_nodes"], optionally one group
```

In `display_path`, a rename can be keyed by gate name or by path without root (`"Lymphocytes/Single Cells/CD45, SSC-A subset"`); path keys win.

### assign_leaf_labels

```
assign_leaf_labels(membership: DataFrame, combine_sep: str = " & ", ungated: str = "ungated")
    -> (labels: np.ndarray[object], paths: np.ndarray[object])
```

`membership` is a boolean DataFrame, events × gate keys. An event is *terminal* in a gate if it is inside the gate and in none of its children. Its label is the name of that gate. Events terminal in several gates get the names joined by `combine_sep`; events in no gate get `ungated`. `paths` holds the matching gate keys.

### gate_geometry, geometry_for

```
gate_geometry(gate: flowkit gate) -> dict                      # JSON-friendly description of a FlowKit gate
geometry_for(adata, sample_id: str, key: str) -> dict | None   # read back from uns["gate_geometry"]
```

## 5.3 Axis ticks: `facsverse.scales`

```
get_transform(adata, var_name: str, sample_id: str | None = None)      # FlowKit transform of a channel
forward(adata, var_name, values, sample_id=None) -> np.ndarray          # raw intensities -> scale of X
axis_ticks(adata, var_name, lim=None, sample_id=None) -> (major_pos, major_labels, minor_pos)
apply_ticks(ax, adata, x: str | None = None, y: str | None = None, sample_id=None) -> None
```

`X` is on FlowJo's display scale; these functions rebuild the workspace transforms from `uns["transforms"]` so that axes can be labelled `0, 10³, 10⁴ …`.

# 6. Quality control: `facsverse.qc`

## 6.1 Markers

### dr_markers, shared_markers

```
dr_markers(adata, markers="auto", exclude: list[str] | None = None) -> list[str]
shared_markers(adata, groups: list[str], markers: list[str] | None = None,
               group_key: str = "wsp_group") -> list[str]
```

`dr_markers`: `"auto"` (or `None`) = `var_names` with `use_for_dr`; an explicit list is checked against `var_names` (`KeyError` if missing); `exclude` is removed. `shared_markers`: the markers that are not all-NaN in any of `groups` (checked on up to 10 000 events per group).

## 6.2 Per-sample summaries

```
sample_metadata(adata, sample_key="sample_id") -> DataFrame          # obs columns constant within a sample + n_events
gate_yields(adata, gates: list[str] | None = None) -> DataFrame       # from uns["gate_counts"]
concordance_table(adata) -> DataFrame                                  # FlowJo vs FlowKit counts per sample and gate, with `status`
pseudobulk(adata, markers, by="sample_id", stat="median", layer=None) -> DataFrame   # groups × markers
population_frequencies(adata, annotation_key, by="sample_id", percent=True) -> DataFrame   # samples × populations
clr(freq: DataFrame, pseudocount: float = 0.5) -> DataFrame           # centred log-ratio per row
```

## 6.3 Sample-level PCA

### sample_pca

```
sample_pca(adata, groups=None, *, gate=None, markers=None, features="median",
           annotation_key="flowjo_population", sample_key="sample_id", sample_unit=None,
           group_key="wsp_group", min_shared_markers=10, n_comps=5, scale=True) -> dict | None
```

One point per sample. Restricts to `groups` and `gate`; summarises each sample by the median of each marker (`features="median"`) or by its CLR-transformed population frequencies (`"frequency"`, using `annotation_key`); z-scores features across samples (`scale`); runs a PCA with `min(n_comps, n_samples − 1, n_features)` components.

* **Returns** a dict: `scores` (samples × PCs joined with `sample_metadata`, plus `label` from `sample_unit`), `loadings` (features × PCs), `explained` (variance ratio), `features`, `matrix` (the unscaled sample × feature table), `groups`, `feature_type`.
* **Returns `None`** (with a warning) when several groups share fewer than `min_shared_markers` markers, or when fewer than 3 samples remain.

## 6.4 One population across samples

### population_profile

```
population_profile(adata, population: str | list[str], key="flowjo_population", markers=None, *,
                   sample_key="sample_id", sample_unit=None, compare_by=None, layer="transformed",
                   min_cells=20, scale="zscore", method="average", metric="euclidean") -> dict
```

Median of every marker in one population (or a pooled list of labels of `obs[key]`), per sample, and a hierarchical clustering of the samples on that profile. `markers` defaults to `uns["dr_markers"]` if present, else `dr_markers(adata)`; `layer` is used if it exists. Samples with fewer than `min_cells` cells in the population are dropped (with a warning). `scale` is `"zscore"` (across samples), `"minmax"` or `"none"`. With `compare_by`, the tree is cut into as many branches as there are conditions and compared with them by ARI; `p_perm` is the fraction of relabellings of the samples (all distinct ones for ≤ 8 samples, 9 999 random ones otherwise) with an ARI at least as high.

* **Returns** a dict: `matrix`, `scaled`, `n_cells`, `meta`, `labels` (row labels from `sample_unit`, made unique), `linkage` (None for < 3 samples), `order`, `dropped`, `ari`, `p_perm`, and the inputs (`population`, `key`, `markers`, `compare_by`, `sample_unit`, `scale`).
* **Raises** `KeyError` if a population label is unknown.

## 6.5 Acquisition stability

```
time_binned(adata, sample_id: str, markers: list[str], n_bins=40, time_var="Time") -> DataFrame
flag_time_bins(binned: DataFrame, markers: list[str], n_mad: float = 4.0) -> Series[bool]
```

`time_binned` cuts one sample's acquisition into equal time bins and returns, per bin, the median of each marker, the number of `events` and the bin centre `time`. `flag_time_bins` is True for bins that deviate by more than `n_mad` MADs from the sample median in any marker or in the event count.

# 7. Dimensionality reduction: `facsverse.dr`

### subsample

```
subsample(adata, n_per_sample: int, key="sample_id", seed=0, copy=True) -> AnnData
```

Up to `n_per_sample` random events from every level of `obs[key]`; the original order is kept.

### prepare

```
prepare(adata, markers: list[str], scale: bool = True, max_value: float = 10.0) -> AnnData
```

New object with only `markers`. Stores the transformed values in `layers["transformed"]`, z-scores `X` (clipped at ±`max_value`) when `scale`, and records `uns["dr_markers"]`. Raises `ValueError` if the markers contain NaN (some samples lack them: use `qc.shared_markers`).

### run_pca, run_harmony, run_neighbors, run_umap

```
run_pca(adata, n_comps: int | None = None, seed=0) -> AnnData          # obsm["X_pca"]; all PCs if None
run_harmony(adata, key: str, basis="X_pca") -> str                      # adds obsm["X_pca_harmony"], returns its name
run_neighbors(adata, n_neighbors=15, use_rep="X_pca", seed=0) -> AnnData   # obsp distances/connectivities
run_umap(adata, min_dist=0.3, seed=0) -> AnnData                        # obsm["X_umap"]; needs run_neighbors
```

### run_tsne, run_phate

```
run_tsne(adata, perplexity=30.0, use_rep="X_pca", seed=0, n_jobs=-1) -> AnnData    # obsm["X_tsne"]
run_phate(adata, knn=5, use_rep="X_pca", seed=0, n_jobs=-1, t="auto") -> AnnData   # obsm["X_phate"]
```

`run_tsne` uses openTSNE, falling back to scanpy with a warning. `run_phate` raises `ImportError` if `phate` is missing. Both record their parameters in `uns["tsne"]` / `uns["phate"]`.

### run_all

```
run_all(adata, markers: list[str], cfg_dr: DRConfig, slow: bool = True) -> (ad_fast, ad_slow | None)
```

The pipeline of notebook 03: `subsample(n_cells_per_sample)` → `prepare` → PCA → optional Harmony (`harmony_key`) → kNN graph → UMAP, giving `ad_fast`. Then `subsample(n_cells_per_sample_slow)` of `ad_fast` → t-SNE and PHATE on the same representation, giving `ad_slow` (`None` if `slow=False`). Cells of `ad_slow` are a subset of `ad_fast`, with the same `obs_names`. A missing `phate` package only warns.

# 8. Clustering: `facsverse.clustering`

### kmeans_scan

```
kmeans_scan(adata, ks, use_rep: str | None = "X_pca", n_silhouette=10000, seed=0) -> DataFrame
```

Columns `k`, `inertia`, `silhouette`. The silhouette is computed on a random subset of `n_silhouette` cells. `use_rep=None` or `"X"` uses `X`.

### run_kmeans, run_leiden

```
run_kmeans(adata, k: int, use_rep="X_pca", key="kmeans", seed=0) -> AnnData     # obs[key], labels "1".."k"
run_leiden(adata, resolution=1.0, key="leiden", seed=0) -> AnnData              # obs[key]; needs run_neighbors
```

### run_flowsom

```
run_flowsom(adata, markers: list[str], xdim=10, ydim=10, n_clusters=12, seed=0, key="flowsom",
            layer: str | None = None, max_cells: int | None = 500000) -> flowsom.FlowSOM
```

Trains an `xdim × ydim` self-organising map on `markers` (from `X`, or from `layer`) and metaclusters the nodes into `n_clusters`. If there are more than `max_cells` cells, the SOM is trained on a random subset and every cell is then mapped onto it. Writes `obs[f"{key}_som"]` (node, `"1"`..`"xdim·ydim"`), `obs[key]` (metacluster, `"1"`..`"n_clusters"`) and `uns[key]` (`xdim`, `ydim`, `n_clusters`, `markers`, `n_train`). Returns the FlowSOM object. Raises `ImportError` if `flowsom` is missing. In notebook 04 it runs on all analysis-gate cells (transformed, not z-scored).

### transfer_labels

```
transfer_labels(source, target, key: str) -> target
```

Copies `source.obs[key]` to `target` by `obs_names` (categories and colours kept); target cells missing from the source get NaN, with a warning. Used to bring FlowSOM labels from all cells to the DR subsamples.

### compare_to_gates

```
compare_to_gates(adata, cluster_key: str, gate_key="flowjo_population", exclude=("ungated",))
    -> (scores: dict, table: DataFrame)
```

`scores`: `ARI`, `NMI`, `n_cells` (cells used, after excluding `exclude` and NaN clusters). `table`: clusters × populations, each row the fraction of the cluster in each population (rows sum to 1).

### cluster_medians, otsu_threshold, fraction_positive

```
cluster_medians(adata, key, markers, layer=None) -> DataFrame                 # clusters × markers
otsu_threshold(values: np.ndarray, bins=256) -> float                         # best cut of a bimodal distribution
fraction_positive(adata, key, markers, layer=None, thresholds: dict | None = None) -> DataFrame
```

`fraction_positive` returns clusters × markers fractions of cells above each marker's threshold (Otsu unless given); the thresholds used are in `result.attrs["thresholds"]`.

# 9. Frequencies and statistics: `facsverse.abundance`

### frequencies

```
frequencies(adata, annotation_key: str, sample_key="sample_id", drop: tuple[str, ...] = (),
            merge_overlaps: str | None = "overlapping gates", unit_key: str | None = None,
            group_key: str = "wsp_group") -> DataFrame
```

Long table, one row per (replicate, population): `sample_id`, `population`, `percent` (of the cells passed, after `drop`), `count`, `n_files`, plus the per-replicate metadata (keywords, `wsp_group`, `n_events` …). Labels containing `" & "` are pooled into `merge_overlaps` (`None` keeps them). Populations are listed **per `group_key` level**: a population absent from a group has no rows there (and is not tested there). With `unit_key` (e.g. `MouseID`), the FCS files of one unit in one group are pooled into one replicate (counts added, then percentages; `sample_id` names the pooled files, with a warning).

### compare_groups

```
compare_groups(freq: DataFrame, compare_by: str, within: str | None = "wsp_group",
               test="mannwhitney", min_n=3, pairs: list[tuple] | None = None) -> DataFrame
```

Tests every population for a difference in `percent` between levels of `compare_by`, separately within each level of `within`. `pairs` lists the comparisons; by default all pairs of levels (one pair for two levels). `test`: `"mannwhitney"` (two-sided) or `"ttest"` (Welch's t-test on logit frequencies).

* **Returns** one row per (within level, population, pair): the `within` column (or `all`), `population`, `group1`, `group2`, `mean_<level>` for both levels, `log2_fold_change` (group2 over group1), `n_<level>` for both levels, `p_value`, `low_n` (either level has fewer than `min_n` samples) and `p_adj` (Benjamini–Hochberg over all populations and pairs within each `within` level). Empty DataFrame if nothing could be compared.
* **Warns** when a `within` level has fewer than two conditions, and when any row is `low_n`.

### condition_levels

```
condition_levels(values: Series) -> list        # category order if categorical, else sorted
```

# 10. Plotting

## 10.1 `plotting.style`

```
set_style(font="Arial", fontsize=7.0) -> None
figure(width="single" | "onehalf" | "double" | mm, height=60, nrows=1, ncols=1, **subplots_kw) -> (Figure, axes)
save_figure(fig_or_ax, name, outdir="results/figures", formats=("pdf", "png"), dpi=300, close=False) -> list[Path]
detach_axes(ax, offset=5, trim=True, left=True, bottom=True) -> None
categorical_axis(ax, axis="x", offset=5) -> None
embedding_axes(ax, basis="UMAP", arrow_frac=0.16, x_label=None, y_label=None) -> None
legend_outside(ax, handles=None, labels=None, title=None, ncol=1, loc="upper left", anchor=(1.01, 1.0),
               markerscale=1.0, **legend_kw)
legend_above(ax, handles=None, labels=None, title=None, ncol=None, **legend_kw)   # one row above the axes
```

`figure` sizes are in millimetres (85, 120 or 180 mm wide) and use constrained layout. `save_figure` writes `outdir/name.<fmt>` for every format (PDF with editable text) and returns the paths. `detach_axes` moves the left/bottom spines outward and trims them to the tick range.

```
CATEGORICAL                  # 8 colour-blind-safe hues, fixed slot order
SEQUENTIAL, SEQUENTIAL_NEUTRAL_START, DENSITY, DIVERGING   # registered matplotlib colormaps
NEUTRAL, INK, INK_SECONDARY, GRID, MM                     # greys and the mm-to-inch factor
categorical_colors(n) -> list[str]            # past 8: lighter, then darker steps of the same hues
color_map(categories, special=None) -> dict   # 'ungated' / 'other' / 'NA' get NEUTRAL
stable_color_map(values) -> dict              # over the sorted unique values
colors_for(adata, key, overwrite=False) -> dict   # stores uns[f"{key}_colors"]
set_colors(colors=None, reset=False) -> dict      # {category: colour} used by every figure from now on
set_obs_colors(adata, key, colors) -> dict        # stores chosen colours in uns[f"{key}_colors"]
merge_colors(auto, colors=None) -> dict           # auto colours + set_colors + colors (keys matched as text)
category_handles(cmap: dict, marker="o", size=4) -> list   # legend handles
discrete_cmap(colors) -> ListedColormap
```

**Choosing colours.** Every figure function that colours categories takes `colors={category: colour}` (only the named categories change; keys are matched as text, unknown keys are ignored); single-colour elements take `color=` and continuous colour takes `cmap=`. `set_colors` applies a choice to every later figure, `set_obs_colors` stores it in an object (and so in the `.h5ad` and `sc.pl.*`). Legends are placed above or beside the panels, never on the data.

## 10.2 `plotting.gating`

| function | inputs | figure |
|---|---|---|
| `plot_gating_tree(adata, group=None, value="pct_parent", figsize_mm=None, color=None)` | `value`: `pct_parent` or `pct_total` | gating hierarchy as a horizontal dendrogram, one row per gate, node size grows with the mean number of events, label = mean value across samples |
| `plot_gating_strategy(adata, sample_id, max_events=50000, ncols=4, panel_mm=42, seed=0, show_counts=True, cmap=None, gate_color=None)` | one sample | one panel per (parent, pair of dimensions): parent events as a density plot with the child gates and % of parent drawn on top |
| `plot_concordance(adata, tolerance=0.01, label_flagged=True, color=None, flag_color=None)` | | FlowJo vs FlowKit count for every gate of every sample, log-log, flagged points labelled |
| `short_sample_names(adata, label=None) -> dict` | obs column(s) or `None` | `{sample_id: display label}`; default = first token of the file name |
| `tree_layout(keys) -> dict` | gate keys | `{key: (depth, row)}` in depth-first order |
| `density_scatter(ax, x, y, bins=200, s=0.6, cmap=DENSITY, rasterized=True, xlim=None, ylim=None)` | arrays | FlowJo-like pseudocolour scatter into `ax` |

## 10.3 `plotting.qc`

| function | inputs | figure |
|---|---|---|
| `plot_event_counts(adata, gates=None, sample_label=None, sort_by=None, colors=None, gate_colors=None)` | gate names | events acquired per sample (`colors` per WSP group); % of all events in the key gates (`gate_colors` per gate); legends above the panels |
| `plot_time_stability(adata, markers, samples=None, n_bins=40, sample_label=None, ncols=4, normalise=True, colors=None)` | markers, samples | median per time bin, one line per sample, flagged bins marked |
| `plot_ridges(adata, markers, gate=None, by="sample_id", color_by="wsp_group", n_max=20000, bins=120, ncols=5, sample_label=None, seed=0, sort_by=None, colors=None)` | `by`: `sample_id` or obs column(s) | stacked histograms per marker; with an obs column, levels pool their samples with equal cells per sample |
| `plot_sample_pca(res, color_by=None, title=None, n_loadings=8, show_loadings=False, colors=None, color=None)` | dict from `qc.sample_pca` | samples on PC1–PC2 (labelled), variance explained, optional PC1 loadings |
| `plot_sample_clustermap(res, color_by=None, method="average", colors=None, cmap=None)` | dict from `qc.sample_pca` | dendrogram + heatmap of samples on z-scored features |

## 10.4 `plotting.embedding`

| function | returns | what it draws |
|---|---|---|
| `plot_embedding(adata, basis="X_umap", color=None, ax=None, layer="transformed", size=None, legend="auto", title=None, cmap=SEQUENTIAL_NEUTRAL_START, vrange=(1, 99), max_legend=60, label_min_frac=0.01, on_data=None, seed=0, rasterized=True, panel_mm=80, colors=None)` | Axes | scatter coloured by an obs column (fixed palette; labels on the data when > 8 categories) or by a marker (percentile-clipped sequential colours); points in random order |
| `plot_embedding_grid(adata, basis, keys, ncols=3, panel_mm=58, **kw)` | Figure | one `plot_embedding` panel per obs column or marker in `keys` (`colors=`, `cmap=` ... are passed on) |
| `plot_markers(adata, basis, markers, ncols=5, panel_mm=34, layer="transformed", **kw)` | Figure | one small panel per marker |
| `plot_density_by(adata, basis, groupby, ncols=None, panel_mm=70, size=None, cmap=DENSITY_KDE, pad=0.06, max_fit=5000, background=None, shared_scale=True, divider=True, vrange=(1, 99.5), seed=0)` | Figure | one panel per level, its cells coloured by their 2-D kernel density (`kde_density`): pale blue (sparse) → navy → teal → yellow-green (densest), one colour scale for all panels, axis arrows on the first panel only, thin divider between panels; `background` draws all cells underneath |
| `plot_pca_variance(adata, ax=None, color=None, line_color=None)` | Axes | variance explained per cell-level PC with the cumulative curve |
| `plot_pca_loadings(adata, pcs=(1, 2), ax=None, n_top=None, cmap=None)` | Axes | heatmap of marker loadings (diverging, 0 = grey) |

`legend` takes `"auto"` (legend on the right unless there are more than `max_legend` categories), `"right"`, `"on data"` (labels at each category's median position) or `"none"`; with `ax=None` a new figure is made with a square `panel_mm` panel plus room for the legend (use `ax.figure` to save it).

## 10.5 `plotting.expression`

| function | inputs | figure |
|---|---|---|
| `plot_cluster_heatmap(adata, key, markers, layer="transformed", scale="minmax", dendrogram=True, show_size=True, method="average", cmap=None, color=None)` | cluster column | median per cluster; `minmax` (0–1, sequential) or `zscore` (diverging); rows ordered by hierarchical clustering; size bar |
| `plot_population_heatmap(profile, cluster_markers=False, show_values=False, colors=None, cmap=None, bar_color=None, title=None, show_stats=False, cell_mm=(7.0, 5.0))` | dict from `qc.population_profile` | samples × markers heatmap with the sample tree, a `compare_by` colour strip and the number of cells per sample; fixed mm layout (`cell_mm` per cell) so labels never overlap; title = the population name, `show_stats=True` adds ARI and permutation p |
| `plot_dotplot(adata, key, markers, layer="transformed", thresholds=None, cmap=None)` | cluster column | colour = scaled median, size = % above the Otsu threshold |
| `plot_confusion(table, title="", scores=None, cmap=None)` | table from `compare_to_gates` | clusters × populations fractions |
| `plot_kmeans_scan(scan, chosen=None, color=None)` | DataFrame from `kmeans_scan` | inertia and silhouette versus k, side by side |

## 10.6 `plotting.abundance`

| function | inputs | figure |
|---|---|---|
| `plot_stacked_bars(freq, colors=None, sample_key="sample_id", label=None, sort_by=None, facet="wsp_group", min_pct=0.0, group_by=None, mean=False, gap=0.6, panel_mm=None, height_mm=70)` | table from `frequencies` | composition, one bar per sample (or per `group_by` level with `mean=True`), one facet per group; populations below `min_pct` everywhere become `other`; `panel_mm`/`height_mm` set the shape |
| `plot_abundance_bars(freq, compare_by, populations=None, within="wsp_group", stats=None, value="percent", error="sd", p_col="p_adj", show_ns=True, annotate="stars", levels=None, colors=None, ncols=4, panel_mm=42, label_points=None, legend=True, seed=0)` | frequencies; optional `compare_groups` table | one panel per population: mean bar, error bar (`sd`/`sem`/`None`), every sample as a dot, brackets with stars or p values |
| `plot_abundance_boxes(freq, compare_by, populations=None, within="wsp_group", stats=None, ncols=5, label_points=None, panel_mm=34, colors=None)` | as above | per-sample dots over a thin box per condition, adjusted p values printed |
| `p_to_stars(p) -> str` | float | `****`, `***`, `**`, `*`, `ns`, or `n/a` |

`value="count"` plots acquired events per population, which is not an absolute count per animal unless equal volumes or counting beads were used.

# 11. Typical use in code

## 11.1 The whole pipeline in one script

```
import facsverse as fv
from facsverse import qc, dr, clustering, abundance
from facsverse.plotting import style as S, qc as pq, embedding as pe, abundance as pa

cfg = fv.load_config("config/Configuration.yaml")
S.set_style(cfg.figures.font, cfg.figures.fontsize)

# 01 check, then import (rename gates here if needed; added to import.population_names)
from facsverse.check import check_config
assert check_config(cfg).ok
adata = fv.wsp_to_anndata_from_config(cfg, population_names={"CD45, SSC-A subset": "CD45+"})
fv.write_h5ad(adata, cfg.h5ad_all)
assert not fv.validate_against_adata(cfg, adata)

# 02 sample-level QC
adata = fv.subset_to_groups(adata, cfg.analysis.groups)
res = qc.sample_pca(adata, cfg.analysis.groups, gate=cfg.analysis.analysis_gate,
                    sample_unit=cfg.analysis.sample_unit)
if res is not None:
    S.save_figure(pq.plot_sample_pca(res, color_by=cfg.analysis.compare_by), "sample_pca", cfg.figures_dir)

# 03 dimensionality reduction (populations left out are recorded in cells.uns)
cells = fv.subset_to_gate(adata, cfg.analysis.analysis_gate)
cells = fv.filter_populations(cells, cfg.analysis.exclude_populations, terminal_only=False)
markers = qc.dr_markers(cells, cfg.analysis.dr_markers, cfg.analysis.exclude_markers)
fast, slow = dr.run_all(cells, markers, cfg.dr)
S.save_figure(pe.plot_embedding(fast, "X_umap", "flowjo_population"), "umap_pop", cfg.figures_dir)

# 04 clustering (FlowSOM on all cells, then copied to the subsample)
clustering.run_flowsom(cells, markers, n_clusters=cfg.clustering.flowsom_n_metaclusters)
clustering.transfer_labels(cells, fast, "flowsom")
scores, table = clustering.compare_to_gates(fast, "flowsom")

# 05 frequencies and statistics, per mouse (files of one mouse pooled)
freq = abundance.frequencies(cells, cfg.analysis.annotation_key, drop=("ungated",),
                             unit_key=cfg.analysis.sample_unit)
stats = abundance.compare_groups(freq, cfg.analysis.compare_by, within="wsp_group", test=cfg.analysis.test)
S.save_figure(pa.plot_abundance_bars(freq, cfg.analysis.compare_by, stats=stats, p_col=cfg.analysis.p_column),
              "abundance", cfg.figures_dir)
```

## 11.2 Working with scanpy directly

The objects are ordinary AnnData objects, so every scanpy function works on them: `sc.pl.umap(fast, color="CD11b")`, `sc.tl.rank_genes_groups(fast, "flowsom")` (markers that distinguish clusters), `sc.pp.neighbors(...)` with other settings. Colours stored by facsverse in `uns[f"{key}_colors"]` are picked up by `sc.pl.*`.

# 12. Extending facsverse

| task | how |
|---|---|
| New clustering method | add `run_<method>(adata, ..., key="<method>", seed=0)` to `clustering.py` that writes a categorical `obs[key]` with string labels. `compare_to_gates`, the heatmaps, `transfer_labels` and notebook 05 then work unchanged. |
| New figure | a function in `plotting/<topic>.py` that takes an AnnData (or a result dict/DataFrame) and returns a `Figure`. Use `S.figure` (sizes in mm), `S.detach_axes` / `S.embedding_axes`, colours from `style` (`colors_for` for categories), and never dual y-axes or rainbow colormaps. |
| New per-sample metric | a function in `qc.py` returning a samples × features DataFrame indexed by `sample_key`; join metadata with `sample_metadata`. |
| New statistical test | a branch in `abundance.compare_groups` (`test=`), keeping the output columns and the BH step. |
| New config field | add it to the dataclass in `config.py` with a default; unknown-key checking then accepts it. Document it in `config/Configuration.yaml` and ANALYSIS_SPEC §2. |
| New check | add it to `check.check_config` (problems stop notebook 01; notes are informational). |
| New notebook cell | edit `tools/build_notebooks.py` and run it. It **regenerates all five notebooks without outputs**, overwriting their content, so keep your own analysis in a copy. `tests/test_notebooks_in_sync.py` fails when the committed notebooks differ from the builder. |
| Test data | `tests/synthetic_data.py` builds the synthetic workspace and FCS files the tests use (deterministic). |
| Example data release | `python tools/package_data.py --anonymize-paths`, upload the zip to Zenodo, set `ZENODO_RECORD` in `tools/download_data.py`. |

## 12.1 Tests and documentation

* `pytest -m "not notebooks"`: unit tests on synthetic data (gate keys, renaming and unique labels, the leaf-label overlap rule, terminal gates and population filters, keyword selection and typing, FCS matching, group selection, sample sheet, the check command, the shared-marker rule, per-group and pooled frequencies, BH adjustment, style, config validation, notebooks in sync with the builder) and the integration test. The integration test imports the synthetic data (and the example data in `Data/` when downloaded) and checks every expectation against the config: samples and groups, keywords, concordance within 1 % for gates with ≥ 2 000 events, named markers, per-group and combined sample PCA, provenance.
* `pytest -m notebooks`: runs notebooks 01–05 with papermill on the synthetic data (small subsamples, temporary results folder).
* `python tools/download_data.py`: downloads the example data set from Zenodo into `Data/` (MD5-checked).
* `python tools/lock_requirements.py`: writes `requirements-lock.txt` from the current (tested) environment.
* `python docs/guide/make_diagrams.py`: regenerates the concept figures of the user guide (synthetic data only) in `docs/guide/img/`.
* `python docs/guide/build_guide.py`: rebuilds both PDFs (`guide` or `reference` to build only one).
* `python tools/build_notebooks.py`: regenerates `notebooks/*.ipynb` (no outputs) from their single source; `tests/test_notebooks_in_sync.py` fails when the committed notebooks differ from it.
