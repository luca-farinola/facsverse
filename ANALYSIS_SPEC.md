# facsverse: Analysis Specification

> **What this document is.** The reference specification of the facsverse
> pipeline: inputs, configuration, data model, every analysis step and its
> acceptance criteria, and the figure style. The code in `src/facsverse/` and
> the notebooks in `notebooks/` implement this spec. If the code and this
> document disagree, this document describes the intended behaviour. It is
> written so that a colleague, or a code-generating assistant, can rebuild or
> extend the pipeline from this file alone.
>
> Spec version 0.1 · 2026-11-16

---

## 0. Scope and principles

**Purpose.** Turn a FlowJo workspace (`.wsp`) plus its FCS files into one
annotated [AnnData](https://anndata.readthedocs.io) object. Then analyse it
with the scverse ecosystem (Scanpy and friends): quality control,
dimensionality reduction (PCA, UMAP, t-SNE, PHATE), clustering (KMeans,
FlowSOM, Leiden) and population-frequency comparisons. All figures are
publication-ready.

**Design principles** (non-negotiable):

| # | Principle | Consequence |
|---|---|---|
| P1 | **FlowJo is the source of truth for gating.** | Gates are re-evaluated with FlowKit and checked against FlowJo's saved counts (§4.1). |
| P2 | **Nothing is renamed unless the user asks.** | Gate names and keyword names are used exactly as in the `.wsp`. Renaming is optional and user-supplied (`import.population_names`). There are no hard-coded maps. |
| P3 | **Metadata travels with the data.** | *Every* user keyword of the workspace becomes an `obs` column under its original name. The set of keywords can differ between workspaces. |
| P4 | **The sample is the replicate, not the cell.** | Sample-level QC (a mouse-level PCA) and all statistics run on per-sample summaries. |
| P5 | **The user chooses.** | Which WSP groups to analyse, which gate defines the analysed cells, which markers to use, and whether downstream results use FlowJo gates or clusters (`analysis.annotation_key`). |
| P6 | **Generic.** | No dataset-specific code. A new panel or workspace needs only a new YAML. |
| P7 | **Reproducible.** | Seeds everywhere, provenance stored in the object, pinned environment, notebooks executable with papermill. |

---

## 1. Inputs

| Input | Requirement |
|---|---|
| FlowJo workspace | FlowJo **v10** `.wsp` (XML, Gating-ML 2.0 namespaces). Tested with 10.10.1. |
| FCS files | FCS 3.0/3.1, one file per WSP sample. File names must be **unique** under `paths.fcs_dir` (subfolders allowed). |
| Compensation / unmixing | As defined in the workspace (acquisition-defined or FlowJo-edited matrix). Spectral data (e.g. Cytek Aurora) arrive already unmixed, and the WSP matrix is then applied on top as FlowJo does. |
| Transforms | As defined in the workspace (biex, logicle, arcsinh, linear …). |
| Gates | Polygon, rectangle, range, ellipse, quadrant and Boolean gates are evaluated by FlowKit. Polygon, rectangle and ellipse gates are drawn in the gating-strategy figure. |

**File location.** The `.wsp` stores absolute FCS paths from the computer it
was saved on. These paths are **ignored**. Files are located by **file name**
anywhere below `paths.fcs_dir`. A WSP sample without a file triggers a
warning, and the conversion fails if none are found.

---

## 2. Configuration (`config/*.yaml`)

Six sections. Unknown keys are an error, so typos fail loudly. Relative paths
are resolved from the YAML file's folder.

### 2.1 `paths`
| key | default | meaning |
|---|---|---|
| `wsp` | *(required)* | FlowJo workspace |
| `fcs_dir` | *(required)* | folder searched recursively for FCS files |
| `fcs_glob` | `**/*.fcs` | glob inside `fcs_dir` (case-insensitive extension) |
| `results_dir` | `results` | h5ad files and tables |
| `figures_dir` | `results/figures` | figures (one sub-folder per notebook) |

### 2.2 `import`
| key | default | meaning |
|---|---|---|
| `groups` | `null` | WSP groups to import. `null` = every non-empty group except `All Samples`. A sample in two selected groups is assigned to the first, with a warning. |
| `transform` | `flowjo` | `flowjo`: `X` holds the workspace's transformed values (FlowJo display scale: biex 0–4096, linear 0–1). `arcsinh`: fluorescence is `arcsinh(compensated / cofactor)` and scatter/time keep FlowJo's linear scaling. |
| `arcsinh_cofactor` | `5000` | number or `{channel: cofactor}`. Only used with `arcsinh`. Tune it with the ridge plots. |
| `layers` | `[raw, compensated]` | linear layers stored next to `X`. Drop `raw` to halve the file size. |
| `max_events_per_sample` | `null` | random downsampling at import. Gate counts are always computed on **all** events first. |
| `population_names` | `{}` | **optional** renaming. The key is a WSP gate name (`"CD45, SSC-A subset"`) or a gate path without root (`"Lymphocytes/Single Cells/CD45, SSC-A subset"`), and path keys win. Unlisted gates keep their WSP names. If two gates in the same position get the same name, they are **merged** (union), which is how differing trees are aligned. |
| `keywords_include` | `null` | keep exactly these keywords (missing ones become `NA`). `null` = automatic selection (§3.4). |
| `keywords_exclude` | `[]` | extra keywords to drop |
| `keywords_as_category` | `[]` | numeric-looking keywords to keep as categories (IDs) |
| `concordance_tolerance` | `0.01` | maximum relative FlowKit vs FlowJo count difference |
| `strict_concordance` | `false` | `true` raises instead of warning |
| `pool_overlaps` | `"overlapping gates"` | label for events that are terminal in more than one gate (§3.3). `null` keeps `"A & B"`. |
| `use_mp` | `false` | FlowKit multiprocessing (off by default; safer on Windows and in Jupyter) |
| `seed` | `0` | downsampling seed |

### 2.3 `analysis`
| key | default | meaning |
|---|---|---|
| `groups` | `null` | WSP groups analysed in notebooks 02–05 (`null` = all imported) |
| `analysis_gate` | *(required)* | the cells to analyse: a gate name, a path, or a **list** (union, e.g. one gate per group) |
| `sample_unit` | `sample_id` | obs column naming one biological unit (e.g. `MouseID`). It labels the sample-level PCA points and abundance plots. |
| `compare_by` | `null` | obs column with the conditions (e.g. `Group`) |
| `dr_markers` | `auto` | `auto` = all fluorescence channels with a marker name ($PnS), or an explicit list |
| `exclude_markers` | `[]` | markers removed from DR/clustering (e.g. the gating marker CD45) |
| `min_shared_markers` | `10` | minimum markers shared by all groups for a combined (cross-group) analysis |
| `annotation_key` | `flowjo_population` | annotation used downstream: `flowjo_population`, `flowsom`, `kmeans`, `leiden` or a user column |
| `sample_pca_features` | `median` | `median` marker expression or population `frequency` |

### 2.4 `dr`
`n_cells_per_sample` (20 000, PCA/UMAP), `n_cells_per_sample_slow` (5 000,
t-SNE/PHATE, a subset of the former), `scale` (true: z-score, clipped at ±10),
`n_pcs` (null = all), `n_neighbors` (15), `umap_min_dist` (0.3),
`tsne_perplexity` (30), `phate_knn` (5), `harmony_key` (null; e.g.
`sample_id` to integrate), `seed`.

### 2.5 `clustering`
`kmeans_k` (12), `kmeans_k_range`, `flowsom_xdim`/`flowsom_ydim` (10×10),
`flowsom_n_metaclusters` (12), `flowsom_max_cells` (500 000 SOM training
cells; every cell is then mapped), `leiden_resolution` (1.0), `seed`.

### 2.6 `figures`
`formats` (`[pdf, png]`), `dpi` (300), `font` (Arial), `fontsize` (7 pt).

---

## 3. Data model: the AnnData contract

One AnnData per import (`results/adata_all.h5ad`). **n_obs = events**,
**n_vars = FCS channels**.

### 3.1 Matrices
| slot | content | dtype |
|---|---|---|
| `X` | transformed, compensated values (see `import.transform`). Scale is recorded in `uns['facsverse']['x_scale']`. | float32 |
| `layers['compensated']` | linear compensated values | float32 |
| `layers['raw']` | linear uncompensated values (optional) | float32 |

Channels that are missing in a sample (different panels) are `NaN`.

### 3.2 `var` (index = marker name if set, else channel name; unique)
| column | example |
|---|---|
| `channel` | `PE-Cy7-A` ($PnN) |
| `marker` | `CD11c` ($PnS, may be empty) |
| `fluorochrome` | `PE-Cy7` |
| `type` | `time` · `scatter` · `fluorescence` · `autofluorescence` |
| `use_for_dr` | `True` for fluorescence channels with a marker name |

### 3.3 `obs`
| column | meaning |
|---|---|
| `sample_id` | FlowKit sample id (= FCS file name) |
| `wsp_group` | the WSP group the sample was imported from |
| `file` | FCS file name |
| `event_index` | row index of the event in its FCS file |
| *every kept keyword* | original name and value, e.g. `Group`, `MouseID`, `Weight` (§3.4) |
| `flowjo_population` | **leaf label**: the deepest gate containing the event, after optional renaming. `ungated` if none. |
| `flowjo_population_detailed` | like above, but overlaps are kept as `"A & B"` |
| `flowjo_population_path` | gate key(s) of the leaf label |

**Leaf-label rule.** An event is *terminal* in gate *g* if it is in *g* and
in none of *g*'s children. Its label is the name of the gate where it is
terminal. If it is terminal in several gates (overlapping siblings or
branches), it is **never assigned silently** to one of them. It gets
`import.pool_overlaps` (default `"overlapping gates"`), and the exact
combination is kept in `flowjo_population_detailed`. A non-leaf gate can be a
label: an event in `CD11c-` but in neither `CD115+` nor `CD115-` is labelled
`CD11c-`.

Reserved names (`sample_id`, `wsp_group`, `event_index`, `file`,
`flowjo_population*`). A keyword with one of these names is stored as
`kw_<name>`, with a warning.

### 3.4 Keyword selection
All keywords stored in the WSP for a sample are candidates. A keyword is
**dropped** if it matches the instrument/format rules: names starting with
`$`, `P<n><X>` (e.g. `P1DISPLAY`), `LASER<n>…`, `FJ_…`, `FLOWJO…`, `CST …`,
`SPILL…`, `COMP…`, or the fixed list `DEFAULT_EXCLUDE` in
`facsverse/metadata.py` (`CREATOR`, `GUID`, `THRESHOLD`, …). Everything else
is kept: keywords added in FlowJo (`Group`, `MouseID`, `Weight`, …) and
informative acquisition keywords (`TUBENAME`, `GROUPNAME`). Keywords added in
FlowJo are marked `workspace` in `uns['keyword_sources']`, and those from the
FCS file are marked `fcs`. Numeric keywords are cast to numbers (integers to
nullable `Int64`) unless listed in `keywords_as_category`. Text keywords
become categoricals. `import.keywords_include` overrides the automatic
selection.

### 3.5 `obsm['gates']`
Boolean DataFrame, one column per gate. The column name is the **gate key**:
the display path without `root`, joined by `" > "`, e.g.
`Lymphocytes > Single Cells > CD45+`. `/` is replaced by `_` (HDF5); commas,
`?`, `+`, spaces are kept. Columns are in tree order (parents first). Gates
absent from a sample's tree are `False` for that sample.

### 3.6 `uns`
| key | content |
|---|---|
| `gating_nodes` | DataFrame, one row per gate key: `name`, `original_name`, `original_path`, `parent_key`, `depth`, `gate_type`, `x_dim`, `y_dim`, `groups` (`;`-joined) |
| `gate_counts` | DataFrame, one row per (sample, gate): `flowjo_count`, `flowkit_count`, `parent_count`, `total_events`, `pct_parent`, `pct_total`, `rel_diff`, `concordant` |
| `gate_geometry` | DataFrame (sample, gate key, `geometry_json`): gate type, dimensions (channel, compensation, transform, min/max), vertices / ellipse parameters, in transformed coordinates |
| `transforms` | DataFrame (sample, channel, transform class, `params_json`) to rebuild FlowKit transforms (used for axis ticks) |
| `spillover` | `{sample_id: {detectors, matrix}}` |
| `samples` | one row per sample: group, file, events acquired/kept, keywords |
| `keyword_columns`, `keyword_sources` | which obs columns came from keywords, and their origin |
| `facsverse` | transform mode, cofactor, renaming map, X scale |
| `provenance` | creation time (UTC), WSP file name and SHA-256, FlowJo version, package versions |

### 3.7 Derived objects
| file | content |
|---|---|
| `results/adata_all.h5ad` | all events (notebook 01) |
| `results/adata_dr.h5ad` | DR subsample of the analysis gate, DR markers only. `X` = scaled, `layers['transformed']` = transformed values. `obsm`: `X_pca`, `X_umap`. `obs` adds `kmeans`, `leiden` and `flowsom`. |
| `results/adata_dr_slow.h5ad` | smaller subset with `X_tsne`, `X_phate` (and `flowsom`) |
| `results/adata_analysis.h5ad` | **all** cells of the analysis gate with `flowsom` and `flowsom_som` |
| `results/frequencies_<key>.csv`, `results/stats_<key>.csv` | notebook 05 tables |

---

## 4. Pipeline steps

Every step is one notebook (`notebooks/0X_*.ipynb`, generated from
`tools/build_notebooks.py`). Each has a papermill `parameters` cell with
`config_path`. Run all of them with
`python tools/run_pipeline.py --config <yaml>`.

### 4.1 Notebook 01: WSP → AnnData
1. Parse the WSP XML (`wsp_xml.parse_wsp`): groups, samples, keywords, FlowJo counts.
2. `io.wsp_to_anndata_from_config(cfg)`: locate files, then for each sample run FlowKit analysis, extract raw/compensated/transformed events, gate membership, geometry, transforms and keywords.
3. Compute leaf labels (§3.3) and the gate-count table.
4. **Concordance check**: for every (sample, gate), `rel_diff = |FlowKit − FlowJo| / FlowJo`.
5. Write `adata_all.h5ad` (lzf compression).

**Acceptance**: every WSP sample of the selected groups is imported. `rel_diff ≤ tolerance` for all gates with ≥ 2 000 events. Larger deviations in small gates are listed and plotted (`flowkit_vs_flowjo_counts`). The object matches §3.

### 4.2 Notebook 02: quality control
| figure | function | what to look for |
|---|---|---|
| Events and gate yields | `plotting.qc.plot_event_counts` | samples with few events or low singlet/analysis-gate yield |
| **Gating hierarchy dendrogram + heatmap**, one per WSP group | `plotting.gating.plot_gating_tree` | The tree has one row per gate (depth-first), node size ∝ √(mean events) and a label with the mean % of parent. The aligned heatmap shows the % of parent per sample, with columns sorted by `compare_by`. Look for outlier samples in a gate. |
| Gating strategy on the data | `plotting.gating.plot_gating_strategy` | one panel per (parent, dimension pair) with a parent-density pseudocolour and the WSP gates and % of parent drawn on top. Axis ticks are in intensity decades, rebuilt from the WSP transforms. |
| FlowKit vs FlowJo | `plotting.gating.plot_concordance` | points off the diagonal / above tolerance |
| Acquisition stability | `plotting.qc.plot_time_stability` | drifts/jumps of marker medians or event rate over time. Bins more than 4 MAD from the median are flagged. |
| Marker ridge plots | `plotting.qc.plot_ridges` | shifted negative/positive peaks between samples of a tissue (staining or instrument batch) |
| **Sample-level PCA** | `qc.sample_pca` + `plotting.qc.plot_sample_pca` | see below |
| Sample clustering | `plotting.qc.plot_sample_clustermap` | samples that cluster by batch instead of biology |

**Sample-level PCA (mouse-level).**
- **Features.** Each sample is one point. Its feature vector is either the median of each DR marker inside the analysis gate (`median`) or its population frequencies, CLR-transformed with a pseudocount of 0.5 (`frequency`).
- **Method.** Features are z-scored across samples, and PCA is run with `n_comps = min(5, n_samples − 1)`.
- **Per group.** The PCA is run separately for each group in `analysis.groups`.
- **Combined.** It is then run for all selected groups together, using only markers measured in every group. If fewer than `min_shared_markers` (10) markers are shared, the combined PCA is skipped with a message.
- **Too few samples.** With fewer than 3 samples it is skipped.
- **Output.** The PC scores are joined with the per-sample metadata, and points are labelled by `sample_unit` and coloured by `compare_by` (per group) or `wsp_group` (combined). A variance-explained panel and a PC1/PC2 loadings panel go with it.

### 4.3 Notebook 03: dimensionality reduction
1. Restrict to `analysis.groups` and `analysis.analysis_gate`. Markers = `qc.dr_markers` minus `exclude_markers`, intersected with the shared markers when there are several groups.
2. Take a stratified subsample of `n_cells_per_sample` per sample (`dr.subsample`).
3. `dr.prepare`: keep the markers, store `layers['transformed']`, and z-score them when `scale` is set. NaNs are an error.
4. Run PCA (all PCs unless `n_pcs` is set). Optionally run Harmony on `harmony_key` (output `X_pca_harmony`).
5. Build the kNN graph (`n_neighbors`) and run UMAP (`min_dist`).
6. Take a subset of `n_cells_per_sample_slow` per sample from the UMAP subsample, then run t-SNE (openTSNE, falling back to scanpy) and PHATE (`knn`), both on the same representation.
7. Figures:
   - PCA variance and loadings.
   - Embeddings coloured by `wsp_group`, `compare_by`, `sample_id` and `flowjo_population`.
   - One panel per marker.
   - Per-condition density panels for each group.

**Acceptance**: the embeddings exist for all cells of the subsample, and the marker panels show the expected lineage separation.

### 4.4 Notebook 04: clustering
| method | input | output column |
|---|---|---|
| KMeans | DR subsample, PCA space. `kmeans_scan` over `kmeans_k_range` gives inertia and silhouette (10 000 cells). | `kmeans` |
| Leiden | kNN graph of the DR subsample (igraph flavour) | `leiden` |
| FlowSOM | **all** analysis-gate cells, transformed values (not z-scored). An `xdim×ydim` SOM is trained on ≤ `flowsom_max_cells` cells, every cell is mapped, and nodes are metaclustered into `flowsom_n_metaclusters`. | `flowsom`, `flowsom_som`. Transferred to the DR objects by `obs_names`. |

Quality and annotation outputs:
- **Agreement with the gates.** ARI and NMI against `flowjo_population`, excluding `ungated`, plus a confusion table (clusters × gates, row-normalised).
- **Characterisation.** A median-expression heatmap per cluster, min–max scaled per marker, with rows hierarchically clustered and a cluster-size bar. A dot plot where colour is the scaled median and size is the % of cells above the marker's Otsu threshold.

Clusters **never** overwrite `flowjo_population`. The user sets `analysis.annotation_key` after inspecting the results. Optional user naming goes into a new column, e.g. `flowsom_named`.

### 4.5 Notebook 05: frequencies and comparison
1. Use the annotation `analysis.annotation_key`. It is read from `adata_analysis.h5ad`, or from the DR subsample for `kmeans` and `leiden`.
2. Compute per-sample frequencies (`abundance.frequencies`, % of analysed cells). `ungated` is dropped and overlap labels are pooled.
3. Figures:
   - Composition: stacked bars per sample, one facet per group, with populations under 0.5% folded into "other".
   - Abundance: one panel per population and group showing every sample as a dot (labelled by `sample_unit`), a box when n ≥ 3, and the mean line otherwise.
4. Statistics (`abundance.compare_groups`):
   - Tests per population within each group: Mann–Whitney U, or Welch's t-test on logit frequencies. Only two-level comparisons are implemented.
   - P values are adjusted with Benjamini–Hochberg within each group.
   - A `low_n` flag is set when either level has fewer than 3 samples. Plots then show "(low n)", and the results are **descriptive only**.

---

## 5. Figure style

Implemented in `facsverse/plotting/style.py`. Call `set_style()` once.

| aspect | rule |
|---|---|
| Axes | **Detached axes**: left and bottom spines offset outward 5 pt (3 pt in small multiples) and **trimmed** to the first and last tick. No top or right spines, no grid. Tick-label rotation survives the spine move. |
| Embeddings | No ticks and no frame. Two short corner arrows labelled `UMAP1`/`UMAP2` (`t-SNE`, `PHATE`, `PC`). Points are drawn in random order. Marker colours are clipped to the 1–99th percentile. |
| Type | Arial (falling back to Helvetica, then DejaVu Sans), 7 pt base and 8 pt titles, left-aligned titles, no legend frames |
| Lines | 0.6 pt axes, 0.8 pt gates and lines |
| Size | in mm: `figure("single"\|"onehalf"\|"double", height_mm)`, which is 85/120/180 mm |
| Output | `save_figure` → PDF (`fonttype 42`, editable text) and PNG at 300 dpi. Point clouds are rasterised inside vector files. |
| Categorical colour | fixed slot order of an 8-hue colour-blind-safe palette (`CATEGORICAL`), never cycled. Past 8 categories, lighter and darker steps of the same hues are used **and** labels are written on the plot. `ungated`/`other` are grey. Colours are stored in `adata.uns[f'{key}_colors']`, so a category has the same colour in every figure, including `sc.pl.*`. |
| Sequential | one hue, light → dark blue (`SEQUENTIAL`, `DENSITY` for pseudocolour, `SEQUENTIAL_NEUTRAL_START` for markers) |
| Diverging | blue ↔ red with a grey midpoint (`DIVERGING`, for z-scores and loadings) |
| Status | red `#d03b3b` only for "flagged" (e.g. concordance), always with a text label |
| Never | dual y-axes, rainbow colormaps, legends inside dense data |

---

## 6. Reproducibility
- Seeds: `import.seed`, `dr.seed`, `clustering.seed` are passed to every random step.
- `uns['provenance']` holds the WSP hash, FlowJo version, package versions and creation time.
- The environment is defined in `environment.yml` (conda). The package is installed with `pip install -e .`.
- `python tools/run_pipeline.py` re-executes all notebooks (papermill) into `notebooks/executed/`.
- Documentation:
  - `python tools/collect_figures.py` copies the gallery figures (downsized PNG) to `docs/figures/`.
  - `python docs/guide/make_diagrams.py` and then `python docs/guide/build_guide.py` rebuild the student guide PDF from `docs/guide/guide.md`.
- Raw data (`*.fcs`, `*.wsp`) and results are **never committed** (`.gitignore`).

---

## 7. Extending
| task | how |
|---|---|
| New experiment | copy `config/example_bm_blood.yaml`, edit `paths`, `groups`, `analysis_gate`, `sample_unit`, `compare_by`, then run the pipeline |
| Align different gating trees | `import.population_names: {"CD45, SSC-A subset": "CD45+"}`. Matching renamed gates are merged, and the trees then share keys. |
| New metadata | add keywords in FlowJo (Workspace → Keywords). They appear automatically as `obs` columns. |
| New clustering method | add `run_<method>(adata, ..., key=...)` to `clustering.py` writing a categorical `obs[key]`. `compare_to_gates`, the heatmaps and notebook 05 then work unchanged. |
| New figure | a function in `plotting/*.py` that takes an AnnData and returns a `Figure`. It uses `style` colours, `detach_axes` / `embedding_axes`, and sizes in mm. |
| New notebook cell | edit `tools/build_notebooks.py` and run it. Do not edit the `.ipynb` by hand. |

---

## 8. Testing
- `pytest -m "not integration"` runs unit tests on synthetic data:
  - gate keys, renaming and the leaf-label overlap rule;
  - keyword selection and dtype casting with variable keyword sets;
  - the shared-marker rule for the combined sample PCA;
  - frequencies and BH adjustment;
  - style (palette, detached axes, saving);
  - config validation.
- `pytest` also runs the integration test on the example data (skipped when `Data/` is absent): 8 samples, `Group`/`MouseID` in `obs`, counts within 1% of FlowJo for gates with ≥ 2 000 events, and per-group (4 points) plus combined (8 points) mouse-level PCA.
