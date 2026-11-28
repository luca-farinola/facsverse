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
| FlowJo workspace | FlowJo **v10** `.wsp` (XML, Gating-ML 2.0 namespaces). Tested with 10.10.1. Other FlowJo versions and FCS files without a workspace are not supported (gating, compensation and transforms come from the workspace). |
| FCS files | FCS 3.0/3.1, one file per WSP sample, anywhere under `paths.fcs_dir` (subfolders allowed). |
| Sample sheet (optional) | CSV, `paths.sample_sheet`: a column `sample` (or `sample_id`/`file`) with the FlowJo sample or FCS file name, and one column per metadata field. Columns become `obs` columns like keywords and win over a keyword of the same name. |
| Compensation / unmixing | As defined in the workspace (acquisition-defined or FlowJo-edited matrix). Spectral data (e.g. Cytek Aurora) arrive already unmixed, and the WSP matrix is then applied on top as FlowJo does. |
| Transforms | As defined in the workspace (biex, logicle, arcsinh, linear …). |
| Gates | Polygon, rectangle, range, ellipse, quadrant and Boolean gates are evaluated by FlowKit. Polygon, rectangle and ellipse gates are drawn in the gating-strategy figure. |

**File location.** The `.wsp` stores absolute FCS paths from the computer it
was saved on. These paths are not used to open files. Each sample's file is
looked up below `paths.fcs_dir` by the FlowJo sample name, then by the file
name of the saved path, then by the `$FIL` keyword. Several files with that
name (e.g. `plate1/A1.fcs`, `plate2/A1.fcs`) are told apart by the folders of
the saved path; a tie is an error. A sample of the imported groups without a
file is an error (`import.require_all_samples: true`, default) or a warning.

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
| `results_dir` | `results/{experiment}` | h5ad files and tables. `{experiment}` (in any path) is the YAML file name without extension, so every config has its own folder. |
| `figures_dir` | `""` | figures (one sub-folder per notebook); `""` = `<results_dir>/figures` |
| `sample_sheet` | `""` | optional per-sample metadata CSV (§1) |

### 2.2 `import`
| key | default | meaning |
|---|---|---|
| `groups` | `null` | WSP groups to import. `null` = every non-empty group except `All Samples` and `exclude_groups`. A sample in two selected groups is assigned to the first, with a warning. |
| `exclude_groups` | `[Compensation]` | groups skipped when `groups` is `null` (FlowJo's single-stain controls). If only `All Samples` remains, their samples are removed from it. |
| `require_all_samples` | `true` | a sample of the imported groups without an FCS file stops the import (`false`: warning) |
| `transform` | `flowjo` | `flowjo`: `X` holds the workspace's transformed values (FlowJo display scale: biex 0–4096, linear 0–1). `arcsinh`: fluorescence is `arcsinh(compensated / cofactor)` and scatter/time keep FlowJo's linear scaling. |
| `arcsinh_cofactor` | `5000` | number or `{channel: cofactor}`. Only used with `arcsinh`. Tune it with the ridge plots. |
| `layers` | `[raw, compensated]` | linear layers stored next to `X`. Drop `raw` to halve the file size. |
| `max_events_per_sample` | `null` | random downsampling at import. Gate counts are always computed on **all** events first. |
| `population_names` | `{}` | **optional** renaming. The key is a WSP gate name (`"CD45, SSC-A subset"`) or a gate path without root (`"Lymphocytes/Single Cells/CD45, SSC-A subset"`), and path keys win. Unlisted gates keep their WSP names. If two gates in the same position get the same name, they are **merged** (union), which is how differing trees are aligned. Notebook 01 can pass more renames; they are added to these and win on the same key. |
| `keywords_include` | `null` | keep exactly these keywords (missing ones become missing values). `null` = automatic selection (§3.4). |
| `keywords_exclude` | `[]` | extra keywords to drop |
| `keywords_as_category` | `[]` | numeric-looking keywords to keep as text categories. **List every ID-like keyword** (`MouseID`, `Plate`): otherwise `"07"` and `"7"` both become 7. |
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
| `exclude_populations` | `[]` | `flowjo_population` labels left out from notebook 03 on (recorded in `uns['population_filters']`, and applied again in notebook 04) |
| `min_shared_markers` | `10` | minimum markers shared by all groups for a combined (cross-group) analysis |
| `annotation_key` | `flowjo_population` | annotation used downstream: `flowjo_population`, `flowsom`, `kmeans`, `leiden` or a user column |
| `sample_pca_features` | `median` | `median` marker expression or population `frequency` |
| `test` | `mannwhitney` | notebook 05: `mannwhitney` or `ttest` (Welch's t-test on logit frequencies) |
| `p_column` | `p_adj` | p value shown in the abundance figures: `p_adj` (Benjamini–Hochberg) or `p_value` |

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
| *every kept keyword* | original name and value, e.g. `Group`, `MouseID`, `Weight` (§3.4); a sample without the keyword has a missing value |
| `flowjo_population` | **leaf label**: the deepest gate containing the event, after optional renaming. `ungated` if none. If one tree has two gates with the same name, their labels are the shortest path ends that tell them apart (`T > CD4+`, `NKT > CD4+`), with a warning. |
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
become categoricals. A keyword a sample does not have is a **missing value**
(never a category such as `"NA"`), and `validate_against_adata` reports
samples without `sample_unit` or `compare_by`. `import.keywords_include`
overrides the automatic selection. Sample-sheet columns (§1) are added after
the selection, with source `sample_sheet`.

### 3.5 `obsm['gates']`
Boolean DataFrame, one column per gate. The column name is the **gate key**:
the display path without `root`, joined by `" > "`, e.g.
`Lymphocytes > Single Cells > CD45+`. `/` is replaced by `_` (HDF5); commas,
`?`, `+`, spaces are kept. Columns are in tree order (parents first). Gates
absent from a sample's tree are `False` for that sample.

### 3.6 `uns`
| key | content |
|---|---|
| `gating_nodes` | DataFrame, one row per gate key: `name`, `label` (leaf label), `original_name`, `original_path`, `parent_key`, `depth`, `gate_type`, `x_dim`, `y_dim`, `groups` (`;`-joined) |
| `gate_counts` | DataFrame, one row per (sample, gate): `flowjo_count` (−1 = not saved), `flowkit_count`, `parent_count`, `total_events`, `pct_parent`, `pct_total`, `rel_diff`, `status` (`concordant`, `differs`, `no FlowJo count`), `concordant` (`status == "concordant"`) |
| `gate_geometry` | DataFrame (sample, gate key, `geometry_json`): gate type, dimensions (channel, compensation, transform, min/max), vertices / ellipse parameters, in transformed coordinates |
| `transforms` | DataFrame (sample, channel, transform class, `params_json`) to rebuild FlowKit transforms (used for axis ticks) |
| `spillover` | `{sample_id: {detectors, matrix}}` |
| `samples` | one row per sample: group, file, events acquired/kept, keywords |
| `keyword_columns`, `keyword_sources` | which obs columns came from keywords, and their origin |
| `facsverse` | transform mode, cofactor, renaming map, X scale, samples without an FCS file, sample sheet |
| `population_filters` | JSON: `exclude_populations` and `terminal_only` applied so far (`gating.filter_populations`); travels with the data to later notebooks |
| `provenance` | creation time (UTC), WSP file name and SHA-256, FlowJo version, package versions |

### 3.7 Derived objects
| file | content |
|---|---|
| `<results_dir>/adata_all.h5ad` | all events (notebook 01) |
| `results/adata_dr.h5ad` | DR subsample of the analysis gate, DR markers only. `X` = scaled, `layers['transformed']` = transformed values. `obsm`: `X_pca`, `X_umap`. `obs` adds `kmeans`, `leiden` and `flowsom`. |
| `results/adata_dr_slow.h5ad` | smaller subset with `X_tsne`, `X_phate` (and `flowsom`) |
| `results/adata_analysis.h5ad` | **all** cells of the analysis gate with `flowsom` and `flowsom_som` |
| `results/frequencies_<key>.csv`, `results/stats_<key>.csv` | notebook 05 tables |

---

## 4. Pipeline steps

Every step is one notebook (`notebooks/0X_*.ipynb`, generated from
`tools/build_notebooks.py`). Each has a papermill `parameters` cell with
`config_path`. Run them in order (01 → 05) in Jupyter; each notebook reads
what the previous one saved in `paths.results_dir`.

### 4.1 Notebook 01: WSP → AnnData
0. Check the config (`check.check_config`, also `facsverse check --config <yaml>`): paths, FlowJo version, groups, FCS matching, `sample_unit`/`compare_by` values, analysis gate, excluded populations, marker names, missing FlowJo counts, results of another workspace in `results_dir`. Problems stop the notebook.
1. Parse the WSP XML (`wsp_xml.parse_wsp`): groups, samples, keywords, FlowJo counts.
2. `io.wsp_to_anndata_from_config(cfg)`: locate files, then for each sample run FlowKit analysis, extract raw/compensated/transformed events, gate membership, geometry, transforms and keywords.
3. Compute leaf labels (§3.3) and the gate-count table.
4. **Concordance check**: for every (sample, gate), `rel_diff = |FlowKit − FlowJo| / FlowJo`. Gates without a saved FlowJo count get the status `no FlowJo count` and their own warning; they are never reported as concordant.
5. Optional (`TERMINAL_ONLY`, off by default): keep only the events of terminal gates (§4.3).
6. Write `adata_all.h5ad` (lzf compression).

**Acceptance**: every WSP sample of the selected groups is imported. `rel_diff ≤ tolerance` for all gates with ≥ 2 000 events. Larger deviations in small gates are listed and plotted (`flowkit_vs_flowjo_counts`). The object matches §3.

### 4.2 Notebook 02: quality control
| figure | function | what to look for |
|---|---|---|
| Events and gate yields | `plotting.qc.plot_event_counts` | samples with few events or low yield in the gates on the path to the analysis gate (`gating.lineage`) |
| **Gating hierarchy dendrogram**, one per WSP group | `plotting.gating.plot_gating_tree` | The tree has one row per gate (depth-first), node size ∝ √(mean events) and a label with the mean % of parent across samples. |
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
1. Restrict to `analysis.groups` and `analysis.analysis_gate`, then leave out populations (`gating.filter_populations`): the labels in `analysis.exclude_populations` and, with `TERMINAL_ONLY`, every event that does not reach a terminal gate (an `ungated` event, or one that stops at a gate with child gates in its group, e.g. a `CD3+` cell in neither `CD4+` nor `CD8+`). The choice is stored in `uns['population_filters']`. Markers = `qc.dr_markers` minus `exclude_markers`, intersected with the shared markers when there are several groups.
2. Take a stratified subsample of `n_cells_per_sample` per sample (`dr.subsample`).
3. `dr.prepare`: keep the markers, store `layers['transformed']`, and z-score them when `scale` is set. NaNs are an error.
4. Run PCA (all PCs unless `n_pcs` is set). Optionally run Harmony on `harmony_key` (output `X_pca_harmony`).
5. Build the kNN graph (`n_neighbors`) and run UMAP (`min_dist`).
6. Take a subset of `n_cells_per_sample_slow` per sample from the UMAP subsample, then run t-SNE (openTSNE, falling back to scanpy) and PHATE (`knn`), both on the same representation.
7. Figures:
   - PCA variance and loadings.
   - Embeddings coloured by `wsp_group`, `compare_by`, `sample_id` and `flowjo_population`.
   - One panel per marker.
   - Per-condition density panels for each group: every cell of the condition coloured by its 2-D kernel density (one-hue blue, shared scale), all cells in grey underneath, axis arrows on the first panel only.

**Acceptance**: the embeddings exist for all cells of the subsample, and the marker panels show the expected lineage separation.

### 4.4 Notebook 04: clustering
| method | input | output column |
|---|---|---|
| KMeans | DR subsample, PCA space. `kmeans_scan` over `kmeans_k_range` gives inertia and silhouette (10 000 cells). | `kmeans` |
| Leiden | kNN graph of the DR subsample (igraph flavour) | `leiden` |
| FlowSOM | **all** analysis-gate cells, with the populations notebook 03 left out removed again (`filter_populations(cells, like=fast)`), transformed values (not z-scored). An `xdim×ydim` SOM is trained on ≤ `flowsom_max_cells` cells, every cell is mapped, and nodes are metaclustered into `flowsom_n_metaclusters`. | `flowsom`, `flowsom_som`. Transferred to the DR objects by `obs_names`. |

Quality and annotation outputs:
- **Agreement with the gates.** ARI and NMI against `flowjo_population`, excluding `ungated`, plus a confusion table (clusters × gates, row-normalised).
- **Characterisation.** A median-expression heatmap per cluster, min–max scaled per marker, with rows hierarchically clustered and a cluster-size bar. A dot plot where colour is the scaled median and size is the % of cells above the marker's Otsu threshold.

Clusters **never** overwrite `flowjo_population`. The user sets `analysis.annotation_key` after inspecting the results. Optional user naming goes into a new column, e.g. `flowsom_named`.

### 4.5 Notebook 05: frequencies and comparison
1. Use the annotation `analysis.annotation_key`. It is read from `adata_analysis.h5ad`, or from the DR subsample for `kmeans` and `leiden`.
2. Optional `TERMINAL_ONLY` switch (§4.3). Compute per-replicate frequencies (`abundance.frequencies`, % of analysed cells). `ungated` is dropped and overlap labels are pooled. Populations are listed **per FlowJo group**: a population absent from a group gets no rows there. The FCS files of one `sample_unit` in one group are **pooled** (counts added) into one replicate, with `n_files`.
3. Figures:
   - Composition: stacked bars per sample, one facet per group, with populations under 0.5% folded into "other".
   - Abundance: one panel per population and group showing every sample as a dot (labelled by `sample_unit`), a box when n ≥ 3, and the mean line otherwise.
4. Statistics (`abundance.compare_groups`):
   - Tests per population within each group: `analysis.test`, Mann–Whitney U (default) or Welch's t-test on logit frequencies. Each pair of conditions is one comparison (`pairs` selects them).
   - P values are adjusted with Benjamini–Hochberg within each group. Figures show `analysis.p_column` (`p_adj` by default).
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
| Never | dual y-axes, rainbow colormaps, legends or labels on top of the data (legends go above or beside the panels) |
| User colours | `S.set_colors({category: colour})` for every figure, `S.set_obs_colors(adata, key, {...})` stored in an object, or per figure `colors=` (categories), `color=` (single colour), `cmap=` (continuous). Unnamed categories keep their automatic colour. |

---

## 6. Reproducibility
- Seeds: `import.seed`, `dr.seed`, `clustering.seed` are passed to every random step.
- `uns['provenance']` holds the WSP hash, FlowJo version, package versions and creation time. Notebooks 02–05 compare the hash with `paths.wsp` (`io.check_provenance`) and warn about results of another (or a changed) workspace.
- The environment is defined in `environment.yml` (conda) and `pyproject.toml`, with FlowKit pinned to `>=1.2,<1.4`. `requirements-lock.txt` pins every package of the tested environment (`python tools/lock_requirements.py`). The package is installed with `pip install -e .`.
- The example data set is published on Zenodo; `python tools/download_data.py` puts it in `Data/` (checked against Zenodo's MD5), and `config/Configuration.yaml`, the notebooks' default config, points to it. `python tools/package_data.py [--anonymize-paths]` packs `Data/` for an upload and lists the personal information (operator, user folders) in the files.
- The tests build a small synthetic workspace and FCS files on the fly (`tests/synthetic_data.py`, deterministic), so they need neither a download nor private data.
- The notebooks are generated without outputs by `tools/build_notebooks.py`; `tests/test_notebooks_in_sync.py` fails when the committed `.ipynb` differ from it.
- Documentation:
  - `python tools/collect_figures.py` copies the gallery figures (downsized PNG) to `docs/figures/`.
  - `python docs/guide/make_diagrams.py` (concept figures from synthetic data) and then `python docs/guide/build_guide.py` rebuild the user guide (`docs/guide/guide.md`) and the developer reference (`docs/guide/reference.md`) as PDFs.
- Raw data (`*.fcs`, `*.wsp`) and results are **never committed** (`.gitignore`).

---

## 7. Extending
| task | how |
|---|---|
| New experiment | copy `config/Configuration.yaml`, edit `paths`, `groups`, `keywords_as_category`, `analysis_gate`, `sample_unit`, `compare_by`, run `facsverse check --config <yaml>`, then notebooks 01–05 |
| Align different gating trees | `import.population_names: {"CD45, SSC-A subset": "CD45+"}`. Matching renamed gates are merged, and the trees then share keys. |
| New metadata | add keywords in FlowJo (Workspace → Keywords), or columns to the sample sheet. They appear automatically as `obs` columns. |
| New clustering method | add `run_<method>(adata, ..., key=...)` to `clustering.py` writing a categorical `obs[key]`. `compare_to_gates`, the heatmaps and notebook 05 then work unchanged. |
| New figure | a function in `plotting/*.py` that takes an AnnData and returns a `Figure`. It uses `style` colours, `detach_axes` / `embedding_axes`, and sizes in mm. |
| New notebook cell | edit `tools/build_notebooks.py` and run it. Do not edit the `.ipynb` by hand. |

---

## 8. Testing
- `pytest -m "not notebooks"` runs the unit tests on synthetic data and the integration test (below):
  - gate keys, renaming and the leaf-label overlap rule;
  - keyword selection and dtype casting with variable keyword sets;
  - the shared-marker rule for the combined sample PCA;
  - frequencies and BH adjustment;
  - style (palette, detached axes, saving);
  - config validation, FCS matching, group selection, sample sheet, the check command;
  - the committed notebooks equal the builder's output and have no outputs.
- The integration test imports a real workspace and reads every expectation from its config: the synthetic data always, the example data set when it has been downloaded into `Data/`. It checks samples and groups, keywords without missing values, counts within 1% of FlowJo for gates with ≥ 2 000 events, the named markers, per-group and combined sample-level PCA, the provenance hash and the terminal-gate filter.
- `pytest -m notebooks` runs notebooks 01–05 with papermill on the synthetic data (small subsamples, temporary results folder).
