# facsverse

**FlowJo workspaces → AnnData → scverse.**
Analyse flow cytometry data with [Scanpy](https://scanpy.readthedocs.io) and
friends, keeping your FlowJo gating, metadata and gating QC, and producing
publication-ready figures.

<p align="center">
  <img src="docs/figures/gating_tree_BM.png" width="49%">
  <img src="docs/figures/gating_strategy_BM.png" width="49%">
</p>

facsverse reads a FlowJo `.wsp` with its FCS files, re-applies the
workspace's compensation, transforms and gates with
[FlowKit](https://github.com/whitews/FlowKit), checks that every gate count
matches FlowJo, and gives you **one `AnnData` object**. In it:

| | |
|---|---|
| `adata.X` | compensated, FlowJo-transformed intensities (events × channels) |
| `adata.obs` | one row per event: sample, FlowJo group, **every workspace keyword under its own name** (`Group`, `MouseID`, `Weight`, …), and the FlowJo population of the event |
| `adata.obsm["gates"]` | one True/False column per gate of the workspace |
| `adata.uns` | gating tree, gate geometry, FlowJo vs FlowKit counts, transforms, spillover, provenance |

On top of that object it provides:

* **QC**:
  - gating hierarchy dendrogram with per-sample % of parent;
  - gating-strategy panels with the WSP gates drawn on the data;
  - FlowKit/FlowJo concordance, event yields, acquisition-time stability and marker ridge plots;
  - a **sample-level (e.g. mouse-level) PCA**, per FlowJo group and across groups.
* **Dimensionality reduction**: PCA, UMAP, t-SNE (openTSNE), PHATE, and optional Harmony.
* **Clustering**: KMeans (with a k scan), **FlowSOM** and Leiden, each compared with your manual gates.
* **Population frequencies** per sample and condition comparisons.
* A **figure style** for papers: detached axes, 7 pt Arial, sizes in mm, editable-text PDF and colour-blind-safe palettes.

The full specification is in [ANALYSIS_SPEC.md](ANALYSIS_SPEC.md). Two
guides go with it:

* [docs/guide/FACS_computational_guide.pdf](docs/guide/FACS_computational_guide.pdf):
  the **user guide**. It explains, with illustrated concepts, what every step
  does to the data and how to read each result (compensation, transforms,
  gating as masks, the mouse as the replicate, QC, PCA/UMAP/t-SNE/PHATE,
  clustering, frequencies and statistics).
* [docs/guide/facsverse_developer_reference.pdf](docs/guide/facsverse_developer_reference.pdf):
  the **developer reference**. It covers every module and function, with its
  inputs, outputs and side effects, the AnnData data contract and how to
  extend the package.

---

## Contents
1. [Installation](#1-installation)
2. [Quick start](#2-quick-start)
3. [Tutorial: step by step](#3-tutorial-step-by-step)
4. [Using your own data](#4-using-your-own-data)
5. [Configuration reference](#5-configuration-reference)
6. [Outputs](#6-outputs)
7. [FAQ / troubleshooting](#7-faq--troubleshooting)
8. [Repository layout](#8-repository-layout)
9. [Citing the tools](#9-citing-the-tools)

---

## 1. Installation

### Option A: conda (recommended)
```bash
git clone https://github.com/luca-farinola/facsverse.git
cd facsverse
conda env create -f environment.yml      # creates the "facsverse" environment
conda activate facsverse
```

### Option B: pip
```bash
git clone https://github.com/luca-farinola/facsverse.git
cd facsverse
pip install -e ".[all]"                  # package + DR, clustering, notebook, docs and test extras
```

### Option C: the exact tested versions
```bash
pip install -r requirements-lock.txt && pip install -e . --no-deps
```
`requirements-lock.txt` pins every package of the environment the test suite
passed in (regenerate it with `python tools/lock_requirements.py`).

Check the installation:
```bash
pytest -m "not notebooks"                # unit tests + import of the example data, a few seconds
pytest -m notebooks                      # runs notebooks 01 → 05 on the example data (a few minutes)
```

> **Windows**: if the console shows `UnicodeEncodeError`, set
> `PYTHONIOENCODING=utf-8` (FlowKit prints tree characters).

---

## 2. Quick start

**Try it first on the example data.** The data set of the tutorial below
(a FlowJo v10 workspace and 8 FCS files: bone marrow and blood of 4 mice,
2 conditions, about 270 MB) is published on Zenodo (https://doi.org/10.5281/zenodo.XXXXXXX).
Download it once into `Data/`; the notebooks use it by default, through
`config/Configuration.yaml`:

```bash
python tools/download_data.py                      # -> Data/FlowjoSession.wsp, Data/FCS_Files/
facsverse check --config config/Configuration.yaml
jupyter lab notebooks/01_wsp_to_anndata.ipynb      # then 02 → 05, in order
```

Results land in `results/Configuration/` (objects and tables) and
`results/Configuration/figures/<notebook>/` (PDF + PNG).

**Then your own data**, in short (details in [§4](#4-using-your-own-data)):

1. Make a folder for the analysis **anywhere outside the facsverse folder**,
   and copy the 5 notebooks and `config/Configuration.yaml` into it. Rename the
   YAML, e.g. `myeloid.yaml`.
2. In the YAML, point `paths.wsp` and `paths.fcs_dir` to your workspace and FCS
   files, and set `paths.results_dir: results`.
3. `facsverse check --config myeloid.yaml`.
4. Set `config_path = "myeloid.yaml"` in the first code cell of each notebook,
   and run notebooks 01 → 05 from that folder.

The code, your raw data and your analyses stay in three separate places, and
nothing is copied twice ([§4, Organising many analyses](#organising-many-analyses)).

---

## 3. Tutorial: step by step

The example data set (Zenodo, see [§2](#2-quick-start)) has mouse
**bone marrow (BM)** and **blood** from 4 mice (2 × ConditionA,
2 × ConditionB), acquired on a Cytek Aurora with a 15-colour myeloid/lymphoid
panel and gated in FlowJo 10.10. In FlowJo, each sample got two keywords:
`Group` (the condition) and `MouseID`.

Every step below is one notebook, and you can also do it by hand in Python as
shown.

### 3.1 Workspace → AnnData (`01_wsp_to_anndata.ipynb`)

```python
import facsverse as fv

cfg = fv.load_config("config/Configuration.yaml")
adata = fv.wsp_to_anndata_from_config(cfg)       # ~1 min for 3 million events
adata
# AnnData object with n_obs × n_vars = 3032040 × 23
#     obs: 'sample_id', 'wsp_group', 'event_index', 'file', 'TUBENAME', 'GROUPNAME',
#          'Group', 'MouseID', 'flowjo_population', 'flowjo_population_detailed', 'flowjo_population_path'
#     var: 'channel', 'marker', 'fluorochrome', 'type', 'use_for_dr'
#     obsm: 'gates'
#     layers: 'compensated'
fv.write_h5ad(adata, cfg.h5ad_all)
```

What happened:
* **Files located by name.** The FCS files were found under `paths.fcs_dir` by **file name**. The absolute paths inside the `.wsp` (from the PC where it was saved) are ignored.
* **FlowJo processing replayed.** The workspace's compensation and biex transforms were applied, and every gate was evaluated.
* **Keywords kept.** `Group` and `MouseID` became `obs` columns **with those names**. Any keyword you add in FlowJo, for example tissue weight, is picked up the same way.
* **Leaf labels.** `flowjo_population` is the deepest gate each event belongs to (e.g. `CD4+`, `CD19+`, or `ungated` for debris).
* **Counts checked.** FlowKit's count for every gate was compared with FlowJo's:

<p align="center"><img src="docs/figures/flowkit_vs_flowjo_counts.png" width="85%"></p>

In the example, every gate of every sample agrees with FlowJo within 1%. The
small differences come from events lying exactly on a polygon edge. Gates
that differ by more than `import.concordance_tolerance` (3% in the example)
are listed in a warning.

Select cells by gate name:
```python
cd4 = fv.subset_to_gate(adata, "CD4+")
leukocytes = fv.subset_to_gate(adata, ["CD45+", "CD45, SSC-A subset"])   # union over groups
mask = fv.gate_mask(adata, "NK1.1+")
```

### 3.2 Quality control (`02_quality_control.ipynb`)

```python
from facsverse import qc
from facsverse.plotting import style as S, gating as pg, qc as pq

S.set_style()                                         # publication style for every figure
fig = pg.plot_gating_tree(adata, group="BM")
S.save_figure(fig, "gating_tree_BM", "results/figures")
```

**Gating hierarchy.** The tree comes from the `.wsp`. Each gate shows its mean
% of parent across samples, and the trees are drawn per FlowJo group because
the BM and Blood strategies differ.

<p align="center"><img src="docs/figures/gating_tree_Blood.png" width="85%"></p>

**Gating strategy drawn on the data** (`pg.plot_gating_strategy(adata, sample_id)`):

<p align="center"><img src="docs/figures/gating_strategy_Blood.png" width="85%"></p>

**Acquisition stability** (`pq.plot_time_stability`). This plot shows the
median of each marker over acquisition time. In the example, the first ~25% of
every run drifts while the fluidics stabilise.

<p align="center"><img src="docs/figures/time_stability_BM.png" width="85%"></p>

**Marker ridge plots** (`pq.plot_ridges`) catch staining and instrument batch effects:

<p align="center"><img src="docs/figures/marker_ridges.png" width="85%"></p>

**Sample-level (mouse-level) PCA.** Each dot is one mouse, summarised by the
median of every marker in the analysis gate. It is computed for each FlowJo
group separately, and then for all groups together when they share at least
10 markers.

```python
res = qc.sample_pca(adata, ["BM"], gate=cfg.analysis.analysis_gate, sample_unit="MouseID")
fig = pq.plot_sample_pca(res, color_by="Group")
res_all = qc.sample_pca(adata, ["BM", "Blood"], gate=cfg.analysis.analysis_gate,
                        sample_unit="MouseID", min_shared_markers=10)
```
<p align="center"><img src="docs/figures/sample_pca_BM.png" width="85%"></p>
<p align="center"><img src="docs/figures/sample_pca_all_groups.png" width="85%"></p>

### 3.3 Dimensionality reduction (`03_dimensionality_reduction.ipynb`)

```python
from facsverse import dr
cells = fv.subset_to_gate(adata, cfg.analysis.analysis_gate)       # CD45+ leukocytes
markers = qc.dr_markers(cells, "auto", exclude=["CD45"])
fast, slow = dr.run_all(cells, markers, cfg.dr)   # fast: PCA+UMAP, slow: t-SNE+PHATE
```

* `dr.run_all` subsamples **the same number of cells from every sample**, z-scores the markers, then runs PCA, a kNN graph and UMAP.
* t-SNE and PHATE run on a smaller subset of the same cells.

<p align="center"><img src="docs/figures/umap_metadata.png" width="85%"></p>
<p align="center"><img src="docs/figures/umap_markers.png" width="85%"></p>

**One UMAP per tissue.** Each FlowJo group (here Blood and BM) also gets a
UMAP computed on its own cells only, so the other tissue does not shape the
map:

<p align="center">
  <img src="docs/figures/umap_flowjo_population_Blood.png" width="49%">
  <img src="docs/figures/umap_flowjo_population_BM.png" width="49%">
</p>

On these maps, the cells of each condition are coloured by their density, so
shifts in abundance between conditions are visible without overplotting
(`pe.plot_density_by`):

<p align="center"><img src="docs/figures/umap_density_Group_BM.png" width="85%"></p>

### 3.4 Clustering (`04_clustering.ipynb`)

```python
from facsverse import clustering
clustering.run_kmeans(fast, k=12)
clustering.run_leiden(fast, resolution=1.0)
clustering.run_flowsom(cells, markers, xdim=10, ydim=10, n_clusters=12)   # on ALL cells
clustering.transfer_labels(cells, fast, "flowsom")
scores, table = clustering.compare_to_gates(fast, "flowsom")              # ARI / NMI vs FlowJo
```

<p align="center">
  <img src="docs/figures/heatmap_flowsom.png" width="49%">
  <img src="docs/figures/confusion_flowsom_vs_flowjo.png" width="49%">
</p>

Clusters never overwrite the FlowJo annotation. **You choose** what to use
downstream by setting `analysis.annotation_key` in the config:
`flowjo_population` (your gates), `flowsom`, `kmeans`, `leiden`, or your own
named column.

### 3.5 Frequencies and conditions (`05_differential_abundance.ipynb`)

```python
from facsverse import abundance
freq = abundance.frequencies(cells, "flowjo_population", drop=("ungated",), unit_key="MouseID")
stats = abundance.compare_groups(freq, "Group", within="wsp_group", test=cfg.analysis.test)
```

* **Per tissue.** Populations are listed per FlowJo group, so a population that
  exists only in one tissue is never tested at 0 % in the other.
* **The mouse is the replicate.** With `unit_key` (`analysis.sample_unit`),
  several FCS files of one mouse in one tissue are pooled before percentages
  are computed.
* **The test** is `analysis.test` (`mannwhitney` by default, or `ttest`:
  Welch's t-test on logit-transformed frequencies). P values are adjusted
  with Benjamini–Hochberg within each tissue, and figures show the adjusted
  value (`analysis.p_column: p_adj`) unless you choose `p_value`.
<p align="center"><img src="docs/figures/composition_flowjo_population.png" width="85%"></p>
<p align="center"><img src="docs/figures/abundance_flowjo_population.png" width="85%"></p>

**One population across mice.** For any gate or cluster, compare its marker
profile between mice. Each row is one mouse in one tissue, and each column is
the median of a marker over that mouse's cells in the population, z-scored
across rows. The heatmap therefore shows how mice **differ**, not which
markers are bright. The dendrogram groups mice with similar profiles, and the
bars give the number of cells behind each row.

```python
from facsverse.plotting import expression as px
prof = qc.population_profile(cells, "CD115-", key="flowjo_population", markers=markers,
                             sample_unit="MouseID", compare_by="Group")
fig = px.plot_population_heatmap(prof)
```
<p align="center"><img src="docs/figures/population_heatmap_CD115-.png" width="85%"></p>

> The replicate is the **mouse**, not the cell. With 2 mice per condition,
> results are descriptive: the smallest possible Mann–Whitney p value with
> 2 vs 2 is 0.33. Every such result is flagged `low_n`.

---

## 4. Using your own data

1. **Check that facsverse fits your data.** You need a FlowJo **v10**
   workspace (`.wsp`) plus the FCS 3.0/3.1 files it was gated on: facsverse
   takes the compensation, transforms and gates from the workspace, so there
   is no route that skips FlowJo. Metadata can come from FlowJo keywords, from
   a sample sheet (step 4), or both.
2. **Prepare the workspace in FlowJo.**
   - Make one group per sample set (e.g. per tissue), with one panel per group.
     FlowJo's `Compensation` group (single-stain controls) is skipped
     automatically (`import.exclude_groups`).
   - Use **one FCS file per biological replicate per group**. If one animal has
     several tubes in a group, notebook 05 pools them into one replicate.
   - Add the condition and animal-ID keywords to every sample (*Workspace →
     Keywords*). A sample without a value is reported, never silently grouped.
   - Give gates you want to analyse separately unique names. If one tree has
     two gates with the same name (`T > CD4+`, `NKT > CD4+`), their labels
     include the parent gate and a warning says so.
   - Name the markers ($PnS) in FlowJo or in the FCS files: unnamed
     fluorescence channels are not used for DR and clustering.
   - Recalculate and save the workspace, so that FlowJo's own gate counts can
     be compared with facsverse's.
3. **Lay out the files.** Put the FCS files anywhere under one folder.
   - Files are matched to the FlowJo samples by sample name, then by the file
     name saved in the workspace, then by the `$FIL` keyword.
   - The same file name in two folders (e.g. `plate1/A1.fcs`, `plate2/A1.fcs`)
     is fine when the folder names match the paths saved in the workspace.
   - A sample without a file stops the import (`import.require_all_samples`).
4. **Make the analysis folder and write your config.** Make a folder for this
   analysis anywhere outside the facsverse folder (see
   [Organising many analyses](#organising-many-analyses)). Copy the 5 notebooks
   from `notebooks/` and `config/Configuration.yaml` (the commented example)
   into it, rename the YAML (e.g. `myeloid.yaml`) and edit the lines marked `<--`:
   - `paths.wsp`, `paths.fcs_dir`: absolute paths, or paths relative to the
     YAML's folder. With `paths.results_dir: results`, the objects, tables and
     figures stay inside the analysis folder.
   - `import.groups` (or `null` for all groups).
   - **`import.keywords_as_category`: list every ID-like keyword** (`MouseID`,
     `Plate`, …). Numeric-looking keywords are converted to numbers
     otherwise, so `"07"` and `"7"` both become 7.
   - `analysis.analysis_gate`, `sample_unit` and `compare_by`.
   - `analysis.exclude_markers` (gating-only markers such as CD45) and
     `min_shared_markers` (lower it for small panels).
   - Optional: `paths.sample_sheet`, a CSV with a column `sample` (FlowJo
     sample name or FCS file name) and one column per metadata field. Its
     columns become `obs` columns like keywords and win over a keyword of the
     same name.

     ```
     sample,Group,MouseID,Batch
     A1.fcs,Control,01,day1
     A2.fcs,Treated,02,day1
     ```
5. **Reset the values tuned to someone else's data:**
   `concordance_tolerance`, the `clustering` section, `arcsinh_cofactor`
   (only with `transform: arcsinh`) and `dr.n_cells_per_sample`.
6. **Check before the long import:**
   ```bash
   facsverse check --config myeloid.yaml     # in the analysis folder; or: python -m facsverse check ...
   ```
   It reads only the workspace and the file names. It reports missing files,
   samples without a condition or replicate keyword, an unknown analysis gate
   or excluded population, unnamed markers, gates without a FlowJo count, and
   results of another workspace in `results_dir`. Notebook 01 runs the same
   check first.
7. **Run the notebooks** 01 → 05 of the analysis folder, with
   `config_path = "myeloid.yaml"` in their first code cell. For a quick first pass set
   `import.max_events_per_sample: 20000`. After notebook 01, check that:
   - the concordance table has no `differs` or `no FlowJo count` gates (or
     you understand why);
   - `adata.uns["keyword_columns"]` lists your keywords with the right types;
   - `adata.var["use_for_dr"].sum()` is the number of markers you expect.
8. **The decisions taken in the notebooks.**
   - Notebook 01: `population_names` renames or merges gates. It is added to
     `import.population_names` of the YAML (the notebook wins on the same key),
     so renames can live in either place.
   - Notebook 03: populations to leave out are `analysis.exclude_populations`
     (start with `[]`), and `TERMINAL_ONLY = True` keeps only the events that
     reach a terminal gate of the tree (dropping, e.g., `CD3+` cells that are
     neither `CD4+` nor `CD8+`). Notebook 04 applies the same choice
     automatically. The same optional switch is offered in notebooks 01, 02
     and 05; it is off by default.
   - Notebook 05: the test (`analysis.test`) and the p value in the figures
     (`analysis.p_column`; report `p_adj`).
   - **Changing a setting inside a notebook is fine.** For example, after
     `cfg = fv.load_config(config_path)` write
     `cfg.analysis.exclude_markers = ["CD45", "CD11b"]` or
     `cfg.analysis.analysis_gate = "CD4+"`. The YAML file is not modified,
     and each notebook reads it again. So repeat the change in later notebooks
     that depend on it (e.g. the analysis gate in 03 and 04), or move it to
     the YAML once you are happy with it.
9. **How to read the output.**
   - Percentages are relative to the analysis gate, after `ungated` events
     and the left-out populations are removed. Leaving a population out
     raises every other percentage.
   - With fewer than 3 replicates per condition, results are flagged `low_n`
     (descriptive only).
   - Benjamini–Hochberg adjustment is applied within each FlowJo group.
   - Notebooks 02–05 warn if the results in `results_dir` were made from
     another workspace (or an older version of it): rerun from notebook 01.

### Organising many analyses

Keep three things in three separate places, none inside another:

| | where | what is in it |
|---|---|---|
| **Code** | the facsverse folder (this repository) | installed once with `pip install -e .`; never holds data or analyses |
| **Raw data** | wherever they are now | `.wsp` + FCS files, untouched and never copied |
| **Analyses** | any folder you choose | one folder per analysis: its YAML, its own copy of the 5 notebooks, its results |

```
Z:\...\FlowData\2023-05_EAE\               raw data (as they are)
    EAE.wsp
    FCS\...
Z:\...\Analyses\2023-05_EAE\               analyses (anywhere you like)
    myeloid\
        myeloid.yaml                       paths.wsp / fcs_dir -> the raw data; results_dir: results
        01_wsp_to_anndata.ipynb ... 05_differential_abundance.ipynb
                                           first cell: config_path = "myeloid.yaml"
        results\                           h5ad files, tables, figures of this analysis
    BM_followup\                           a second analysis of the same experiment
```

* **Notebooks run from any folder.** facsverse is installed, so `import facsverse`
  works everywhere, and `config_path` is the only line of a notebook that says
  where its files are.
* **Customise freely.** Each analysis has its own copy of the notebooks and the
  YAML, so changes stay in that analysis. New analyses start from the clean
  notebooks in `notebooks/`.
* **The code is shared.** `git pull` or a change in `src/facsverse` applies to
  every analysis the next time it runs. Write the code version used into the
  analysis folder, e.g.
  `git -C <facsverse folder> rev-parse --short HEAD > facsverse_commit.txt`.

**A follow-up analysis from a subset.** To continue with part of an existing
import (e.g. only the bone marrow), without importing again, replace the import
in the follow-up's notebook 01 with:

```python
cfg = fv.load_config(config_path)
adata = fv.read_h5ad(r"Z:\...\Analyses\2023-05_EAE\myeloid\results\adata_all.h5ad")
adata = adata[adata.obs["wsp_group"].isin(["BM"])].copy()   # any obs column: Group, MouseID, ...
fv.write_h5ad(adata, cfg.h5ad_all)                           # this analysis's results/adata_all.h5ad
```

Then run notebooks 02 → 05 as usual. The follow-up YAML must point to the same
`.wsp` (notebooks 02–05 check it), and `analysis.groups` may only list groups
kept in the subset. Its `import` section is not used: the import settings are
those of the original analysis. To look at one group only, setting
`analysis.groups: [BM]` without writing a subset also works.

---

## 5. Configuration reference

All options, with defaults and meaning, are documented in
[ANALYSIS_SPEC.md §2](ANALYSIS_SPEC.md#2-configuration-configyaml) and
commented in [config/Configuration.yaml](config/Configuration.yaml).
The most important ones:

| option | what it controls |
|---|---|
| `paths.results_dir` | where objects, tables and figures go; `{experiment}` = the config's file name |
| `paths.sample_sheet` | optional CSV with per-sample metadata (adds to / overrides keywords) |
| `import.groups`, `import.exclude_groups` | which FlowJo groups are imported (`Compensation` is skipped by default) |
| `import.require_all_samples` | stop (default) or only warn when a sample has no FCS file |
| `import.transform` | `flowjo` (workspace scales, default) or `arcsinh` (+ `arcsinh_cofactor`) |
| `import.population_names` | optional renaming / merging of gates (empty by default; notebook 01 adds to it) |
| `import.keywords_as_category` | ID-like keywords kept as text (`"07"` stays `"07"`) |
| `import.keywords_include` / `keywords_exclude` | override the automatic keyword selection |
| `analysis.analysis_gate` | cells used for QC PCA, DR, clustering and frequencies |
| `analysis.exclude_populations` | `flowjo_population` labels left out from notebook 03 on |
| `analysis.groups` | groups included in the analysis notebooks |
| `analysis.sample_unit`, `analysis.compare_by` | replicate and condition keywords |
| `analysis.min_shared_markers` | minimum shared markers for cross-group analyses (10) |
| `analysis.annotation_key` | FlowJo gates or a clustering for notebook 05 |
| `analysis.test`, `analysis.p_column` | notebook 05: `mannwhitney`/`ttest`; `p_adj`/`p_value` in figures |
| `dr.*`, `clustering.*` | subsample sizes, UMAP/t-SNE/PHATE and clustering parameters |
| `figures.*` | formats, dpi, font, font size |

---

## 6. Outputs

Paths are relative to `paths.results_dir` (by default `results/<experiment>/`):

| path | content |
|---|---|
| `adata_all.h5ad` | all events, all gates (≈ 0.5 GB per million events × 23 channels) |
| `adata_dr.h5ad`, `adata_dr_slow.h5ad` | DR subsamples with PCA/UMAP and t-SNE/PHATE plus clusters |
| `adata_analysis.h5ad` | all cells of the analysis gate with FlowSOM clusters |
| `frequencies_<key>.csv` | one row per (replicate, population): `percent`, `count`, `n_files` (FCS files pooled) and the sample metadata |
| `stats_<key>.csv` | one row per (group, population, pair of conditions): means, `log2_fold_change`, n per condition, `p_value`, `p_adj`, `low_n` |
| `figures/0X_*/` | every figure as PDF (editable text) and PNG (300 dpi) |

Every object stores the populations left out so far in
`uns["population_filters"]` and the workspace's SHA-256 in `uns["provenance"]`.

Open any h5ad in Python with `anndata.read_h5ad(...)`. The objects work
directly with every `scanpy` function (`sc.pl.umap(fast, color="CD11b")`
etc.).

---

## 7. FAQ / troubleshooting

**"N WSP sample(s) have no FCS file"**: a file is matched by the FlowJo sample name, the file name saved in the workspace, or its `$FIL` keyword. Subfolders are searched. The same name in two folders is resolved by the folder names saved in the workspace, and a tie is an error. Set `import.require_all_samples: false` to continue without the missing samples.

**"… does not match the current workspace"** (notebooks 02–05): the `.h5ad` was made from another workspace, or from the same one before it was changed in FlowJo. Rerun from notebook 01. Use one `results_dir` per experiment (`../results/{experiment}`).

**My single-stain controls appear as samples.** Only with `import.groups` listing their group. With `groups: null` the `Compensation` group is skipped (`import.exclude_groups`).

**My two tissues have different gating trees.** That is fine. Every group gets its own tree. To analyse cells across groups, list one gate per group in `analysis.analysis_gate` (as in the example), or rename the gates to a common name with `import.population_names`.

**Counts differ from FlowJo.**
- Up to ~1% is normal: polygon-edge events, and FlowJo's own counts are saved at the last time the workspace was recalculated.
- Large differences usually mean the FCS file is not the one gated in FlowJo, or a gate type is not supported. Check `adata.uns["gate_counts"]`.

**Which transform should I use?**
- The default `flowjo` reproduces exactly what you saw in FlowJo, and the gates sit on the same scale.
- `arcsinh` is common in computational cytometry. Tune the cofactor per channel and check the ridge plots: negative populations should be centred near 0 and not split into two peaks.

**Memory.** Every event is kept (float32). For very large experiments set `import.max_events_per_sample` and/or `import.layers: [compensated]`.

**Can I keep using Scanpy plots?** Yes. Colours are stored in `adata.uns["<key>_colors"]`, so `sc.pl.*` uses the same palette.

**Can I choose the colours?** Yes, in three ways:
- for every figure from now on: `S.set_colors({"ConditionA": "#8a8985", "ConditionB": "#d03b3b"})`
  (any category: a condition, a group, a population, a sample);
- stored in an object, so they are saved with it and used by `sc.pl.*`:
  `S.set_obs_colors(adata, "Group", {...})`;
- for one figure: `colors={category: colour}` in any plot function that colours
  categories, `color=` for single-colour elements (bars, dots), and `cmap=` for
  continuous colour (densities, heatmaps, marker expression).

Categories you do not name keep their automatic colour.

---

## 8. Repository layout

```
├── ANALYSIS_SPEC.md          full specification (data model, steps, style)
├── README.md
├── environment.yml / pyproject.toml / requirements-lock.txt (exact tested versions)
├── config/                   Configuration.yaml (the example data set; template for your own)
├── src/facsverse/
│   ├── io.py                 workspace → AnnData (FCS matching, sample sheet, provenance check)
│   ├── check.py, cli.py      `facsverse check --config <yaml>`
│   ├── wsp_xml.py            .wsp XML reader (groups, keywords, FlowJo counts)
│   ├── metadata.py           keyword selection and typing
│   ├── gating.py             gate keys, leaf labels, gate selection
│   ├── scales.py             FlowJo-scale axis ticks
│   ├── qc.py                 QC metrics, sample-level PCA
│   ├── dr.py                 subsampling, PCA, UMAP, t-SNE, PHATE, Harmony
│   ├── clustering.py         KMeans, FlowSOM, Leiden, comparison with gates
│   ├── abundance.py          frequencies and statistics
│   └── plotting/             style + gating / qc / embedding / expression / abundance figures
├── notebooks/                01 → 05 (generated by tools/build_notebooks.py; copy them into each analysis folder)
├── tools/                    build_notebooks.py, download_data.py, package_data.py, lock_requirements.py, collect_figures.py
├── docs/guide/               user guide and developer reference (PDF + Markdown source)
├── tests/                    pytest (unit, integration, notebook smoke test; synthetic data built on the fly)
└── Data/, results/           not in git (Data/ = the example data, from tools/download_data.py)
```

---

## 9. Citing the tools

If you use facsverse, please cite the tools that do the work:
* **FlowKit**: White S. *et al.* FlowKit: a Python toolkit for integrated manual and automated cytometry analysis workflows. *Front. Immunol.* 2021.
* **AnnData / Scanpy**: Virshup I. *et al.* 2024 (*JOSS*); Wolf F.A. *et al.* *Genome Biology* 2018.
* **FlowSOM**: Van Gassen S. *et al.* *Cytometry A* 2015 (Python implementation: Couckuyt A. *et al.* *Bioinformatics* 2024).
* **UMAP**: McInnes L. *et al.* 2018 · **openTSNE**: Poličar P.G. *et al.* *J. Stat. Softw.* 2024 · **PHATE**: Moon K.R. *et al.* *Nat. Biotechnol.* 2019 · **Leiden**: Traag V.A. *et al.* *Sci. Rep.* 2019 · **Harmony**: Korsunsky I. *et al.* *Nat. Methods* 2019.

License: MIT.
