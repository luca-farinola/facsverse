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

The full specification is in [ANALYSIS_SPEC.md](ANALYSIS_SPEC.md). A
student-level explanation of every computational step is in
[docs/guide/FACS_computational_guide.pdf](docs/guide/FACS_computational_guide.pdf).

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

Check the installation:
```bash
pytest -m "not integration"              # unit tests on synthetic data, a few seconds
```

> **Windows**: if the console shows `UnicodeEncodeError`, set
> `PYTHONIOENCODING=utf-8` (FlowKit prints tree characters).

---

## 2. Quick start

1. Put your workspace and FCS files somewhere, e.g.
   ```
   Data/
   ├── FlowjoSession.wsp
   └── FCS_Files/
       ├── BM/     A1 Well_001_General mix.fcs ...
       └── Blood/  B1 Well_008_General mix.fcs ...
   ```
2. Copy and edit the example config: `config/example_bm_blood.yaml`.
3. Run everything:
   ```bash
   python tools/run_pipeline.py --config config/example_bm_blood.yaml
   ```
   or open `notebooks/01_wsp_to_anndata.ipynb` in JupyterLab and go through
   notebooks 01 → 05.

Figures land in `results/figures/<notebook>/` as PDF + PNG, and objects and
tables in `results/`.

---

## 3. Tutorial: step by step

The example data set has mouse **bone marrow (BM)** and **blood** from 4 mice
(2 × ConditionA, 2 × ConditionB). It was acquired on a Cytek Aurora with a
15-colour myeloid/lymphoid panel and gated in FlowJo 10.10. In FlowJo, each
sample got two keywords: `Group` (the condition) and `MouseID`.

Every step below is one notebook, and you can also do it by hand in Python as
shown.

### 3.1 Workspace → AnnData (`01_wsp_to_anndata.ipynb`)

```python
import facsverse as fv

cfg = fv.load_config("config/example_bm_blood.yaml")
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
* **Leaf labels.** `flowjo_population` is the deepest gate each event belongs to (e.g. `CD4+`, `PMNs`, or `ungated` for debris).
* **Counts checked.** FlowKit's count for every gate was compared with FlowJo's:

<p align="center"><img src="docs/figures/flowkit_vs_flowjo_counts.png" width="85%"></p>

In the example, every gate agrees within 1% except the small Blood `PMNs`
gate in two samples (378 vs 390 events). Events lying exactly on a polygon
edge cause differences like this. They are listed in a warning.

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
fig = pg.plot_gating_tree(adata, group="BM", sort_by="Group")
S.save_figure(fig, "gating_tree_BM", "results/figures")
```

**Gating hierarchy.** The tree comes from the `.wsp`. The heatmap shows the
% of parent for each sample, and the trees are drawn per FlowJo group because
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
<p align="center"><img src="docs/figures/phate_metadata.png" width="85%"></p>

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
freq = abundance.frequencies(cells, "flowjo_population", drop=("ungated",))
stats = abundance.compare_groups(freq, "Group", within="wsp_group")
```
<p align="center"><img src="docs/figures/composition_flowjo_population.png" width="85%"></p>
<p align="center"><img src="docs/figures/abundance_flowjo_population.png" width="85%"></p>

> The replicate is the **mouse**, not the cell. With 2 mice per condition,
> results are descriptive: the smallest possible Mann–Whitney p value with
> 2 vs 2 is 0.33. Every such result is flagged `low_n`.

---

## 4. Using your own data

1. **In FlowJo**:
   - Make groups for the sample sets you want to analyse (e.g. one per tissue).
   - Add keywords for your metadata (*Workspace → Keywords*): condition, animal ID, weight, day, …
   - Save the workspace.
2. Copy `config/example_bm_blood.yaml` to `config/my_experiment.yaml` and set:
   * `paths.wsp`, `paths.fcs_dir`;
   * `import.groups`: the FlowJo groups to import;
   * `analysis.analysis_gate`: the gate with the cells you want to analyse. If your groups use different names for it, give a list.
   * `analysis.sample_unit`: the keyword that identifies a biological replicate (e.g. `MouseID`);
   * `analysis.compare_by`: the keyword with the conditions (e.g. `Group`).
3. Optional: rename gates with `import.population_names`, e.g. to make the Blood and BM trees match:
   ```yaml
   population_names:
     "CD45, SSC-A subset": "CD45+"
   ```
   Gates you don't list keep their FlowJo names.
4. Run `python tools/run_pipeline.py --config config/my_experiment.yaml`.

---

## 5. Configuration reference

All options, with defaults and meaning, are documented in
[ANALYSIS_SPEC.md §2](ANALYSIS_SPEC.md#2-configuration-configyaml) and
commented in [config/example_bm_blood.yaml](config/example_bm_blood.yaml).
The most important ones:

| option | what it controls |
|---|---|
| `import.groups` | which FlowJo groups are imported |
| `import.transform` | `flowjo` (workspace scales, default) or `arcsinh` (+ `arcsinh_cofactor`) |
| `import.population_names` | optional renaming / merging of gates (empty by default) |
| `import.keywords_include` / `keywords_exclude` | override the automatic keyword selection |
| `analysis.analysis_gate` | cells used for QC PCA, DR, clustering and frequencies |
| `analysis.groups` | groups included in the analysis notebooks |
| `analysis.sample_unit`, `analysis.compare_by` | replicate and condition keywords |
| `analysis.min_shared_markers` | minimum shared markers for cross-group analyses (10) |
| `analysis.annotation_key` | FlowJo gates or a clustering for notebook 05 |
| `dr.*`, `clustering.*` | subsample sizes, UMAP/t-SNE/PHATE and clustering parameters |
| `figures.*` | formats, dpi, font, font size |

---

## 6. Outputs

| path | content |
|---|---|
| `results/adata_all.h5ad` | all events, all gates (≈ 0.5 GB per million events × 23 channels) |
| `results/adata_dr.h5ad`, `adata_dr_slow.h5ad` | DR subsamples with PCA/UMAP and t-SNE/PHATE plus clusters |
| `results/adata_analysis.h5ad` | all cells of the analysis gate with FlowSOM clusters |
| `results/frequencies_<key>.csv`, `stats_<key>.csv` | per-sample frequencies and condition tests |
| `results/figures/0X_*/` | every figure as PDF (editable text) and PNG (300 dpi) |
| `notebooks/executed/` | executed notebooks (when run via `tools/run_pipeline.py`) |

Open any h5ad in Python with `anndata.read_h5ad(...)`. The objects work
directly with every `scanpy` function (`sc.pl.umap(fast, color="CD11b")`
etc.).

---

## 7. FAQ / troubleshooting

**"N WSP sample(s) have no FCS file"**: the file names in `paths.fcs_dir` must match the names of the samples in FlowJo. Subfolders are searched, and duplicate names are refused.

**My two tissues have different gating trees.** That is fine. Every group gets its own tree. To analyse cells across groups, list one gate per group in `analysis.analysis_gate` (as in the example), or rename the gates to a common name with `import.population_names`.

**Counts differ from FlowJo.**
- Up to ~1% is normal: polygon-edge events, and FlowJo's own counts are saved at the last time the workspace was recalculated.
- Large differences usually mean the FCS file is not the one gated in FlowJo, or a gate type is not supported. Check `adata.uns["gate_counts"]`.

**Which transform should I use?**
- The default `flowjo` reproduces exactly what you saw in FlowJo, and the gates sit on the same scale.
- `arcsinh` is common in computational cytometry. Tune the cofactor per channel and check the ridge plots: negative populations should be centred near 0 and not split into two peaks.

**Memory.** Every event is kept (float32). For very large experiments set `import.max_events_per_sample` and/or `import.layers: [compensated]`.

**Can I keep using Scanpy plots?** Yes. Colours are stored in `adata.uns["<key>_colors"]`, so `sc.pl.*` uses the same palette.

---

## 8. Repository layout

```
├── ANALYSIS_SPEC.md          full specification (data model, steps, style)
├── README.md
├── environment.yml / pyproject.toml
├── config/                   YAML configs (example_bm_blood.yaml)
├── src/facsverse/
│   ├── io.py                 workspace → AnnData
│   ├── wsp_xml.py            .wsp XML reader (groups, keywords, FlowJo counts)
│   ├── metadata.py           keyword selection and typing
│   ├── gating.py             gate keys, leaf labels, gate selection
│   ├── scales.py             FlowJo-scale axis ticks
│   ├── qc.py                 QC metrics, sample-level PCA
│   ├── dr.py                 subsampling, PCA, UMAP, t-SNE, PHATE, Harmony
│   ├── clustering.py         KMeans, FlowSOM, Leiden, comparison with gates
│   ├── abundance.py          frequencies and statistics
│   └── plotting/             style + gating / qc / embedding / expression / abundance figures
├── notebooks/                01 → 05 (generated by tools/build_notebooks.py)
├── tools/                    build_notebooks.py, run_pipeline.py
├── docs/guide/               student guide (PDF + source)
├── tests/                    pytest (unit + integration)
└── Data/, results/           not in git
```

---

## 9. Citing the tools

If you use facsverse, please cite the tools that do the work:
* **FlowKit**: White S. *et al.* FlowKit: a Python toolkit for integrated manual and automated cytometry analysis workflows. *Front. Immunol.* 2021.
* **AnnData / Scanpy**: Virshup I. *et al.* 2024 (*JOSS*); Wolf F.A. *et al.* *Genome Biology* 2018.
* **FlowSOM**: Van Gassen S. *et al.* *Cytometry A* 2015 (Python implementation: Couckuyt A. *et al.* *Bioinformatics* 2024).
* **UMAP**: McInnes L. *et al.* 2018 · **openTSNE**: Poličar P.G. *et al.* *J. Stat. Softw.* 2024 · **PHATE**: Moon K.R. *et al.* *Nat. Biotechnol.* 2019 · **Leiden**: Traag V.A. *et al.* *Sci. Rep.* 2019 · **Harmony**: Korsunsky I. *et al.* *Nat. Methods* 2019.

License: MIT.
