"""Generate the numbered analysis notebooks in ``notebooks/``.

The notebooks are the user-facing tutorial; this script is their single
source so that all five share the same setup and style. Edit the cells
here, then run::

    python tools/build_notebooks.py

Each notebook has a ``parameters`` cell (papermill) with ``config_path``.
"""
from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"


def md(src: str):
    return nbf.v4.new_markdown_cell(src.strip("\n"))


def code(src: str, tags: list[str] | None = None):
    c = nbf.v4.new_code_cell(src.strip("\n"))
    if tags:
        c.metadata["tags"] = tags
    return c


PARAMS = code('config_path = "../config/Configuration.yaml"', tags=["parameters"])


def setup(fig_sub: str) -> nbf.NotebookNode:
    return code(f'''
%load_ext autoreload
%autoreload 2 --full
# ^ re-imports facsverse when its code changes, so no kernel restart is needed
#   (--full reloads whole modules, so newly added functions are picked up too)

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import facsverse as fv
from facsverse import qc, dr, clustering, abundance
from facsverse.plotting import style as S, gating as pg, qc as pq, embedding as pe, expression as px, abundance as pa

cfg = fv.load_config(config_path)
S.set_style(cfg.figures.font, cfg.figures.fontsize)
FIG = cfg.figures_dir / "{fig_sub}"

def save(fig, name):
    """Save a figure in every configured format (PDF with editable text + PNG)."""
    paths = S.save_figure(fig, name, FIG, cfg.figures.formats, cfg.figures.dpi)
    print("saved", ", ".join(p.name for p in paths))
''')


# ======================================================================
nb1 = [
    md("""
# 01 · From a FlowJo workspace to an AnnData object

**Goal**: read the FlowJo workspace (`.wsp`) together with its FCS files and
build a single `AnnData` object in which

* every **row** (`obs`) is one acquired event (cell),
* every **column** (`var`) is one channel / marker,
* `X` holds the compensated, **FlowJo-transformed** intensities,
* every **gate** of the workspace is a boolean column in `obsm['gates']`,
* every **keyword** of the workspace (e.g. `Group`, `MouseID`) is an `obs` column with its original name.

The gating is re-computed with [FlowKit](https://github.com/whitews/FlowKit),
which re-implements FlowJo's gating engine. We check that FlowKit and FlowJo
agree on the number of events in every gate before trusting the result.

All settings come from the YAML config (`config_path` below).
"""),
    PARAMS,
    setup("01_import"),
    md("""
## 1. What is inside the workspace?

`parse_wsp` reads the XML of the workspace directly: the groups, the samples
in each group, the keywords and FlowJo's own event counts.
"""),
    code('''
from facsverse.wsp_xml import parse_wsp

info = parse_wsp(cfg.paths.wsp)
print("FlowJo version:", info["flowjo_version"])
for g, samples in info["groups"].items():
    print(f"{g:>12}: {len(samples)} samples")
'''),
    code('''
# keywords per sample (FCS keywords + the ones added in FlowJo)
from facsverse.metadata import select_keywords
pd.DataFrame({s: {k: v for k, (v, _) in select_keywords(d["keywords"]).items()}
              for s, d in info["samples"].items()}).T
'''),
    md("""
### Rename gates (optional)

The table lists every gate of the workspace and the groups that use it. To
rename gates, fill `population_names` below: keys are WSP gate names, or full
paths `A/B/C` from the table (a path wins over a name); values are the names
you want. Gates not listed keep their WSP name. Renaming two gates to the same
name merges them, which is how you align gate trees that differ between
groups (e.g. `"CD45, SSC-A subset"` in one group and `"CD45+"` in the other).
"""),
    code('''
gates = {}
for g, samples in info["groups"].items():
    if g == "All Samples":  # FlowJo's built-in group
        continue
    for s in samples:
        for path in info["samples"][s]["counts"]:
            gates.setdefault("/".join(path[1:]), set()).add(g)
pd.DataFrame({"groups": {p: ", ".join(sorted(v)) for p, v in gates.items()}}).rename_axis("gate path")
'''),
    code('''
population_names = {
    # "CD45, SSC-A subset": "CD45+",
    # "Lymphocytes/Single Cells/CD45+/NK1.1-/CD11b+/CD115-": "Granulocytes",
}
'''),
    md("""
## 2. Convert

This step: finds every FCS file under `paths.fcs_dir` **by file name** (the
absolute paths stored in the `.wsp` are ignored, so the project can move between
computers), applies the workspace compensation and transforms, evaluates every
gate and assembles the AnnData. It takes ~1 min for 3 million events.
"""),
    code('''
adata = fv.wsp_to_anndata_from_config(cfg, population_names=population_names)
adata
'''),
    md("""
### The channels (`var`)

`use_for_dr` marks the fluorescent channels that carry a marker name; they are
the default input for dimensionality reduction and clustering.
"""),
    code("adata.var"),
    md("""
### The events (`obs`)

* `wsp_group`: the FlowJo group the sample belongs to.
* the workspace keywords, with their original names (`adata.uns['keyword_columns']`).
* `flowjo_population`: the **deepest gate** each event falls into (its "leaf"
  population). Events inside two overlapping gates get the label set by
  `import.pool_overlaps`; `flowjo_population_detailed` keeps the exact
  combination (e.g. `CD4+ & CD8+`).
"""),
    code('''
print("keyword columns:", list(adata.uns["keyword_columns"]))
adata.obs.head()
'''),
    code('''
adata.obs.groupby("wsp_group", observed=True)["flowjo_population"].value_counts().unstack(0).fillna(0).astype(int)
'''),
    md("""
### The gates (`obsm['gates']`)

One boolean column per gate, named by its path. Use `fv.gate_mask(adata, "CD4+")`
or `fv.subset_to_gate(adata, "CD4+")` to select cells by gate name.
"""),
    code('''
adata.obsm["gates"].sum().rename("events").to_frame()
'''),
    md("""
## 3. Does FlowKit reproduce FlowJo?

For each gate and sample we compare FlowKit's count with the count FlowJo saved
in the workspace. Small differences (< 1 %) are expected: the two programs
treat events lying exactly on a polygon edge slightly differently. Larger
differences usually affect small gates (few hundred events) and should be
inspected.
"""),
    code('''
conc = qc.concordance_table(adata)
print(f"{(~conc['concordant']).sum()} of {len(conc)} gate counts differ by > {cfg.import_.concordance_tolerance:.0%}")
conc.sort_values("rel_diff", ascending=False).head(10)
'''),
    code('''
fig = pg.plot_concordance(adata, tolerance=cfg.import_.concordance_tolerance)
save(fig, "flowkit_vs_flowjo_counts")
'''),
    md("## 4. Save"),
    code('''
path = fv.write_h5ad(adata, cfg.h5ad_all)
print(f"written {path}  ({path.stat().st_size / 1e9:.2f} GB)")
'''),
    md("""
**Next** → `02_quality_control.ipynb`
"""),
]

# ======================================================================
nb2 = [
    md("""
# 02 · Quality control

Before looking at biology we check the **data**:

1. how many events each sample has and how many survive the main gates;
2. the gating hierarchy of each FlowJo group, with the mean % of parent of each gate;
3. the gating strategy itself, drawn on the data (supplementary-figure style);
4. acquisition stability over time (clogs, bubbles, drifts);
5. marker distributions per sample (staining / instrument batch effects);
6. a **sample-level PCA**: each dot is one biological unit (here a mouse),
   to see whether samples group by biology or by batch.
"""),
    PARAMS,
    setup("02_qc"),
    code('''
adata = fv.read_h5ad(cfg.h5ad_all)
problems = fv.config.validate_against_adata(cfg, adata)
assert not problems, problems
groups = cfg.analysis.groups or list(adata.obs["wsp_group"].cat.categories)
adata = fv.subset_to_groups(adata, groups)   # every plot below shows only these groups
markers = qc.dr_markers(adata, cfg.analysis.dr_markers, cfg.analysis.exclude_markers)
print("groups:", groups, f"({adata.obs['sample_id'].nunique()} samples)")
print("markers:", markers)
'''),
    md("## 1. Events per sample and yield of the key gates"),
    code('''
key_gates = ["Single Cells"] + ([cfg.analysis.analysis_gate] if isinstance(cfg.analysis.analysis_gate, str)
                                else list(cfg.analysis.analysis_gate))
fig = pq.plot_event_counts(adata, gates=key_gates, sort_by=cfg.analysis.compare_by)
save(fig, "events_and_yields")
'''),
    md("""
## 2. Gating hierarchy (one tree per FlowJo group)

The tree is the gating strategy read from the `.wsp`. Each gate is labelled
with its mean **% of parent** across samples, and node size reflects the mean
number of events in the gate.
"""),
    code('''
for g in groups:
    fig = pg.plot_gating_tree(adata, group=g)
    save(fig, f"gating_tree_{g}")
'''),
    md("""
## 3. Gating strategy drawn on the data

For one sample per group: each panel shows the parent population as a density
plot with the child gates of the workspace drawn on top and their % of parent.
Set `example_samples` to choose other samples.
"""),
    code('''
example_samples = {g: adata.obs.loc[adata.obs["wsp_group"] == g, "sample_id"].cat.remove_unused_categories().cat.categories[0]
                   for g in groups}
for g, s in example_samples.items():
    fig = pg.plot_gating_strategy(adata, s)
    save(fig, f"gating_strategy_{g}_{s.split(' ')[0]}")
'''),
    md("""
## 4. Acquisition stability

Median of every marker in 40 consecutive time bins of each sample (centred on
the sample's median). Flat lines = stable acquisition. Bins deviating by more
than 4 MADs are marked in red. A systematic drift at the start of acquisition
(as in this example data set) is common on the Aurora while the fluidics
stabilise; if it is strong, consider excluding the first part of the run with
a Time gate in FlowJo.
"""),
    code('''
for g in groups:
    samples = list(adata.obs.loc[adata.obs["wsp_group"] == g, "sample_id"].unique())
    fig = pq.plot_time_stability(adata, markers[:11], samples=samples)
    save(fig, f"time_stability_{g}")
'''),
    md("""
## 5. Marker distributions per sample (ridge plots)

Inside the analysis gate. Peaks of the same marker should line up between
samples of the same tissue; shifted negative peaks indicate staining or
instrument variation.
"""),
    code('''
fig = pq.plot_ridges(adata, markers, gate=cfg.analysis.analysis_gate, color_by="wsp_group", n_max=10000)
save(fig, "marker_ridges")
'''),
    code('''
cond = cfg.analysis.compare_by
if cond:
    # one ridge per mouse, sorted and coloured by condition inside each tissue
    fig = pq.plot_ridges(adata, markers, gate=cfg.analysis.analysis_gate, sort_by=cond, color_by=cond, n_max=10000)
    save(fig, f"marker_ridges_by_{cond}")
    # one ridge per tissue x condition, pooling its mice (equal cells per mouse)
    fig = pq.plot_ridges(adata, markers, gate=cfg.analysis.analysis_gate, by=["wsp_group", cond],
                         color_by=cond, n_max=20000, ncols=4)
    save(fig, f"marker_ridges_pooled_{cond}")
'''),
    md("""
## 6. Sample-level (mouse-level) PCA

Each sample is summarised by the **median expression of every marker** inside
the analysis gate (`analysis.sample_pca_features: median`) or by its
**population frequencies** (`frequency`). These features are z-scored and
reduced with PCA, so each dot in the plot is one mouse.

* run **per FlowJo group** (tissues can never be compared marker-by-marker
  without the tissue effect dominating);
* then on **all groups together**, only if they share at least
  `analysis.min_shared_markers` markers – here you expect the samples to
  separate by tissue first.
"""),
    code('''
spca = {}
for g in groups:
    res = qc.sample_pca(adata, [g], gate=cfg.analysis.analysis_gate, markers=markers,
                        features=cfg.analysis.sample_pca_features, sample_unit=cfg.analysis.sample_unit)
    if res is None:
        continue
    spca[g] = res
    fig = pq.plot_sample_pca(res, color_by=cfg.analysis.compare_by, title=f"Sample-level PCA · {g}")
    save(fig, f"sample_pca_{g}")
    fig = pq.plot_sample_clustermap(res, color_by=cfg.analysis.compare_by)
    save(fig, f"sample_clustermap_{g}")
'''),
    code('''
if len(groups) > 1:
    res = qc.sample_pca(adata, groups, gate=cfg.analysis.analysis_gate, markers=markers,
                        features=cfg.analysis.sample_pca_features, sample_unit=cfg.analysis.sample_unit,
                        min_shared_markers=cfg.analysis.min_shared_markers)
    if res is not None:
        spca["all"] = res
        fig = pq.plot_sample_pca(res, color_by="wsp_group", title="Sample-level PCA · all groups")
        save(fig, "sample_pca_all_groups")
        print(f"{len(res['features'])} shared markers used:", res["features"])
'''),
    code('''
# the scores table, e.g. to export
pd.concat({k: v["scores"] for k, v in spca.items()}, names=["analysis"]).round(3)
'''),
    md("**Next** → `03_dimensionality_reduction.ipynb`"),
]

# ======================================================================
nb3 = [
    md("""
# 03 · Dimensionality reduction: PCA, UMAP, t-SNE, PHATE

We keep the cells of the **analysis gate** (`analysis.analysis_gate`, here CD45⁺
leukocytes) of the selected groups and embed them using the DR markers.

* **Subsampling**: an equal number of cells per sample (`dr.n_cells_per_sample`)
  so that no sample dominates; t-SNE and PHATE use a smaller subset
  (`dr.n_cells_per_sample_slow`) of the same cells.
* **Scaling**: markers are z-scored (`dr.scale`) so every marker contributes equally.
* **PCA** first (linear, interpretable), then a kNN graph → **UMAP**; **t-SNE**
  (openTSNE) and **PHATE** are computed on the PCA as well.
"""),
    PARAMS,
    setup("03_dr"),
    code('''
adata = fv.read_h5ad(cfg.h5ad_all)
groups = cfg.analysis.groups or list(adata.obs["wsp_group"].cat.categories)
adata = adata[adata.obs["wsp_group"].isin(groups)]
cells = fv.subset_to_gate(adata, cfg.analysis.analysis_gate)
del adata
markers = qc.dr_markers(cells, cfg.analysis.dr_markers, cfg.analysis.exclude_markers)
if len(groups) > 1:
    markers = qc.shared_markers(cells, groups, markers)
print(f"{cells.n_obs:,} cells in the analysis gate; {len(markers)} markers: {markers}")
'''),
    code('''
fast, slow = dr.run_all(cells, markers, cfg.dr)
print(fast)
print(slow)
'''),
    code('''
# flowjo_population labels to remove from the plots and the saved results (look at the
# plots below, then fill in and rerun from here), e.g. ["CD11b+", "CD3+"]; [] = keep all
remove = []
fast = fast[~fast.obs["flowjo_population"].isin(remove)].copy()
slow = slow[~slow.obs["flowjo_population"].isin(remove)].copy()
print(f"{fast.n_obs:,} cells (fast), {slow.n_obs:,} cells (slow)")
'''),
    md("""
## PCA

How much variance each component explains, and which markers drive the first
components (loadings: positive = high on the PC, negative = low).
"""),
    code('''
fig, axes = S.figure("double", 70, 1, 3, gridspec_kw={"width_ratios": [1.2, 0.7, 1.3]})
pe.plot_pca_variance(fast, axes[0])
pe.plot_pca_loadings(fast, (1, 2, 3), axes[1])
pe.plot_embedding(fast, "X_pca", "flowjo_population", ax=axes[2], legend="right", on_data=False)
save(fig, "pca_overview")
'''),
    md("## UMAP"),
    code('''
colors = ["wsp_group", cfg.analysis.compare_by, "sample_id", "flowjo_population"]
fig = pe.plot_embedding_grid(fast, "umap", [c for c in colors if c], ncols=2)
save(fig, "umap_metadata")
'''),
    code('''
# one large UMAP coloured by the FlowJo population
# (on_data=False: legend only, no labels on the plot; panel_mm sets the size)
ax = pe.plot_embedding(fast, "umap", "flowjo_population", panel_mm=80)
save(ax.figure, "umap_flowjo_population")
'''),
    code('''
fig = pe.plot_markers(fast, "umap", markers)
save(fig, "umap_markers")
'''),
    md("""
Density per condition: all cells in grey, the condition's cells as a density
plot. Differences in abundance between conditions show up as differences in
density, without the overplotting of a coloured scatter.
"""),
    code('''
for g in groups:
    sub = fast[fast.obs["wsp_group"] == g]
    if cfg.analysis.compare_by:
        fig = pe.plot_density_by(sub, "umap", cfg.analysis.compare_by)
        save(fig, f"umap_density_{cfg.analysis.compare_by}_{g}")
'''),
    md("## t-SNE and PHATE"),
    code('''
for basis in ("tsne", "phate"):
    if f"X_{basis}" not in slow.obsm:
        print(f"{basis} not computed (package missing?)")
        continue
    fig = pe.plot_embedding_grid(slow, basis, [c for c in colors if c], ncols=2)
    save(fig, f"{basis}_metadata")
    fig = pe.plot_markers(slow, basis, markers)
    save(fig, f"{basis}_markers")
'''),
    md("## Save"),
    code('''
fv.write_h5ad(fast, cfg.results_dir / "adata_dr.h5ad")
fv.write_h5ad(slow, cfg.results_dir / "adata_dr_slow.h5ad")
'''),
    md("**Next** → `04_clustering.ipynb`"),
]

# ======================================================================
nb4 = [
    md("""
# 04 · Clustering and annotation

Three unsupervised methods, each stored in its own `obs` column (the FlowJo
annotation `flowjo_population` is never overwritten):

| method | idea | runs on |
|---|---|---|
| **KMeans** | `k` centroids, each cell to the nearest | DR subsample (PCA space) |
| **FlowSOM** | self-organising map (10×10 nodes) + consensus metaclustering | **all** cells of the analysis gate |
| **Leiden** | communities in the kNN graph | DR subsample |

Each clustering is compared with the manual gates (ARI / NMI, confusion
table) and characterised with a marker heatmap and a dot plot.
At the end **you decide** which annotation to use downstream by setting
`analysis.annotation_key` in the config (`flowjo_population`, `flowsom`,
`kmeans` or `leiden`).
"""),
    PARAMS,
    setup("04_clustering"),
    code('''
fast = fv.read_h5ad(cfg.results_dir / "adata_dr.h5ad")
slow = fv.read_h5ad(cfg.results_dir / "adata_dr_slow.h5ad")
markers = list(fast.uns["dr_markers"])

adata = fv.read_h5ad(cfg.h5ad_all)
groups = cfg.analysis.groups or list(adata.obs["wsp_group"].cat.categories)
cells = fv.subset_to_gate(adata[adata.obs["wsp_group"].isin(groups)], cfg.analysis.analysis_gate)
del adata
cells = cells[cells.obs["flowjo_population"].isin(fast.obs["flowjo_population"].unique())].copy()  # same populations as notebook 03
print(f"{cells.n_obs:,} cells; {fast.n_obs:,} in the DR subsample")
'''),
    md("""
## KMeans: choosing k

Inertia always decreases with k; look for the "elbow". The silhouette score
(higher = better separated clusters) helps too. Flow data rarely has a clear
optimum – choose a k slightly larger than the number of populations you
expect and merge clusters after annotation.
"""),
    code('''
scan = clustering.kmeans_scan(fast, cfg.clustering.kmeans_k_range, seed=cfg.clustering.seed)
fig = px.plot_kmeans_scan(scan, cfg.clustering.kmeans_k)
save(fig, "kmeans_k_scan")
scan
'''),
    code('''
clustering.run_kmeans(fast, cfg.clustering.kmeans_k, seed=cfg.clustering.seed)
clustering.run_leiden(fast, cfg.clustering.leiden_resolution, seed=cfg.clustering.seed)
'''),
    md("""
## FlowSOM on all cells

FlowSOM is fast enough to use every cell of the analysis gate. The SOM is
trained on up to `clustering.flowsom_max_cells` cells and every cell is mapped
onto it. FlowSOM uses the **transformed** (not z-scored) intensities, as in
the original R implementation.
"""),
    code('''
clustering.run_flowsom(cells, markers, xdim=cfg.clustering.flowsom_xdim, ydim=cfg.clustering.flowsom_ydim,
                       n_clusters=cfg.clustering.flowsom_n_metaclusters, seed=cfg.clustering.seed,
                       max_cells=cfg.clustering.flowsom_max_cells)
for target in (fast, slow):
    clustering.transfer_labels(cells, target, "flowsom")
cells.obs["flowsom"].value_counts().sort_index()
'''),
    md("## Clusters on the embeddings"),
    code('''
fig = pe.plot_embedding_grid(fast, "umap", ["flowjo_population", "flowsom", "kmeans", "leiden"], ncols=2)
save(fig, "umap_clusters")
'''),
    md("""
## Agreement with the manual (FlowJo) gates

ARI (adjusted Rand index) and NMI (normalised mutual information) are 0 for a
random partition and 1 for identical partitions. Values of 0.5–0.7 are typical:
clusters split or merge gates. The confusion table shows **which** gates each
cluster corresponds to (rows sum to 100 %).
"""),
    code('''
rows = []
for key in ("flowsom", "kmeans", "leiden"):
    scores, table = clustering.compare_to_gates(fast, key)
    rows.append({"method": key, **scores})
    fig = px.plot_confusion(table, key, scores)
    save(fig, f"confusion_{key}_vs_flowjo")
pd.DataFrame(rows).round(3)
'''),
    md("## Characterising clusters"),
    code('''
for key in ("flowsom", "flowjo_population"):
    fig = px.plot_cluster_heatmap(fast, key, markers)
    save(fig, f"heatmap_{key}")
fig = px.plot_dotplot(fast, "flowsom", markers)
save(fig, "dotplot_flowsom")
'''),
    md("""
### Naming clusters (optional)

Once you know what each cluster is, give it a name, for example:

```python
names = {"1": "B cells", "2": "NK cells", ...}
for ad_ in (cells, fast, slow):
    ad_.obs["flowsom_named"] = ad_.obs["flowsom"].map(names).astype("category")
```
and set `analysis.annotation_key: flowsom_named`.
"""),
    md("## Save"),
    code('''
fv.write_h5ad(cells, cfg.results_dir / "adata_analysis.h5ad")
fv.write_h5ad(fast, cfg.results_dir / "adata_dr.h5ad")
fv.write_h5ad(slow, cfg.results_dir / "adata_dr_slow.h5ad")
print("annotation used downstream:", cfg.analysis.annotation_key)
'''),
    md("**Next** → `05_differential_abundance.ipynb`"),
]

# ======================================================================
nb5 = [
    md("""
# 05 · Population frequencies and condition comparison

Frequencies are computed **per sample** (one mouse, one tissue) – the
biological replicate – for the annotation chosen in
`analysis.annotation_key`. Cells are never treated as replicates.

> ⚠️ With 2 mice per condition no test can reach significance (the smallest
> possible Mann–Whitney p value with 2 vs 2 is 0.33). The tables and plots here
> are **descriptive**; use them to plan the number of animals of the real
> experiment.
"""),
    PARAMS,
    setup("05_abundance"),
    code('''
key = cfg.analysis.annotation_key
cells = fv.read_h5ad(cfg.results_dir / "adata_analysis.h5ad")
if key not in cells.obs:  # kmeans / leiden live on the DR subsample (equal cells per sample)
    cells = fv.read_h5ad(cfg.results_dir / "adata_dr.h5ad")
    print(f"'{key}' only exists on the DR subsample: frequencies are estimated from it.")
print(f"annotation: {key}; {cells.n_obs:,} cells")
'''),
    code('''
freq = abundance.frequencies(cells, key, drop=("ungated",))
freq.to_csv(cfg.results_dir / f"frequencies_{key}.csv", index=False)
freq.pivot_table(index="population", columns="sample_id", values="percent", observed=True).round(2)
'''),
    code('''
colors = S.colors_for(cells, key)
cond = cfg.analysis.compare_by
# one bar per sample, grouped by condition (labels = sample_unit, e.g. MouseID)
fig = pa.plot_stacked_bars(freq, colors=colors, label=cfg.analysis.sample_unit, group_by=cond, min_pct=0.5)
save(fig, f"composition_{key}")
# one bar per condition: mean composition of its samples
if cond:
    fig = pa.plot_stacked_bars(freq, colors=colors, group_by=cond, mean=True, min_pct=0.5)
    save(fig, f"composition_{key}_mean_by_{cond}")
'''),
    code('''
# "mannwhitney": no distribution assumption, but with 2 vs 2 the smallest possible p is 0.33
# "ttest": Welch's t-test on logit-transformed frequencies; works with n = 2 but assumes normality
TEST = "ttest"
stats = abundance.compare_groups(freq, cfg.analysis.compare_by, within="wsp_group", test=TEST)
# for more than 2 conditions, choose the comparisons: pairs=[("A", "B"), ("A", "C")]
stats.to_csv(cfg.results_dir / f"stats_{key}.csv", index=False)
stats.sort_values("p_value").head(15)
'''),
    code('''
top = list(freq.groupby("population", observed=True)["percent"].mean().sort_values(ascending=False).index[:10])
# bar = mean, error bar = SD, dots = samples; brackets = comparisons in `stats`
#   p_col:    "p_value" (raw) or "p_adj" (Benjamini-Hochberg within each tissue)
#   annotate: "p" (the number), "stars" (ns/*/**/...) or "both"
fig = pa.plot_abundance_bars(freq, cfg.analysis.compare_by, populations=top, stats=stats, error="sd",
                             p_col="p_value", annotate="p", label_points=cfg.analysis.sample_unit)
save(fig, f"abundance_{key}")
# the previous box/dot version is still available:
# fig = pa.plot_abundance_boxes(freq, cfg.analysis.compare_by, populations=top, stats=stats,
#                               label_points=cfg.analysis.sample_unit)
'''),
    md("""
## One population across mice

Pick any population, a FlowJo gate or a cluster from notebook 04, and compare
its marker profile between mice. Each row is one sample (mouse x tissue), each
column the median of a marker over that mouse's cells in the population,
z-scored across mice: the heatmap shows how mice **differ**, not which
markers are bright. The dendrogram groups mice with similar profiles; the
title says whether its first split follows `analysis.compare_by` (ARI = 1:
perfect split) and how often a split that good happens by chance
(permutation p; with 2 vs 2 mice a perfect split already has p = 0.33).
"""),
    code('''
# any annotation: "flowjo_population", "flowsom", "kmeans", "leiden" (or a named one from 04)
pop_key = key
src = cells if pop_key in cells.obs else fv.read_h5ad(cfg.results_dir / "adata_dr.h5ad")
src.obs[pop_key].value_counts().rename("cells").to_frame().T
'''),
    code('''
population = src.obs[pop_key].value_counts().index[0]   # e.g. "Ly6C+" or "8"; a list pools several
markers = qc.dr_markers(src, cfg.analysis.dr_markers, cfg.analysis.exclude_markers)
prof = qc.population_profile(src, population, key=pop_key, markers=markers, min_cells=20,
                             sample_unit=cfg.analysis.sample_unit, compare_by=cfg.analysis.compare_by)
# cluster_markers=True also orders the markers; show_values=True prints the medians in the cells
fig = px.plot_population_heatmap(prof, cluster_markers=False)
tag = "".join(c if c.isalnum() or c in "+-" else "_" for c in "_".join(map(str, prof["population"])))
save(fig, f"population_heatmap_{pop_key}_{tag}")
prof["matrix"].set_index(prof["labels"]).round(0)   # the medians behind the heatmap
'''),
    md("""
## Where to go from here

* Change `analysis.annotation_key` and re-run this notebook to compare gate-
  and cluster-based frequencies.
* For more samples, consider a binomial/beta-binomial GLM per population
  (e.g. with `statsmodels`) with the condition as covariate and the tissue or
  batch as additional terms.
"""),
]


def write(name: str, cells: list) -> None:
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.metadata["language_info"] = {"name": "python"}
    path = NB_DIR / name
    nbf.write(nb, path)
    print("wrote", path.relative_to(ROOT))


if __name__ == "__main__":
    NB_DIR.mkdir(exist_ok=True)
    write("01_wsp_to_anndata.ipynb", nb1)
    write("02_quality_control.ipynb", nb2)
    write("03_dimensionality_reduction.ipynb", nb3)
    write("04_clustering.ipynb", nb4)
    write("05_differential_abundance.ipynb", nb5)
