"""Generate the numbered analysis notebooks in ``notebooks/``.

The notebooks are the user-facing tutorial; this script is their single
source so that all five share the same setup and style. Edit the cells
here, then run::

    python tools/build_notebooks.py

The notebooks are written **without outputs**: they are examples for
other users, and ``tests/test_notebooks_in_sync.py`` fails when the
committed ``.ipynb`` files differ from what this script writes. Run your own
analysis in a copy, or commit only the regenerated (output-free) files.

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


PARAMS = code('''
# Your experiment's YAML config, relative to this notebook. The default is the example
# data set from Zenodo: download it once with `python tools/download_data.py`.
config_path = "../config/Configuration.yaml"
''', tags=["parameters"])


def terminal_switch(obj: str, note: str) -> list:
    """The optional "terminal gates only" step offered in several notebooks (off by default)."""
    return [
        md(f"""
### Optional: keep only the final populations of the gating tree

Set `TERMINAL_ONLY = True` and rerun from here to drop the events that do not
reach a terminal gate: `ungated` events and events that stop at a gate with
child gates (e.g. `CD3+` cells that are neither `CD4+` nor `CD8+`). {note}
"""),
        code(f'''
TERMINAL_ONLY = False
if TERMINAL_ONLY:
    n_before = {obj}.n_obs
    {obj} = fv.filter_populations({obj}, terminal_only=True)
    print(f"{{n_before - {obj}.n_obs:,}} events dropped; {{{obj}.n_obs:,}} left")
'''),
    ]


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
from facsverse import qc, dr, clustering, abundance, gating as G
from facsverse.plotting import style as S, gating as pg, qc as pq, embedding as pe, expression as px, abundance as pa

cfg = fv.load_config(config_path)
# Settings can be changed here for this notebook only (the YAML is not modified), e.g.
#   cfg.analysis.exclude_markers = ["CD45", "CD11b"]
# Later notebooks read the YAML again: repeat the change there if they depend on it.
S.set_style(cfg.figures.font, cfg.figures.fontsize)
# Colours of categories in every figure (conditions, groups, populations, ...), e.g.
#   S.set_colors({{"ConditionA": "#8a8985", "ConditionB": "#d03b3b"}})
# One figure only: colors={{...}} (categories), color=... or cmap=... in the plot call.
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
## 0. Check the config

The same check as `facsverse check --config <yaml>` on the command line: it
reads only the workspace and the file names, so problems show up before the
long import.
"""),
    code('''
from facsverse.check import check_config

report = check_config(cfg)
print(report)
assert report.ok, "fix the problems listed above (in the YAML or the workspace) first"
'''),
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

Renames in `import.population_names` of the YAML are applied as well: the
dictionary below is added to them and wins on the same key.
"""),
    code('''
gates = {}
for g, samples in info["groups"].items():
    if g == "All Samples" or g in cfg.import_.exclude_groups:  # FlowJo's built-in group, compensation controls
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
# "differs": beyond import.concordance_tolerance; "no FlowJo count": not saved in the workspace, so not checked
print(conc["status"].value_counts().to_string())
conc.sort_values("rel_diff", ascending=False).head(10)
'''),
    code('''
fig = pg.plot_concordance(adata, tolerance=cfg.import_.concordance_tolerance)
save(fig, "flowkit_vs_flowjo_counts")
'''),
    *terminal_switch("adata", "Here it shrinks `adata_all.h5ad`, but notebook 02 then draws the gating "
                     "strategy with the kept events only. Gate counts and yields stay those of all events."),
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
fv.check_provenance(adata, cfg, "adata_all.h5ad")    # warns if it was made from another workspace
problems = fv.validate_against_adata(cfg, adata)
assert not problems, "\\n".join(problems)
groups = cfg.analysis.groups or list(adata.obs["wsp_group"].cat.categories)
adata = fv.subset_to_groups(adata, groups)   # every plot below shows only these groups
markers = qc.dr_markers(adata, cfg.analysis.dr_markers, cfg.analysis.exclude_markers)
print("groups:", groups, f"({adata.obs['sample_id'].nunique()} samples)")
print("markers:", markers)
'''),
    md("""
## 1. Events per sample and yield of the key gates

The key gates are the gates on the way from the top of the tree to the
analysis gate (`analysis.analysis_gate`); add any other gate name to `key_gates`.
"""),
    code('''
analysis_keys = fv.resolve_gates(adata, cfg.analysis.analysis_gate)
key_gates = list(dict.fromkeys(G.key_name(k) for a in analysis_keys for k in G.lineage(a)))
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
    *terminal_switch("adata", "Here it applies to the plots below (time stability, ridges and "
                     "sample-level PCA) only; nothing is saved."),
    md("""
## 4. Acquisition stability

Median of every marker in 40 consecutive time bins of each sample (centred on
the sample's median). Flat lines = stable acquisition. Bins deviating by more
than 4 MADs are marked in red. A systematic drift at the start of acquisition
is common (e.g. on the Aurora while the fluidics stabilise); if it is strong,
consider excluding the first part of the run with a Time gate in FlowJo.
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

We keep the cells of the **analysis gate** (`analysis.analysis_gate`, e.g. CD45⁺
leukocytes) of the selected groups and embed them using the DR markers.

* **Populations left out**: the `flowjo_population` labels in
  `analysis.exclude_populations` and, optionally, every event that does not
  reach a terminal gate. Notebook 04 applies the same choice automatically.
* **Subsampling**: an equal number of cells per sample (`dr.n_cells_per_sample`)
  so that no sample dominates; t-SNE and PHATE use a smaller subset
  (`dr.n_cells_per_sample_slow`) of the same cells.
* **Scaling**: markers are z-scored (`dr.scale`) so every marker contributes equally.
* **PCA** first (linear, interpretable), then a kNN graph → **UMAP**; **t-SNE**
  (openTSNE) and **PHATE** are computed on the PCA as well.
* **Per group**: each FlowJo group (e.g. Blood, BM) also gets a UMAP of its own,
  computed on that group's cells only; the density plots use these.
"""),
    PARAMS,
    setup("03_dr"),
    code('''
adata = fv.read_h5ad(cfg.h5ad_all)
fv.check_provenance(adata, cfg, "adata_all.h5ad")
groups = cfg.analysis.groups or list(adata.obs["wsp_group"].cat.categories)
adata = adata[adata.obs["wsp_group"].isin(groups)]
cells = fv.subset_to_gate(adata, cfg.analysis.analysis_gate)
del adata
cells.obs["flowjo_population"].value_counts().rename("cells").to_frame().T   # the labels you can leave out
'''),
    md("""
### Populations to leave out

`analysis.exclude_populations` lists `flowjo_population` labels (leaf
populations, see the table above) to remove, e.g. `["CD3+"]`. Look at the
plots below, then fill it in (in the YAML, or here for a quick look) and rerun
from this cell. `TERMINAL_ONLY = True` also drops every event that stops at a
gate with child gates (e.g. `CD3+` cells that are neither `CD4+` nor `CD8+`).
The choice is stored with the results, and notebook 04 applies the same one.
"""),
    code('''
exclude = cfg.analysis.exclude_populations   # e.g. ["CD3+"]; [] = keep every population
TERMINAL_ONLY = False
cells = fv.filter_populations(cells, exclude, terminal_only=TERMINAL_ONLY)
markers = qc.dr_markers(cells, cfg.analysis.dr_markers, cfg.analysis.exclude_markers)
if len(groups) > 1:
    markers = qc.shared_markers(cells, groups, markers)
print(f"{cells.n_obs:,} cells; {len(markers)} markers: {markers}")
'''),
    code('''
fast, slow = dr.run_all(cells, markers, cfg.dr)
print(fast)
print(slow)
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
### UMAP per group

A separate UMAP for each FlowJo group (e.g. Blood, BM): PCA, kNN graph and UMAP
are computed on that group's cells only (same `dr` settings), with every DR
marker measured in that group, including markers the other group lacks. The
other tissue no longer shapes the map, so the group's own populations separate
better. The coordinates cannot be compared between groups or with the combined
UMAP above.
"""),
    code('''
all_markers = qc.dr_markers(cells, cfg.analysis.dr_markers, cfg.analysis.exclude_markers)
by_group = {}   # group -> its own PCA/UMAP object (like `fast`, for that group only)
for g in groups:
    cells_g = cells[cells.obs["wsp_group"] == g]
    markers_g = qc.shared_markers(cells_g, [g], all_markers)   # the markers measured in this group
    by_group[g], _ = dr.run_all(cells_g, markers_g, cfg.dr, slow=False)
    print(f"{g}: {by_group[g].n_obs:,} cells; {len(markers_g)} markers: {markers_g}")
'''),
    code('''
for g, ad in by_group.items():
    ax = pe.plot_embedding(ad, "umap", "flowjo_population", panel_mm=80, title=f"UMAP · {g}")
    save(ax.figure, f"umap_flowjo_population_{g}")
    fig = pe.plot_markers(ad, "umap", list(ad.var_names))
    fig.suptitle(f"UMAP · {g}")
    save(fig, f"umap_markers_{g}")
'''),
    md("""
Density per condition on each group's own UMAP: one panel per level of
`compare_by`, its cells coloured by their density (one colour scale for all
panels of a group). Differences in abundance between conditions show up as
differences in density, without the overplotting of a coloured scatter.
"""),
    code('''
if cfg.analysis.compare_by:
    for g, ad in by_group.items():
        fig = pe.plot_density_by(ad, "umap", cfg.analysis.compare_by)
        fig.suptitle(f"UMAP · {g}")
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
fv.check_provenance(fast, cfg, "adata_dr.h5ad")
markers = list(fast.uns["dr_markers"])

adata = fv.read_h5ad(cfg.h5ad_all)
groups = cfg.analysis.groups or list(adata.obs["wsp_group"].cat.categories)
cells = fv.subset_to_gate(adata[adata.obs["wsp_group"].isin(groups)], cfg.analysis.analysis_gate)
del adata
cells = fv.filter_populations(cells, like=fast)   # leave out the same populations as notebook 03
print("populations left out in notebook 03:", G.population_filters(fast))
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
> possible Mann–Whitney p value with 2 vs 2 is 0.33). Comparisons with fewer
> than 3 animals per condition are flagged `low_n`: treat them as
> **descriptive**, and use them to plan the number of animals.

The test (`analysis.test`) and the p value shown in the figures
(`analysis.p_column`, adjusted by default) are set in the config.
"""),
    PARAMS,
    setup("05_abundance"),
    code('''
key = cfg.analysis.annotation_key
cells = fv.read_h5ad(cfg.results_dir / "adata_analysis.h5ad")
if key not in cells.obs:  # kmeans / leiden live on the DR subsample (equal cells per sample)
    cells = fv.read_h5ad(cfg.results_dir / "adata_dr.h5ad")
    print(f"'{key}' only exists on the DR subsample: frequencies are estimated from it.")
fv.check_provenance(cells, cfg, "the analysis object")
print(f"annotation: {key}; {cells.n_obs:,} cells; populations left out:", G.population_filters(cells))
'''),
    *terminal_switch("cells", "Here it changes the frequencies below: they become % of the cells in "
                     "terminal gates."),
    md("""
Percentages are relative to the cells passed: the analysis gate, without
`ungated` events and the populations left out (notebook 03 and the switch
above). Leaving a population out therefore raises every other percentage.
Populations are listed per FlowJo group, and the FCS files of one
`analysis.sample_unit` in one group are pooled into one replicate.
"""),
    code('''
freq = abundance.frequencies(cells, key, drop=("ungated",), unit_key=cfg.analysis.sample_unit)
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
# analysis.test: "mannwhitney" (default; no distribution assumption, but with 2 vs 2 the
#   smallest possible p is 0.33) or "ttest" (Welch's t-test on logit-transformed
#   frequencies; works with n = 2 but assumes normality)
TEST = cfg.analysis.test
stats = abundance.compare_groups(freq, cfg.analysis.compare_by, within="wsp_group", test=TEST)
# for more than 2 conditions, choose the comparisons: pairs=[("A", "B"), ("A", "C")]
stats.to_csv(cfg.results_dir / f"stats_{key}.csv", index=False)
print("test:", TEST)
stats.sort_values("p_value").head(15)
'''),
    code('''
top = list(freq.groupby("population", observed=True)["percent"].mean().sort_values(ascending=False).index[:10])
# bar = mean, error bar = SD, dots = samples; brackets = comparisons in `stats`
#   p_col:    analysis.p_column: "p_adj" (default; Benjamini-Hochberg within each tissue) or "p_value" (raw)
#   annotate: "p" (the number), "stars" (ns/*/**/...) or "both"
P_COL = cfg.analysis.p_column
fig = pa.plot_abundance_bars(freq, cfg.analysis.compare_by, populations=top, stats=stats, error="sd",
                             p_col=P_COL, annotate="p", label_points=cfg.analysis.sample_unit)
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
# cluster_markers=True also orders the markers; show_values=True prints the medians in the cells;
# colors={condition: colour} for the side strip, cmap=... for the heatmap
fig = px.plot_population_heatmap(prof, cluster_markers=False)
tag = "".join(c if c.isalnum() or c in "+-" else "_" for c in "_".join(map(str, prof["population"])))
save(fig, f"population_heatmap_{pop_key}_{tag}")
if prof["ari"] is not None:   # show_stats=True also writes this under the title
    print(f"dendrogram vs {prof['compare_by']}: ARI = {prof['ari']:.2f}, permutation p = {prof['p_perm']:.2f}")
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
