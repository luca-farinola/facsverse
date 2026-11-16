% Flow cytometry, computationally
% A student's guide to the facsverse pipeline: from a FlowJo workspace to UMAPs, clusters and statistics
% facsverse 0.1 · November 2026

# How to read this guide

You probably already know the biology of flow cytometry: cells pass one by one through lasers, fluorescent antibodies report which proteins each cell carries, and in FlowJo you draw gates to find your populations. This guide is about the other half – **what the computer does with the numbers** – so that every step of the facsverse pipeline (and of most computational cytometry papers) stops being a black box.

Each chapter follows one step of the pipeline, explains the idea with a small picture, and then shows what the step produced on our example data set: mouse bone marrow (BM) and blood, 4 mice (2 × ConditionA, 2 × ConditionB), 15 fluorescent markers measured on a Cytek Aurora spectral cytometer, about 3 million events.

> Boxes like this one contain the "take-home" message of a section. Words in **bold** are explained in the glossary at the end.

# 1. What is actually in an FCS file?

## 1.1 A table of numbers

An FCS file is, at its heart, a big table. Every **row** is one **event** – usually one cell, but it can also be a doublet (two cells stuck together), a piece of debris or a bubble. Every **column** is one **parameter** (channel): the time at which the event was measured, forward scatter (FSC), side scatter (SSC) and one column per fluorescence detector or – on a spectral instrument – per fluorochrome after unmixing.

In our data each file has 23 columns: `Time`, six scatter channels (`FSC-A`, `FSC-H`, `SSC-A`, `SSC-H`, `SSC-B-A`, `SSC-B-H`), 15 fluorochrome channels such as `PE-Cy7-A`, and `AF-A`, the autofluorescence signature estimated during unmixing. A typical bone-marrow file has ~470 000 rows.

Besides the table, the file has a header with **keywords**: pairs of name and value that describe the acquisition. `$PnN` is the channel name (`PE-Cy7-A`), `$PnS` the stain (`CD11c`), `$TOT` the number of events, `$DATE` the date. FlowJo lets you add your own keywords (we added `Group` and `MouseID`); facsverse turns every one of them into a column of the final object, so the metadata never get lost.

## 1.2 Area, height and doublets

A detector does not see a number, it sees a pulse: the voltage rises while the cell crosses the laser and falls afterwards. The instrument summarises the pulse by its **height** (H, the maximum) and its **area** (A, the integral). For a single cell, area and height are proportional. Two cells passing together produce a pulse that is about as high but twice as long – so twice the area. That is why plotting SSC-A against SSC-H puts singlets on a tight diagonal and doublets above it, and why the second gate of almost every strategy (*Single Cells*) uses exactly these two parameters.

![The gating strategy of one bone-marrow sample, reproduced from the FlowJo workspace. Each panel shows the parent population as a density plot; the black shapes are the gates stored in the .wsp; numbers are % of parent.](../figures/gating_strategy_BM.png)

# 2. Making the numbers comparable: compensation and transforms

## 2.1 Spillover and compensation are linear algebra

A fluorochrome does not emit at a single wavelength. FITC, for example, also sends some light into the PE detector. What a detector measures is therefore a **mixture**: the PE detector reads "true PE + a fraction of FITC + …". If we write the true signals of one cell as a vector *s* and the measured signals as *m*, the mixing is a matrix multiplication

*m = s · S*

where *S* is the **spillover matrix**: entry *S*<sub>ij</sub> is the fraction of fluorochrome *i* that lands in detector *j* (1 on the diagonal). Compensation simply undoes the mixing by multiplying with the inverse matrix: *s = m · S*<super>-1</super>. That is all FlowJo's "compensation" is.

On a **spectral** cytometer such as the Aurora, each fluorochrome is recorded in dozens of detectors and the instrument computes the true signals by **unmixing** (least squares fitting of reference spectra, again linear algebra). The files we receive are already unmixed; the workspace still contains a small "acquisition-defined" matrix that FlowJo applies on top, and facsverse applies it exactly like FlowJo.

![Left: two fluorochromes measured in two detectors; spillover tilts the double-negative and single-positive populations. Right: after multiplying by the inverse spillover matrix the populations are square again.](img/compensation.png)

## 2.2 Why we never look at raw intensities

Fluorescence intensities span five or six orders of magnitude (from ~10<super>1</super> to ~10<super>6</super>). On a linear axis everything negative or dim is squeezed into a single pixel. A logarithm fixes the dynamic range but cannot handle **zero or negative values** – and after compensation many events are negative, simply because subtracting spillover from a noisy measurement can overshoot.

The solution is a transform that is **linear around zero and logarithmic for large values**. FlowJo's *biex* (biexponential), the *logicle* transform and the *arcsinh* used in computational cytometry all have this shape. arcsinh(x / c) behaves like x / c for |x| < c and like log(2x / c) for x ≫ c; the **cofactor** *c* sets where the switch from linear to log happens.

![Linear, logarithmic, FlowJo biex and arcsinh transforms of the same intensities. Only the last two treat negative values gracefully and spread both dim and bright cells.](img/transforms.png)

> facsverse uses the transform stored in the workspace by default, so the numbers are exactly the ones you saw in FlowJo and the gates sit on the same scale. The arcsinh option is there for analyses that need it, but its cofactor must be chosen per channel by looking at the data.

# 3. Gating, as the computer sees it

## 3.1 A gate is a yes/no question

For the computer a gate is a geometric shape in a two-dimensional space (polygon, rectangle, ellipse) or a range on one axis. For every event it answers a **yes/no question**: is this point inside the shape? The answer for all events is a vector of True/False values – a **boolean mask**.

Child gates are evaluated only on events of their parent, so a gating tree is a chain of logical ANDs: *CD4⁺ T cell* = in Lymphocytes AND in Single Cells AND in CD45⁺ AND … AND in CD4⁺. facsverse stores the mask of **every gate** of the workspace as one column of `adata.obsm["gates"]`, which makes any population a one-line selection (`fv.subset_to_gate(adata, "CD4+")`).

![Left: a polygon gate on a scatter plot. Right: the same information as the computer stores it – one True/False value per event and per gate.](img/gating_mask.png)

## 3.2 Re-computing FlowJo's gates

The `.wsp` file is an XML document that describes every gate (its shape, its axes, the transform and compensation used) but not which cells are inside. facsverse uses **FlowKit**, a Python re-implementation of FlowJo's gating engine, to apply the gates to the FCS files again. To make sure nothing was lost in translation, it compares the number of events FlowKit finds in every gate with the number FlowJo saved in the workspace.

![FlowKit versus FlowJo counts for all gates of all 8 samples. Points on the diagonal agree; the two red diamonds are the small blood PMN gate, which differs by 1–3 %.](../figures/flowkit_vs_flowjo_counts.png)

Differences below 1 % are expected: they come from events lying exactly on the edge of a polygon, which the two programs treat slightly differently. They matter most in small gates, where a dozen edge events is already a few percent.

## 3.3 Leaf populations

Many analyses need **one label per cell**. facsverse assigns every event to the **deepest gate** that contains it – its "leaf". An event inside CD3⁺ and CD4⁺ is labelled `CD4+`; an event in CD3⁺ but in neither CD4⁺ nor CD8⁺ (a double-negative T cell) is labelled `CD3+`; debris outside the first gate is `ungated`. When two gates of the workspace overlap, an event can sit in both; rather than choosing one arbitrarily, it is labelled `overlapping gates` (the exact combination is kept in a second column).

# 4. From a workspace to an AnnData object

The scverse ecosystem (Scanpy, scvi-tools, …) was built for single-cell RNA sequencing, but its central data structure fits flow cytometry perfectly. An **AnnData** object is a matrix with annotated rows and columns:

![The AnnData object built by facsverse. X: events × channels; obs: one row of metadata per event; var: one row per channel; obsm: extra per-event matrices (gate masks, embeddings); uns: everything else (gating tree, counts, transforms).](img/anndata.png)

* **X** – the transformed, compensated intensities (cells × markers).
* **obs** – a table with one row per cell: which sample it came from, its FlowJo group, every keyword (condition, mouse, weight…) and its FlowJo population.
* **var** – one row per channel: detector name, marker name, fluorochrome, type.
* **obsm** – matrices with one row per cell: the gate masks now, the PCA/UMAP coordinates later.
* **uns** – "unstructured" information: the gating tree, the gate counts, the transforms.

Because every cell carries its own metadata, any question becomes a filter on `obs`: all CD45⁺ cells of ConditionB mice in blood is a single line of code.

# 5. Quality control: trust the data before the biology

## 5.1 Gating tree and gate yields

The gating hierarchy is the first thing to check: does every sample have a similar fraction of cells in every gate? The dendrogram below is drawn from the workspace; the heatmap next to it shows the percentage of parent for every sample. A sample with an odd value in a high-level gate (singlets, CD45⁺) points to a technical problem; differences deep in the tree may be biology.

![Gating hierarchy of the blood samples and % of parent for each mouse.](../figures/gating_tree_Blood.png)

## 5.2 Is the acquisition stable over time?

The `Time` column lets us check the run itself. We cut each sample's acquisition into 40 time bins and compute the median of every marker in each bin. A stable run is a flat line; clogs and bubbles show up as jumps, slow drifts as slopes.

![Median marker expression along the acquisition of the four bone-marrow samples. All four runs drift during the first quarter while the fluidics stabilise.](../figures/time_stability_BM.png)

In our data the first ~25 % of every run is visibly different – a common Aurora behaviour. If the effect is large, one can add a Time gate in FlowJo to exclude the beginning of each run.

## 5.3 Are the stainings comparable? Ridge plots

Plotting the distribution of each marker for every sample, stacked, is the quickest way to see **batch effects**: if the negative peak of a marker sits at a different position in one sample, the difference is technical (staining, instrument settings), not biological.

![Distribution of every marker in CD45⁺ cells of each sample. Bone marrow in blue, blood in orange.](../figures/marker_ridges.png)

## 5.4 The mouse is the replicate: sample-level PCA

The most important QC plot looks at **samples, not cells**. Each sample (one mouse, one tissue) is summarised by the median expression of every marker in its CD45⁺ cells – a vector of 14 numbers. We put these vectors in a table (samples × markers), z-score each column so that every marker counts the same, and run a PCA on it. Each dot is now **one mouse**.

What to look for: samples should cluster by biology (condition, tissue), not by technical factors (acquisition day, plate, staining batch). An isolated dot is a candidate outlier animal.

![Sample-level PCA of the bone-marrow samples: each dot is one mouse; PC1 separates ConditionA from ConditionB.](../figures/sample_pca_BM.png)

facsverse computes this PCA for each FlowJo group (tissue) separately – comparing tissues marker-by-marker would just show that blood is not bone marrow – and then for all groups together, provided they share at least 10 markers.

# 6. Dimensionality reduction: seeing 14 dimensions in 2

Every cell is a point in a 14-dimensional space (one axis per marker). We cannot see 14 dimensions, and biaxial plots only ever show two markers at a time. Dimensionality reduction (**DR**) computes a 2-D picture that tries to keep similar cells close together.

## 6.1 Before we start: subsample and scale

UMAP, t-SNE and PHATE get slow with millions of cells, and 20 000 cells per sample are enough to show every population above ~0.05 %. We therefore take the **same number of cells from every sample** (so that large samples do not dominate) and **z-score** every marker (subtract the mean, divide by the standard deviation) so that a marker with a large dynamic range does not outweigh the others.

## 6.2 PCA – the linear baseline

Principal component analysis finds the directions in marker space along which cells vary the most. PC1 is the single direction with the largest variance, PC2 the largest variance perpendicular to PC1, and so on. Each PC is a weighted sum of markers; the weights (**loadings**) tell you what the component means biologically (e.g. "high CD11b and Ly6C, low CD19" = myeloid vs B cell axis). PCA is fast, exact and interpretable, but it can only draw straight lines – populations that differ in a non-linear way overlap.

## 6.3 The kNN graph

UMAP, Leiden and PHATE all start from the same object: the **k-nearest-neighbour graph**. For every cell we find its *k* (here 15) most similar cells in PCA space and connect them. Populations become densely connected neighbourhoods of the graph.

![Building a kNN graph (k = 3 for clarity): each cell is connected to its nearest neighbours; groups of similar cells become densely connected communities.](img/knn.png)

## 6.4 UMAP, t-SNE and PHATE

* **t-SNE** turns distances into probabilities of being neighbours and places the cells in 2-D so that these probabilities are preserved. It is excellent at separating clusters but the distances *between* clusters and the cluster sizes are not meaningful. *Perplexity* (~ number of neighbours considered) is its main knob.
* **UMAP** builds a fuzzy version of the kNN graph and finds a 2-D layout with a similar graph. It is faster than t-SNE and keeps a bit more of the global structure. *n_neighbors* and *min_dist* control local vs global detail and how tightly points pack.
* **PHATE** lets information diffuse along the kNN graph (a random walk of *t* steps) and then embeds the diffusion distances. It is designed to preserve **continuous transitions** – differentiation trajectories, activation gradients – rather than to break data into islands.

![UMAP of CD45⁺ cells from both tissues, coloured by tissue, condition, sample and FlowJo population.](../figures/umap_metadata.png)

![The same UMAP coloured by every marker: the islands correspond to the main lineages.](../figures/umap_markers.png)

> Never read distances between clusters on a t-SNE or UMAP, and never compare cluster sizes by eye. Use them as maps to navigate, and quantify with gates or clusters.

# 7. Clustering: letting the data define populations

Manual gating finds the populations you look for. **Clustering** groups cells by similarity across all markers at once, which can reveal populations that no two-marker plot shows.

## 7.1 KMeans

Choose a number *k*, place *k* centroids, assign every cell to the nearest centroid, move each centroid to the mean of its cells, repeat until nothing changes. KMeans is simple and fast but you must choose *k*, and it prefers round clusters of similar size. The **elbow** of the within-cluster variance and the **silhouette score** (how much closer a cell is to its own cluster than to the next one, from −1 to 1) help to choose *k*.

## 7.2 FlowSOM

FlowSOM, designed for cytometry, works in two steps. First a **self-organising map** (SOM): a grid of 10 × 10 = 100 nodes, each with a "prototype" marker profile, is fitted to the data so that every cell has a nearby node and neighbouring nodes have similar profiles. Then the 100 nodes – not the millions of cells – are grouped into a few **metaclusters** by consensus hierarchical clustering. Because it summarises the data with 100 prototypes, FlowSOM is fast enough to cluster every cell.

![KMeans assigns cells to k centroids directly; FlowSOM first fits a grid of many small nodes (the self-organising map) and then merges neighbouring nodes into metaclusters.](img/clustering.png)

## 7.3 Leiden

Leiden works on the kNN graph: it looks for **communities**, groups of cells that have many more connections among themselves than to the rest. The *resolution* parameter decides how fine the communities are. It does not need *k* and handles irregularly shaped populations well.

## 7.4 Do clusters agree with my gates?

We compare every clustering with the FlowJo populations. The **adjusted Rand index (ARI)** and **normalised mutual information (NMI)** are 0 for a random assignment and 1 for a perfect match; values of 0.5–0.7 are typical because clusters split large gated populations into subsets or merge small ones. The confusion table shows *which* gate each cluster corresponds to, and the heatmap of median marker expression tells you what each cluster is.

![Median marker expression of the FlowSOM metaclusters (scaled 0–1 per marker) and their size.](../figures/heatmap_flowsom.png)

![Fraction of each FlowSOM metacluster falling in each FlowJo population.](../figures/confusion_flowsom_vs_flowjo.png)

> Clusters are hypotheses, not results. Name them by looking at the heatmap, check them on biaxial plots, and decide whether you continue with your gates or with the clusters (`analysis.annotation_key`).

# 8. From populations to results

## 8.1 Frequencies per sample

Once every cell has a label – from gating or clustering – we count, for every sample, the fraction of cells in each population. The result is a small table: samples × populations. This table, not the million cells, is what we compare between conditions.

![Composition of CD45⁺ cells in each mouse (FlowJo populations).](../figures/composition_flowjo_population.png)

## 8.2 The replicate is the animal

It is tempting to test whether "cells from ConditionB express more CD11b" with a million cells per group – the p value will be astronomically small and meaningless, because cells from the same mouse are not independent. The unit of replication is the **mouse**. With 2 mice per condition no test can be significant (the smallest possible Mann–Whitney p value with 2 versus 2 is 0.33); facsverse flags such results as `low n` and they should be read as descriptive. When many populations are tested, p values are corrected for multiple testing (Benjamini–Hochberg).

![Frequency of the main populations per mouse and condition, in each tissue.](../figures/abundance_flowjo_population.png)

# 9. The pipeline at a glance

| step | notebook | what it answers |
|---|---|---|
| Import | 01 | Is the FlowJo analysis reproduced exactly? |
| QC | 02 | Are the samples technically comparable? Are there batch effects or outlier animals? |
| DR | 03 | What does the cellular landscape look like? |
| Clustering | 04 | Which populations does the data define, and do they match the gates? |
| Abundance | 05 | Which populations change between conditions, per animal? |

# Glossary

**AnnData** – the data structure of the scverse ecosystem: a matrix (cells × features) with tables of annotations for rows (obs) and columns (var).

**ARI / NMI** – scores (0 to 1) of agreement between two ways of grouping the same cells.

**Batch effect** – a technical difference between groups of samples (day, plate, staining) that can be confused with biology.

**Biex / logicle / arcsinh** – transforms that are linear near zero and logarithmic for large values; they display negative and dim events properly.

**Cofactor** – the arcsinh scale parameter: below it the transform is ~linear, above it ~logarithmic.

**Compensation / unmixing** – removing the contribution of other fluorochromes from each signal by linear algebra (inverse spillover matrix / least-squares fit of spectra).

**Event** – one row of an FCS file; usually one cell.

**FlowKit** – Python library that re-implements FlowJo's compensation, transforms and gates.

**FlowSOM** – clustering method: self-organising map of many nodes, then metaclustering of the nodes.

**Gate key** – facsverse's name for a gate: its path in the tree, e.g. `Lymphocytes > Single Cells > CD45+`.

**kNN graph** – network connecting each cell to its *k* most similar cells.

**Leaf population** – the deepest gate an event belongs to.

**Leiden** – graph-based community detection on the kNN graph.

**Loadings** – weights of each marker in a principal component.

**PCA** – principal component analysis: linear projection onto the directions of largest variance.

**PHATE / t-SNE / UMAP** – non-linear dimensionality reductions producing 2-D maps of cells.

**Silhouette score** – how well each cell fits its own cluster compared with the nearest other cluster.

**Spillover matrix** – the fractions of each fluorochrome detected in each detector.

**z-score** – a value minus the mean, divided by the standard deviation; puts markers on the same scale.
