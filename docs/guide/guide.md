% Flow cytometry, computationally
% A user's guide to facsverse: what it does to your data, why, and how to read every result
% facsverse 0.1 · November 2026

# How to read this guide

You probably know the biology of flow cytometry already. Cells pass one by one through lasers, fluorescent antibodies report which proteins each cell carries, and in FlowJo you draw gates to find your populations. This guide is about the other half: **what the computer does with the numbers**. The aim is that no step of facsverse, and few steps of a computational cytometry paper, feels like a black box.

The guide follows the pipeline from start to end. Every chapter explains one idea, shows it with a small picture, and then says what facsverse does with it and what you should look at. All pictures are drawn from small **invented data sets** made for the purpose. They are built to show one idea clearly. They are not results from a real experiment, so you can read the guide before you have data of your own.

The guide does not list functions or arguments. That is the job of the separate *developer reference* (`facsverse_developer_reference.pdf`), written for people who want to call the package from their own code or extend it.

> Boxes like this one hold the take-home message of a section. Words in **bold** are explained in the glossary at the end.

# 1. Why facsverse exists

## 1.1 What FlowJo does well, and where it stops

FlowJo is excellent at what it was built for: looking at two markers at a time and drawing gates by hand, guided by your knowledge of the immune system. Most of what we know about leukocyte populations was found this way, and manual gating remains the reference that every computational method is compared with.

Two things have changed. Panels have grown. A conventional cytometer measured 4 to 8 colours; a spectral instrument such as the Cytek Aurora measures 20 to 40. The number of two-marker plots grows with the square of the number of markers: 8 markers give 28 possible plots, 15 give 105, 30 give 435. Nobody looks at 435 plots for every sample, so with a large panel some combinations of markers are never inspected, and populations that are only visible in those combinations are never found.

![The number of two-marker (biaxial) plots grows with the square of the number of markers. Right: the 28 plots needed to see every pair of only 8 markers.](img/biaxial_explosion.png)

Experiments have also grown. A study with 4 tissues, 3 conditions and 6 mice per group has 72 samples. Questions like "is this monocyte subset shifted in every knockout mouse?" or "does any sample look technically different from the others?" need every sample summarised the same way, and need statistics done on the right unit (the mouse, see chapter 6). Doing this by exporting tables from FlowJo into Excel is slow and error-prone, and it is hard for someone else to repeat exactly.

## 1.2 What facsverse adds

facsverse is a bridge. It reads your FlowJo workspace (the `.wsp` file) together with the FCS files and builds a single object that the Python single-cell ecosystem (**scverse**: Scanpy, AnnData and the tools built on them) understands. That ecosystem was developed for single-cell RNA sequencing, where every cell is described by thousands of numbers. It already contains well-tested methods for exactly the problems a large cytometry panel creates: looking at many dimensions at once, finding populations without drawing gates, and comparing samples.

The important word is *bridge*. facsverse does not ask you to throw away your FlowJo work:

* **Your gates stay the reference.** The gates are re-applied exactly as they are stored in the workspace, and the number of cells in every gate is checked against the number FlowJo saved.
* **Your names stay your names.** Gate names, group names and keyword names are kept exactly as written in FlowJo. Nothing is renamed unless you ask for it.
* **Your metadata travel with the cells.** Every keyword you add in FlowJo (condition, mouse ID, tissue weight, day of the experiment …) becomes a column attached to every cell.
* **You make the decisions.** Which samples to analyse, which cells to look at, which markers to use, whether to continue with your gates or with computer-found clusters: at each step these are your choices, written down where you can see them.

![What facsverse does. The workspace and the FCS files are read together, FlowJo's processing is repeated and checked, and the result is one object that every later step (quality control, maps of the cells, clustering, statistics) works on.](img/pipeline.png)

## 1.3 The pipeline in five notebooks

The work is organised as five Jupyter notebooks that you run in order. Each one answers one question:

| notebook | question it answers |
|---|---|
| 01 Import | Is the FlowJo analysis reproduced exactly, with all the metadata? |
| 02 Quality control | Are the samples technically comparable? Are there batch effects or outlier animals? |
| 03 Dimensionality reduction | What does the landscape of cells look like when all markers are used at once? |
| 04 Clustering | Which populations does the data itself define, and do they match the gates? |
| 05 Statistics | Which populations change between conditions, counted per animal? |

Settings that describe the experiment (where the files are, which FlowJo groups to use, which keyword holds the condition, which populations to leave out) live in a small text file, the **YAML config**. Decisions that need you to look at the data first (renaming gates, naming clusters) are written directly in the notebooks, as a short list or dictionary that you fill in after looking at a table or plot. Chapter 11 collects all of them. The example data set of this guide is published on Zenodo; after `python tools/download_data.py` the notebooks run on it as they are, so you can try every step before using your own data.

# 2. What is actually in an FCS file?

## 2.1 A table of numbers with a header

An FCS file is, at heart, a large table. Every **row** is one **event**. Usually an event is one cell, but it can also be two cells stuck together (a doublet), a fragment of a dead cell, a bead or a bubble. The cytometer does not know which; that is what gating decides later. Every **column** is one **parameter**, also called a channel: the time at which the event was measured, forward scatter (FSC), side scatter (SSC), and one column per fluorescence detector or, on a spectral instrument, one per fluorochrome after unmixing. A typical file has a few hundred thousand to a few million rows and 10 to 50 columns.

Besides the table, the file has a text header made of **keywords**: pairs of a name and a value. Some are written by the instrument: `$PnN` is the name of channel *n* (`BV421-A`), `$PnS` the stain on it (`CD3`), `$TOT` the number of events, `$DATE` the acquisition date, `$SPILLOVER` the compensation matrix. FlowJo lets you add your own keywords to each sample (condition, mouse ID, organ weight …). These keywords are stored in the workspace, not in the FCS file, and they are exactly what you need later to group the samples. facsverse reads both kinds. Instrument-internal keywords (laser settings, file-format details) are dropped, and every other keyword becomes a column of the final object under its original name.

![Left: the data part of an FCS file, one row per event and one column per parameter. Negative fluorescence values (red) are normal after compensation (chapter 3). Right: header keywords. The last three (orange) were added in FlowJo; facsverse turns every such keyword into a column of metadata.](img/fcs_table.png)

## 2.2 Area, height and doublets

A detector does not see a number. It sees a **pulse**: the signal rises while the cell crosses the laser beam and falls when it has passed. The electronics summarise each pulse with a few numbers: the **height** (H, the maximum), the **area** (A, the integral under the curve) and sometimes the width. For a single cell, area and height are proportional. Two cells passing together produce a pulse that is about as high as one cell but lasts twice as long, so it has about twice the area.

This is why almost every gating strategy starts with an area-versus-height plot. Single cells fall on a tight diagonal; doublets sit above it. The *Single Cells* gate keeps the diagonal. The doublets matter: a T cell stuck to a B cell is positive for both CD3 and CD19 and would look like a strange new population.

![Left: a single cell and a doublet produce pulses of similar height but different area. Right: in an FSC-A versus FSC-H plot the singlets form a diagonal and the doublets lie above it; the black polygon is a typical singlet gate.](img/pulse.png)

## 2.3 Why the numbers are not yet comparable

The values in the raw table cannot be compared directly between channels or between instruments. Each fluorochrome has its own brightness, each detector its own gain, and every channel contains some light from other fluorochromes. Chapter 3 explains how this mixing is undone, and chapter 4 explains how the numbers are put on a scale that a person (and an algorithm) can work with.

# 3. Spillover, compensation and unmixing

## 3.1 Every fluorochrome shines in more than one detector

A fluorochrome does not emit light at a single wavelength but over a broad range, often 100 nm or more. A detector, on the other hand, collects a fixed window of wavelengths. Because emission spectra overlap, a detector meant for PE also receives some of the light of FITC, and a little of APC, and so on. What a detector reports is therefore a **mixture**: "the PE signal plus 22 % of the FITC signal plus 8 % of …".

We can write this as a table, the **spillover matrix** *S*. Row *i* says how much of fluorochrome *i* lands in each detector, as a fraction of what lands in its own detector (so the diagonal is 1). The matrix is measured with single-stained controls: cells or beads stained with one fluorochrome at a time.

![Left: emission spectra of three fluorochromes and the windows of three detectors. The green area is FITC light collected by the PE detector. Right: the corresponding spillover matrix: FITC sends 22 % of its signal into the PE detector.](img/spectra.png)

## 3.2 Compensation is solving a small equation

If the true signals of one cell are written as a list of numbers *s* (one per fluorochrome) and the measured signals as *m* (one per detector), the mixing is a matrix multiplication: *m = s · S*. Undoing it means multiplying by the inverse matrix: *s = m · S*<super>-1</super>. That is all compensation is. It is applied to every event independently, and it does not depend on gates.

Two consequences are worth knowing. First, when compensation is correct, a population that is negative for a marker is centred on zero in that marker, whatever its brightness in other channels. Over-compensation pushes it below zero, under-compensation leaves it tilted upwards. Second, compensation subtracts one noisy measurement from another. An event with almost no true PE signal can end up slightly positive or slightly negative after subtraction. **Negative values after compensation are therefore normal**, and they carry information: the spread of the negative population around zero tells you how much noise the spillover adds. This is called *spreading error*.

![Left: measured data. Cells that carry only FITC appear PE-positive because of spillover, so the FITC⁺ population is tilted. Right: after multiplying by the inverse spillover matrix the populations are square; the FITC⁺ cells sit at PE = 0, spread above and below zero by noise.](img/compensation.png)

## 3.3 Spectral cytometers unmix instead of compensating

A spectral cytometer such as the Aurora records every event in many detectors (dozens) across the whole spectrum. Each fluorochrome then has a **signature**: its pattern of brightness over all detectors, measured from single-stained reference controls. The autofluorescence of unstained cells has a signature too.

**Unmixing** asks: which amounts of each signature, added together, best rebuild the signal measured for this cell? This is solved by least-squares fitting, the same mathematics as fitting a line through points, only with one unknown per fluorochrome. The result is one value per fluorochrome (plus one for autofluorescence), and those values are what the FCS file contains. Unmixing is done in the instrument software before you see the data.

![Left: reference signatures of two fluorochromes and of autofluorescence across 24 detectors. Right: the signal of one cell (black dots) is rebuilt as 3.0 × PE + 1.6 × PE-Cy5 + 0.8 × autofluorescence. Those three amounts are the unmixed values.](img/unmixing.png)

> facsverse applies exactly the compensation stored in the workspace, as FlowJo does. Spectral data arrive already unmixed; the workspace may still hold a small correction matrix on top, and that is applied too. You never need to compensate by hand.

# 4. Transforms: putting intensities on a readable scale

## 4.1 Why we never look at raw intensities

Fluorescence intensities span five to six orders of magnitude, from about 10 to about 10<super>6</super>. On a linear axis almost everything dim or negative is squeezed into a narrow strip at zero, and only the brightest cells are spread out. A logarithmic axis fixes the dynamic range but has its own problem: the logarithm of zero or of a negative number is not defined. After compensation many events are negative (chapter 3), so a log scale either throws them away or piles them up at the left edge. In the example below a third of all cells simply disappear on the log axis, and the negative population appears smeared over three decades.

## 4.2 Linear near zero, logarithmic far from it

The solution is a transform that is **linear around zero and logarithmic for large values**. FlowJo's *biex* (biexponential), the *logicle* transform and the *arcsinh* (inverse hyperbolic sine) used in computational cytometry all have this shape. For arcsinh the rule is simple: arcsinh(*x*/*c*) behaves like *x*/*c* when *x* is small compared with *c*, and like a logarithm when *x* is much larger than *c*. The number *c* is the **cofactor**: it sets where the scale switches from linear to logarithmic.

![The same intensities through four transforms. Left: over the full range. Right: zoomed around zero, where the logarithm is undefined and biex and arcsinh stay smooth and linear.](img/transforms.png)

## 4.3 Choosing the cofactor

The cofactor matters. If it is too small, the linear region is narrower than the noise around zero, and the noise is stretched out on a logarithmic scale: one negative population is split into two peaks, one on each side of zero, which look like a "dim" and a "negative" population that do not exist. If it is too large, dim but real populations are squeezed into the negative one. A good cofactor makes the negative population a single, symmetric peak centred near zero. The right value depends on the channel, the detector and the instrument, and it must be chosen by looking at the data (the ridge plots of chapter 7 are made for this).

![The same cells shown four ways. Linear: the negatives are a spike at zero. log10: a third of the cells are missing and the rest is distorted. arcsinh with a cofactor that is too small: one negative population looks like two. arcsinh with a suitable cofactor: one negative and one positive peak.](img/transform_histograms.png)

> By default facsverse uses the transforms stored in the workspace, so the numbers are exactly the ones you saw in FlowJo and every gate sits on the same scale. An arcsinh option exists for analyses that need it; if you use it, check every channel's cofactor on the ridge plots.

# 5. Gating, as the computer sees it

## 5.1 A gate is a yes/no question

For a person, a gate is a shape drawn on a plot. For the computer it is a geometric object (a polygon, a rectangle, an ellipse, or a range on one axis) defined on two (or one) channels after compensation and transformation. For every event the computer asks one **yes/no question**: is this point inside the shape? The answers for all events form a column of True/False values, called a **boolean mask**.

![Left: a polygon gate on a two-marker plot; events inside are blue. Right: the same information as the computer stores it, one True or False per event.](img/gating_mask.png)

## 5.2 A gating tree is a chain of ANDs

Gates are arranged in a tree. A child gate is only ever applied to the events of its parent, so being in a deep gate means being in every gate above it: *CD4⁺* = in *Lymphocytes* AND in *Single Cells* AND in *CD45⁺* AND in *CD3⁺* AND in the *CD4⁺* shape. facsverse stores the mask of **every gate** of the workspace, one column per gate, for every event. Any population is then a one-line selection, and any question such as "how many CD45⁺ cells does each mouse have?" is a count of True values.

Each gate is identified by its path from the top of the tree, for example `Lymphocytes > Single Cells > CD45+`. The path is needed because the same name can appear in different places: a *CD4⁺* gate under T cells and another one under a different parent are two different populations.

![Left: a gating tree. Right: the gate masks for a few events, one column per gate (blue = inside). A child is only True where its parent is True, so each row reads like a path down the tree.](img/gating_tree_and.png)

## 5.3 One label per cell: the leaf population

Many analyses need **one label per cell**: colouring a map, counting frequencies, comparing with clusters. facsverse gives every event the name of the **deepest gate that contains it**, its *leaf*. An event in CD3⁺ and CD4⁺ is labelled `CD4+`. An event in CD3⁺ but in neither CD4⁺ nor CD8⁺ (a double-negative T cell) is labelled `CD3+`, so labels can be the names of gates that have children. Debris outside the first gate is labelled `ungated`.

Sometimes two gates of the workspace overlap: two rectangles share a corner, and some events are inside both. Choosing one of the two at random would hide the problem, so these events are labelled `overlapping gates`, and the exact combination (for example `CD4+ & CD8+`) is kept in a second column. If you see many overlapping events, fix the gates in FlowJo.

This label is stored in a column called `flowjo_population`. It is the column used by default for colouring plots and for statistics.

![Leaf labels. Every event gets the name of the deepest gate it falls in. Events in CD3⁺ but in neither child gate keep the label CD3+; events in two overlapping gates are labelled 'overlapping gates' instead of being given to one of them.](img/leaf_labels.png)

## 5.4 Re-computing FlowJo's gates, and checking them

The `.wsp` file is a text document (XML) that describes every gate: its shape, its axes, the transform and compensation it was drawn on. It does not say which cells are inside; FlowJo works that out again every time it opens the workspace. facsverse does the same thing with **FlowKit**, a Python re-implementation of FlowJo's gating engine.

To make sure nothing was lost in translation, facsverse compares, for every gate of every sample, the number of events FlowKit finds with the number FlowJo saved in the workspace. The two agree almost exactly. Small differences come from events lying exactly on the edge of a gate: intensities are stored with limited precision, so many events share the same coordinates, and some of them fall precisely on a polygon edge. Whether an edge counts as inside is a convention, and the two programs do not always choose the same one. A dozen such events are invisible in a gate of 100 000 cells but are a few percent of a gate of 300 cells, which is why differences above the 1 % tolerance are almost always found in small gates.

![Left: digitised intensities put some events exactly on the edge of a gate (red); whether they count as inside is a convention. Right: the resulting count difference is negligible for large gates and can exceed the 1 % tolerance only for small ones.](img/concordance_edge.png)

> If a large gate disagrees, the usual reason is that the FCS file is not the one that was gated in FlowJo, or that the workspace was not recalculated before saving. facsverse lists every disagreement and plots them in notebook 01.

## 5.5 When two gating trees should be one

Different tissues are often gated differently, and the same population can end up with different names: `CD45+` in bone marrow, `CD45, SSC-A subset` in blood. Without help the computer treats them as two unrelated gates. If you want to analyse them together, you can rename gates in notebook 01 (or in the config, `import.population_names`; both are applied, and the notebook wins when both rename the same gate). You give a small dictionary that maps a FlowJo name (or a full path) to the name you want. Gates that end up with the same name in the same position are merged, and from then on they are one population. Gates you do not list keep their FlowJo names.

![Renaming gates to align two trees. The dictionary is written in notebook 01 after looking at the table of gate names; without it both gates keep their FlowJo names.](img/population_names.png)

# 6. One object for everything: AnnData, and the real replicate

## 6.1 The AnnData object

The scverse ecosystem was built for single-cell RNA sequencing, but its central data structure fits flow cytometry very well. An **AnnData** object is a matrix with annotated rows and columns, plus a few drawers for everything else. facsverse puts the whole experiment in one such object:

* **X**: the main matrix, one row per event and one column per channel, holding the compensated and transformed intensities. Linear copies of the same matrix (compensated, and optionally raw) are kept as **layers**.
* **obs**: a table with one row per event: the sample it came from, its FlowJo group, every keyword (condition, mouse, weight …), and its FlowJo population. Clusters found later are added here as new columns.
* **var**: a table with one row per channel: detector name, marker name, fluorochrome, and whether it is a scatter, time, fluorescence or autofluorescence channel.
* **obsm**: matrices with one row per event: the gate masks of chapter 5, and later the coordinates of the PCA, UMAP, t-SNE and PHATE maps.
* **uns**: everything else: the gating tree, the gate counts (FlowJo and FlowKit side by side), the gate shapes, the transforms, the spillover matrices, a table of the samples, the colours of every category, and the provenance (which workspace file was used, its fingerprint, the date and the software versions).

![The AnnData object built by facsverse. Rows of X, obs and obsm are the same events in the same order, so any selection on one applies to all of them.](img/anndata.png)

Because every cell carries its own metadata, any question becomes a filter on the obs table. "All CD45⁺ cells of ConditionB mice in blood" is a single line of code. The object is saved as an `.h5ad` file, which any scverse tool can open.

## 6.2 The mouse is the replicate, not the cell

This is the most important idea in the analysis of cytometry data, and the easiest to get wrong. It is tempting to compare conditions using cells: "ConditionB cells express more CD11b than ConditionA cells, p < 10<super>-100</super>". With tens of thousands of cells per group, almost any difference is "significant". The p value is meaningless, though, because cells from the same mouse are not independent observations. They share the mouse's genes, age, cage, the tube they were stained in and the minute they were acquired. Ten thousand cells from one mouse tell you a lot about that mouse and nothing about whether a second mouse would look the same.

The question "does the condition change this marker?" is a question about mice. Each mouse therefore contributes one number per measurement (its median expression, or its percentage of a population), and the statistics are done on those numbers. With 3 mice per condition, n = 3, however many cells were acquired. This is called avoiding **pseudoreplication**.

![The same invented data counted two ways. Each dot is one cell, each black line one mouse's median. Treating 60 000 cells per condition as replicates gives an astronomically small p value; treating the 3 mice per condition as replicates gives p = 0.40, the honest answer.](img/pseudoreplication.png)

> facsverse is built around this rule. Every sample-level figure and every statistical test works on per-sample (per-mouse) summaries. Which keyword identifies the animal is set once in the config (`analysis.sample_unit`, for example `MouseID`).

# 7. Quality control: trust the data before the biology

Quality control answers a simple question: if two samples differ, is it biology or is it technique? Notebook 02 looks at the data from several angles. None of these checks is a pass/fail test. They are pictures to look at before you believe any result.

## 7.1 Event counts and gate yields

The first check is plain counting: how many events did each sample acquire, and what fraction ended up in the key gates (singlets, live cells, CD45⁺)? A sample with far fewer events, or a much lower singlet fraction than its siblings, points to a technical problem (a clog, a bad stain, a dying sample). The gating tree is drawn as a dendrogram with the mean percentage of parent next to every gate, and a heatmap shows the same value for every sample. Differences in high-level gates are usually technical; differences deep in the tree may be biology.

## 7.2 Is the acquisition stable over time?

The `Time` column lets us check the run itself. Each sample's acquisition is cut into 40 time bins, and in every bin facsverse computes the median of each marker and the number of events. A stable run gives flat lines. A drift (often at the start, while the fluidics settle) appears as a slope. A clog or a bubble appears as a sudden drop in the event rate together with a jump in the medians. Bins that differ from the sample's own median by more than 4 **MAD**s (median absolute deviations, a robust measure of spread) are marked in red.

![Three typical acquisition profiles: a stable run, a drift at the beginning, and a clog. Top: marker median per time bin. Bottom: events per bin. Red ticks mark bins more than 4 MAD from the sample median.](img/time_stability.png)

If a run has a problem, the usual fix is in FlowJo: add a Time gate that excludes the bad part, save the workspace and re-import.

## 7.3 Are the stainings comparable? Ridge plots

A ridge plot stacks the distribution of one marker for every sample. It is the quickest way to see **batch effects**. The key is the *negative* peak. Cells that do not carry a marker should look the same in every sample of a tissue, so if the negative peak of one sample sits somewhere else, the difference is technical (staining, antibody lot, instrument settings), not biological. A biological change looks different: the peaks stay where they are, and the proportion of cells in the positive peak changes.

![Left: a technical shift. In mouse 4 the whole distribution, including the negative peak, has moved. Right: a biological change. The peaks stay in place and ConditionB mice have more cells in the positive peak.](img/ridges_batch.png)

## 7.4 The sample-level PCA: one dot per mouse

The most informative QC plot looks at samples, not cells. Every sample (one mouse in one tissue) is summarised by the median of every marker in its analysed cells, a list of 10 to 40 numbers. These lists are stacked into a small table (samples × markers). Each column is z-scored, so that every marker counts the same, and a PCA (section 8.3) is run on the table. In the resulting plot **each dot is one mouse**.

What to look for. Mice should group by biology (condition) and not by technical factors (acquisition day, staining batch, plate position). A dot far from all the others is a candidate outlier animal: go back to its gating, its ridge plots and its acquisition profile before deciding anything. Instead of marker medians, the same plot can be made from population frequencies (how much of each population every mouse has).

![The sample-level PCA in three steps. 1: the cells of each mouse. 2: each mouse becomes one row of median marker values (z-scored per marker). 3: a PCA of that table, one dot per mouse; mouse 6 stands apart from its group and should be checked.](img/sample_pca_concept.png)

facsverse computes this PCA separately for each FlowJo group (tissue), because comparing tissues marker by marker mostly shows that blood is not bone marrow. It then repeats it for all groups together, provided they share at least 10 markers; with fewer shared markers the combined PCA would be dominated by the missing ones and is skipped. With fewer than 3 samples a PCA makes no sense and is skipped as well.

## 7.5 Choosing what to analyse

At the end of QC you decide which samples go forward (all FlowJo groups, or only some) and which gate defines the cells of interest, the **analysis gate** (for example CD45⁺ leukocytes). Every later notebook uses exactly these cells.

# 8. Dimensionality reduction: seeing 15 dimensions in 2

## 8.1 The idea

Every cell is a point in a space with one axis per marker: 15 markers, 15 dimensions. We cannot see 15 dimensions, and a two-marker plot shows only 2 of them at a time. **Dimensionality reduction** (DR) computes a two-dimensional picture in which cells that are similar across all markers end up close together. It is a map: it shows where the populations are and how they relate, but, like any flat map of a round world, it distorts some things.

## 8.2 Two preparations: equal sampling and scaling

The fast map-making methods still get slow with millions of cells, and 20 000 cells per sample are enough to show every population above roughly 0.05 %. facsverse therefore takes a **random subsample with the same number of cells from every sample**. Equal numbers matter: if one sample had five times more cells than another, the map would mostly show that sample. t-SNE and PHATE, which are slower still, use a smaller subset (5 000 per sample) of the same cells, so the different maps can be compared cell by cell.

Second, every marker is **z-scored**: its mean is subtracted and the result divided by its standard deviation. Without this, a marker with a wide range of values (a bright lineage marker) would count much more than a marker with a narrow range (a dim activation marker), only because of its units. After z-scoring, every marker has the same spread and counts the same.

![Left and middle: stratified subsampling takes the same number of cells (here 20 000) from every sample, whatever its size. Right: three markers on their own scales (outlines) and after z-scoring (filled), when all three have the same spread.](img/subsample_scale.png)

Markers used only for gating are usually left out of the map, for example CD45 when all analysed cells are CD45⁺. They carry no information inside the gate, and their remaining variation is mostly noise.

## 8.3 PCA: the straight-line baseline

**Principal component analysis** finds the directions in marker space along which the cells vary most. The first principal component (PC1) is the single direction with the largest spread. PC2 is the direction with the next largest spread that is perpendicular to PC1, and so on. Each PC is a weighted sum of the markers, and the weights, called **loadings**, tell you what the PC means. A PC with high loadings for CD11b and Ly6C and negative loadings for CD3 and CD19, for example, is a "myeloid versus lymphoid" axis.

PCA is fast, gives the same result every time, and is easy to interpret. Its limitation is that it can only make straight cuts through the data. Populations that differ in a curved, non-linear way overlap in a PCA plot. That is why PCA is mostly used as a first step: the more complex methods below start from the PCA rather than from the raw markers, which removes some noise and speeds them up.

![Left: two markers and the two principal components; PC1 follows the largest spread. Middle: the cells projected onto PC1. Right: the loadings, which say what PC1 means in terms of markers.](img/pca_concept.png)

## 8.4 The neighbourhood graph

UMAP, Leiden clustering and PHATE all start from the same object: the **k-nearest-neighbour (kNN) graph**. For every cell, the computer finds the *k* most similar cells (15 by default, measured in PCA space) and connects them with an edge. The result is a network in which each population is a densely connected community and different populations are connected by few edges or none. The graph is a compact description of "who resembles whom" that does not depend on any two particular markers.

![Building a kNN graph (k = 3 for clarity). Left: one cell and its three nearest neighbours. Right: when every cell is connected to its neighbours, populations become densely connected communities.](img/knn.png)

## 8.5 t-SNE, UMAP and PHATE

The three non-linear methods differ in what they try to preserve.

* **t-SNE** turns distances between cells into probabilities of being neighbours and places the cells in 2-D so that these probabilities are kept. It is very good at separating populations into clear islands. Its main setting is the **perplexity**, roughly the number of neighbours each cell pays attention to (30 by default).
* **UMAP** builds a fuzzy version of the kNN graph and looks for a 2-D layout whose graph is as similar as possible. It is faster than t-SNE and keeps a little more of the large-scale arrangement. Its settings are the number of neighbours (local versus global detail) and the minimum distance (how tightly points may pack).
* **PHATE** lets information spread along the kNN graph, like a random walk of a few steps, and then draws the distances that result. It was designed to keep **continuous transitions** (differentiation, activation) as connected paths, rather than to separate populations. As a side effect, distinct populations often shrink to small dots.

The figure shows all four maps of the same invented data: two ordinary populations (one tight, one broad), a rare population (3 % of the cells) and a branching trajectory, in 10 markers.

![The same invented 10-marker data set (two populations, a rare population and a branching trajectory) shown by PCA, t-SNE, UMAP and PHATE. PCA overlaps the trajectory and the rare population; t-SNE and UMAP separate everything but make the broad population B look about as compact as A; PHATE keeps the branches as continuous lines and shrinks the discrete populations to points at the edge.](img/embeddings_compare.png)

## 8.6 How to read (and not read) these maps

These maps are for navigating, not for measuring. Some things they show reliably, some they do not:

* **Reliable**: which cells are neighbours. Cells that sit together in an island are similar across all markers. Colouring the map by a marker or by your FlowJo populations tells you what each island is.
* **Not reliable**: the size of an island (t-SNE and UMAP tend to give populations similar sizes regardless of how variable they really are), the distance between islands, and the empty space between them.
* **Not reliable either**: the exact layout. A different random seed or subsample rotates and rearranges the islands; the neighbourhoods stay.

To compare conditions on a map, facsverse draws one panel per condition with all cells in grey and that condition's cells as a density on top, so that a shift is visible without one condition hiding the other.

> Never draw a conclusion from the distance between two clusters or the size of a cluster on a UMAP or t-SNE. Use the maps to see what exists and to form hypotheses; measure with gates, clusters and per-mouse statistics.

## 8.7 Removing populations you do not want

After looking at the maps you may decide that some leaf populations do not belong in the analysis, for example a "CD3+" leftover of double-negative cells, or a contaminating population. This is a plain list of population names in the config (`analysis.exclude_populations`); after you fill it in and rerun notebook 03, the maps and the saved results no longer contain those cells. Notebook 04 then automatically uses the same set of populations.

A frequent special case is keeping only the **final populations of the gating strategy**. Events that stop at a gate with child gates (a CD3+ cell that is neither CD4+ nor CD8+, a doublet left in "Lymphocytes") and `ungated` events are then removed. Notebook 03 has a switch for it (`TERMINAL_ONLY = True`), off by default. The same switch is offered in notebooks 01, 02 and 05, so you can decide at each step. Remember that removing cells changes every remaining percentage (section 10.2).

## 8.8 Batch correction (optional)

If the sample-level PCA or the ridge plots show a technical difference between batches, an integration method (Harmony) can be switched on. It adjusts the PCA so that cells from different batches mix. Use it with care: it removes differences between whatever groups you name, including real biological ones if batches and conditions coincide.

# 9. Clustering: letting the data define populations

Manual gating finds the populations you look for. **Clustering** groups cells by similarity across all markers at once, with no gates. It can confirm your gating, split a gated population into subsets you had not separated, or reveal populations that no two-marker plot shows. facsverse runs three methods that work in different ways. Each one adds its own column to the obs table, next to `flowjo_population`, and **never overwrites your gates**.

## 9.1 KMeans

KMeans needs one number, *k*, the number of clusters. It starts with *k* centres at random positions and then repeats two steps: assign every cell to its nearest centre, then move every centre to the mean of its cells. When nothing changes any more, the cells assigned to a centre form a cluster.

![KMeans step by step: place k centres, assign every cell to the nearest one, move each centre to the mean of its cells, and repeat until the clusters no longer change.](img/kmeans_steps.png)

KMeans is simple and fast, but it has two weaknesses. You must choose *k*, and it prefers round clusters of similar size, so it tends to cut large or elongated populations in pieces. Two numbers help with *k*. The **inertia** (how far cells are from their centre) always decreases as *k* grows; look for the "elbow" where adding clusters stops helping much. The **silhouette score** compares, for every cell, the distance to its own cluster with the distance to the next one. It goes from −1 to 1, and higher is better separated. Flow data rarely give a sharp optimum; it is usually better to choose *k* a little larger than the number of populations you expect and merge clusters afterwards, than to choose it too small and mix populations.

![Choosing k on invented data with 5 populations. Middle: the inertia always decreases; the elbow is at k = 5. Right: the silhouette score is highest at k = 5.](img/choose_k.png)

## 9.2 FlowSOM

FlowSOM was designed for cytometry and works in two steps. First, a **self-organising map** (SOM): a grid of nodes (10 × 10 = 100 by default), each with its own marker profile, is fitted to the data so that every cell has a node close to it and neighbouring nodes on the grid have similar profiles. Then the 100 nodes, not the millions of cells, are grouped into a smaller number of **metaclusters** by hierarchical clustering. Because the second step works on only 100 profiles, FlowSOM is fast enough to cluster every cell of the analysis gate, not only the subsample used for the maps. It is a good default for cytometry: fast, stable, and good at finding small populations, because a rare population can capture its own nodes.

![FlowSOM. 1: many nodes are spread over the cells. 2: neighbouring nodes with similar profiles are merged into metaclusters. Right: the same nodes on the map grid, coloured by metacluster.](img/flowsom.png)

## 9.3 Leiden

Leiden works on the kNN graph of section 8.4. It looks for **communities**: groups of cells with many more edges among themselves than to the rest of the graph. It does not need *k*. Instead, the **resolution** decides how fine the communities are. A low resolution gives a few large clusters; a high resolution splits populations into subsets, and eventually splits continuous populations into arbitrary pieces. It handles irregularly shaped populations well.

![Leiden clustering of the same graph at three resolutions. At low resolution the main populations and the trajectory branches are found; at high resolution even homogeneous populations are cut into several pieces.](img/leiden_resolution.png)

## 9.4 Do the clusters agree with my gates?

Every clustering is compared with your FlowJo populations. Two scores summarise the agreement in one number: the **adjusted Rand index (ARI)** and the **normalised mutual information (NMI)**. Both are 0 for a random assignment and 1 for a perfect match. Values of 0.5 to 0.8 are typical and not a failure: clusters often split a large gated population into subsets, or merge two small gates whose cells are nearly identical.

The **confusion table** tells you which. Each row is a cluster, each column a gate, and each cell of the table is the fraction of that cluster's cells that fall in that gate. A row with a single dark square is a cluster that corresponds to one gate. Two rows sharing the same column are a gate split into two clusters, which is worth a closer look: is it a real subset? A row spread over two columns is a cluster that merges two gates.

![Left: invented data with four gates (boxes) and four clusters (colours). Gate B is split into clusters 2 and 3; gates C and D are merged into cluster 4. Right: the confusion table shows exactly this, and the ARI is 0.74 even though every cluster is meaningful.](img/clusters_vs_gates.png)

## 9.5 What is each cluster?

A cluster is only a number until you know what it is. facsverse draws a **heatmap of median marker expression** per cluster: rows are clusters, columns are markers, colour is the median scaled from 0 to 1 per marker, and rows are ordered so that similar clusters sit together. A **dot plot** adds a second piece of information: the size of each dot is the percentage of the cluster's cells that are positive for the marker (above an automatic threshold), the colour is the median. Together they let you name the clusters ("Ly6C-high monocytes"). In notebook 04 you write these names in a small dictionary, and they become a new column.

> Clusters are hypotheses, not results. Name them using the heatmap, check them on two-marker plots of the original data, and then decide whether the rest of the analysis uses your gates or the clusters (`analysis.annotation_key`). facsverse never makes that choice for you.

# 10. From populations to results

## 10.1 Frequencies per sample

Once every cell has a label (a gate or a cluster), the analysis leaves the cell level. For every sample, facsverse counts the cells with each label and divides by the number of analysed cells in that sample. The result is a small table, samples × populations, of percentages. This table, not the million cells, is what is compared between conditions. It is shown as stacked bars, one bar per mouse (or one per condition, averaged), which sum to 100 %.

![Left: counting the cells of each population in each mouse and dividing by the row total. Right: the resulting composition, one stacked bar per mouse.](img/frequencies_concept.png)

Two details. Events labelled `ungated` are left out of the counts. Events in overlapping gates are pooled into one category, so they do not create dozens of tiny combined populations.

## 10.2 Percentages are linked to each other

Percentages always add up to 100 %. If one population expands, the percentage of every other population must drop, even if their absolute numbers did not change at all. This is a property of all **compositional data**. In the example below only neutrophils increase, but in percentages B cells, T cells and monocytes all seem to decrease.

![The same experiment in absolute numbers (left) and in percentages (right). Only neutrophils change, but in percentages every population appears to change.](img/compositional.png)

There are two practical consequences. First, interpret a decrease in percentage together with the populations that increased. Second, if absolute numbers matter (cells per µl of blood, cells per organ), they must be measured: with counting beads, a fixed acquired volume, or the cell count of the tissue. The number of events acquired is not an absolute count, because it depends on how long the sample was run. facsverse can plot event counts, but it labels them as counts of acquired events.

## 10.3 Comparing conditions: tests on mice

For every population, facsverse compares the percentages between the levels of the condition keyword, separately for every tissue. A population that exists in only one tissue is tested only there. Two tests are available, chosen in the config (`analysis.test`). The **Mann–Whitney U test** uses only the ranks of the values, so it makes no assumption about their distribution (the default). **Welch's t-test** is applied to percentages after a logit transform, which makes percentages close to 0 % or 100 % behave better. With more than two conditions every pair is compared, or only the pairs you list. If one animal has several FCS files in one tissue, their cells are pooled first, so the animal still counts once.

## 10.4 How many mice do you need?

With very few animals no test can be significant, however large the effect. With 2 mice per condition there are only 6 ways to rank the 4 values, and 2 of them are "perfect separation" (both of one condition above both of the other). Even a perfect result therefore has p = 2/6 = 0.33. With 3 mice per condition the smallest possible p value is 0.10, and only from 4 mice per condition can a Mann–Whitney test reach p < 0.05. facsverse marks every comparison with fewer than 3 animals per condition as `low n`. Such results are descriptive: show every mouse as a dot and describe what you see, but do not attach a p value to them.

![Left: the smallest p value a Mann–Whitney test can give, as a function of the number of animals per condition. Right: with 2 versus 2 mice there are only 6 possible rankings, 2 of which are perfect separations, so the best possible p is 0.33.](img/small_n.png)

## 10.5 Many populations, many tests

When 20 populations are tested and none of them truly changes, about one of them will still have p < 0.05 by chance, because that is what 0.05 means: a 1-in-20 chance of a false alarm per test. The more populations you test, the more false alarms you get. facsverse therefore also reports **adjusted p values** using the Benjamini–Hochberg procedure, which controls the **false discovery rate**: the expected fraction of false alarms among the results you call significant. The adjustment is done within each tissue, over all populations and all pairs of conditions tested.

![Twenty populations tested, only one with a real difference. Two raw p values (blue) are below 0.05; after Benjamini–Hochberg adjustment (orange) only the real effect remains below 0.05.](img/multiple_testing.png)

## 10.6 One population, mouse by mouse

Percentages say whether a population expands or shrinks. A second question is whether the cells of a population *look different* between conditions: do the monocytes of treated mice express more Ly6C? facsverse can take one population (a gate or a cluster) and compute the median of every marker in every mouse, giving a mice × markers table for that population alone. The table is shown as a heatmap with a tree that groups mice with similar profiles. Mice with fewer than 20 cells in the population are left out, because their medians would be noise.

If the tree splits the mice exactly by condition, that is suggestive. To judge how suggestive, facsverse cuts the tree into as many branches as there are conditions and measures the agreement with the conditions (the ARI, as in section 9.4). It then shuffles the condition labels in every possible way and counts how often a random labelling agrees at least as well: that fraction is a **permutation p value**. With 3 versus 3 mice a perfect split happens by chance in 2 of 20 labellings, so p = 0.10. Like any test, this says more as the number of mice grows.

![One population (invented monocyte data) summarised per mouse. Each row is a mouse's median for every marker, scaled per marker; the tree groups similar mice; the colour strip shows the condition. Here the tree splits the mice exactly by condition (ARI = 1).](img/population_profile_concept.png)

# 11. Your decisions, step by step

The computer does the arithmetic, but at every step a person decides. facsverse keeps these decisions visible: settings that describe the experiment are in the YAML config, and decisions that need you to look at the data first are written in the notebook, as a list or dictionary filled in after a table or a plot.

![The five notebooks and the decision you make in each one.](img/decisions.png)

| step | you decide | where |
|---|---|---|
| Before you start | which FlowJo groups to import; where the files are; which keywords are IDs | config: `paths`, `import.groups`, `import.keywords_as_category`; then `facsverse check --config <yaml>` |
| 01 Import | whether to rename or merge gates | notebook 01: `population_names` (or config: `import.population_names`) |
| 02 QC | which groups to analyse; whether any animal is an outlier | config: `analysis.groups`; your judgement |
| 03 DR | the analysis gate; markers left out; populations to remove; final populations only | config: `analysis.analysis_gate`, `exclude_markers`, `exclude_populations`; notebook 03: `TERMINAL_ONLY` |
| 04 Clustering | *k*, resolution, number of metaclusters; cluster names | config: `clustering`; notebook 04: names dictionary |
| 05 Statistics | gates or clusters; the condition keyword; which pairs to compare; the test; raw or adjusted p in figures | config: `analysis.annotation_key`, `compare_by`, `test`, `p_column`; notebook 05: `pairs` |

Any setting can also be changed inside a notebook, right after the config is read (`cfg.analysis.exclude_markers = [...]`). The YAML file is not changed, and the next notebook reads it again, so repeat the change there if it depends on it, or write it into the YAML once you are sure.

## 11.1 Common pitfalls

* **Testing cells instead of animals.** Every p value must come from per-animal numbers (section 6.2).
* **Reading a UMAP like a ruler.** Cluster sizes and distances between clusters on a UMAP or t-SNE are not measurements (section 8.6).
* **Too few animals for a test.** With 2 per condition, describe; do not test (section 10.4).
* **Forgetting that percentages are linked.** A decrease in percentage can be caused by another population increasing (section 10.2).
* **Calling a technical shift biology.** Check the negative peaks on the ridge plots and the sample-level PCA first (chapter 7).
* **Clustering the gating marker.** Leave markers used to define the analysis gate out of DR and clustering (section 8.2).
* **Taking clusters at face value.** Name them from the heatmap and confirm them on the raw data (section 9.5).
* **Ignoring the concordance check.** If a large gate disagrees with FlowJo, the import is not what you think it is (section 5.4).

# Glossary

**Adjusted p value (BH)** – a p value corrected for the number of tests by the Benjamini–Hochberg procedure, controlling the false discovery rate.

**AnnData** – the data structure of the scverse ecosystem: a matrix (cells × features) with tables of annotations for rows (obs) and columns (var).

**Analysis gate** – the gate whose cells are analysed in notebooks 03–05 (for example CD45⁺).

**ARI / NMI** – adjusted Rand index and normalised mutual information: scores of agreement between two ways of grouping the same cells, 0 for random and 1 for identical.

**Batch effect** – a technical difference between groups of samples (day, plate, staining) that can be confused with biology.

**Biex / logicle / arcsinh** – transforms that are linear near zero and logarithmic for large values; they display negative and dim events properly.

**Boolean mask** – a column of True/False values, one per event, saying whether the event is in a gate.

**Cofactor** – the arcsinh scale parameter: below it the transform is roughly linear, above it roughly logarithmic.

**Compensation / unmixing** – removing the contribution of other fluorochromes from each signal (inverse spillover matrix, or least-squares fit of reference signatures on a spectral instrument).

**Compositional data** – data that add up to a fixed total (100 %); a change in one part changes all the others.

**Dimensionality reduction (DR)** – computing a low-dimensional (2-D) picture of high-dimensional data.

**Event** – one row of an FCS file; usually one cell.

**False discovery rate** – the expected fraction of false positives among the results called significant.

**FCS file** – the standard file format of flow cytometry data: a table of events × parameters plus a header of keywords.

**FlowKit** – a Python library that re-implements FlowJo's compensation, transforms and gates; facsverse uses it to re-apply the workspace.

**FlowSOM** – clustering method: a self-organising map of many nodes, then metaclustering of the nodes.

**Gate key** – facsverse's name for a gate: its path in the tree, for example `Lymphocytes > Single Cells > CD45+`.

**kNN graph** – a network connecting each cell to its *k* most similar cells.

**Keyword** – a name/value pair describing a sample, stored in the FCS header or added in FlowJo.

**Leaf population** – the deepest gate an event belongs to; stored as `flowjo_population`.

**Leiden** – graph-based community detection on the kNN graph.

**Loadings** – the weights of each marker in a principal component.

**MAD** – median absolute deviation, a robust measure of spread that is not thrown off by a few extreme values.

**Mann–Whitney U test** – a rank-based test comparing two groups without assuming a distribution.

**Metacluster** – in FlowSOM, a group of SOM nodes with similar profiles; the final clusters.

**PCA** – principal component analysis: projection onto the directions of largest variance.

**Permutation p value** – the fraction of random relabellings of the samples that give a result at least as extreme as the observed one.

**PHATE / t-SNE / UMAP** – non-linear dimensionality reductions producing 2-D maps of cells.

**Pseudoreplication** – treating non-independent observations (cells from one animal) as independent replicates.

**Ridge plot** – stacked distributions of one marker, one per sample.

**scverse** – the Python ecosystem for single-cell data (AnnData, Scanpy and related tools).

**Silhouette score** – how well each cell fits its own cluster compared with the nearest other cluster, from −1 to 1.

**Spillover matrix** – the fraction of each fluorochrome's light collected in each detector.

**Subsampling (stratified)** – taking the same number of random cells from every sample.

**Workspace (.wsp)** – the FlowJo file that stores the gates, groups, keywords, compensation and transforms (but not the events).

**YAML config** – the text file with the settings of an analysis (paths, groups, analysis gate, condition keyword …).

**z-score** – a value minus the mean, divided by the standard deviation; puts markers on the same scale.
