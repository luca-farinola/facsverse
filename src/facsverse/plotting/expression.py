"""Cluster / population characterisation: heatmaps, dot plots, confusion tables, k scans."""
from __future__ import annotations

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .. import clustering as C
from . import style as S


def _scale(M: pd.DataFrame, how: str) -> pd.DataFrame:
    if how == "minmax":
        return (M - M.min()) / (M.max() - M.min()).replace(0, 1)
    if how == "zscore":
        return (M - M.mean()) / M.std(ddof=0).replace(0, 1)
    return M


def plot_cluster_heatmap(adata, key: str, markers: list[str], layer: str | None = "transformed",
                         scale: str = "minmax", dendrogram: bool = True, show_size: bool = True, method: str = "average",
                         cmap=None, color: str | None = None):
    """Median marker expression per cluster/population.

    ``scale='minmax'`` maps each marker to 0–1 across clusters (sequential
    colormap); ``'zscore'`` uses a diverging colormap centred on 0. Rows are
    ordered by hierarchical clustering so similar clusters sit together.
    """
    from scipy.cluster.hierarchy import dendrogram as dendro
    from scipy.cluster.hierarchy import linkage

    layer = layer if (layer and layer in adata.layers) else None
    M = C.cluster_medians(adata, key, markers, layer)
    Z = _scale(M, scale)
    sizes = adata.obs[key].value_counts().reindex(M.index)
    n_r, n_c = Z.shape
    fig = plt.figure(figsize=(min(180, 45 + 6.5 * n_c) * S.MM, (22 + 4.6 * n_r) * S.MM), layout="constrained")
    gs = fig.add_gridspec(1, 3, width_ratios=[0.9 if dendrogram else 0.001, 6, 1.4 if show_size else 0.001])
    order = list(range(n_r))
    if dendrogram and n_r > 2:
        axd = fig.add_subplot(gs[0])
        dn = dendro(linkage(Z.to_numpy(), method=method), orientation="left", ax=axd, no_labels=True,
                    color_threshold=0, above_threshold_color=S.INK_SECONDARY)
        order = dn["leaves"][::-1]
        axd.axis("off")
    axh = fig.add_subplot(gs[1])
    default_cmap, vmin, vmax = (S.SEQUENTIAL, 0, 1) if scale != "zscore" else (S.DIVERGING, -2.5, 2.5)
    im = axh.imshow(Z.to_numpy()[order], aspect="auto", cmap=cmap or default_cmap, vmin=vmin, vmax=vmax,
                    interpolation="nearest")
    for i in range(1, n_c):
        axh.axvline(i - 0.5, color="white", lw=0.8)
    for i in range(1, n_r):
        axh.axhline(i - 0.5, color="white", lw=0.8)
    axh.set_xticks(range(n_c), Z.columns, rotation=90)
    axh.set_yticks(range(n_r), [str(Z.index[i]) for i in order])
    axh.tick_params(length=0)
    for sp in axh.spines.values():
        sp.set_visible(False)
    axh.set_title(f"Median expression per {key} ({'scaled 0–1' if scale == 'minmax' else scale})", loc="left")
    cb = fig.colorbar(im, ax=axh, location="bottom", shrink=0.3, aspect=12, pad=0.01)
    cb.outline.set_visible(False)
    if show_size:
        axs = fig.add_subplot(gs[2], sharey=axh)
        pct = 100 * sizes.iloc[order] / sizes.sum()
        axs.barh(range(n_r), pct.values, height=0.7, color=color or S.CATEGORICAL[0], ec="none")
        axs.set_xlabel("% cells")
        axs.tick_params(axis="y", left=False, labelleft=False)
        axs.spines["left"].set_visible(False)
        S.detach_axes(axs, left=False)
    return fig


def plot_population_heatmap(profile: dict, cluster_markers: bool = False, show_values: bool = False,
                            colors: dict | None = None, cmap=None, bar_color: str | None = None,
                            title: str | None = None, show_stats: bool = False,
                            cell_mm: tuple[float, float] = (7.0, 5.0)):
    """Heatmap of one population across samples, from :func:`facsverse.qc.population_profile`.

    Rows = samples (e.g. mice) ordered by the dendrogram on the left; a
    colour strip shows ``compare_by`` (``colors={level: colour}`` to change
    it); columns = markers; colour = the per-marker scaled median (z-score
    across samples by default, so the heatmap shows how mice *differ*, not
    which markers are bright; ``cmap`` to change it). The bars on the right
    are the number of cells behind each median.

    The layout is fixed in millimetres (``cell_mm`` = width, height of one
    cell) and the figure grows with the number of markers and samples, so
    labels never overlap the plots. The title is the population name
    (``title`` to change it); ``show_stats=True`` adds the agreement of the
    dendrogram with ``compare_by`` (ARI, permutation p) below it.
    ``cluster_markers=True`` also orders the markers by similarity.
    """
    from matplotlib.patches import Patch
    from scipy.cluster.hierarchy import dendrogram as dendro
    from scipy.cluster.hierarchy import leaves_list, linkage

    Z, M = profile["scaled"], profile["matrix"]
    order = profile["order"]
    cols = list(Z.columns)
    if cluster_markers and Z.shape[1] > 2:
        cols = [cols[i] for i in leaves_list(linkage(Z.to_numpy().T, method="average"))]
    Z = Z.iloc[order][cols]
    n_r, n_c = Z.shape
    cond = profile["compare_by"]
    meta = profile["meta"].iloc[order]
    has_cond = bool(cond) and cond in meta
    has_tree = profile["linkage"] is not None
    row_labels = [str(v) for v in profile["labels"].iloc[order]]
    cmap_c = S.merge_colors(S.stable_color_map(meta[cond].dropna()), colors) if has_cond else {}

    # ---- layout in mm --------------------------------------------------------
    fs = plt.rcParams["font.size"]
    ch = 0.62 * fs * 25.4 / 72                     # width of one character (mm)
    cw, rh = cell_mm
    heat_w = max(n_c * cw, 30.0)
    heat_h = n_r * rh
    tree_w = 16.0 if has_tree else 0.0
    strip_w = 3.5 if has_cond else 0.0
    lab_w = max(len(t) for t in row_labels) * ch + 3
    bar_w = 22.0
    leg_w = (max([len(str(cond))] + [len(str(k)) for k in cmap_c]) * ch + 9) if has_cond else 0.0
    marker_h = max([len(str(c)) for c in cols] + [len(str(cond)) if has_cond else 0]) * ch + 3
    title_h = 9.0 + (4.0 if show_stats else 0.0)
    cbar_h = 3.0
    x0 = 3.0
    x_tree = x0
    x_strip = x_tree + tree_w + (1.0 if has_tree else 0.0)
    x_heat = x_strip + strip_w + (1.2 if has_cond else 0.0)
    x_bar = x_heat + heat_w + lab_w + 3
    x_leg = x_bar + bar_w + 4
    W = x_leg + leg_w + 2
    y_cbar = 10.0                                   # room for the colour-bar ticks and label below it
    y_heat = y_cbar + cbar_h + 3 + marker_h
    H = y_heat + heat_h + title_h
    fig = plt.figure(figsize=(W * S.MM, H * S.MM))

    def add(x, y, w, h):
        return fig.add_axes([x / W, y / H, w / W, h / H])

    # ---- dendrogram and condition strip --------------------------------------
    if has_tree:
        axd = add(x_tree, y_heat, tree_w, heat_h)
        dendro(profile["linkage"], orientation="left", ax=axd, no_labels=True, color_threshold=0,
               above_threshold_color=S.INK_SECONDARY)
        axd.set_ylim(10 * n_r, 0)                   # leaf i at row i (scipy puts leaves at 5, 15, 25, ...)
        axd.axis("off")
    if has_cond:
        axc = add(x_strip, y_heat, strip_w, heat_h)
        rgb = [[mcolors.to_rgb(cmap_c.get(str(v), S.NEUTRAL))] for v in meta[cond].astype(str)]
        axc.imshow(rgb, aspect="auto", interpolation="nearest")
        axc.set_xticks([0], [cond], rotation=90)
        axc.set_yticks([])
        axc.tick_params(length=0)
        for sp in axc.spines.values():
            sp.set_visible(False)

    # ---- heatmap -------------------------------------------------------------
    axh = add(x_heat, y_heat, heat_w, heat_h)
    scale = profile["scale"]
    default_cmap, vmin, vmax = (S.DIVERGING, -2, 2) if scale == "zscore" else (S.SEQUENTIAL, None, None)
    if scale == "minmax":
        vmin, vmax = 0, 1
    im = axh.imshow(Z.to_numpy(dtype=float), aspect="auto", cmap=cmap or default_cmap, vmin=vmin, vmax=vmax,
                    interpolation="nearest")
    for i in range(1, n_c):
        axh.axvline(i - 0.5, color="white", lw=0.8)
    for i in range(1, n_r):
        axh.axhline(i - 0.5, color="white", lw=0.8)
    if show_values:  # the raw medians, in the display scale
        Mo = M.iloc[order][cols].to_numpy()
        for i in range(n_r):
            for j in range(n_c):
                axh.text(j, i, f"{Mo[i, j]:.0f}", ha="center", va="center", fontsize=fs - 2.5, color=S.INK)
    axh.set_xticks(range(n_c), cols, rotation=90)
    axh.yaxis.tick_right()
    axh.set_yticks(range(n_r), row_labels)
    axh.tick_params(length=0, pad=2)
    for sp in axh.spines.values():
        sp.set_visible(False)

    # ---- colour bar ----------------------------------------------------------
    cb_w = min(heat_w, max(30.0, 0.6 * heat_w))
    cax = add(x_heat, y_cbar, cb_w, cbar_h)
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.outline.set_visible(False)
    if scale == "zscore":
        cb.set_ticks([-2, -1, 0, 1, 2])
    cb.ax.tick_params(length=2, labelsize=fs - 1)
    cb.set_label({"zscore": "median, z-score across samples", "minmax": "median, scaled 0-1 across samples"}
                 .get(scale, "median"), fontsize=fs - 0.5)

    # ---- cells per sample ----------------------------------------------------
    axs = add(x_bar, y_heat, bar_w, heat_h)
    axs.barh(range(n_r), profile["n_cells"].iloc[order].to_numpy(), height=0.7,
             color=bar_color or S.INK_SECONDARY, ec="none")
    axs.set_ylim(n_r - 0.5, -0.5)
    axs.set_xlabel("cells")
    axs.tick_params(axis="y", left=False, labelleft=False)
    axs.spines["left"].set_visible(False)
    axs.xaxis.set_major_locator(plt.MaxNLocator(3))
    S.detach_axes(axs, left=False)

    # ---- legend and title ----------------------------------------------------
    if has_cond:
        axl = add(x_leg, y_heat, leg_w, heat_h)
        axl.axis("off")
        handles = [Patch(fc=c, ec="none", label=str(k)) for k, c in cmap_c.items()]
        axl.legend(handles=handles, title=cond, loc="upper left", bbox_to_anchor=(0, 1), frameon=False,
                   borderaxespad=0)
    pop = title if title is not None else " + ".join(map(str, profile["population"]))
    fig.text(x0 / W, (H - 2.0) / H, pop, ha="left", va="top", fontsize=plt.rcParams["axes.titlesize"],
             fontweight="bold")
    if show_stats and profile["ari"] is not None:
        fig.text(x0 / W, (H - 7.5) / H,
                 f"dendrogram vs {cond}: ARI = {profile['ari']:.2f}, permutation p = {profile['p_perm']:.2f}",
                 ha="left", va="top", fontsize=fs - 1, color=S.INK_SECONDARY)
    return fig


def plot_dotplot(adata, key: str, markers: list[str], layer: str | None = "transformed", thresholds: dict | None = None,
                 cmap=None):
    """Dot plot: colour = scaled median expression, size = % of cells above the
    marker's Otsu threshold (an automatic positive/negative cut)."""
    layer = layer if (layer and layer in adata.layers) else None
    med = _scale(C.cluster_medians(adata, key, markers, layer), "minmax")
    frac = C.fraction_positive(adata, key, markers, layer, thresholds).reindex(med.index)
    n_r, n_c = med.shape
    fig, ax = S.figure(min(180, 40 + 6 * n_c), 22 + 5 * n_r)
    yy, xx = np.meshgrid(np.arange(n_r), np.arange(n_c), indexing="ij")
    sc_ = ax.scatter(xx.ravel(), yy.ravel(), s=4 + 70 * frac.to_numpy().ravel(), c=med.to_numpy().ravel(),
                     cmap=cmap or S.SEQUENTIAL, vmin=0, vmax=1, ec=S.GRID, lw=0.3)
    ax.set_xticks(range(n_c), med.columns, rotation=90)
    ax.set_yticks(range(n_r), med.index.astype(str))
    ax.set_xlim(-0.6, n_c - 0.4)
    ax.set_ylim(n_r - 0.4, -0.6)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = plt.colorbar(sc_, ax=ax, shrink=0.35, aspect=10, pad=0.01)
    cb.outline.set_visible(False)
    cb.set_label("Scaled median")
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], ls="", marker="o", ms=np.sqrt(4 + 70 * f), mfc=S.NEUTRAL, mec="none", label=f"{int(100 * f)}%")
          for f in (0.25, 0.5, 1.0)]
    ax.legend(handles=hs, title="% positive", loc="upper left", bbox_to_anchor=(1.0, 0.35))
    return fig


def plot_confusion(table: pd.DataFrame, title: str = "", scores: dict | None = None, cmap=None):
    """Rows = clusters, columns = manual populations, value = fraction of the cluster."""
    n_r, n_c = table.shape
    fig, ax = S.figure(min(180, 40 + 6 * n_c), 26 + 4.6 * n_r)
    order = table.to_numpy().argmax(axis=1).argsort(kind="stable")
    T = table.iloc[order]
    im = ax.imshow(T.to_numpy(), aspect="auto", cmap=cmap or S.SEQUENTIAL, vmin=0, vmax=1, interpolation="nearest")
    for i in range(n_r):
        for j in range(n_c):
            v = T.iat[i, j]
            if v >= 0.1:
                ax.text(j, i, f"{100 * v:.0f}", ha="center", va="center", fontsize=plt.rcParams["font.size"] - 2,
                        color="white" if v > 0.55 else S.INK)
    ax.set_xticks(range(n_c), T.columns, rotation=90)
    ax.set_yticks(range(n_r), T.index.astype(str))
    ax.set_xlabel(T.columns.name or "FlowJo population")
    ax.set_ylabel(T.index.name or "cluster")
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    t = title
    if scores:
        t = f"{title}  ARI = {scores['ARI']:.2f}, NMI = {scores['NMI']:.2f}".strip()
    ax.set_title(t, loc="left")
    cb = plt.colorbar(im, ax=ax, shrink=0.4, aspect=12, pad=0.01)
    cb.outline.set_visible(False)
    cb.set_label("Fraction of cluster")
    return fig


def plot_kmeans_scan(scan: pd.DataFrame, chosen: int | None = None, color: str | None = None):
    """Elbow (inertia) and silhouette versus k, side by side (never on a dual axis)."""
    fig, (a1, a2) = S.figure("single", 48, 1, 2)
    a1.plot(scan["k"], scan["inertia"], color=color or S.CATEGORICAL[0], marker="o", ms=3)
    a1.set_xlabel("k")
    a1.set_ylabel("Inertia (within-cluster SS)")
    a1.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    a2.plot(scan["k"], scan["silhouette"], color=color or S.CATEGORICAL[0], marker="o", ms=3)
    a2.set_xlabel("k")
    a2.set_ylabel("Silhouette score")
    for ax in (a1, a2):
        if chosen is not None:
            ax.axvline(chosen, color=S.INK_SECONDARY, lw=0.6, ls=(0, (3, 2)))
        ax.set_xticks(scan["k"].to_numpy()[::2])
        S.detach_axes(ax)
    return fig
