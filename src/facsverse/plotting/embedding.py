"""Embedding plots (PCA / UMAP / t-SNE / PHATE) in the facsverse style."""
from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import style as S

BASIS_LABEL = {"X_pca": "PC", "X_umap": "UMAP", "X_tsne": "t-SNE", "X_phate": "PHATE", "X_pca_harmony": "PC"}


def _embedding(adata, basis: str) -> np.ndarray:
    """First two columns of ``adata.obsm[basis]``, with a helpful error if it is missing."""
    if basis not in adata.obsm:
        have = [k for k in adata.obsm if k.startswith("X_")]
        hint = (" t-SNE and PHATE are computed on the smaller subsample: pass `slow`, not `fast`."
                if basis in ("X_tsne", "X_phate") else "")
        raise KeyError(f"{basis!r} is not in this object (it has {have}).{hint}")
    return np.asarray(adata.obsm[basis])[:, :2]


def _point_size(n: int) -> float:
    return float(np.clip(120000 / max(n, 1), 0.3, 6))


def plot_embedding(
    adata,
    basis: str = "X_umap",
    color: str | None = None,
    ax=None,
    layer: str | None = "transformed",
    size: float | None = None,
    legend: str = "auto",
    title: str | None = None,
    cmap=S.SEQUENTIAL_NEUTRAL_START,
    vrange: tuple[float, float] = (1, 99),
    max_legend: int = 60,
    label_min_frac: float = 0.01,
    on_data: bool | None = None,
    seed: int = 0,
    rasterized: bool = True,
    panel_mm: float = 80,
):
    """Scatter of an embedding coloured by an obs column or a marker.

    * categorical: fixed palette (``adata.uns[f'{color}_colors']``), legend on
      the right; with more than 8 categories labels are also written on the
      plot at each category's median position (colour never identifies alone).
    * continuous / marker: one-hue sequential colormap clipped to the
      1st–99th percentile.
    Points are drawn in random order so that no group hides another.

    Without ``ax`` a new figure is made with a square ``panel_mm`` plot plus
    room for the legend; use ``ax.figure`` to save it.
    """
    if not basis.startswith("X_"):
        basis = f"X_{basis}"
    if ax is None:
        ax = _standalone_axes(adata, color, legend, max_legend, panel_mm)
    E = _embedding(adata, basis)
    n = E.shape[0]
    order = np.random.default_rng(seed).permutation(n)
    s = size or _point_size(n)
    label = BASIS_LABEL.get(basis, basis.replace("X_", "").upper())
    if color is None:
        ax.scatter(E[order, 0], E[order, 1], s=s, c=S.CATEGORICAL[0], lw=0, rasterized=rasterized)
    elif color in adata.obs and (hasattr(adata.obs[color], "cat") or adata.obs[color].dtype == object):
        if not hasattr(adata.obs[color], "cat"):
            adata.obs[color] = adata.obs[color].astype("category")
        cmap_d = S.colors_for(adata, color)
        vals = adata.obs[color].to_numpy()
        cols = np.array([cmap_d.get(v, S.NEUTRAL) for v in vals])
        ax.scatter(E[order, 0], E[order, 1], s=s, c=cols[order], lw=0, rasterized=rasterized)
        cats = [c for c in adata.obs[color].cat.categories if (vals == c).any()]
        if legend == "auto":
            legend = "right" if len(cats) <= max_legend else "none"
        if legend == "right":
            S.legend_outside(ax, S.category_handles({c: cmap_d[c] for c in cats}), cats, title=color,
                             ncol=_legend_ncol(len(cats)))
        if on_data is None:
            on_data = len(cats) > len(S.CATEGORICAL) or legend == "on data"
        if on_data:
            _label_on_data(ax, E, vals, cats, n, label_min_frac)
    else:
        if color in adata.var_names:
            j = adata.var_names.get_loc(color)
            X = adata.layers[layer] if layer and layer in adata.layers else adata.X
            v = np.asarray(X[:, j]).ravel()
        else:
            v = adata.obs[color].to_numpy(dtype=float)
        lo, hi = np.nanpercentile(v, vrange)
        o2 = np.argsort(v)  # high values on top for markers
        sc_ = ax.scatter(E[o2, 0], E[o2, 1], s=s, c=v[o2], cmap=cmap, vmin=lo, vmax=hi, lw=0, rasterized=rasterized)
        cb = plt.colorbar(sc_, ax=ax, shrink=0.5, aspect=14, pad=0.01)
        cb.outline.set_visible(False)
        cb.ax.tick_params(length=2, labelsize=plt.rcParams["font.size"] - 1.5)
        cb.set_ticks([lo, hi], labels=["low", "high"])
    S.embedding_axes(ax, label)
    ax.set_title(title if title is not None else (color or ""), loc="left")
    return ax


def _legend_ncol(n: int) -> int:
    """Legend columns: at most ~16 rows per column."""
    return max(1, math.ceil(n / 16))


def _standalone_axes(adata, color, legend, max_legend, panel_mm):
    """A figure whose plot area stays ``panel_mm`` square, widened for the legend."""
    extra = 0.0
    if color is not None and color in adata.obs and (hasattr(adata.obs[color], "cat") or adata.obs[color].dtype == object):
        cats = [str(c) for c in pd.unique(adata.obs[color].dropna())]
        if legend == "right" or (legend == "auto" and len(cats) <= max_legend):
            ncol = _legend_ncol(len(cats))
            char_mm = 0.62 * plt.rcParams["font.size"] * 25.4 / 72  # ~ width of one character
            longest = max([len(c) for c in cats] + [len(str(color))])
            extra = ncol * (longest * char_mm + 8)
    elif color is not None:
        extra = 12  # colourbar
    fig = plt.figure(figsize=((panel_mm + extra + 6) * S.MM, (panel_mm + 10) * S.MM))
    w, h = fig.get_size_inches()
    m = 5 * S.MM
    return fig.add_axes([m / w, m / h, panel_mm * S.MM / w, panel_mm * S.MM / h])


def _label_on_data(ax, E, vals, cats, n, min_frac, min_sep: float = 0.07):
    """Write category names at their median position, largest first, skipping
    labels that would land within ``min_sep`` (axis fraction) of a placed one."""
    span = np.ptp(E, axis=0)
    span[span == 0] = 1
    sizes = {c: int((vals == c).sum()) for c in cats}
    placed: list[np.ndarray] = []
    for c in sorted(cats, key=lambda c: -sizes[c]):
        if sizes[c] < max(20, min_frac * n) or str(c) in ("ungated", "other", "overlapping gates"):
            continue
        m = vals == c
        p = np.array([np.median(E[m, 0]), np.median(E[m, 1])])
        if any(np.all(np.abs((p - q) / span) < [min_sep * 1.8, min_sep]) for q in placed):
            continue
        placed.append(p)
        ax.text(p[0], p[1], str(c), ha="center", va="center", fontsize=plt.rcParams["font.size"] - 1,
                color=S.INK, bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.75))


def plot_embedding_grid(adata, basis: str, colors: list[str], ncols: int = 3, panel_mm: float = 58, **kw):
    n = len(colors)
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * panel_mm * 1.25 * S.MM, nrows * panel_mm * S.MM),
                             layout="constrained", squeeze=False)
    for ax, c in zip(axes.ravel(), colors):
        plot_embedding(adata, basis, c, ax=ax, **kw)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    return fig


def plot_markers(adata, basis: str, markers: list[str], ncols: int = 5, panel_mm: float = 34, layer="transformed", **kw):
    """Small multiples: one panel per marker, shared style, compact colourbars."""
    n = len(markers)
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * panel_mm * S.MM, nrows * panel_mm * S.MM),
                             layout="constrained", squeeze=False)
    for ax, m in zip(axes.ravel(), markers):
        plot_embedding(adata, basis, m, ax=ax, layer=layer, **kw)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    return fig


def plot_density_by(adata, basis: str, groupby: str, ncols: int | None = None, panel_mm: float = 70,
                    bins: int = 150, seed: int = 0):
    """One panel per level of ``groupby``: all cells in grey, the level's cells as a density.

    Good for comparing conditions or tissues without overplotting.
    """
    if not basis.startswith("X_"):
        basis = f"X_{basis}"
    E = _embedding(adata, basis)
    levels = list(adata.obs[groupby].cat.categories) if hasattr(adata.obs[groupby], "cat") else sorted(adata.obs[groupby].unique())
    levels = [l for l in levels if (adata.obs[groupby] == l).any()]
    ncols = ncols or min(len(levels), 4)
    nrows = math.ceil(len(levels) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * panel_mm * S.MM, nrows * panel_mm * S.MM),
                             layout="constrained", squeeze=False)
    xr = np.percentile(E[:, 0], [0.2, 99.8])
    yr = np.percentile(E[:, 1], [0.2, 99.8])
    s = _point_size(len(E)) * 0.6
    label = BASIS_LABEL.get(basis, basis)
    from .gating import density_scatter
    for ax, l in zip(axes.ravel(), levels):
        m = (adata.obs[groupby] == l).to_numpy()
        ax.scatter(E[:, 0], E[:, 1], s=s, c="#e9e8e4", lw=0, rasterized=True)
        density_scatter(ax, E[m, 0], E[m, 1], bins=bins, s=s, xlim=tuple(xr), ylim=tuple(yr))
        ax.set_xlim(*xr)
        ax.set_ylim(*yr)
        S.embedding_axes(ax, label)
        ax.set_title(f"{l}  (n = {m.sum():,})", loc="left")
    for ax in axes.ravel()[len(levels):]:
        ax.axis("off")
    return fig


def plot_pca_variance(adata, ax=None):
    """Variance explained by each cell-level PC, with the cumulative curve."""
    vr = np.asarray(adata.uns["pca"]["variance_ratio"])
    if ax is None:
        _, ax = S.figure(70, 50)
    x = np.arange(1, len(vr) + 1)
    ax.bar(x, 100 * vr, width=0.7, color=S.CATEGORICAL[0], ec="none", label="per PC")
    ax.plot(x, 100 * np.cumsum(vr), color=S.INK, lw=1, marker="o", ms=2.5, label="cumulative")
    ax.set_xlabel("Principal component")
    ax.set_ylabel("% variance explained")
    ax.set_xticks(x)
    ax.set_ylim(0, 100)
    ax.legend(loc="center right")
    S.detach_axes(ax)
    return ax


def plot_pca_loadings(adata, pcs=(1, 2), ax=None, n_top: int | None = None):
    """Heatmap of marker loadings on the first PCs (diverging colormap, 0 = grey)."""
    L = pd.DataFrame(adata.varm["PCs"], index=adata.var_names).iloc[:, : max(pcs)]
    L.columns = [f"PC{i + 1}" for i in range(L.shape[1])]
    if ax is None:
        _, ax = S.figure(60, 70)
    v = np.abs(L.to_numpy()).max()
    im = ax.imshow(L.to_numpy(), aspect="auto", cmap=S.DIVERGING, vmin=-v, vmax=v, interpolation="nearest")
    ax.set_yticks(range(L.shape[0]), L.index)
    ax.set_xticks(range(L.shape[1]), L.columns)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = plt.colorbar(im, ax=ax, shrink=0.5, aspect=12)
    cb.outline.set_visible(False)
    cb.set_label("Loading")
    return ax
