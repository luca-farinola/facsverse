"""QC figures: event yields, acquisition stability, marker ridges, sample-level PCA."""
from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .. import gating as G
from .. import qc as Q
from . import style as S
from .gating import short_sample_names


def _sample_order(adata, sort_by=None) -> list[str]:
    meta = adata.obs.groupby("sample_id", observed=True).first()
    cols = ["wsp_group"] + ([sort_by] if isinstance(sort_by, str) else list(sort_by or []))
    return list(meta.sort_values(cols).index)


# ----------------------------------------------------------------------
def _fmt_count(v, _=None) -> str:
    """Event counts as 500, 1.5K, 20K, 1.2M (never two ticks with the same label)."""
    if abs(v) >= 1e6:
        return f"{v / 1e6:.1f}".rstrip("0").rstrip(".") + "M"
    if abs(v) >= 1e3:
        return f"{v / 1e3:.1f}".rstrip("0").rstrip(".") + "K"
    return f"{v:.0f}"


def plot_event_counts(adata, gates: list[str] | None = None, sample_label=None, sort_by=None,
                      colors: dict | None = None, gate_colors: dict | None = None):
    """Left: events acquired per sample. Right: % of all events in key gates.

    ``colors`` = ``{WSP group: colour}`` for the bars, ``gate_colors`` =
    ``{gate name: colour}`` for the dots. Legends sit above the panels.
    """
    order = _sample_order(adata, sort_by)
    names = short_sample_names(adata, sample_label)
    counts = adata.uns["gate_counts"]
    total = counts.groupby("sample_id")["total_events"].first().reindex(order)
    groups = adata.obs.groupby("sample_id", observed=True)["wsp_group"].first().reindex(order)
    gcols = S.merge_colors(S.colors_for(adata, "wsp_group"), colors)
    gates = gates or ["Single Cells"]
    dcols = S.merge_colors({g: S.CATEGORICAL[i % 8] for i, g in enumerate(gates)}, gate_colors)
    fig, (a1, a2) = S.figure("double", 26 + 5 * len(order), 1, 2, gridspec_kw={"width_ratios": [1, 1.3]})
    y = np.arange(len(order))[::-1]
    a1.barh(y, total.values, height=0.7, color=[gcols[g] for g in groups], ec="none")
    a1.set_yticks(y, [names[s] for s in order])
    a1.set_xlabel("Events acquired")
    a1.xaxis.set_major_locator(plt.MaxNLocator(4))
    a1.xaxis.set_major_formatter(plt.FuncFormatter(_fmt_count))
    S.detach_axes(a1)
    S.legend_above(a1, S.category_handles({g: gcols[g] for g in pd.unique(groups)}, marker="s"),
                   [str(g) for g in pd.unique(groups)], title="WSP group")
    for gname in gates:
        sub = counts[counts["name"] == gname].groupby("sample_id")["pct_total"].sum().reindex(order)
        a2.scatter(sub.values, y, s=18, color=dcols[gname], ec="white", lw=0.4, label=gname, zorder=3)
        for xi, yi in zip(sub.values, y):
            a2.plot([0, xi], [yi, yi], color=S.GRID, lw=0.6, zorder=1)
    a2.set_yticks(y, [names[s] for s in order])
    a2.set_xlim(0, 100)
    a2.set_xlabel("% of all events")
    S.legend_above(a2, title="Gate")
    S.detach_axes(a2)
    return fig


# ----------------------------------------------------------------------
def plot_time_stability(adata, markers: list[str], samples: list[str] | None = None, n_bins: int = 40,
                        sample_label=None, ncols: int = 4, normalise: bool = True, colors: dict | None = None):
    """Median of each marker in consecutive acquisition-time bins, one line per sample.

    A flat line = stable acquisition. Jumps or drifts point to clogs or
    bubbles; flagged bins (> 4 MADs) are marked with a red tick.
    """
    samples = samples or _sample_order(adata)
    names = short_sample_names(adata, sample_label)
    panels = ["events"] + list(markers)
    nrows = math.ceil(len(panels) / ncols)
    fig, axes = S.figure("double", 34 * nrows + 10, nrows, ncols, squeeze=False, sharex=True)
    cols = S.merge_colors(S.color_map(samples), colors)   # colors = {sample_id: colour}
    for s in samples:
        b = Q.time_binned(adata, s, list(markers), n_bins=n_bins)
        flags = Q.flag_time_bins(b, list(markers))
        x = np.linspace(0, 100, len(b))
        for ax, p in zip(axes.ravel(), panels):
            v = b[p].to_numpy(float)
            if p == "events":
                v = 100 * v / v.mean()
            elif normalise:
                v = v - np.median(v)
            ax.plot(x, v, color=cols[s], lw=0.8, label=names[s])
            if flags.any():
                ax.scatter(x[flags.to_numpy()], v[flags.to_numpy()], marker="|", s=14, color="#d03b3b", lw=0.8, zorder=4)
    for ax, p in zip(axes.ravel(), panels):
        ax.set_title("Event rate (% of mean)" if p == "events" else f"{p} (Δ median)" if normalise else p, loc="left")
        S.detach_axes(ax, offset=3)
    for ax in axes.ravel()[len(panels):]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("Acquisition time (%)")
    h, l = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=min(len(l), 8), title="Sample")
    return fig


# ----------------------------------------------------------------------
def plot_ridges(adata, markers: list[str], gate=None, by: str | list[str] = "sample_id", color_by: str = "wsp_group",
                n_max: int = 20000, bins: int = 120, ncols: int = 5, sample_label=None, seed: int = 0,
                sort_by: str | list[str] | None = None, colors: dict | None = None):
    """Stacked histograms for every marker (ridge plot), one ridge per row.

    * ``by="sample_id"`` (default): one ridge per sample. ``sort_by`` orders
      the samples inside each tissue (e.g. ``"Group"``), so conditions sit
      together; ``color_by="Group"`` colours them by condition.
    * ``by=<obs column>`` or a list of columns (e.g. ``["wsp_group", "Group"]``):
      one ridge per level, pooling its samples. Every sample contributes the
      same number of cells (``n_max`` split between them), so one large
      sample cannot dominate its condition. Include ``"wsp_group"`` to keep
      tissues apart.

    Peaks that shift between samples of the same tissue suggest staining or
    instrument variation (batch effects) rather than biology.
    """
    ad = adata if gate is None else adata[G.gate_mask(adata, gate)]
    obs = ad.obs
    if by == "sample_id":
        row = obs["sample_id"].astype(str)
        order = [str(s) for s in _sample_order(ad, sort_by)]
        names = {str(k): v for k, v in short_sample_names(adata, sample_label).items()}
    else:
        cols = [by] if isinstance(by, str) else list(by)
        row = obs[cols[0]].astype(str)
        for c in cols[1:]:
            row = row + " · " + obs[c].astype(str)
        combos = obs[cols].drop_duplicates()
        combos = combos.sort_values(cols)  # categorical columns sort in category order
        order = [" · ".join(str(v) for v in r) for r in combos.itertuples(index=False)]
        names = {o: o for o in order}
    lvl = obs[color_by].astype(str).groupby(row.to_numpy()).agg(lambda v: v.iloc[0] if v.nunique() == 1 else "mixed")
    if (lvl == "mixed").any():
        import warnings
        warnings.warn(f"'{color_by}' is not constant within some ridges; they are drawn grey. "
                      f"Add '{color_by}' to `by` to split them.")
    if color_by == "wsp_group" and hasattr(adata.obs[color_by], "cat"):
        cmap = {str(k): v for k, v in S.colors_for(adata, color_by).items()}
    else:  # same colours as the sample PCA and abundance figures
        cmap = S.stable_color_map(obs[color_by].dropna())
    cmap = {str(k): v for k, v in S.merge_colors(cmap, colors).items()}   # colors = {color_by level: colour}
    lvl_color = lvl  # row -> colour level
    rng = np.random.default_rng(seed)
    codes = row.to_numpy()
    samples = obs["sample_id"].astype(str).to_numpy()
    take = {}
    for o in order:
        pos = np.flatnonzero(codes == o)
        if by == "sample_id" or not pos.size:
            take[o] = rng.choice(pos, min(n_max, pos.size), replace=False) if pos.size else pos
            continue
        per = max(1, n_max // len(np.unique(samples[pos])))  # equal cells per sample
        parts = []
        for s in np.unique(samples[pos]):
            p = pos[samples[pos] == s]
            parts.append(rng.choice(p, min(per, p.size), replace=False))
        take[o] = np.concatenate(parts)
    nrows = math.ceil(len(markers) / ncols)
    fig, axes = S.figure("double", 6 + nrows * max(30, 8 + 4.2 * len(order)), nrows, ncols, squeeze=False)
    for ax, m in zip(axes.ravel(), markers):
        j = ad.var_names.get_loc(m)
        allv = np.concatenate([np.asarray(ad.X[take[o], j]).ravel() for o in order])
        lo, hi = np.nanpercentile(allv, [0.5, 99.8])
        edges = np.linspace(lo, hi, bins + 1)
        mids = 0.5 * (edges[1:] + edges[:-1])
        for i, o in enumerate(order[::-1]):
            v = np.asarray(ad.X[take[o], j]).ravel()
            h, _ = np.histogram(v, edges)
            h = h / max(h.max(), 1) * 1.6
            c = cmap.get(lvl_color[o], S.NEUTRAL)
            ax.fill_between(mids, i, i + h, color=c, alpha=0.55, lw=0, zorder=2 * (len(order) - i))
            ax.plot(mids, i + h, color="white", lw=0.8, zorder=2 * (len(order) - i) + 1)
            ax.plot(mids, i + h, color=c, lw=0.6, zorder=2 * (len(order) - i) + 1)
        ax.set_yticks(np.arange(len(order)), [names[o] for o in order[::-1]])
        ax.set_title(m, loc="left")
        ax.set_xlim(lo, hi)
        from .. import scales
        scales.apply_ticks(ax, adata, x=m)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_position(("outward", 3))
    for ax in axes.ravel()[len(markers):]:
        ax.axis("off")
    shown = [k for k in cmap if k in set(lvl_color)]
    if len(shown) > 1:
        fig.legend(handles=S.category_handles({k: cmap[k] for k in shown}), title=color_by,
                   loc="outside upper right", ncol=len(shown), frameon=False)
    return fig


# ----------------------------------------------------------------------
def plot_sample_pca(res: dict, color_by: str | None = None, title: str | None = None, n_loadings: int = 8,
                    show_loadings: bool = False, colors: dict | None = None, color: str | None = None):
    """Samples in PC1–PC2 (labelled) and the variance explained per PC; with
    ``show_loadings=True`` a third panel shows the ``n_loadings`` features
    that weigh most on PC1 (the full table is in ``res["loadings"]``).

    Each dot is one sample unit (e.g. a mouse). Samples close together have a
    similar overall phenotype; a separation that follows processing day,
    plate or tissue instead of biology indicates a batch effect.

    ``colors={level of color_by: colour}`` changes the dot colours (e.g.
    ``{"Control": "#8a8985", "Treated": "#d03b3b"}``); ``color`` is the colour
    of the dots without ``color_by`` and of the variance bars.
    """
    sc_ = res["scores"]
    ev = res["explained"]
    ratios = [1.25, 0.7, 1] if show_loadings else [1.4, 0.6]
    fig, axes = S.figure("double" if show_loadings else "onehalf", 62, 1, len(ratios),
                         gridspec_kw={"width_ratios": ratios})
    ax = axes[0]
    if color_by is not None and color_by in sc_:
        cmap = S.merge_colors(S.stable_color_map(sc_[color_by]), colors)
        cats = list(cmap)
        for c in cats:
            m = sc_[color_by].astype(str) == str(c)
            ax.scatter(sc_.loc[m, "PC1"], sc_.loc[m, "PC2"], s=34, color=cmap[c], ec="white", lw=0.6, label=c, zorder=3)
        S.legend_outside(ax, title=color_by)
    else:
        ax.scatter(sc_["PC1"], sc_["PC2"], s=34, color=color or S.CATEGORICAL[0], ec="white", lw=0.6, zorder=3)
    for _, r in sc_.iterrows():
        ax.annotate(r["label"], (r["PC1"], r["PC2"]), xytext=(4, 3), textcoords="offset points",
                    fontsize=plt.rcParams["font.size"] - 1, color=S.INK_SECONDARY)
    ax.axhline(0, color=S.GRID, lw=0.5, zorder=0)
    ax.axvline(0, color=S.GRID, lw=0.5, zorder=0)
    ax.set_xlabel(f"PC1 ({100 * ev[0]:.0f}% variance)")
    ax.set_ylabel(f"PC2 ({100 * ev[1]:.0f}% variance)" if len(ev) > 1 else "PC2")
    ax.margins(0.18)
    S.detach_axes(ax)
    ax.set_title(title or f"Sample-level PCA ({res['feature_type']})", loc="left")

    ax = axes[1]
    ax.bar(np.arange(1, len(ev) + 1), 100 * ev, width=0.65, color=color or S.CATEGORICAL[0], ec="none")
    ax.set_xticks(np.arange(1, len(ev) + 1), [str(i) for i in range(1, len(ev) + 1)])
    ax.set_xlabel("Principal component")
    ax.set_ylabel("% variance explained")
    S.detach_axes(ax)
    S.categorical_axis(ax, "x")
    if not show_loadings:
        return fig

    ax = axes[2]
    L = res["loadings"]
    top = L["PC1"].abs().sort_values(ascending=False).index[:n_loadings]
    y = np.arange(len(top))[::-1]
    ax.barh(y + 0.18, L.loc[top, "PC1"], height=0.34, color=S.CATEGORICAL[0], label="PC1")
    if "PC2" in L:
        ax.barh(y - 0.18, L.loc[top, "PC2"], height=0.34, color=S.CATEGORICAL[1], label="PC2")
    ax.set_yticks(y, top)
    ax.axvline(0, color=S.INK, lw=0.6)
    ax.set_xlabel("Loading")
    S.legend_outside(ax)
    S.detach_axes(ax)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_title(f"Top {len(top)} features on PC1", loc="left")
    return fig


def plot_sample_clustermap(res: dict, color_by: str | None = None, method: str = "average",
                           colors: dict | None = None, cmap=None):
    """Hierarchical clustering of samples on their z-scored features (dendrogram + heatmap).

    ``colors={level of color_by: colour}`` for the strip, ``cmap`` for the heatmap.
    """
    from scipy.cluster.hierarchy import dendrogram, linkage

    M = res["matrix"]
    Z = (M - M.mean()) / M.std(ddof=1).replace(0, 1)
    link = linkage(Z.to_numpy(), method=method, metric="euclidean")
    labels = res["scores"].loc[Z.index, "label"].astype(str).tolist()
    n_s, n_f = Z.shape
    fig = plt.figure(figsize=(min(180, 40 + 6 * n_f) * S.MM, (34 + 5 * n_s) * S.MM), layout="constrained")
    gs = fig.add_gridspec(2 if color_by else 1, 3, width_ratios=[0.6, 0.12 if color_by else 0.001, 6],
                          height_ratios=[1, 0.0001] if color_by else [1])
    axd = fig.add_subplot(gs[0, 0])
    dn = dendrogram(link, orientation="left", ax=axd, color_threshold=0, above_threshold_color=S.INK_SECONDARY,
                    no_labels=True)
    axd.axis("off")
    order = dn["leaves"][::-1]
    axh = fig.add_subplot(gs[0, 2])
    vmax = np.nanmax(np.abs(Z.to_numpy()))
    im = axh.imshow(Z.to_numpy()[order], aspect="auto", cmap=cmap or S.DIVERGING, vmin=-vmax, vmax=vmax,
                    interpolation="nearest")
    axh.set_yticks(range(n_s), [labels[i] for i in order])
    axh.set_xticks(range(n_f), Z.columns, rotation=90)
    axh.tick_params(length=0)
    for sp in axh.spines.values():
        sp.set_visible(False)
    axh.yaxis.tick_right()
    if color_by:
        axc = fig.add_subplot(gs[0, 1])
        vals = res["scores"].loc[Z.index, color_by].astype(str).to_numpy()[order]
        cmap_c = {str(k): v for k, v in S.merge_colors(S.stable_color_map(res["scores"][color_by]), colors).items()}
        axc.imshow(np.array([[i] for i in range(n_s)]), aspect="auto",
                   cmap=S.discrete_cmap([cmap_c[v] for v in vals]), interpolation="nearest")
        axc.set_xticks([])
        axc.set_yticks([])
        for sp in axc.spines.values():
            sp.set_visible(False)
        axh.legend(handles=S.category_handles(cmap_c, marker="s"), title=color_by, loc="upper left",
                   bbox_to_anchor=(1.12, 1.0))
    cb = fig.colorbar(im, ax=axh, location="bottom", shrink=0.35, aspect=12, pad=0.02)
    cb.set_label("z-score across samples")
    cb.outline.set_visible(False)
    return fig
