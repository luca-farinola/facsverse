"""Population-frequency figures: stacked bars and per-population condition plots."""
from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import style as S


def plot_stacked_bars(freq: pd.DataFrame, colors: dict | None = None, sample_key: str = "sample_id",
                      label: str | list[str] | None = None, sort_by: list[str] | None = None, facet: str | None = "wsp_group",
                      min_pct: float = 0.0):
    """Composition of every sample (bars sum to 100 %), one facet per tissue/group.

    Populations below ``min_pct`` in every sample are folded into 'other'.
    Segments are separated by thin white gaps; the legend lists populations in
    stacking order.
    """
    f = freq.copy()
    if min_pct > 0:
        small = f.groupby("population", observed=True)["percent"].max() < min_pct
        f.loc[f["population"].isin(small[small].index), "population"] = "other"
        f = f.groupby([c for c in f.columns if c not in ("percent", "count")], observed=True, as_index=False)[["percent", "count"]].sum()
    pops = list(f.groupby("population", observed=True)["percent"].mean().sort_values(ascending=False).index)
    if "other" in pops:
        pops.remove("other")
        pops.append("other")
    colors = colors or S.color_map(pops)
    facets = [None] if facet is None else list(pd.unique(f[facet]))
    fig, axes = S.figure("double", 70, 1, len(facets), squeeze=False, sharey=True)
    for ax, fc in zip(axes.ravel(), facets):
        sub = f if fc is None else f[f[facet] == fc]
        wide = sub.pivot_table(index=sample_key, columns="population", values="percent", observed=True).fillna(0)
        meta = sub.drop_duplicates(sample_key).set_index(sample_key)
        order = list(meta.sort_values(sort_by).index) if sort_by else list(wide.index)
        wide = wide.reindex(order)
        x = np.arange(len(order))
        bottom = np.zeros(len(order))
        for p in pops:
            if p not in wide:
                continue
            v = wide[p].to_numpy()
            ax.bar(x, v, bottom=bottom, width=0.75, color=colors.get(p, S.NEUTRAL), ec="white", lw=0.5, label=p)
            bottom += v
        if label is None:
            labs = [str(s).split(" ")[0] for s in order]
        else:
            cols = [label] if isinstance(label, str) else label
            labs = [" ".join(str(meta.loc[s, c]) for c in cols) for s in order]
        ax.set_xticks(x, labs, rotation=90)
        ax.set_ylim(0, 100)
        ax.set_title(str(fc) if fc is not None else "", loc="left")
        S.detach_axes(ax)
        S.categorical_axis(ax, "x")
    axes.ravel()[0].set_ylabel("% of cells")
    h, l = axes.ravel()[0].get_legend_handles_labels()
    S.legend_outside(axes.ravel()[-1], h[::-1], l[::-1], title="Population", ncol=1 if len(pops) <= 18 else 2)
    return fig


def plot_abundance_boxes(freq: pd.DataFrame, compare_by: str, populations: list[str] | None = None,
                         within: str | None = "wsp_group", stats: pd.DataFrame | None = None, ncols: int = 5,
                         label_points: str | None = None, panel_mm: float = 34):
    """One small panel per population: per-sample % as dots over a thin box, per condition.

    With small n every animal is shown; the box only summarises. Adjusted p
    values from :func:`facsverse.abundance.compare_groups` are printed when given.
    """
    pops = populations or list(freq.groupby("population", observed=True)["percent"].mean().sort_values(ascending=False).index)
    cmap = S.stable_color_map(freq[compare_by].dropna())
    levels = list(cmap)
    facets = [None] if within is None else list(pd.unique(freq[within]))
    panels = [(p, w) for w in facets for p in pops]
    nrows = math.ceil(len(panels) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * panel_mm * S.MM, nrows * panel_mm * 1.05 * S.MM),
                             layout="constrained", squeeze=False)
    rng = np.random.default_rng(0)
    for ax, (p, w) in zip(axes.ravel(), panels):
        sub = freq[(freq["population"] == p) & ((freq[within] == w) if w is not None else True)]
        for i, lv in enumerate(levels):
            v = sub.loc[sub[compare_by].astype(str) == lv, "percent"].to_numpy(float)
            if v.size == 0:
                continue
            if v.size >= 3:
                ax.boxplot([v], positions=[i], widths=0.5, showfliers=False, patch_artist=True,
                           boxprops=dict(facecolor="none", edgecolor=S.INK_SECONDARY, lw=0.6),
                           medianprops=dict(color=S.INK, lw=0.9), whiskerprops=dict(color=S.INK_SECONDARY, lw=0.6),
                           capprops=dict(color=S.INK_SECONDARY, lw=0.6))
            else:
                ax.plot([i - 0.22, i + 0.22], [v.mean()] * 2, color=S.INK, lw=0.9)
            jx = i + rng.uniform(-0.12, 0.12, v.size)
            ax.scatter(jx, v, s=16, color=cmap[lv], ec="white", lw=0.5, zorder=3)
            if label_points:
                labs = sub.loc[sub[compare_by].astype(str) == lv, label_points].astype(str).to_numpy()
                for xx, yy, t in zip(jx, v, labs):
                    ax.annotate(t, (xx, yy), xytext=(3, 0), textcoords="offset points", va="center",
                                fontsize=plt.rcParams["font.size"] - 2, color=S.INK_SECONDARY)
        ax.set_xticks(range(len(levels)), levels, rotation=30, ha="right")
        ax.set_xlim(-0.6, len(levels) - 0.4)
        ax.set_ylim(bottom=0)
        ttl = p if w is None else f"{p} · {w}"
        if stats is not None and not stats.empty:
            hit = stats[(stats["population"] == p) & ((stats[within] == w) if w is not None and within in stats else True)]
            if len(hit):
                q = hit["p_adj"].iloc[0]
                ttl += f"\np.adj = {q:.2g}" + (" (low n)" if bool(hit["low_n"].iloc[0]) else "")
        ax.set_title(ttl, loc="left", fontsize=plt.rcParams["font.size"] - 0.5)
        S.detach_axes(ax, offset=3)
        S.categorical_axis(ax, "x", offset=3)
    for ax in axes.ravel()[len(panels):]:
        ax.axis("off")
    for row in axes:
        row[0].set_ylabel("% of cells")
    return fig
