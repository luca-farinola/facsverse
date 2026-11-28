"""Population-frequency figures: stacked bars and per-population condition plots."""
from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import style as S


def _levels(values: pd.Series) -> list:
    """Category order if categorical, else sorted unique values."""
    if hasattr(values, "cat"):
        return [c for c in values.cat.categories if (values == c).any()]
    return sorted(pd.unique(values.dropna()), key=str)


def plot_stacked_bars(freq: pd.DataFrame, colors: dict | None = None, sample_key: str = "sample_id",
                      label: str | list[str] | None = None, sort_by: list[str] | None = None, facet: str | None = "wsp_group",
                      min_pct: float = 0.0, group_by: str | None = None, mean: bool = False,
                      gap: float = 0.6, panel_mm: float | None = None, height_mm: float = 70):
    """Composition of every sample (bars sum to 100 %), one facet per tissue/group.

    Populations below ``min_pct`` in every sample are folded into 'other'.
    Segments are separated by thin white gaps; the legend lists populations in
    stacking order.

    ``group_by`` (e.g. the condition column) puts the samples of each level
    next to each other, with a ``gap`` between levels and the level name over
    its bars. With ``mean=True`` each level is a single bar: the mean
    composition of its samples (n given under the bar).
    """
    if mean and group_by is None:
        raise ValueError("mean=True needs group_by (the column whose levels are averaged).")
    f = freq.copy()
    if min_pct > 0:
        small = f.groupby("population", observed=True)["percent"].max() < min_pct
        f.loc[f["population"].isin(small[small].index), "population"] = "other"
        f = f.groupby([c for c in f.columns if c not in ("percent", "count")], observed=True, as_index=False)[["percent", "count"]].sum()
    pops = list(f.groupby("population", observed=True)["percent"].mean().sort_values(ascending=False).index)
    if "other" in pops:
        pops.remove("other")
        pops.append("other")
    colors = S.merge_colors(S.color_map(pops), colors)   # colors = {population: colour}, others automatic
    facets = [None] if facet is None else list(pd.unique(f[facet]))
    groups_all = _levels(f[group_by]) if group_by else [None]
    n_bars = max(
        (len(groups_all) if mean else (f if fc is None else f[f[facet] == fc])[sample_key].nunique())
        for fc in facets
    )
    if panel_mm is None:
        width = "double"
    else:
        width = len(facets) * panel_mm + 40  # + y label and legend
    fig, axes = S.figure(width, height_mm, 1, len(facets), squeeze=False, sharey=True)
    for ax, fc in zip(axes.ravel(), facets):
        sub = f if fc is None else f[f[facet] == fc]
        wide = sub.pivot_table(index=sample_key, columns="population", values="percent", observed=True).fillna(0)
        meta = sub.drop_duplicates(sample_key).set_index(sample_key)

        # bars: (x position, sample ids in the bar, tick label) ------------
        bars, blocks, x0 = [], [], 0.0
        groups = [g for g in groups_all if g is None or (meta[group_by] == g).any()]
        for g in groups:
            m = meta if g is None else meta[meta[group_by] == g]
            order = list(m.sort_values(sort_by).index) if sort_by else list(m.index)
            if mean:
                bars.append((x0, order, f"{g}\n(n = {len(order)})"))
                blocks.append((g, x0, x0))
                x0 += 1 + gap * 0.5
                continue
            start = x0
            for s in order:
                if label is None:
                    lab = str(s).split(" ")[0]
                else:
                    cols = [label] if isinstance(label, str) else label
                    lab = " ".join(str(meta.loc[s, c]) for c in cols)
                bars.append((x0, [s], lab))
                x0 += 1
            blocks.append((g, start, x0 - 1))
            x0 += gap

        x = np.array([b[0] for b in bars])
        vals = pd.DataFrame([wide.loc[b[1]].mean() for b in bars]).fillna(0)
        bottom = np.zeros(len(bars))
        for p in pops:
            if p not in vals:
                continue
            v = vals[p].to_numpy()
            ax.bar(x, v, bottom=bottom, width=0.75, color=colors.get(p, S.NEUTRAL), ec="white", lw=0.5, label=p)
            bottom += v
        ticks = [b[2] for b in bars]
        ax.set_xticks(x, ticks, rotation=0 if mean or max(len(t) for t in ticks) <= 4 else 90)
        ax.set_xlim(-0.6, max(x0 - (gap * 0.5 if mean else gap), 1) - 0.4)
        ax.set_ylim(0, 100)
        if group_by and not mean:
            for g, a, b in blocks:
                ax.plot([a - 0.38, b + 0.38], [102, 102], color=S.INK, lw=0.6, clip_on=False)
                ax.text((a + b) / 2, 103.5, str(g), ha="center", va="bottom", clip_on=False)
            ax.set_title(str(fc) if fc is not None else "", loc="left", pad=14)
        else:
            ax.set_title(str(fc) if fc is not None else "", loc="left")
        S.detach_axes(ax)
        S.categorical_axis(ax, "x")
    axes.ravel()[0].set_ylabel("% of cells")
    h, l = axes.ravel()[0].get_legend_handles_labels()
    # as many legend columns as needed to fit the figure height (~4.2 mm per row)
    rows_fit = max(1, int((height_mm - 14) / 4.2))
    S.legend_outside(axes.ravel()[-1], h[::-1], l[::-1], title="Population", ncol=math.ceil(len(h) / rows_fit))
    return fig


def _match_populations(freq: pd.DataFrame, populations) -> list:
    """Map the requested populations onto the names in ``freq``, comparing as text
    (so ``7`` finds FlowSOM cluster ``"7"``); unknown names raise an error."""
    if isinstance(populations, (str, int, np.integer)):
        populations = [populations]
    by_text = {str(p): p for p in pd.unique(freq["population"])}
    missing = [p for p in populations if str(p) not in by_text]
    if missing:
        raise ValueError(f"Population(s) {missing} not in the table. Available: {sorted(by_text, key=str)}")
    return [by_text[str(p)] for p in populations]


def _panels(freq: pd.DataFrame, pops: list, within: str | None, value: str) -> list[tuple]:
    """The (population, facet) panels to draw: only those with a value in at least
    one sample, so a gate that does not exist in a tissue (no rows, or NaN in
    every condition) gets no empty panel."""
    has = freq[np.isfinite(freq[value].to_numpy(float))]
    facets = [None] if within is None else list(pd.unique(freq[within]))
    panels = []
    for w in facets:
        present = set(has["population"] if w is None else has.loc[has[within] == w, "population"])
        panels += [(p, w) for p in pops if p in present]
    if not panels:
        raise ValueError(f"No values to plot: every requested population is empty ({value!r}).")
    return panels


def p_to_stars(p: float) -> str:
    """GraphPad-style significance label."""
    if p is None or not np.isfinite(p):
        return "n/a"
    for thr, s in ((1e-4, "****"), (1e-3, "***"), (1e-2, "**"), (0.05, "*")):
        if p < thr:
            return s
    return "ns"


def plot_abundance_bars(freq: pd.DataFrame, compare_by: str, populations: list[str] | None = None,
                        within: str | None = "wsp_group", stats: pd.DataFrame | None = None,
                        value: str = "percent", error: str = "sd", p_col: str = "p_adj", show_ns: bool = True,
                        annotate: str = "stars",
                        levels: list | None = None, colors: dict | None = None, ncols: int = 4,
                        panel_mm: float = 42, label_points: str | None = None, legend: bool = True,
                        seed: int = 0):
    """One panel per population: mean per condition as a bar, error bar, every sample as a dot.

    * ``value``: ``"percent"`` (of the cells passed to :func:`frequencies`) or
      ``"count"`` (events of that population acquired per sample – *not* an
      absolute count per animal unless equal volumes/beads were acquired).
    * ``error``: ``"sd"``, ``"sem"`` or ``None``.
    * ``stats``: the table from :func:`facsverse.abundance.compare_groups`;
      each of its comparisons is drawn as a bracket labelled with stars from
      ``p_col`` (``p_adj`` by default, ``p_value`` for unadjusted). ``show_ns``
      also draws the non-significant ones. ``annotate``: ``"stars"``,
      ``"p"`` (the p value itself) or ``"both"``.
    * ``levels`` sets the order of the conditions on the x axis.
    """
    from ..abundance import condition_levels

    if populations is not None:
        pops = _match_populations(freq, populations)
    else:
        pops = list(freq.groupby("population", observed=True)[value].mean().sort_values(ascending=False).index)
    levels = list(levels) if levels is not None else condition_levels(freq[compare_by])
    cmap = {str(k): v for k, v in S.merge_colors(S.stable_color_map(levels), colors).items()}
    panels = _panels(freq, pops, within, value)
    nrows = math.ceil(len(panels) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * panel_mm * S.MM, nrows * panel_mm * 1.15 * S.MM),
                             layout="constrained", squeeze=False)
    rng = np.random.default_rng(seed)
    pos = {lv: i for i, lv in enumerate(levels)}
    for ax, (p, w) in zip(axes.ravel(), panels):
        sub = freq[(freq["population"] == p) & ((freq[within] == w) if w is not None else True)]
        top = 0.0
        for lv in levels:
            sel = sub[compare_by].astype(str) == str(lv)
            v = sub.loc[sel, value].to_numpy(float)
            if v.size == 0:
                continue
            i = pos[lv]
            m = v.mean()
            err = None
            if error and v.size > 1:
                err = v.std(ddof=1) / (np.sqrt(v.size) if error == "sem" else 1)
            ax.bar(i, m, width=0.7, color=cmap.get(str(lv), S.NEUTRAL), ec="none", zorder=1)
            if err is not None:
                ax.errorbar(i, m, yerr=err, color=S.INK, lw=0.7, capsize=2.5, capthick=0.7, zorder=2)
            jx = i + rng.uniform(-0.15, 0.15, v.size)
            ax.scatter(jx, v, s=12, color=S.INK, alpha=0.7, ec="white", lw=0.4, zorder=3)
            if label_points:
                labs = sub.loc[sel, label_points].astype(str).to_numpy()
                for xx, yy, t in zip(jx, v, labs):
                    ax.annotate(t, (xx, yy), xytext=(3, 0), textcoords="offset points", va="center",
                                fontsize=plt.rcParams["font.size"] - 2, color=S.INK_SECONDARY)
            top = max(top, v.max(), m + (err or 0))
        # significance brackets ------------------------------------------
        if stats is not None and not stats.empty and "group1" in stats:
            hit = stats[stats["population"] == p]
            if w is not None and within in stats:
                hit = hit[hit[within] == w]
            hit = hit[hit["group1"].isin(pos) & hit["group2"].isin(pos)]
            if not show_ns:
                hit = hit[hit[p_col] < 0.05]
            if len(hit):
                spans = hit.assign(a=hit["group1"].map(pos), b=hit["group2"].map(pos))
                spans = spans.assign(lo=spans[["a", "b"]].min(axis=1), hi=spans[["a", "b"]].max(axis=1))
                # shortest brackets lowest, so longer ones arch over them
                spans = spans.assign(width=spans["hi"] - spans["lo"]).sort_values(["width", "lo"])
                step = 0.09 * (top or 1)
                y = top + step * 0.6
                for _, r in spans.iterrows():
                    ax.plot([r["lo"], r["lo"], r["hi"], r["hi"]], [y, y + step * 0.25, y + step * 0.25, y],
                            color=S.INK, lw=0.6, clip_on=False)
                    q = r[p_col]
                    if annotate == "p":
                        lab = f"p = {q:.2g}" if np.isfinite(q) else "n/a"
                    elif annotate == "both":
                        lab = f"{p_to_stars(q)} (p = {q:.2g})" if np.isfinite(q) else "n/a"
                    else:
                        lab = p_to_stars(q)
                    ax.text((r["lo"] + r["hi"]) / 2, y + step * 0.3, lab, ha="center", va="bottom",
                            fontsize=plt.rcParams["font.size"] - (1.5 if lab == "ns" else 0))
                    y += step * 1.25
                top = y
        ax.set_ylim(0, (top or 1) * 1.05)
        ax.set_xticks(range(len(levels)), [str(lv) for lv in levels], rotation=45, ha="right")
        ax.set_xlim(-0.6, len(levels) - 0.4)
        ttl = p if w is None else f"{p} · {w}"
        ax.set_title(ttl, fontweight="bold", fontsize=plt.rcParams["font.size"])
        S.detach_axes(ax, offset=3)
        S.categorical_axis(ax, "x", offset=3)
    for ax in axes.ravel()[len(panels):]:
        ax.axis("off")
    ylab = "% of cells" if value == "percent" else "Events"
    for row in axes:
        row[0].set_ylabel(ylab)
    if legend:
        from matplotlib.patches import Patch
        fig.legend([Patch(color=cmap.get(str(lv), S.NEUTRAL)) for lv in levels], [str(lv) for lv in levels],
                   title=compare_by,
                   loc="outside right upper", frameon=False)
    if stats is not None and not stats.empty and "low_n" in stats and stats["low_n"].any():
        fig.text(0.0, 0.0, f"Fewer than 3 samples per condition: p values are descriptive only ({p_col}).",
                 fontsize=plt.rcParams["font.size"] - 1.5, color=S.INK_SECONDARY, ha="left", va="bottom")
    return fig


def plot_abundance_boxes(freq: pd.DataFrame, compare_by: str, populations: list[str] | None = None,
                         within: str | None = "wsp_group", stats: pd.DataFrame | None = None, ncols: int = 5,
                         label_points: str | None = None, panel_mm: float = 34, colors: dict | None = None):
    """One small panel per population: per-sample % as dots over a thin box, per condition.

    With small n every animal is shown; the box only summarises. Adjusted p
    values from :func:`facsverse.abundance.compare_groups` are printed when given.
    """
    if populations is not None:
        pops = _match_populations(freq, populations)
    else:
        pops = list(freq.groupby("population", observed=True)["percent"].mean().sort_values(ascending=False).index)
    cmap = {str(k): v for k, v in S.merge_colors(S.stable_color_map(freq[compare_by].dropna()), colors).items()}
    levels = list(cmap)
    panels = _panels(freq, pops, within, "percent")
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
