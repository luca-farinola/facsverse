"""Gating figures: hierarchy dendrogram + frequency heatmap, gating-strategy
panels with the WSP gates drawn on the data, and FlowKit/FlowJo concordance."""
from __future__ import annotations

import json
import math
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Ellipse, Polygon, Rectangle

from .. import gating as G
from .. import scales
from . import style as S

CRITICAL = "#d03b3b"   # status colour: reserved for "flagged"


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------
def short_sample_names(adata, label: str | list[str] | None = None) -> dict[str, str]:
    """``{sample_id: display label}``.

    ``label`` can be an obs column (``"MouseID"``), a list of columns joined
    with a space, or ``None`` = the first token of the file name (``"A1"``).
    """
    meta = adata.obs.groupby("sample_id", observed=True).first()
    out = {}
    for s in meta.index:
        if label is None:
            out[s] = str(s).split(" ")[0].replace(".fcs", "")
        else:
            cols = [label] if isinstance(label, str) else list(label)
            out[s] = " ".join(str(meta.loc[s, c]) for c in cols)
    return out


def tree_layout(keys: list[str]) -> dict[str, tuple[int, int]]:
    """``{key: (depth, row)}`` with one row per gate in depth-first (pre-)order.

    Every gate owns a row, so the tree lines up 1:1 with a heatmap of
    per-sample values next to it (like an indented outline / dendrogram).
    """
    keyset = set(keys)
    children = defaultdict(list)
    roots = []
    for k in keys:
        p = G.parent_key(k)
        if p is not None and p in keyset:
            children[p].append(k)
        else:
            roots.append(k)
    pos: dict[str, tuple[int, int]] = {}

    def visit(k, depth):
        pos[k] = (depth, len(pos))
        for c in children.get(k, []):
            visit(c, depth + 1)

    for r in roots:
        visit(r, 1)
    return pos


def _var_for_channel(adata, channel: str) -> str | None:
    if not channel:
        return None
    hit = adata.var.index[adata.var["channel"] == channel]
    if len(hit):
        return hit[0]
    hit = adata.var.index[adata.var["channel"] == channel.replace("Comp-", "")]
    return hit[0] if len(hit) else (channel if channel in adata.var_names else None)


def _plot_values(adata, var: str) -> np.ndarray:
    """Values on the FlowJo display scale (what the gate coordinates use)."""
    j = adata.var_names.get_loc(var)
    mode = adata.uns.get("facsverse", {}).get("transform", "flowjo")
    if mode == "flowjo" or adata.var.loc[var, "type"] not in ("fluorescence", "autofluorescence"):
        return np.asarray(adata.X[:, j]).ravel()
    if "compensated" not in adata.layers:
        raise ValueError("Gating plots on arcsinh data need layers['compensated'].")
    t = scales.get_transform(adata, var)
    return np.asarray(t.apply(np.asarray(adata.layers["compensated"][:, j]).reshape(-1, 1))).ravel()


def density_scatter(ax, x, y, bins: int = 200, s: float = 0.6, cmap=S.DENSITY, rasterized: bool = True,
                    xlim=None, ylim=None):
    """FlowJo-like pseudocolour plot: each event coloured by local density (sequential, one hue)."""
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if x.size == 0:
        return None
    xr = xlim or (np.nanmin(x), np.nanmax(x))
    yr = ylim or (np.nanmin(y), np.nanmax(y))
    H, xe, ye = np.histogram2d(x, y, bins=bins, range=[xr, yr])
    ix = np.clip(np.searchsorted(xe, x) - 1, 0, bins - 1)
    iy = np.clip(np.searchsorted(ye, y) - 1, 0, bins - 1)
    d = np.log1p(H[ix, iy])
    order = np.argsort(d)
    return ax.scatter(x[order], y[order], c=d[order], s=s, cmap=cmap, lw=0, rasterized=rasterized)


def _draw_gate(ax, geo: dict, xlim, ylim, label: str, color=S.INK):
    t = geo.get("type", "")
    dims = geo.get("dims", [])
    center = None
    if t == "PolygonGate" and geo.get("vertices"):
        v = np.asarray(geo["vertices"])
        ax.add_patch(Polygon(v, closed=True, fill=False, ec=color, lw=0.8))
        center = (v[:, 0].mean(), v[:, 1].max())
    elif t == "RectangleGate" and dims:
        x0 = dims[0]["min"] if dims[0]["min"] is not None else xlim[0]
        x1 = dims[0]["max"] if dims[0]["max"] is not None else xlim[1]
        if len(dims) > 1:
            y0 = dims[1]["min"] if dims[1]["min"] is not None else ylim[0]
            y1 = dims[1]["max"] if dims[1]["max"] is not None else ylim[1]
        else:
            y0, y1 = ylim
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=color, lw=0.8))
        center = ((x0 + x1) / 2, y1)
    elif t == "EllipsoidGate" and geo.get("coordinates"):
        c = np.asarray(geo["coordinates"])
        cov = np.asarray(geo["covariance_matrix"])
        vals, vecs = np.linalg.eigh(cov)
        k = math.sqrt(geo.get("distance_square") or 1.0)
        w, h = 2 * k * np.sqrt(vals[::-1])
        ang = math.degrees(math.atan2(vecs[1, -1], vecs[0, -1]))
        ax.add_patch(Ellipse(c, w, h, angle=ang, fill=False, ec=color, lw=0.8))
        center = (c[0], c[1] + h / 2)
    if center is not None:
        cx = float(np.clip(center[0], *sorted(xlim)))
        cy = float(np.clip(center[1], *sorted(ylim)))
        ax.annotate(label, (cx, cy), xytext=(0, -2), textcoords="offset points", ha="center", va="top",
                    fontsize=plt.rcParams["font.size"] - 1, color=S.INK,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))


def _limits(v: np.ndarray, var: str, adata, gate_vals: list[float]):
    vtype = adata.var.loc[var, "type"]
    if vtype in ("scatter", "time"):
        lo, hi = 0.0, 1.0
        if vtype == "time":
            lo, hi = float(np.nanmin(v)), float(np.nanmax(v))
    else:
        lo, hi = np.nanpercentile(v, [0.2, 99.9])
        gv = [g for g in gate_vals if g is not None and np.isfinite(g)]
        if gv:
            lo, hi = min(lo, min(gv)), max(hi, max(gv))
        pad = 0.04 * (hi - lo)
        lo, hi = lo - pad, hi + pad
    return float(lo), float(hi)


# ----------------------------------------------------------------------
# 1. gating hierarchy dendrogram + heatmap
# ----------------------------------------------------------------------
def plot_gating_tree(
    adata,
    group: str | None = None,
    value: str = "pct_parent",
    sample_label: str | list[str] | None = None,
    sort_by: str | list[str] | None = None,
    annotate: bool = True,
    figsize_mm: tuple[float, float] | None = None,
    cmap=S.SEQUENTIAL,
):
    """Gating hierarchy as a horizontal dendrogram, aligned with a heatmap of
    ``value`` (``pct_parent`` or ``pct_total``) for every sample.

    The tree is drawn per WSP group because groups can have different gating
    strategies. Node size reflects the mean number of events in the gate.
    """
    counts = adata.uns["gate_counts"]
    if group is not None:
        counts = counts[counts["wsp_group"] == group]
    keys = [k for k in adata.uns["gating_nodes"]["gate_key"] if k in set(counts["gate_key"])]
    pos = tree_layout(keys)
    order = sorted(keys, key=lambda k: pos[k][1])
    mat = counts.pivot_table(index="gate_key", columns="sample_id", values=value, observed=True).reindex(order)
    mean_n = counts.groupby("gate_key")["flowkit_count"].mean().reindex(order)

    # sample order and labels
    meta = adata.obs.groupby("sample_id", observed=True).first()
    samples = [s for s in mat.columns]
    if sort_by:
        cols = [sort_by] if isinstance(sort_by, str) else list(sort_by)
        samples = list(meta.loc[samples].sort_values(cols).index)
    mat = mat[samples]
    labels = short_sample_names(adata, sample_label)

    n_rows, n_cols = len(order), len(samples)
    max_depth = max(p[0] for p in pos.values())
    if figsize_mm is None:
        figsize_mm = (min(180, 60 + 8 * n_cols + 9 * max_depth), 16 + 4.6 * (n_rows + 1))
    fig = plt.figure(figsize=(figsize_mm[0] * S.MM, figsize_mm[1] * S.MM), layout="constrained")
    gs = GridSpec(1, 3, figure=fig, width_ratios=[max_depth * 0.55 + 2.6, 0.32 * n_cols, 0.1])
    axt, axh, axc = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])

    # tree ---------------------------------------------------------------
    ys = {k: n_rows - 1 - pos[k][1] for k in keys}  # first row at the top
    root_y = n_rows  # virtual "All events" row above the first gate
    for k in keys:
        p = G.parent_key(k)
        x, y = pos[k][0], ys[k]
        px, py = (pos[p][0], ys[p]) if p in pos else (0, root_y)
        axt.plot([px, px, x], [py, y, y], color=S.INK_SECONDARY, lw=0.6, solid_capstyle="butt",
                 solid_joinstyle="miter", zorder=1)
    axt.scatter([0], [root_y], s=12, c=S.INK, zorder=3)
    axt.annotate("All events", (0, root_y), xytext=(5, 0), textcoords="offset points", ha="left", va="center")
    sizes = 5 + 45 * (np.sqrt(mean_n) / np.sqrt(mean_n.max()))
    fs = plt.rcParams["font.size"]
    for k in keys:
        x, y = pos[k][0], ys[k]
        axt.scatter([x], [y], s=sizes[k], c=S.CATEGORICAL[0], ec="white", lw=0.6, zorder=3)
        txt = axt.annotate(G.key_name(k), (x, y), xytext=(6, 0), textcoords="offset points",
                           ha="left", va="center", color=S.INK)
        axt.annotate(f"{mat.loc[k].mean():.1f}%", xy=(1, 0.5), xycoords=txt, xytext=(3, 0),
                     textcoords="offset points", ha="left", va="center", fontsize=fs - 1.5,
                     color=S.INK_SECONDARY)
    axt.set_xlim(-0.3, max_depth + 2.6)
    axt.set_ylim(-0.5, n_rows + 0.5)
    axt.axis("off")
    axt.set_title(f"Gating hierarchy{f' – {group}' if group else ''}  (mean % of parent)", loc="left")

    # heatmap -----------------------------------------------------------
    data = mat.to_numpy(dtype=float)
    im = axh.imshow(data, aspect="auto", cmap=cmap, vmin=0, vmax=100, interpolation="nearest",
                    extent=(-0.5, n_cols - 0.5, -0.5, n_rows - 0.5), origin="upper")
    axh.set_xticks(range(n_cols), [labels[s] for s in samples], rotation=90)
    axh.set_yticks([])
    axh.set_ylim(-0.5, n_rows + 0.5)
    for sp in axh.spines.values():
        sp.set_visible(False)
    axh.tick_params(axis="x", length=0)
    # thin surface gaps between cells
    for i in range(1, n_cols):
        axh.axvline(i - 0.5, color="white", lw=1.0)
    for i in range(1, n_rows):
        axh.axhline(i - 0.5, color="white", lw=1.0)
    if annotate:
        for i in range(n_rows):
            for j in range(n_cols):
                v = data[i, j]
                if np.isfinite(v):
                    axh.text(j, n_rows - 1 - i, f"{v:.0f}", ha="center", va="center",
                             fontsize=plt.rcParams["font.size"] - 2,
                             color="white" if v > 55 else S.INK)
    axh.set_title("% of parent" if value == "pct_parent" else "% of all events", loc="left")
    cb = fig.colorbar(im, cax=axc)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=2)
    return fig


# ----------------------------------------------------------------------
# 2. gating strategy panels
# ----------------------------------------------------------------------
def plot_gating_strategy(
    adata,
    sample_id: str,
    max_events: int = 50000,
    ncols: int = 4,
    panel_mm: float = 42,
    seed: int = 0,
    show_counts: bool = True,
):
    """One panel per (parent gate, pair of dimensions): the parent's events as
    a density plot with all child gates drawn on top, in hierarchy order.
    This is the classic supplementary "gating strategy" figure.
    """
    ad = adata[adata.obs["sample_id"] == sample_id]
    nodes = adata.uns["gating_nodes"]
    counts = adata.uns["gate_counts"]
    counts = counts[counts["sample_id"] == sample_id].set_index("gate_key")
    keys = [k for k in nodes["gate_key"] if k in counts.index]
    node = nodes.set_index("gate_key")
    G_ = ad.obsm["gates"]

    panels = []  # (parent_key or None, xdim, ydim, [children])
    seen = {}
    for k in keys:
        p = G.parent_key(k)
        dims = (node.loc[k, "x_dim"], node.loc[k, "y_dim"])
        sig = (p, dims)
        if sig not in seen:
            seen[sig] = len(panels)
            panels.append([p, dims[0], dims[1], []])
        panels[seen[sig]][3].append(k)

    rng = np.random.default_rng(seed)
    n = len(panels)
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * panel_mm * S.MM, nrows * panel_mm * S.MM * 0.95),
                             layout="constrained", squeeze=False)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    for ax, (p, xd, yd, kids) in zip(axes.ravel(), panels):
        mask = np.ones(ad.n_obs, dtype=bool) if p is None else G_[p].to_numpy(dtype=bool)
        idx = np.flatnonzero(mask)
        if idx.size > max_events:
            idx = np.sort(rng.choice(idx, max_events, replace=False))
        sub = ad[idx]
        xv, yv = _var_for_channel(adata, xd), _var_for_channel(adata, yd)
        if xv is None:
            ax.text(0.5, 0.5, f"{', '.join(G.key_name(k) for k in kids)}\n(no plottable dimensions)",
                    ha="center", va="center", transform=ax.transAxes)
            ax.axis("off")
            continue
        x = _plot_values(sub, xv)
        geos = [(k, G.geometry_for(adata, sample_id, k)) for k in kids]
        gx = [d.get("min") for _, g in geos if g for d in g["dims"][:1]] + [d.get("max") for _, g in geos if g for d in g["dims"][:1]]
        gx += [v[0] for _, g in geos if g and g.get("vertices") for v in g["vertices"]]
        xlim = _limits(x, xv, adata, gx)
        if yv is not None:
            y = _plot_values(sub, yv)
            gy = [d.get("min") for _, g in geos if g and len(g["dims"]) > 1 for d in g["dims"][1:2]]
            gy += [d.get("max") for _, g in geos if g and len(g["dims"]) > 1 for d in g["dims"][1:2]]
            gy += [v[1] for _, g in geos if g and g.get("vertices") for v in g["vertices"]]
            ylim = _limits(y, yv, adata, gy)
            density_scatter(ax, x, y, xlim=xlim, ylim=ylim)
        else:
            ax.hist(x[np.isfinite(x)], bins=200, range=xlim, color=S.CATEGORICAL[0], histtype="stepfilled", lw=0)
            ylim = ax.get_ylim()
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        for k, geo in geos:
            if geo is None:
                continue
            lab = G.key_name(k)
            if show_counts and k in counts.index:
                lab = f"{lab}\n{counts.loc[k, 'pct_parent']:.1f}%"
            _draw_gate(ax, geo, xlim, ylim, lab)
        ax.set_xlabel(_axis_label(adata, xv))
        ax.set_ylabel(_axis_label(adata, yv) if yv else "Events")
        scales.apply_ticks(ax, adata, x=xv, y=yv, sample_id=sample_id)
        S.detach_axes(ax, offset=3)
        parent_name = "All events" if p is None else G.key_name(p)
        n_par = ad.n_obs if p is None else int(mask.sum())
        ax.set_title(f"{parent_name}  (n = {n_par:,})", loc="left", fontsize=plt.rcParams["font.size"])
    fig.suptitle(short_sample_names(adata)[sample_id] + f" — {sample_id}", x=0.01, ha="left")
    return fig


def _axis_label(adata, var: str | None) -> str:
    if var is None:
        return ""
    v = adata.var.loc[var]
    if v["marker"]:
        return f"{v['marker']} ({v['fluorochrome']})"
    return v["channel"]


# ----------------------------------------------------------------------
# 3. concordance with FlowJo
# ----------------------------------------------------------------------
def plot_concordance(adata, tolerance: float = 0.01, label_flagged: bool = True):
    """FlowJo vs FlowKit event counts for every gate of every sample (log-log)."""
    c = adata.uns["gate_counts"]
    c = c[c["flowjo_count"] > 0]
    fig, (ax1, ax2) = S.figure("double", 62, 1, 2)
    ok = c["rel_diff"] <= tolerance
    lim = (max(1, c[["flowjo_count", "flowkit_count"]].min().min() * 0.7), c[["flowjo_count", "flowkit_count"]].max().max() * 1.4)
    ax1.plot(lim, lim, color=S.GRID, lw=0.8, zorder=0)
    ax1.scatter(c.loc[ok, "flowjo_count"], c.loc[ok, "flowkit_count"], s=8, c=S.CATEGORICAL[0], ec="white", lw=0.3,
                label=f"within {tolerance:.0%}")
    ax1.scatter(c.loc[~ok, "flowjo_count"], c.loc[~ok, "flowkit_count"], s=12, c=CRITICAL, marker="D", ec="white",
                lw=0.3, label=f"> {tolerance:.0%} difference")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(lim)
    ax1.set_ylim(lim)
    ax1.set_xlabel("FlowJo count")
    ax1.set_ylabel("FlowKit count")
    ax1.legend(loc="upper left")
    S.detach_axes(ax1, trim=False)
    if label_flagged:
        names = short_sample_names(adata)
        for _, r in c[~ok].iterrows():
            ax1.annotate(f"{names[r['sample_id']]} {r['name']}", (r["flowjo_count"], r["flowkit_count"]),
                         xytext=(4, -6), textcoords="offset points", fontsize=plt.rcParams["font.size"] - 1.5,
                         color=S.INK_SECONDARY)
    # relative difference by gate depth
    rd = 100 * c["rel_diff"]
    ax2.axhline(100 * tolerance, color=CRITICAL, lw=0.6, ls=(0, (3, 2)))
    ax2.text(c["depth"].max() + 0.4, 100 * tolerance, f"{tolerance:.0%} tolerance", va="bottom", ha="right",
             fontsize=plt.rcParams["font.size"] - 1, color=CRITICAL)
    jitter = np.random.default_rng(0).uniform(-0.15, 0.15, len(c))
    ax2.scatter(c["depth"] + jitter, rd, s=8, c=np.where(ok, S.CATEGORICAL[0], CRITICAL), ec="white", lw=0.3)
    ax2.set_xlabel("Gate depth in hierarchy")
    ax2.set_ylabel("|FlowKit − FlowJo| / FlowJo (%)")
    ax2.set_xticks(range(1, int(c["depth"].max()) + 1))
    S.detach_axes(ax2)
    return fig
