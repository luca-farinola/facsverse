"""Publication style for every facsverse figure.

* **Detached axes**: left/bottom spines are moved outward by ``offset`` points
  and trimmed to the first/last tick; top/right spines are removed.
* Small, consistent typography (default Arial 7 pt) and thin lines.
* Figure sizes in millimetres (single column 85 mm, double column 180 mm).
* Vector output with editable text (``pdf.fonttype = 42``) and rasterised
  point clouds, so a PDF with a million events stays small.
* Colour is assigned by the job it does:
  - categorical (identity): fixed slot order, never cycled (``CATEGORICAL``);
  - sequential (magnitude): one hue, light -> dark (``SEQUENTIAL``);
  - diverging (polarity, e.g. z-scores): blue <-> red with a grey midpoint (``DIVERGING``).
  The categorical palette is the validated colour-blind-safe reference
  palette of the dataviz method; when more than 8 categories are needed
  (cell populations), lighter/darker steps of the same hues are used AND the
  categories are labelled directly on the plot so colour never carries
  identity alone.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, to_hex, to_rgb

# ----------------------------------------------------------------------
# palettes
# ----------------------------------------------------------------------
CATEGORICAL = [
    "#2a78d6",  # 1 blue
    "#eb6834",  # 2 orange
    "#1baf7a",  # 3 aqua
    "#eda100",  # 4 yellow
    "#e87ba4",  # 5 magenta
    "#008300",  # 6 green
    "#6250d6",  # 7 violet
    "#e34948",  # 8 red
]
NEUTRAL = "#8a8985"           # 'other' / 'ungated' / missing
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
GRID = "#e4e3df"
SURFACE = "#ffffff"

_BLUE_RAMP = ["#f4f8fd", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5",
              "#2a78d6", "#1c5cab", "#104281", "#0d366b"]
SEQUENTIAL = LinearSegmentedColormap.from_list("facsverse_seq", _BLUE_RAMP)
SEQUENTIAL_NEUTRAL_START = LinearSegmentedColormap.from_list(
    "facsverse_expr", ["#e9e8e4"] + _BLUE_RAMP[2:])     # expression on embeddings
DIVERGING = LinearSegmentedColormap.from_list(
    "facsverse_div", ["#104281", "#3987e5", "#9ec5f4", "#f0efec", "#f4a7a6", "#e34948", "#9b1c1c"])
DENSITY = LinearSegmentedColormap.from_list(
    "facsverse_density", ["#cde2fb", "#6da7ec", "#2a78d6", "#104281", "#0d366b"])

for _cm in (SEQUENTIAL, SEQUENTIAL_NEUTRAL_START, DIVERGING, DENSITY):
    try:
        mpl.colormaps.register(_cm)
    except ValueError:  # already registered (module reloaded)
        pass

MM = 1 / 25.4
WIDTHS = {"single": 85, "onehalf": 120, "double": 180}


def _shade(hex_color: str, amount: float) -> str:
    """Lighten (amount > 0) or darken (amount < 0) a colour towards white/black."""
    rgb = np.array(to_rgb(hex_color))
    target = np.ones(3) if amount > 0 else np.zeros(3)
    return to_hex(rgb + (target - rgb) * abs(amount))


def categorical_colors(n: int) -> list[str]:
    """``n`` colours in fixed slot order. Past 8: lighter, then darker steps of the same hues."""
    if n <= len(CATEGORICAL):
        return CATEGORICAL[:n]
    steps = [0.0, 0.45, -0.35, 0.7, -0.6]
    out = [_shade(c, s) if s else c for s in steps for c in CATEGORICAL]
    if n > len(out):
        raise ValueError(f"{n} categories is too many to colour; fold small ones into 'other'.")
    return out[:n]


USER_COLORS: dict[str, str] = {}   # category (as text) -> colour, set with set_colors()


def set_colors(colors: dict | None = None, reset: bool = False) -> dict[str, str]:
    """Choose the colour of categories **in every figure from now on**.

    ``S.set_colors({"Control": "#8a8985", "Treated": "#d03b3b", "B cells": "tab:green"})``

    Keys are category values compared as text (a condition, a group, a
    population, a sample id ...); values are any matplotlib colour. Calls
    add up; ``reset=True`` (or ``S.set_colors({}, reset=True)``) forgets them.
    Categories not listed keep their automatic colour. A single figure can
    also take ``colors={...}`` (categories) or ``color=``/``cmap=``.
    """
    if reset:
        USER_COLORS.clear()
    USER_COLORS.update({str(k): to_hex(v) for k, v in (colors or {}).items()})
    return dict(USER_COLORS)


def merge_colors(auto: dict, colors: dict | None = None) -> dict:
    """``auto`` ({category: colour}) with :func:`set_colors` and then ``colors`` on top.

    Keys are matched as text, so ``{7: "red"}`` colours the FlowSOM cluster
    ``"7"``. Only categories present in ``auto`` change (a misspelt key is
    ignored rather than added as an empty category).
    """
    out = dict(auto)
    text = {str(k): k for k in out}
    for over in (USER_COLORS, {str(k): v for k, v in (colors or {}).items()}):
        for k, v in over.items():
            if k in text:
                out[text[k]] = to_hex(v)
    return out


def color_map(categories: Sequence, special: dict | None = None) -> dict:
    """Stable ``{category: colour}``. 'ungated'/'other'/'NA' get the neutral grey.
    Colours chosen with :func:`set_colors` win."""
    special = {"ungated": NEUTRAL, "other": NEUTRAL, "NA": NEUTRAL, "nan": NEUTRAL,
               "overlapping gates": "#c3c2b7", **(special or {})}
    cats = [c for c in categories if str(c) not in special]
    cols = categorical_colors(len(cats))
    out = {c: col for c, col in zip(cats, cols)}
    for c in categories:
        if str(c) in special:
            out[c] = special[str(c)]
    return {c: out[c] for c in categories} if not USER_COLORS else \
        {c: USER_COLORS.get(str(c), out[c]) for c in categories}


def stable_color_map(values) -> dict:
    """Colour map over the *sorted* unique values, so a level keeps its colour in every figure."""
    import pandas as pd
    cats = sorted(pd.unique(pd.Series(list(values)).astype(str)), key=lambda v: (v in ("NA", "nan"), v))
    return color_map(cats)


def colors_for(adata, key: str, overwrite: bool = False) -> dict:
    """Colours of an obs column, stored in ``adata.uns[f'{key}_colors']`` (scanpy convention).

    Storing them once means every figure (and ``sc.pl.*``) shows the same
    category in the same colour.
    """
    col = adata.obs[key]
    cats = list(col.cat.categories) if hasattr(col, "cat") else sorted(col.dropna().unique())
    ukey = f"{key}_colors"
    if not overwrite and ukey in adata.uns and len(adata.uns[ukey]) == len(cats):
        cmap = dict(zip(cats, adata.uns[ukey]))
        if USER_COLORS:                     # colours chosen with set_colors() win, also for sc.pl.*
            cmap = merge_colors(cmap)
            if hasattr(col, "cat"):
                adata.uns[ukey] = np.array([cmap[c] for c in cats])
        return cmap
    cmap = color_map(cats)
    if hasattr(col, "cat"):
        adata.uns[ukey] = np.array([cmap[c] for c in cats])
    return cmap


def set_obs_colors(adata, key: str, colors: dict) -> dict:
    """Store colours for the categories of ``obs[key]`` in ``adata.uns[f'{key}_colors']``.

    Every figure made from this object (and ``sc.pl.*``) then uses them;
    they are saved with the ``.h5ad``. Unlisted categories keep their colour.
    """
    cmap = merge_colors(colors_for(adata, key), colors)
    col = adata.obs[key]
    if hasattr(col, "cat"):
        adata.uns[f"{key}_colors"] = np.array([cmap[c] for c in col.cat.categories])
    return cmap


# ----------------------------------------------------------------------
# style
# ----------------------------------------------------------------------
def set_style(font: str = "Arial", fontsize: float = 7.0) -> None:
    """Apply the facsverse rcParams. Call once at the top of a notebook."""
    fallback = [font, "Helvetica", "Liberation Sans", "DejaVu Sans"]
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": fallback,
        "font.size": fontsize,
        "axes.titlesize": fontsize + 1,
        "axes.titleweight": "regular",
        "axes.labelsize": fontsize,
        "xtick.labelsize": fontsize - 0.5,
        "ytick.labelsize": fontsize - 0.5,
        "legend.fontsize": fontsize - 0.5,
        "legend.title_fontsize": fontsize,
        "legend.frameon": False,
        "legend.handletextpad": 0.3,
        "legend.borderaxespad": 0.2,
        "figure.titlesize": fontsize + 2,
        "axes.linewidth": 0.6,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.minor.size": 1.5,
        "ytick.minor.size": 1.5,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "lines.linewidth": 1.0,
        "lines.markersize": 3,
        "patch.linewidth": 0.5,
        "axes.prop_cycle": mpl.cycler(color=CATEGORICAL),
        "image.cmap": "facsverse_seq",
        "figure.dpi": 110,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "savefig.facecolor": SURFACE,
        "pdf.fonttype": 42,     # editable text in Illustrator / Inkscape
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })
    # silence "findfont" spam when Arial is not installed (Linux)
    import logging
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)


def detach_axes(ax, offset: float = 5, trim: bool = True, left: bool = True, bottom: bool = True) -> None:
    """Move the left/bottom spines outward and trim them to the tick range.

    This is the "detached axis" look: the data area floats free of the axes.
    """
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_visible(left)
    ax.spines["bottom"].set_visible(bottom)
    # Spine.set_position() resets tick-label styling: remember and restore it.
    saved = {}
    for name, axis in (("x", ax.xaxis), ("y", ax.yaxis)):
        labs = axis.get_ticklabels()
        if labs:
            saved[name] = (labs[0].get_rotation(), labs[0].get_ha(), labs[0].get_va())
    if left:
        ax.spines["left"].set_position(("outward", offset))
    if bottom:
        ax.spines["bottom"].set_position(("outward", offset))
    for name, (rot, ha, va) in saved.items():
        ax.tick_params(axis=name, labelrotation=rot)
        for lab in (ax.xaxis if name == "x" else ax.yaxis).get_ticklabels():
            lab.set_ha(ha)
            lab.set_va(va)
    if trim:
        _trim(ax, left, bottom)


def _trim(ax, left: bool, bottom: bool) -> None:
    """Limit spines to the outermost visible ticks (call after limits are final)."""
    if bottom:
        xt = np.asarray(ax.get_xticks())
        lo, hi = sorted(ax.get_xlim())
        xt = xt[(xt >= lo - 1e-9) & (xt <= hi + 1e-9)]
        if xt.size:
            ax.spines["bottom"].set_bounds(xt.min(), xt.max())
    if left:
        yt = np.asarray(ax.get_yticks())
        lo, hi = sorted(ax.get_ylim())
        yt = yt[(yt >= lo - 1e-9) & (yt <= hi + 1e-9)]
        if yt.size:
            ax.spines["left"].set_bounds(yt.min(), yt.max())


def categorical_axis(ax, axis: str = "x", offset: float = 5) -> None:
    """Detached look for a categorical axis: no spine, just labels."""
    ax.spines["bottom" if axis == "x" else "left"].set_visible(False)
    (ax.xaxis if axis == "x" else ax.yaxis).set_tick_params(length=0)
    other = "left" if axis == "x" else "bottom"
    ax.spines[other].set_position(("outward", offset))


def embedding_axes(ax, basis: str = "UMAP", arrow_frac: float = 0.16, x_label: str | None = None,
                   y_label: str | None = None) -> None:
    """Embedding style: no spines/ticks, two short arrows in the corner labelled e.g. UMAP1/UMAP2."""
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("")
    ax.set_ylabel("")
    kw = dict(xycoords="axes fraction", textcoords="axes fraction",
              arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.18", lw=0.6, color=INK,
                              shrinkA=0, shrinkB=0))
    ax.annotate("", xy=(arrow_frac, 0), xytext=(0, 0), **kw)
    ax.annotate("", xy=(0, arrow_frac), xytext=(0, 0), **kw)
    # labels start at the corner and run along their arrow (x below it, y left of it), offset in
    # points, so they never overlap each other, however small the panel or short the arrows
    lab = dict(xy=(0, 0), xycoords="axes fraction", textcoords="offset points",
               fontsize=mpl.rcParams["font.size"] - 1, color=INK_SECONDARY)
    ax.annotate(x_label or f"{basis}1", xytext=(1, -1.5), ha="left", va="top", **lab)
    ax.annotate(y_label or f"{basis}2", xytext=(-1.5, 1), ha="right", va="bottom", rotation=90, **lab)


def figure(width: str | float = "single", height: float = 60, nrows: int = 1, ncols: int = 1, **kwargs):
    """``plt.subplots`` with the size given in millimetres (width can be 'single'/'onehalf'/'double')."""
    w = WIDTHS.get(width, width) if isinstance(width, str) else width
    kwargs.setdefault("layout", "constrained")
    return plt.subplots(nrows, ncols, figsize=(w * MM, height * MM), **kwargs)


def save_figure(fig, name: str, outdir: str | Path = "results/figures", formats: Iterable[str] = ("pdf", "png"),
                dpi: int = 300, close: bool = False) -> list[Path]:
    """Save ``fig`` as ``outdir/name.<fmt>`` for every format. Returns the paths.

    ``fig`` can also be an Axes (e.g. what ``plot_embedding`` returns); its
    figure is saved.
    """
    if not hasattr(fig, "savefig") and hasattr(fig, "figure"):
        fig = fig.figure
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    paths = []
    for fmt in formats:
        p = outdir / f"{name}.{fmt}"
        fig.savefig(p, dpi=dpi)
        paths.append(p)
    if close:
        plt.close(fig)
    return paths


def legend_outside(ax, handles=None, labels=None, title=None, ncol: int = 1, loc: str = "upper left",
                   anchor=(1.01, 1.0), markerscale: float = 1.0, **kw):
    """Legend outside the axes on the right, without frame."""
    if handles is None:
        handles, labels = ax.get_legend_handles_labels()
    return ax.legend(handles, labels, title=title, ncol=ncol, loc=loc, bbox_to_anchor=anchor,
                     markerscale=markerscale, frameon=False, **kw)


def legend_above(ax, handles=None, labels=None, title=None, ncol: int | None = None, **kw):
    """Legend in one row above the axes (outside the data), aligned left, without frame."""
    if handles is None:
        handles, labels = ax.get_legend_handles_labels()
    ncol = ncol or max(1, len(handles))
    leg = ax.legend(handles, labels, title=title, ncol=ncol, loc="lower left", bbox_to_anchor=(0.0, 1.02),
                    frameon=False, borderaxespad=0.0, columnspacing=1.0, **kw)
    if title:
        leg._legend_box.align = "left"
    return leg


def category_handles(cmap: dict, marker: str = "o", size: float = 4):
    from matplotlib.lines import Line2D
    return [Line2D([], [], ls="", marker=marker, ms=size, mfc=c, mec="none", label=str(k)) for k, c in cmap.items()]


def discrete_cmap(colors: Sequence[str]) -> ListedColormap:
    return ListedColormap(list(colors))
