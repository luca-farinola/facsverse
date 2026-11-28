"""Concept figures for the facsverse user guide.

Every figure is drawn from small *synthetic* data sets built here, so the
guide explains ideas, not one experiment. Run from the repository root:

    python docs/guide/make_diagrams.py            # all figures
    python docs/guide/make_diagrams.py knn pca    # only some

Figures are written to ``docs/guide/img/<name>.png``.
"""
from __future__ import annotations

import sys
import warnings
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from matplotlib.path import Path as MPath

from facsverse.plotting import style as S

warnings.filterwarnings("ignore")
OUT = Path(__file__).parent / "img"
C = S.CATEGORICAL
FLAG = "#d03b3b"


def rng(seed: int = 1):
    return np.random.default_rng(seed)


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=220)
    plt.close(fig)
    print("  ", name)


def blank(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def box(ax, x, y, w, h, color, title, sub="", fs=7.5, sub_fs=6, text="white", ec="white", top=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=color, ec=ec, lw=1.2))
    ty = y + h - 0.45 if top else y + h / 2 + (0.18 if sub else 0)
    ax.text(x + w / 2, ty, title, ha="center", va="center", fontsize=fs, color=text, fontweight="bold")
    if sub:
        ax.text(x + w / 2, ty - 0.4, sub, ha="center", va="top", fontsize=sub_fs, color=text,
                linespacing=1.25)


def arrow(ax, a, b, color=S.INK_SECONDARY, lw=0.9, style="-|>", ms=7):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=ms, color=color, lw=lw,
                                 shrinkA=0, shrinkB=0))


def asinh_ticks(ax, axis="x", c=150):
    ticks = np.array([-1e3, 0, 1e3, 1e4, 1e5]) if c < 500 else np.array([0, 1e4, 1e5])
    labels = ["-10³", "0", "10³", "10⁴", "10⁵"] if c < 500 else ["0", "10⁴", "10⁵"]
    pos = np.arcsinh(ticks / c)
    (ax.set_xticks if axis == "x" else ax.set_yticks)(pos, labels)


# ======================================================================
# 1. why facsverse
# ======================================================================
def pipeline():
    fig, ax = plt.subplots(figsize=(170 * S.MM, 78 * S.MM))
    ax.set_xlim(0, 17)
    ax.set_ylim(0, 7.8)
    ax.axis("off")
    box(ax, 0.1, 4.4, 3.3, 1.6, C[1], "FlowJo workspace", ".wsp: gates, groups,\nkeywords, transforms")
    box(ax, 0.1, 1.9, 3.3, 1.6, C[1], "FCS files", "one per sample:\nevents × channels")
    box(ax, 4.6, 1.6, 3.6, 4.8, S.INK_SECONDARY, "facsverse import",
        "find files by name\nre-apply compensation\nand transforms\nre-evaluate every gate\ncheck counts vs FlowJo")
    box(ax, 9.3, 1.6, 2.8, 4.8, C[0], "AnnData", "one object:\nevery cell, its\nintensities, gates\nand metadata")
    arrow(ax, (3.45, 5.2), (4.55, 4.6))
    arrow(ax, (3.45, 2.7), (4.55, 3.4))
    arrow(ax, (8.25, 4.0), (9.25, 4.0))
    steps = [("Quality control", "is the data trustworthy?"), ("Dimensionality red.", "what does it look like?"),
             ("Clustering", "which populations exist?"), ("Statistics", "what changes, per animal?")]
    for i, (t, s) in enumerate(steps):
        y = 6.2 - i * 1.75
        box(ax, 13.2, y, 3.7, 1.35, C[[2, 3, 4, 6][i]], t, s, fs=7, sub_fs=5.8)
        arrow(ax, (12.15, 4.0), (13.15, y + 0.67), lw=0.7)
    ax.text(8.5, 0.55, "Everything you did in FlowJo is kept: gate names, groups and keywords travel with every cell.",
            ha="center", fontsize=6.5, color=S.INK_SECONDARY)
    save(fig, "pipeline")


def biaxial_explosion():
    fig, axes = S.figure("double", 62, 1, 2, gridspec_kw={"width_ratios": [1, 1.1]})
    n = np.arange(2, 41)
    axes[0].plot(n, n * (n - 1) / 2, color=C[0], lw=1.2)
    for m in (8, 15, 30):
        v = m * (m - 1) // 2
        axes[0].plot(m, v, "o", color=C[0], ms=3.5)
        xy_text = {8: (0.5, 170), 15: (19, 70), 30: (14, 520)}[m]
        axes[0].annotate(f"{m} markers → {v} plots", (m, v), xytext=xy_text,
                         fontsize=6.2, arrowprops=dict(arrowstyle="-", lw=0.4, color=S.INK_SECONDARY))
    axes[0].set_xlabel("Number of markers")
    axes[0].set_ylabel("Two-marker (biaxial) plots")
    axes[0].set_title("Every pair of markers is one plot", loc="left")
    S.detach_axes(axes[0])
    ax = axes[1]
    m = 8
    r = rng(3)
    names = ["CD3", "CD4", "CD8", "CD19", "NK1.1", "CD11b", "Ly6C", "Ly6G"]
    for i, j in combinations(range(m), 2):
        x0, y0 = j - 1, m - 1 - i - 1
        ax.add_patch(Rectangle((x0 + 0.06, y0 + 0.06), 0.88, 0.88, fc="#f4f8fd", ec=S.GRID, lw=0.5))
        pts = r.normal(0.5, 0.15, (25, 2))
        pts[:12] += r.choice([-0.22, 0.22], (12, 2))
        pts = np.clip(pts, 0.1, 0.9)
        ax.scatter(x0 + pts[:, 0], y0 + pts[:, 1], s=0.8, c=C[0], lw=0)
    for k in range(1, m):
        ax.text(k - 1 + 0.5, m - 1.85 + 1.05, names[k], ha="center", va="bottom", fontsize=5.5, rotation=0)
    for k in range(m - 1):
        ax.text(k - 0.12, m - 2 - k + 0.5, names[k], ha="right", va="center", fontsize=5.5)
    ax.set_xlim(-1.2, m - 1)
    ax.set_ylim(-0.2, m - 0.6)
    ax.set_aspect("equal")
    blank(ax)
    ax.set_title("8 markers already give 28 plots", loc="left")
    save(fig, "biaxial_explosion")


# ======================================================================
# 2. FCS files
# ======================================================================
def fcs_table():
    fig, ax = plt.subplots(figsize=(170 * S.MM, 70 * S.MM))
    ax.set_xlim(0, 17)
    ax.set_ylim(0, 7)
    ax.axis("off")
    cols = ["Time", "FSC-A", "FSC-H", "SSC-A", "BV421-A\n(CD3)", "PE-A\n(CD19)", "APC-A\n(CD11b)", "…"]
    r = rng(5)
    data = np.column_stack([np.sort(r.uniform(0, 300, 7)).round(1), r.integers(40000, 160000, 7),
                            r.integers(35000, 120000, 7), r.integers(8000, 90000, 7),
                            r.normal(1500, 3000, 7).round(0), r.normal(800, 2500, 7).round(0),
                            r.normal(4000, 9000, 7).round(0)])
    x0, w = 0.3, 1.33
    ax.add_patch(Rectangle((x0 - 0.1, 0.55), w * len(cols) + 0.2, 5.2, fc="#f7f7f5", ec=S.GRID, lw=0.6))
    for j, c in enumerate(cols):
        ax.text(x0 + j * w + w / 2, 5.35, c, ha="center", va="center", fontsize=6, fontweight="bold",
                color=S.INK)
    for i in range(7):
        y = 4.75 - i * 0.55
        ax.text(x0 - 0.15, y, f"event {i + 1}", ha="right", va="center", fontsize=5.6, color=S.INK_SECONDARY)
        for j in range(len(cols)):
            v = "…" if j == len(cols) - 1 else (f"{data[i, j]:.1f}" if j == 0 else f"{int(data[i, j]):,}")
            neg = j in (4, 5, 6) and data[i, j] < 0
            ax.text(x0 + j * w + w / 2, y, v, ha="center", va="center", fontsize=5.8,
                    color=FLAG if neg else S.INK, family="monospace")
    ax.text(x0 + 4 * w, 0.68, "rows = events (cells, doublets, debris) · columns = parameters (channels)\n"
            "negative values (red) are normal after compensation", ha="center", fontsize=5.8, color=S.INK_SECONDARY)
    kx = 11.2
    ax.add_patch(FancyBboxPatch((kx, 0.55), 5.75, 5.2, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc="#eef4fc", ec=C[0], lw=0.8))
    ax.text(kx + 0.25, 5.4, "Header keywords (text)", fontsize=6.8, fontweight="bold", va="center")
    kws = [("$P5N", "BV421-A", "channel name"), ("$P5S", "CD3", "stain / marker"), ("$TOT", "481 233", "events"),
           ("$DATE", "12-MAR-2026", "acquisition"), ("$SPILLOVER", "…", "compensation"),
           ("Group", "ConditionA", "added in FlowJo"), ("MouseID", "3", "added in FlowJo"),
           ("Weight", "0.21", "added in FlowJo")]
    for i, (k, v, note) in enumerate(kws):
        y = 4.75 - i * 0.52
        user = note == "added in FlowJo"
        ax.text(kx + 0.25, y, k, fontsize=5.8, family="monospace", color=C[1] if user else S.INK)
        ax.text(kx + 1.85, y, v, fontsize=5.6, family="monospace")
        ax.text(kx + 3.95, y, note, fontsize=5.0, color=C[1] if user else S.INK_SECONDARY)
    save(fig, "fcs_table")


def pulse():
    fig, axes = S.figure("double", 58, 1, 2, gridspec_kw={"width_ratios": [1.15, 1]})
    t = np.linspace(0, 10, 500)
    g = lambda c, w=0.7: np.exp(-0.5 * ((t - c) / w) ** 2)  # noqa: E731
    single, double = g(3), g(6.4) + g(7.6)
    double = double / double.max() * 1.02
    ax = axes[0]
    for y, col, lab, xm in ((single, C[0], "single cell", 3), (double, C[1], "two cells stuck together", 7)):
        ax.plot(t, y, color=col, lw=1.1)
        ax.fill_between(t, 0, y, color=col, alpha=0.18, lw=0)
        ax.text(xm, y.max() + 0.08, lab, ha="center", fontsize=6.3, color=col)
    ax.annotate("", (1.35, 1.0), (1.35, 0), arrowprops=dict(arrowstyle="<->", lw=0.6))
    ax.text(1.15, 0.5, "height (H)", rotation=90, ha="right", va="center", fontsize=6)
    ax.text(3, 0.32, "area (A)", ha="center", fontsize=6, color=C[0])
    ax.text(7, 0.32, "≈ 2 × area\nsame height", ha="center", fontsize=6, color=C[1])
    ax.set_xlabel("Time while the event crosses the laser")
    ax.set_ylabel("Detector signal")
    ax.set_yticks([])
    ax.set_xticks([])
    ax.set_ylim(0, 1.3)
    ax.set_title("A detector sees a pulse", loc="left")
    S.detach_axes(ax, trim=False)
    ax = axes[1]
    r = rng(2)
    h = r.uniform(0.2, 1, 1800)
    a = h * r.normal(1, 0.04, h.size)
    hd = r.uniform(0.2, 0.9, 260)
    ad = hd * r.normal(1.9, 0.12, hd.size)
    ax.scatter(h, a, s=1.2, c=C[0], lw=0, alpha=0.6, rasterized=True)
    ax.scatter(hd, ad, s=1.2, c=C[1], lw=0, alpha=0.7, rasterized=True)
    ax.add_patch(Polygon([[0.15, 0.1], [1.05, 0.93], [1.05, 1.2], [0.15, 0.3]], fill=False, ec=S.INK, lw=0.8))
    ax.text(0.62, 0.38, "singlets", fontsize=6.3, color=C[0], rotation=36)
    ax.text(0.3, 1.25, "doublets", fontsize=6.3, color=C[1])
    ax.set_xlabel("FSC-H (height)")
    ax.set_ylabel("FSC-A (area)")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("Area vs height separates doublets", loc="left")
    S.detach_axes(ax, trim=False)
    save(fig, "pulse")


# ======================================================================
# 3. spillover, compensation, unmixing
# ======================================================================
def spectra():
    fig, axes = S.figure("double", 60, 1, 2, gridspec_kw={"width_ratios": [1.6, 1]})
    wl = np.linspace(480, 760, 600)
    spec = {"FITC": (525, 22), "PE": (578, 26), "APC": (662, 24)}
    det = {"FITC det.": (510, 540), "PE det.": (565, 595), "APC det.": (650, 680)}
    ax = axes[0]
    for i, (name, (mu, sd)) in enumerate(spec.items()):
        y = np.exp(-0.5 * ((wl - mu) / sd) ** 2) + 0.35 * np.exp(-0.5 * ((wl - mu - 35) / (sd * 1.8)) ** 2)
        y /= y.max()
        ax.plot(wl, y, color=C[[5, 3, 7][i]], lw=1.1)
        ax.text(mu, 1.05, name, ha="center", fontsize=6.5, color=C[[5, 3, 7][i]])
        if name == "FITC":
            m = (wl >= 565) & (wl <= 595)
            ax.fill_between(wl[m], 0, y[m], color=C[5], alpha=0.45, lw=0)
    for name, (lo, hi) in det.items():
        ax.axvspan(lo, hi, color=S.GRID, alpha=0.6, lw=0, zorder=0)
        ax.text((lo + hi) / 2, -0.12, name, ha="center", fontsize=5.6, color=S.INK_SECONDARY)
    ax.annotate("FITC light that lands\nin the PE detector", (580, 0.18), xytext=(615, 0.62), fontsize=6,
                arrowprops=dict(arrowstyle="->", lw=0.5))
    ax.set_xlabel("Wavelength (nm)", labelpad=10)
    ax.set_ylabel("Emission (normalised)")
    ax.set_ylim(-0.18, 1.18)
    ax.set_title("Emission spectra overlap the detectors", loc="left")
    S.detach_axes(ax)
    ax = axes[1]
    M = np.array([[1, 0.22, 0.01], [0.03, 1, 0.08], [0.0, 0.02, 1]])
    ax.imshow(M, cmap=S.SEQUENTIAL, vmin=0, vmax=0.3)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                    color="white" if M[i, j] > 0.2 else S.INK)
    ax.set_xticks(range(3), ["FITC det.", "PE det.", "APC det."], fontsize=6)
    ax.set_yticks(range(3), ["FITC", "PE", "APC"], fontsize=6)
    ax.set_xlabel("measured in detector")
    ax.set_ylabel("light from fluorochrome")
    ax.set_title("Spillover matrix S", loc="left")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    save(fig, "spectra")


def compensation():
    r = rng(1)
    n = 1500
    true = np.vstack([r.normal([300, 300], 120, (n, 2)), r.normal([30000, 300], [6000, 120], (n, 2)),
                      r.normal([300, 25000], [120, 5000], (n, 2))])
    S_ = np.array([[1.0, 0.25], [0.05, 1.0]])
    meas = true @ S_ + r.normal(0, 150, true.shape)
    comp = meas @ np.linalg.inv(S_)
    t = lambda x: np.arcsinh(x / 150)  # noqa: E731
    fig, axes = S.figure("double", 62, 1, 2)
    for ax, d, title in ((axes[0], meas, "Measured: true signal mixed by S"),
                         (axes[1], comp, r"Compensated: measured $\times\ S^{-1}$")):
        ax.scatter(t(d[:, 0]), t(d[:, 1]), s=1.2, c=C[0], lw=0, alpha=0.5, rasterized=True)
        ax.set_xlabel("FITC")
        ax.set_ylabel("PE")
        asinh_ticks(ax, "x")
        asinh_ticks(ax, "y")
        ax.set_title(title, loc="left")
        S.detach_axes(ax)
    axes[0].annotate("FITC$^+$ cells look\nPE-positive", (t(30000), t(6000)), xytext=(t(2500), t(900)),
                     arrowprops=dict(arrowstyle="->", lw=0.6), fontsize=6.3)
    axes[1].annotate("PE signal back at 0:\nnoise spreads it\nabove AND below 0", (t(24000), t(200)),
                     xytext=(t(1300), t(2500)), arrowprops=dict(arrowstyle="->", lw=0.6), fontsize=6.3)
    save(fig, "compensation")


def unmixing():
    fig, axes = S.figure("double", 60, 1, 2, gridspec_kw={"width_ratios": [1, 1]})
    d = np.arange(1, 25)
    ref = {"PE": np.exp(-0.5 * ((d - 9) / 1.6) ** 2) + 0.25 * np.exp(-0.5 * ((d - 13) / 2.5) ** 2),
           "PE-Cy5": np.exp(-0.5 * ((d - 16) / 1.5) ** 2) + 0.45 * np.exp(-0.5 * ((d - 9) / 1.6) ** 2),
           "autofluor.": 0.5 * np.exp(-0.5 * ((d - 5) / 4) ** 2)}
    for k in ref:
        ref[k] = ref[k] / ref[k].max()
    cols = [C[3], C[6], S.NEUTRAL]
    ax = axes[0]
    for (k, v), c in zip(ref.items(), cols):
        ax.plot(d, v, "-o", color=c, ms=2, lw=1, label=k)
    ax.set_xlabel("Detector (24 on one laser)")
    ax.set_ylabel("Reference signature")
    ax.set_title("Each fluorochrome has a full-spectrum signature", loc="left")
    ax.legend(loc="upper right")
    S.detach_axes(ax)
    ax = axes[1]
    amounts = {"PE": 3.0, "PE-Cy5": 1.6, "autofluor.": 0.8}
    bottom = np.zeros_like(d, dtype=float)
    for (k, v), c in zip(ref.items(), cols):
        ax.bar(d, amounts[k] * v, bottom=bottom, color=c, width=0.8, lw=0, label=f"{amounts[k]:.1f} × {k}")
        bottom += amounts[k] * v
    meas = bottom + rng(4).normal(0, 0.08, d.size)
    ax.plot(d, meas, "k.", ms=3, label="measured")
    ax.set_xlabel("Detector")
    ax.set_ylabel("Signal of one cell")
    ax.set_title("Unmixing finds the amounts that rebuild it", loc="left")
    ax.legend(loc="upper right")
    S.detach_axes(ax)
    save(fig, "unmixing")


# ======================================================================
# 4. transforms
# ======================================================================
def transforms():
    import flowkit as fk
    x = np.linspace(-2000, 2.6e5, 4000)
    biex = fk.transforms.WSPBiexTransform(negative=0, width=-100, positive=4.42, max_value=262144)
    curves = {
        "linear": x / x.max(),
        "log10": np.where(x > 0, np.log10(np.clip(x, 1, None)) / np.log10(x.max()), np.nan),
        "FlowJo biex": biex.apply(x.reshape(-1, 1)).ravel() / 4096,
        "arcsinh (cofactor 150)": np.arcsinh(x / 150) / np.arcsinh(x.max() / 150),
    }
    fig, axes = S.figure("double", 58, 1, 2)
    for i, (k, v) in enumerate(curves.items()):
        axes[0].plot(x, v, color=C[i], lw=1.2, label=k)
        axes[1].plot(x, v, color=C[i], lw=1.2)
    axes[0].set_xlabel("Raw intensity")
    axes[0].set_ylabel("Transformed value (scaled 0–1)")
    axes[0].legend(loc="lower right")
    axes[0].set_title("Full range", loc="left")
    axes[1].set_xlim(-2000, 5000)
    axes[1].axvline(0, color=S.GRID, lw=0.6)
    axes[1].set_xlabel("Raw intensity (zoom around 0)")
    axes[1].set_title("Near zero: log is undefined, biex/arcsinh are linear", loc="left")
    for ax in axes:
        S.detach_axes(ax)
    save(fig, "transforms")


def transform_histograms():
    r = rng(7)
    neg = r.normal(0, 400, 6000)
    pos = r.lognormal(np.log(20000), 0.35, 3000)
    x = np.concatenate([neg, pos])
    fig, axes = S.figure("double", 50, 1, 4)
    axes[0].hist(x, bins=200, color=C[0], lw=0)
    axes[0].set_title("Linear", loc="left")
    axes[0].set_xticks([0, 30000, 60000], ["0", "30k", "60k"])
    axes[0].text(0.3, 0.7, "negatives and dim\ncells squashed at 0", transform=axes[0].transAxes, fontsize=5.8,
                 color=S.INK_SECONDARY)
    axes[1].hist(np.log10(x[x > 1]), bins=200, color=C[0], lw=0)
    axes[1].set_title(f"log10: {100 * (x <= 1).mean():.0f}% of cells vanish", loc="left")
    axes[1].set_xticks([1, 2, 3, 4, 5], ["10¹", "10²", "10³", "10⁴", "10⁵"])
    axes[1].text(0.03, 0.7, "the negative population\nis cut in half and\nsmeared over 3 decades",
                 transform=axes[1].transAxes, fontsize=5.8, color=S.INK_SECONDARY)
    for ax, c, title, note in ((axes[2], 100, "arcsinh, cofactor too small", "one population\nlooks like two"),
                               (axes[3], 1000, "arcsinh, cofactor right", "")):
        ax.hist(np.arcsinh(x / c), bins=200, color=C[0], lw=0)
        asinh_ticks(ax, "x", c)
        ax.set_title(title, loc="left")
        if note:
            ax.text(0.03, 0.7, note, transform=ax.transAxes, fontsize=5.8, color=FLAG)
    for ax in axes:
        ax.set_yticks([])
        ax.set_xlabel("intensity")
        S.detach_axes(ax, left=False)
    axes[0].set_ylabel("cells")
    save(fig, "transform_histograms")


# ======================================================================
# 5. gating
# ======================================================================
def gating_mask():
    r = rng(1)
    pts = np.vstack([r.normal([0.3, 0.3], 0.07, (250, 2)), r.normal([0.7, 0.65], 0.08, (250, 2)),
                     r.uniform(0, 1, (80, 2))])
    poly = np.array([[0.5, 0.45], [0.92, 0.45], [0.95, 0.9], [0.55, 0.92]])
    inside = MPath(poly).contains_points(pts)
    fig = plt.figure(figsize=(170 * S.MM, 58 * S.MM), layout="constrained")
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.15])
    ax = fig.add_subplot(gs[0])
    ax.scatter(pts[~inside, 0], pts[~inside, 1], s=4, c=S.NEUTRAL, lw=0)
    ax.scatter(pts[inside, 0], pts[inside, 1], s=4, c=C[0], lw=0)
    ax.add_patch(Polygon(poly, fill=False, ec=S.INK, lw=0.9))
    ax.text(0.73, 0.94, "gate 'CD11b+'", ha="center", fontsize=6.5)
    ax.set_xlabel("CD11b")
    ax.set_ylabel("SSC-A")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("A gate is a shape…", loc="left")
    S.detach_axes(ax, trim=False)
    ax2 = fig.add_subplot(gs[1])
    ax2.axis("off")
    ax2.set_title("…and, for the computer, one True/False per event", loc="left")
    rows = [("event", "CD11b", "SSC-A", "in 'CD11b+'?")]
    idx = [250, 251, 0, 252, 1, 253, 2, 254]
    for i in idx:
        rows.append((str(i), f"{pts[i, 0]:.2f}", f"{pts[i, 1]:.2f}", "True" if inside[i] else "False"))
    for rr, row in enumerate(rows):
        for c, val in enumerate(row):
            color = S.INK if rr == 0 else (C[0] if val == "True" else (S.NEUTRAL if val == "False" else S.INK))
            ax2.text(0.02 + c * 0.24, 0.92 - rr * 0.1, val, fontsize=6.8, color=color,
                     fontweight="bold" if rr == 0 else "normal", family="monospace" if rr else None)
    ax2.text(0.02, 0.0, "This column of True/False values is called a boolean mask.", fontsize=6.3,
             color=S.INK_SECONDARY)
    save(fig, "gating_mask")


TREE = [("All events", 0, None), ("Lymphocytes", 1, 0), ("Single Cells", 2, 1), ("CD45+", 3, 2),
        ("CD3+", 4, 3), ("CD4+", 5, 4), ("CD8+", 5, 4), ("CD19+", 4, 3)]


def gating_tree_and():
    fig, axes = S.figure("double", 66, 1, 2, gridspec_kw={"width_ratios": [0.9, 1.3]})
    ax = axes[0]
    ypos = {}
    for i, (name, depth, parent) in enumerate(TREE):
        y = -i
        ypos[i] = (depth, y)
        if parent is not None:
            pd_, py = ypos[parent]
            ax.plot([pd_ * 0.6, pd_ * 0.6, depth * 0.6], [py, y, y], color=S.INK_SECONDARY, lw=0.7)
        ax.plot(depth * 0.6, y, "o", ms=4, color=C[0] if depth else S.INK)
        ax.text(depth * 0.6 + 0.15, y, name, va="center", fontsize=6.5)
    ax.set_xlim(-0.2, 4.6)
    ax.set_ylim(-len(TREE) + 0.4, 0.6)
    blank(ax)
    ax.set_title("Gating tree (hierarchy)", loc="left")
    ax = axes[1]
    r = rng(11)
    n = 14
    M = np.zeros((n, len(TREE) - 1), bool)
    leaves = r.choice([0, 1, 2, 3, 4, 5, 5, 6, 6, 7, 7], n)  # TREE index of the deepest gate (0 = debris)
    for e, leaf in enumerate(leaves):
        node = leaf
        while node:  # walk up to the root, switching every ancestor on
            M[e, node - 1] = True
            node = TREE[node][2]
    names = [t[0] for t in TREE[1:]]
    ax.imshow(M, cmap=S.discrete_cmap(["#f0efec", C[0]]), aspect="auto")
    ax.set_xticks(range(len(names)), names, rotation=40, ha="right", fontsize=6)
    ax.set_yticks(range(n), [f"event {i + 1}" for i in range(n)], fontsize=5.5)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(names)), minor=True)
    ax.set_yticks(np.arange(-0.5, n), minor=True)
    ax.grid(which="minor", color="white", lw=1)
    ax.tick_params(which="minor", length=0)
    ax.set_title("obsm['gates']: blue = inside", loc="left")
    save(fig, "gating_tree_and")


def leaf_labels():
    r = rng(8)
    pts = np.vstack([r.normal([0.3, 0.72], 0.06, (160, 2)), r.normal([0.72, 0.3], 0.06, (160, 2)),
                     r.normal([0.3, 0.3], 0.06, (120, 2)), r.normal([0.52, 0.52], 0.03, (25, 2)),
                     r.uniform(-0.05, 1.05, (120, 2))])
    cd3 = (pts[:, 0] > 0.08) & (pts[:, 0] < 0.95) & (pts[:, 1] > 0.08) & (pts[:, 1] < 0.95)
    cd4 = cd3 & (pts[:, 0] < 0.56) & (pts[:, 1] > 0.48)
    cd8 = cd3 & (pts[:, 0] > 0.48) & (pts[:, 1] < 0.56)
    lab = np.where(~cd3, "ungated", np.where(cd4 & cd8, "overlapping gates",
                   np.where(cd4, "CD4+", np.where(cd8, "CD8+", "CD3+"))))
    colors = {"CD4+": C[0], "CD8+": C[1], "CD3+": C[2], "overlapping gates": C[7], "ungated": S.NEUTRAL}
    fig, axes = S.figure("double", 66, 1, 2, gridspec_kw={"width_ratios": [1, 1.05]})
    ax = axes[0]
    for k, c in colors.items():
        m = lab == k
        ax.scatter(pts[m, 0], pts[m, 1], s=3, c=c, lw=0, label=f"{k} ({m.sum()})")
    ax.add_patch(Rectangle((0.08, 0.08), 0.87, 0.87, fill=False, ec=S.INK, lw=0.9))
    ax.add_patch(Rectangle((0.08, 0.48), 0.48, 0.47, fill=False, ec=C[0], lw=0.9))
    ax.add_patch(Rectangle((0.48, 0.08), 0.47, 0.48, fill=False, ec=C[1], lw=0.9))
    ax.text(0.1, 0.985, "CD3+", fontsize=6.5)
    ax.text(0.1, 0.9, "CD4+", fontsize=6.5, color=C[0])
    ax.text(0.85, 0.1, "CD8+", fontsize=6.5, color=C[1])
    ax.set_xlabel("CD8")
    ax.set_ylabel("CD4")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    ax.set_title("Each event gets the deepest gate it is in", loc="left")
    S.legend_outside(ax, title="flowjo_population", markerscale=2)
    axes[1].axis("off")
    txt = [("in CD3+ and CD4+ only", "CD4+"), ("in CD3+ and CD8+ only", "CD8+"),
           ("in CD3+, in neither child", "CD3+  (double-negative T cells)"),
           ("in CD4+ AND CD8+", "overlapping gates"), ("outside every gate", "ungated")]
    axes[1].text(0.3, 0.95, "Rule", fontsize=7, fontweight="bold")
    axes[1].text(0.3, 0.88, "event is …", fontsize=6.3, color=S.INK_SECONDARY)
    axes[1].text(0.72, 0.88, "label", fontsize=6.3, color=S.INK_SECONDARY)
    for i, (a, b) in enumerate(txt):
        y = 0.78 - i * 0.13
        axes[1].text(0.3, y, a, fontsize=6.2)
        axes[1].text(0.72, y, b.split("  ")[0], fontsize=6.2, color=list(colors.values())[[0, 1, 2, 3, 4][i]],
                     fontweight="bold")
    axes[1].text(0.3, 0.08, "An overlap is never assigned silently to one gate;\n"
                 "the exact combination is kept in\nflowjo_population_detailed ('CD4+ & CD8+').",
                 fontsize=6, color=S.INK_SECONDARY)
    save(fig, "leaf_labels")


def concordance_edge():
    fig, axes = S.figure("double", 58, 1, 2)
    ax = axes[0]
    r = rng(9)
    g = r.normal([0.5, 0.5], 0.13, (900, 2))
    grid = np.round(g * 40) / 40  # digitised values: many events share coordinates
    poly = np.array([[0.3, 0.3], [0.7, 0.3], [0.7, 0.7], [0.3, 0.7]])
    path = MPath(poly)
    inside = path.contains_points(grid)
    edge = (np.isclose(grid[:, 0], 0.3) | np.isclose(grid[:, 0], 0.7) | np.isclose(grid[:, 1], 0.3)
            | np.isclose(grid[:, 1], 0.7)) & (grid >= 0.3).all(1) & (grid <= 0.7).all(1)
    ax.scatter(grid[~edge, 0], grid[~edge, 1], s=2.5, c=np.where(inside[~edge], C[0], S.NEUTRAL), lw=0)
    ax.scatter(grid[edge, 0], grid[edge, 1], s=6, c=FLAG, lw=0)
    ax.add_patch(Polygon(poly, fill=False, ec=S.INK, lw=0.8))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("marker 1")
    ax.set_ylabel("marker 2")
    ax.set_title(f"{edge.sum()} events lie exactly on the edge (red)", loc="left")
    S.detach_axes(ax, trim=False)
    ax = axes[1]
    n = np.logspace(1.5, 5.5, 100)
    for k, c in ((5, C[0]), (20, C[1])):
        ax.plot(n, 100 * k / n, color=c, lw=1.1, label=f"{k} edge events")
    ax.axhline(1, color=S.INK_SECONDARY, lw=0.6, ls="--")
    ax.text(2e5, 1.25, "1% tolerance", fontsize=6, color=S.INK_SECONDARY, ha="right")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Events in the gate")
    ax.set_ylabel("Possible count difference (%)")
    ax.set_title("The same edge matters more in small gates", loc="left")
    ax.legend(loc="upper right")
    S.detach_axes(ax)
    save(fig, "concordance_edge")


def population_names():
    fig, ax = plt.subplots(figsize=(170 * S.MM, 60 * S.MM))
    ax.set_xlim(0, 17)
    ax.set_ylim(0, 6)
    ax.axis("off")

    def tree(x0, title, names, color):
        ax.text(x0, 5.6, title, fontsize=7, fontweight="bold")
        for i, (n, d) in enumerate(names):
            y = 5.0 - i * 0.62
            ax.text(x0 + d * 0.45, y, n, fontsize=6.3, color=color if "CD45" in n else S.INK,
                    fontweight="bold" if "CD45" in n else "normal")
    tree(0.2, "Bone marrow tree", [("Lymphocytes", 0), ("Single Cells", 1), ("CD45+", 2), ("CD3+", 3),
                                   ("CD19+", 3)], C[0])
    tree(5.2, "Blood tree", [("Lymphocytes", 0), ("Single Cells", 1), ("CD45, SSC-A subset", 2), ("CD3+", 3),
                             ("CD19+", 3)], C[1])
    ax.add_patch(FancyBboxPatch((10.0, 2.2), 6.7, 2.6, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc="#eef4fc", ec=C[0], lw=0.8))
    ax.text(10.3, 4.35, "population_names = {", fontsize=6.6, family="monospace")
    ax.text(10.6, 3.7, '"CD45, SSC-A subset": "CD45+",', fontsize=6.6, family="monospace", color=C[1])
    ax.text(10.3, 3.05, "}", fontsize=6.6, family="monospace")
    ax.text(10.3, 2.45, "written in notebook 01, after looking at the gates", fontsize=5.8,
            color=S.INK_SECONDARY)
    arrow(ax, (8.9, 3.5), (9.9, 3.5))
    ax.text(8.5, 0.7, "Without renaming, both gates keep their FlowJo names and are simply two different "
            "populations.\nWith it, the two trees share the key 'Lymphocytes > Single Cells > CD45+' and the "
            "gates can be analysed together.", ha="center", fontsize=6, color=S.INK_SECONDARY, linespacing=1.4)
    save(fig, "population_names")


# ======================================================================
# 6. AnnData and the replicate
# ======================================================================
def anndata_diagram():
    fig, ax = plt.subplots(figsize=(170 * S.MM, 86 * S.MM))
    ax.set_xlim(0, 17)
    ax.set_ylim(0, 8.6)
    ax.axis("off")
    box(ax, 4.4, 0.7, 6.0, 4.9, C[0], "X", "events × channels\ncompensated, transformed\nintensities\n\n"
        "layers: 'compensated', 'raw'\n(the same matrix, linear)", fs=9, sub_fs=6.3, top=True)
    box(ax, 0.2, 0.7, 4.0, 4.9, C[1], "obs", "one row per event:\nsample_id, wsp_group,\nfile, event_index,\n"
        "every keyword (Group,\nMouseID, Weight …),\nflowjo_population,\nlater: kmeans, flowsom …", fs=9, sub_fs=6.1, top=True)
    box(ax, 4.4, 5.8, 6.0, 2.1, C[2], "var", "one row per channel:\nchannel, marker, fluorochrome,\ntype, use_for_dr",
        fs=9, sub_fs=6.1, top=True)
    box(ax, 10.6, 0.7, 2.9, 4.9, C[6], "obsm", "per-event\nmatrices:\n\n'gates' (one\nTrue/False column\nper gate)\n\n"
        "X_pca, X_umap,\nX_tsne, X_phate", fs=9, sub_fs=6.1, top=True)
    box(ax, 13.7, 0.7, 3.1, 7.2, S.INK_SECONDARY, "uns", "everything else:\n\ngating tree\ngate counts\n(FlowJo vs\nFlowKit)\n"
        "gate shapes\ntransforms\nspillover\nsample table\ncolours\nprovenance\n(file hash,\nversions, date)",
        fs=9, sub_fs=6.1, top=True)
    ax.text(7.4, 0.25, "rows of X, obs and obsm are the same events, in the same order", ha="center",
            fontsize=6.3, color=S.INK_SECONDARY)
    save(fig, "anndata")


def pseudoreplication():
    from scipy import stats
    r = rng(12)
    fig, axes = S.figure("double", 64, 1, 2, gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    mice_means = {"ConditionA": [4.0, 4.6, 3.5], "ConditionB": [4.4, 5.3, 3.9]}
    cells_a, cells_b, mouse_a, mouse_b = [], [], [], []
    x = 0
    for g, (cond, ms) in enumerate(mice_means.items()):
        for i, m in enumerate(ms):
            v = r.normal(m, 1.0, 20000)
            (cells_a if g == 0 else cells_b).append(v)
            (mouse_a if g == 0 else mouse_b).append(np.median(v))
            show = r.choice(v, 300, replace=False)
            ax.scatter(x + r.uniform(-0.28, 0.28, show.size), show, s=0.8, c=C[g], lw=0, alpha=0.35,
                       rasterized=True)
            ax.plot([x - 0.32, x + 0.32], [np.median(v)] * 2, color=S.INK, lw=1.2)
            ax.text(x, 0.3, f"mouse {i + 1 + 3 * g}", ha="center", fontsize=5.6)
            x += 1
        x += 0.6
    ax.set_xticks([1, 4.6], list(mice_means))
    ax.set_ylabel("Marker expression (each dot = one cell)")
    ax.set_ylim(0, 9)
    ax.set_title("Cells cluster within their mouse", loc="left")
    S.detach_axes(ax)
    S.categorical_axis(ax, "x")
    p_cell = stats.ttest_ind(np.concatenate(cells_a), np.concatenate(cells_b)).pvalue
    p_mouse = stats.ttest_ind(mouse_a, mouse_b).pvalue
    ax = axes[1]
    ax.axis("off")
    ax.text(0.0, 0.92, "The same data, two ways of counting", fontsize=7.2, fontweight="bold")
    ax.text(0.0, 0.76, "cells as replicates", fontsize=6.6, color=FLAG)
    p_txt = "p < 10⁻¹⁰⁰" if p_cell < 1e-100 else f"p ≈ {p_cell:.0e}"
    ax.text(0.0, 0.67, f"n = 60 000 vs 60 000   →   {p_txt}", fontsize=6.3, family="monospace")
    ax.text(0.0, 0.5, "mice as replicates", fontsize=6.6, color=C[0])
    ax.text(0.0, 0.41, f"n = 3 vs 3              →   p = {p_mouse:.2f}", fontsize=6.3, family="monospace")
    ax.text(0.0, 0.08, "Cells from one mouse share its genes, age, cage,\nstaining and acquisition: they are not\n"
            "independent. The question 'does the condition\nchange this marker?' can only be answered\n"
            "by comparing mice.", fontsize=6.1, color=S.INK_SECONDARY, linespacing=1.35)
    save(fig, "pseudoreplication")


# ======================================================================
# 7. quality control
# ======================================================================
def time_stability():
    r = rng(13)
    n = 40
    t = np.arange(n)
    good = 1500 + r.normal(0, 25, n)
    drift = 1500 + 260 * np.exp(-t / 6) + r.normal(0, 25, n)
    clog = 1500 + r.normal(0, 25, n)
    clog[24:27] -= [380, 520, 300]
    rate = np.full(n, 1000.0) + r.normal(0, 40, n)
    rate_c = rate.copy()
    rate_c[24:27] = [260, 90, 300]
    fig, axes = S.figure("double", 62, 2, 3, sharex=True, gridspec_kw={"height_ratios": [1.3, 1]})
    for j, (y, ev, title) in enumerate(((good, rate, "Stable run"), (drift, rate, "Drift at the start"),
                                        (clog, rate_c, "Clog / bubble"))):
        med = np.median(y)
        mad = 1.4826 * np.median(np.abs(y - med))
        flag = np.abs(y - med) > 4 * mad
        flag |= np.abs(ev - np.median(ev)) > 4 * 1.4826 * np.median(np.abs(ev - np.median(ev)))
        axes[0, j].plot(t, y, color=C[0], lw=1)
        axes[0, j].scatter(t[flag], np.full(flag.sum(), 1900), marker="|", color=FLAG, s=20)
        axes[0, j].set_ylim(900, 1950)
        axes[0, j].set_title(title, loc="left")
        axes[1, j].bar(t, ev, color=S.NEUTRAL, width=0.8, lw=0)
        axes[1, j].set_xlabel("Acquisition time bin")
        for ax in axes[:, j]:
            S.detach_axes(ax)
    axes[0, 0].set_ylabel("Marker median")
    axes[1, 0].set_ylabel("Events / bin")
    axes[0, 2].text(29, 1080, "red ticks = bins > 4 MAD\nfrom the sample median", fontsize=5.8, color=FLAG)
    save(fig, "time_stability")


def ridges_batch():
    r = rng(14)
    fig, axes = S.figure("double", 72, 1, 2)
    samples = ["mouse 1", "mouse 2", "mouse 3", "mouse 4", "mouse 5", "mouse 6"]
    bins = np.linspace(-1.5, 6, 150)
    for k, (ax, title) in enumerate(((axes[0], "Technical shift: the whole curve moves"),
                                     (axes[1], "Biology: same peaks, different proportions"))):
        for i, s in enumerate(samples):
            if k == 0:
                shift = 0.9 if i == 3 else r.normal(0, 0.05)
                v = np.concatenate([r.normal(0 + shift, 0.4, 6000), r.normal(3.5 + shift, 0.45, 3000)])
                col = FLAG if i == 3 else C[0]
            else:
                frac = 0.3 if i < 3 else 0.6
                v = np.concatenate([r.normal(0, 0.4, int(9000 * (1 - frac))), r.normal(3.5, 0.45, int(9000 * frac))])
                col = C[0] if i < 3 else C[1]
            h, _ = np.histogram(v, bins=bins, density=True)
            h = h / h.max() * 0.9
            base = len(samples) - 1 - i
            mids = 0.5 * (bins[1:] + bins[:-1])
            ax.fill_between(mids, base, base + h, color=col, alpha=0.35, lw=0)
            ax.plot(mids, base + h, color=col, lw=0.8)
            ax.text(-1.6, base + 0.15, s, ha="right", fontsize=6)
        ax.axvline(0, color=S.GRID, lw=0.6, zorder=0)
        ax.set_yticks([])
        ax.set_xlabel("Marker (transformed)")
        ax.set_title(title, loc="left")
        S.detach_axes(ax, left=False)
    axes[0].text(1.0, 2.55, "negative peak shifted too:\nstaining or instrument", fontsize=5.8, color=FLAG)
    axes[1].text(4.4, 4.6, "ConditionA", fontsize=6, color=C[0])
    axes[1].text(4.4, 1.6, "ConditionB", fontsize=6, color=C[1])
    save(fig, "ridges_batch")


def sample_pca_concept():
    r = rng(15)
    from sklearn.decomposition import PCA
    fig, axes = S.figure("double", 64, 1, 3, gridspec_kw={"width_ratios": [1, 1.05, 1]})
    n_mice, markers = 8, ["CD3", "CD4", "CD8", "CD19", "NK1.1", "CD11b", "Ly6C", "Ly6G", "CD115", "MHCII"]
    cond = np.array([0] * 4 + [1] * 4)
    batch = np.array([0, 0, 1, 1, 0, 0, 1, 1])
    eff = r.normal(0, 1, len(markers))
    med = r.normal(0, 0.35, (n_mice, len(markers))) + np.outer(cond, eff * 0.9)
    med[5] += r.normal(0, 1.6, len(markers))  # an outlier animal
    ax = axes[0]
    for m in range(n_mice):
        pts = r.normal([m % 4 * 1.0, -(m // 4) * 1.4], 0.22, (60, 2))
        ax.scatter(pts[:, 0], pts[:, 1], s=1.5, c=C[cond[m]], lw=0, alpha=0.7)
        ax.text(m % 4 * 1.0, -(m // 4) * 1.4 + 0.5, f"M{m + 1}", ha="center", fontsize=5.8)
    ax.set_xlim(-0.6, 3.6)
    ax.set_ylim(-2.2, 0.9)
    blank(ax)
    ax.set_title("1 · cells of each mouse", loc="left")
    ax = axes[1]
    Z = (med - med.mean(0)) / med.std(0)
    ax.imshow(Z, cmap=S.DIVERGING, vmin=-2.5, vmax=2.5, aspect="auto")
    ax.set_xticks(range(len(markers)), markers, rotation=90, fontsize=5.5)
    ax.set_yticks(range(n_mice), [f"M{i + 1}" for i in range(n_mice)], fontsize=5.5)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("2 · one row of medians per mouse", loc="left")
    ax = axes[2]
    sc_ = PCA(2).fit(Z)
    P = sc_.transform(Z)
    for c in (0, 1):
        m = cond == c
        ax.scatter(P[m, 0], P[m, 1], s=22, c=C[c], ec="white", lw=0.6, label=["ConditionA", "ConditionB"][c])
    for i, (x, y) in enumerate(P):
        ax.text(x + 0.18, y + 0.12, f"M{i + 1}", fontsize=5.6)
    ax.annotate("outlier?", P[5], xytext=(P[5, 0] - 1.8, P[5, 1] - 1.2), fontsize=6, color=FLAG,
                arrowprops=dict(arrowstyle="->", lw=0.5, color=FLAG))
    ev = sc_.explained_variance_ratio_ * 100
    ax.set_xlabel(f"PC1 ({ev[0]:.0f}%)")
    ax.set_ylabel(f"PC2 ({ev[1]:.0f}%)")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(loc="lower left", fontsize=5.5, handletextpad=0.1)
    ax.set_title("3 · PCA: one dot = one mouse", loc="left")
    S.detach_axes(ax, trim=False)
    _ = batch
    save(fig, "sample_pca_concept")


# ======================================================================
# 8. dimensionality reduction
# ======================================================================
def subsample_scale():
    r = rng(16)
    fig, axes = S.figure("double", 56, 1, 3, gridspec_kw={"width_ratios": [1, 1, 1.25]})
    sizes = np.array([480, 210, 350, 90, 400, 260]) * 1000
    names = [f"S{i + 1}" for i in range(6)]
    axes[0].bar(names, sizes / 1000, color=S.NEUTRAL, width=0.7, lw=0)
    axes[0].set_ylabel("cells (thousands)")
    axes[0].set_title("Before: S1 has 5× more cells than S4", loc="left")
    axes[1].bar(names, sizes / 1000, color="none", ec=S.GRID, width=0.7, lw=0.8)
    axes[1].bar(names, np.minimum(sizes, 20000) / 1000, color=C[0], width=0.7, lw=0)
    axes[1].set_ylim(axes[0].get_ylim())
    axes[1].set_yticks(axes[0].get_yticks())
    axes[1].set_title("After: 20 000 from each", loc="left")
    for ax in axes[:2]:
        S.detach_axes(ax)
        S.categorical_axis(ax, "x")
    ax = axes[2]
    raw = {"CD11b": r.normal(2200, 700, 3000), "CD3": r.normal(900, 220, 3000), "MHCII": r.normal(300, 60, 3000)}
    for i, (k, v) in enumerate(raw.items()):
        z = (v - v.mean()) / v.std()
        ax.hist(v / 1000, bins=60, histtype="step", color=C[i], lw=0.9)
        ax.hist(z + 9, bins=60, histtype="stepfilled", color=C[i], alpha=0.35, lw=0, label=k)
    ax.axvline(5.2, color=S.GRID, lw=0.6)
    ax.text(2.0, ax.get_ylim()[1] * 0.95, "transformed", fontsize=6, ha="center")
    ax.text(9.0, ax.get_ylim()[1] * 0.95, "z-scored", fontsize=6, ha="center")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("z-score: every marker on the same scale", loc="left")
    ax.legend(loc="upper right", fontsize=5.5, bbox_to_anchor=(1.0, 0.85))
    S.detach_axes(ax, left=False, trim=False)
    save(fig, "subsample_scale")


def pca_concept():
    r = rng(17)
    n = 600
    a = r.normal(0, 1.6, n)
    b = r.normal(0, 0.45, n)
    th = np.deg2rad(32)
    X = np.column_stack([a * np.cos(th) - b * np.sin(th), a * np.sin(th) + b * np.cos(th)])
    lab = (a > 0).astype(int)
    fig, axes = S.figure("double", 60, 1, 3, gridspec_kw={"width_ratios": [1.1, 1, 0.8]})
    ax = axes[0]
    ax.scatter(X[:, 0], X[:, 1], s=2, c=[C[l] for l in lab], lw=0, alpha=0.6)
    for vec, s, name in (((np.cos(th), np.sin(th)), 3.2, "PC1"), ((-np.sin(th), np.cos(th)), 1.2, "PC2")):
        ax.annotate("", (vec[0] * s, vec[1] * s), (0, 0), arrowprops=dict(arrowstyle="-|>", lw=1, color=S.INK))
        ax.text(vec[0] * s * 1.08, vec[1] * s * 1.08, name, fontsize=6.5, fontweight="bold")
    ax.set_xlabel("CD11b")
    ax.set_ylabel("Ly6C")
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("PC1 = direction of largest spread", loc="left")
    S.detach_axes(ax, trim=False)
    ax = axes[1]
    ax.hist(a[lab == 0], bins=40, color=C[0], alpha=0.6, lw=0)
    ax.hist(a[lab == 1], bins=40, color=C[1], alpha=0.6, lw=0)
    ax.set_xlabel("PC1 score")
    ax.set_yticks([])
    ax.set_title("Cells projected on PC1", loc="left")
    S.detach_axes(ax, left=False)
    ax = axes[2]
    load = {"CD11b": 0.62, "Ly6C": 0.55, "CD115": 0.4, "CD3": -0.2, "CD19": -0.33}
    ax.barh(list(load)[::-1], list(load.values())[::-1],
            color=[C[7] if v > 0 else C[0] for v in list(load.values())[::-1]], height=0.6)
    ax.axvline(0, color=S.INK, lw=0.6)
    ax.set_xlabel("loading on PC1")
    ax.set_title("Loadings say what PC1 means", loc="left")
    S.detach_axes(ax)
    save(fig, "pca_concept")


def knn():
    r = rng(1)
    pts = np.vstack([r.normal([0, 0], 0.35, (12, 2)), r.normal([2.4, 1.0], 0.35, (12, 2)),
                     r.normal([1.0, 2.5], 0.3, (10, 2))])
    d = ((pts[:, None] - pts[None]) ** 2).sum(-1)
    nn = np.argsort(d, 1)[:, 1:4]
    fig, axes = S.figure("double", 62, 1, 2)
    ax = axes[0]
    i0 = int(np.argmin(((pts[:12] - pts[:12].mean(0)) ** 2).sum(1)))  # a cell in the middle of a population
    order = np.argsort(d[i0])
    ax.scatter(pts[:, 0], pts[:, 1], c=S.NEUTRAL, s=18, ec="white", lw=0.6, zorder=2)
    for j in order[1:4]:
        ax.plot(*pts[[i0, j]].T, color=C[0], lw=1, zorder=1)
        ax.scatter(*pts[j], c=C[0], s=18, ec="white", lw=0.6, zorder=3)
    ax.scatter(*pts[i0], c=S.INK, s=26, zorder=4)
    rad = np.sqrt(d[i0, order[3]])
    ax.add_patch(plt.Circle(pts[i0], rad, fill=False, ls="--", lw=0.6, ec=C[0]))
    ax.text(pts[i0, 0] + 0.1, pts[i0, 1] - rad - 0.3, "its 3 nearest\nneighbours", fontsize=6, color=C[0])
    ax.set_title("1 · find each cell's k nearest neighbours", loc="left")
    ax = axes[1]
    for i, js in enumerate(nn):
        for j in js:
            ax.plot(*pts[[i, j]].T, color=S.GRID, lw=0.8, zorder=1)
    cols = [C[0]] * 12 + [C[1]] * 12 + [C[2]] * 10
    ax.scatter(pts[:, 0], pts[:, 1], c=cols, s=22, ec="white", lw=0.6, zorder=2)
    ax.set_title("2 · connect them: populations = dense communities", loc="left")
    for ax in axes:
        blank(ax)
        ax.set_aspect("equal")
    save(fig, "knn")


def _toy_cytometry(n=3000, seed=18):
    """10-marker toy data: 3 discrete populations (one rare) + a branching trajectory."""
    r = rng(seed)
    d = 10
    centres = r.normal(0, 4, (3, d))
    pops = [r.normal(centres[0], 0.6, (900, d)), r.normal(centres[1], 1.2, (900, d)),
            r.normal(centres[2], 0.5, (90, d))]
    start, mid, ends = r.normal(0, 4, d), r.normal(0, 4, d), r.normal(0, 4, (2, d))
    t = r.uniform(0, 1, 560)
    stem = start + np.outer(t, mid - start) + r.normal(0, 0.35, (t.size, d))
    t1 = r.uniform(0, 1, 280)
    b1 = mid + np.outer(t1, ends[0] - mid) + r.normal(0, 0.35, (280, d))
    t2 = r.uniform(0, 1, 280)
    b2 = mid + np.outer(t2, ends[1] - mid) + r.normal(0, 0.35, (280, d))
    X = np.vstack(pops + [stem, b1, b2])
    lab = np.array(["population A"] * 900 + ["population B (broad)"] * 900 + ["rare population C"] * 90
                   + ["trajectory: stem"] * 560 + ["trajectory: branch 1"] * 280 + ["trajectory: branch 2"] * 280)
    pseudo = np.concatenate([np.full(1890, np.nan), t * 0.5, 0.5 + t1 * 0.5, 0.5 + t2 * 0.5])
    return X, lab, pseudo


def embeddings_compare():
    import anndata as ad
    import scanpy as sc
    X, lab, _ = _toy_cytometry()
    a = ad.AnnData(X.astype(np.float32))
    sc.pp.scale(a)
    sc.tl.pca(a, n_comps=9)
    sc.pp.neighbors(a, n_neighbors=15, use_rep="X_pca", random_state=0)
    sc.tl.umap(a, min_dist=0.3, random_state=0)
    from openTSNE import TSNE
    tsne = np.asarray(TSNE(perplexity=30, random_state=0, n_jobs=-1, verbose=False).fit(a.obsm["X_pca"]))
    import phate
    ph = phate.PHATE(knn=5, random_state=0, verbose=False, n_jobs=-1).fit_transform(a.obsm["X_pca"])
    embs = {"PCA": a.obsm["X_pca"][:, :2], "t-SNE": tsne, "UMAP": a.obsm["X_umap"], "PHATE": ph}
    cats = list(dict.fromkeys(lab))
    cmap = {c: C[i] for i, c in enumerate(cats)}
    fig, axes = S.figure("double", 64, 1, 4)
    r = rng(0)
    order = r.permutation(len(lab))
    for ax, (k, E) in zip(axes, embs.items()):
        ax.scatter(E[order, 0], E[order, 1], s=1.2, c=[cmap[l] for l in lab[order]], lw=0, rasterized=True)
        ax.set_title(k, loc="left")
        S.embedding_axes(ax, k.replace("-", ""), x_label=f"{k}1", y_label=f"{k}2")
    fig.legend(S.category_handles(cmap), list(cmap), loc="outside lower center", ncol=6, frameon=False)
    save(fig, "embeddings_compare")


# ======================================================================
# 9. clustering
# ======================================================================
def kmeans_steps():
    r = rng(19)
    pts = np.vstack([r.normal(c, 0.45, (120, 2)) for c in ([0, 0], [3, 0.4], [1.4, 2.6])])
    cent = np.array([[0.2, 2.8], [0.6, 2.2], [3.6, 2.6]])
    fig, axes = S.figure("double", 50, 1, 4)
    titles = ["1 · place k = 3 centres", "2 · assign to nearest", "3 · move centres to the mean",
              "… repeat until stable"]
    for step, ax in enumerate(axes):
        lab = np.argmin(((pts[:, None] - cent[None]) ** 2).sum(-1), 1)
        if step == 0:
            ax.scatter(pts[:, 0], pts[:, 1], s=2, c=S.NEUTRAL, lw=0)
        else:
            ax.scatter(pts[:, 0], pts[:, 1], s=2, c=[C[l] for l in lab], lw=0)
        new = np.array([pts[lab == k].mean(0) for k in range(3)])
        if step == 2:
            for k in range(3):
                ax.annotate("", new[k], cent[k], arrowprops=dict(arrowstyle="->", lw=0.7))
        ax.scatter(*cent.T, marker="X", s=40, c=S.INK, ec="white", lw=0.5, zorder=3)
        if step >= 2:
            cent = new
        if step == 3:
            for _ in range(10):
                lab = np.argmin(((pts[:, None] - cent[None]) ** 2).sum(-1), 1)
                cent = np.array([pts[lab == k].mean(0) for k in range(3)])
            ax.cla()
            ax.scatter(pts[:, 0], pts[:, 1], s=2, c=[C[l] for l in lab], lw=0)
            ax.scatter(*cent.T, marker="X", s=40, c=S.INK, ec="white", lw=0.5, zorder=3)
        ax.set_title(titles[step], loc="left")
        blank(ax)
        ax.set_aspect("equal")
    save(fig, "kmeans_steps")


def choose_k():
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    r = rng(20)
    pts = np.vstack([r.normal(c, 0.5, (200, 2)) for c in ([0, 0], [4, 0], [2, 3.5], [6, 3.5], [8, 0])])
    ks = list(range(2, 11))
    inert, sil = [], []
    for k in ks:
        km = KMeans(k, n_init=4, random_state=0).fit(pts)
        inert.append(km.inertia_)
        sil.append(silhouette_score(pts, km.labels_))
    fig, axes = S.figure("double", 52, 1, 3)
    km = KMeans(5, n_init=4, random_state=0).fit(pts)
    axes[0].scatter(pts[:, 0], pts[:, 1], s=2, c=[C[l] for l in km.labels_], lw=0)
    blank(axes[0])
    axes[0].set_title("Toy data with 5 populations", loc="left")
    axes[1].plot(ks, inert, "-o", color=C[0], ms=3)
    axes[1].annotate("elbow", (5, inert[3]), xytext=(6.5, inert[0] * 0.6), fontsize=6.3,
                     arrowprops=dict(arrowstyle="->", lw=0.5))
    axes[1].set_xlabel("k")
    axes[1].set_ylabel("within-cluster variance (inertia)")
    axes[1].set_title("Always decreases with k", loc="left")
    axes[2].plot(ks, sil, "-o", color=C[1], ms=3)
    axes[2].set_xlabel("k")
    axes[2].set_ylabel("silhouette (−1 … 1)")
    axes[2].set_title("Highest = best separated", loc="left")
    for ax in axes[1:]:
        S.detach_axes(ax)
    save(fig, "choose_k")


def flowsom_diagram():
    from sklearn.cluster import AgglomerativeClustering, KMeans
    r = rng(1)
    pts = np.vstack([r.normal(c, 0.4, (300, 2)) for c in ([0, 0], [3, 0.5], [1.5, 2.8], [4, 3])])
    som = KMeans(36, n_init=2, random_state=0).fit(pts)
    meta = AgglomerativeClustering(4, linkage="average").fit(som.cluster_centers_).labels_
    fig, axes = S.figure("double", 60, 1, 3, gridspec_kw={"width_ratios": [1, 1, 0.9]})
    axes[0].scatter(pts[:, 0], pts[:, 1], s=2, c=S.GRID, lw=0)
    axes[0].scatter(*som.cluster_centers_.T, s=20, c=S.INK_SECONDARY, ec="white", lw=0.5)
    axes[0].set_title("1 · 36 nodes cover the cells", loc="left")
    axes[1].scatter(pts[:, 0], pts[:, 1], s=2, c=S.GRID, lw=0)
    axes[1].scatter(*som.cluster_centers_.T, s=24, c=[C[m] for m in meta], ec="white", lw=0.5)
    axes[1].set_title("2 · nodes merged into 4 metaclusters", loc="left")
    for ax in axes[:2]:
        ax.set_xlabel("marker 1")
        ax.set_ylabel("marker 2")
        ax.set_xticks([])
        ax.set_yticks([])
        S.detach_axes(ax, trim=False)
    ax = axes[2]
    g = 6
    for i in range(36):
        x, y = i % g, i // g
        ax.add_patch(plt.Circle((x, y), 0.38, color=C[meta[i]]))
    ax.set_xlim(-0.6, g - 0.4)
    ax.set_ylim(-0.6, g - 0.4)
    ax.set_aspect("equal")
    blank(ax)
    ax.set_title("the 6 × 6 map grid", loc="left")
    save(fig, "flowsom")


def leiden_resolution():
    import anndata as ad
    import scanpy as sc
    X, lab, _ = _toy_cytometry(n=3000, seed=21)
    a = ad.AnnData(X.astype(np.float32))
    sc.pp.scale(a)
    sc.tl.pca(a, n_comps=9)
    sc.pp.neighbors(a, n_neighbors=15, use_rep="X_pca", random_state=0)
    sc.tl.umap(a, random_state=0)
    fig, axes = S.figure("double", 60, 1, 3)
    for ax, res in zip(axes, (0.05, 0.3, 1.5)):
        sc.tl.leiden(a, resolution=res, key_added="l", random_state=0, flavor="igraph", n_iterations=2,
                     directed=False)
        cl = a.obs["l"].astype(int).to_numpy()
        cols = S.categorical_colors(cl.max() + 1)
        ax.scatter(a.obsm["X_umap"][:, 0], a.obsm["X_umap"][:, 1], s=1, c=[cols[c] for c in cl], lw=0,
                   rasterized=True)
        ax.set_title(f"resolution {res}: {cl.max() + 1} clusters", loc="left")
        S.embedding_axes(ax, "UMAP")
    save(fig, "leiden_resolution")


def clusters_vs_gates():
    from sklearn.metrics import adjusted_rand_score
    r = rng(22)
    A = r.normal([0.25, 0.75], 0.07, (300, 2))
    B1 = r.normal([0.67, 0.80], 0.05, (150, 2))
    B2 = r.normal([0.82, 0.62], 0.05, (150, 2))
    Cc = r.normal([0.30, 0.25], 0.06, (150, 2))
    D = r.normal([0.45, 0.20], 0.05, (100, 2))
    pts = np.vstack([A, B1, B2, Cc, D])
    gate = np.array(["gate A"] * 300 + ["gate B"] * 300 + ["gate C"] * 150 + ["gate D"] * 100)
    clus = np.array(["1"] * 300 + ["2"] * 150 + ["3"] * 150 + ["4"] * 250)
    fig, axes = S.figure("double", 62, 1, 2, gridspec_kw={"width_ratios": [1, 1.1]})
    ax = axes[0]
    cm = {"1": C[0], "2": C[1], "3": C[2], "4": C[3]}
    ax.scatter(pts[:, 0], pts[:, 1], s=2.5, c=[cm[c] for c in clus], lw=0)
    for (x, y, w, h, n) in ((0.08, 0.55, 0.35, 0.4, "gate A"), (0.55, 0.45, 0.4, 0.5, "gate B"),
                            (0.12, 0.05, 0.26, 0.38, "gate C"), (0.385, 0.05, 0.17, 0.32, "gate D")):
        ax.add_patch(Rectangle((x, y), w, h, fill=False, ec=S.INK, lw=0.7))
        ax.text(x + 0.01, y + h + 0.01, n, fontsize=6)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("marker 1")
    ax.set_ylabel("marker 2")
    ax.set_title("Boxes = gates · colours = clusters", loc="left")
    S.detach_axes(ax, trim=False)
    import pandas as pd
    tab = pd.crosstab(pd.Series(clus, name="cluster"), pd.Series(gate, name="gate"), normalize="index")
    ax = axes[1]
    ax.imshow(tab.to_numpy(), cmap=S.SEQUENTIAL, vmin=0, vmax=1, aspect="auto")
    for i in range(tab.shape[0]):
        for j in range(tab.shape[1]):
            v = tab.iat[i, j]
            if v > 0:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.3, color="white" if v > 0.5 else S.INK)
    ax.set_xticks(range(tab.shape[1]), tab.columns)
    ax.set_yticks(range(tab.shape[0]), [f"cluster {c}" for c in tab.index])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ari = adjusted_rand_score(gate, clus)
    ax.set_title(f"Confusion table (ARI = {ari:.2f})", loc="left")
    ax.text(1.02, 0.5, "gate B is split\ninto 2 clusters;\nC and D merge\ninto cluster 4", transform=ax.transAxes,
            fontsize=6, color=S.INK_SECONDARY, va="center")
    save(fig, "clusters_vs_gates")


# ======================================================================
# 10. from populations to results
# ======================================================================
def frequencies_concept():
    fig, axes = S.figure("double", 60, 1, 2, gridspec_kw={"width_ratios": [1.15, 1]})
    pops = ["B cells", "T cells", "NK cells", "Monocytes", "Neutrophils"]
    counts = np.array([[5200, 3100, 400, 900, 2400], [4100, 3600, 300, 1500, 3000], [6000, 2500, 500, 700, 1800],
                       [3500, 2900, 350, 2100, 4600]])
    ax = axes[0]
    ax.axis("off")
    ax.text(0, 0.95, "Counts per sample (cells with each label)", fontsize=6.8, fontweight="bold")
    for j, p in enumerate(pops):
        ax.text(0.2 + j * 0.16, 0.82, p, fontsize=5.6, ha="center", rotation=0)
    for i in range(4):
        ax.text(0, 0.7 - i * 0.11, f"mouse {i + 1}", fontsize=6)
        for j in range(5):
            ax.text(0.2 + j * 0.16, 0.7 - i * 0.11, f"{counts[i, j]:,}", fontsize=6, ha="center", family="monospace")
    pct = 100 * counts / counts.sum(1, keepdims=True)
    ax.text(0, 0.18, "÷ total of the row  →  % of the analysed cells", fontsize=6.3, color=C[0])
    ax.text(0, 0.06, f"mouse 1: B cells = 5 200 / {counts[0].sum():,} = {pct[0, 0]:.1f}%", fontsize=6,
            family="monospace", color=S.INK_SECONDARY)
    ax = axes[1]
    bottom = np.zeros(4)
    for j, p in enumerate(pops):
        ax.bar(range(4), pct[:, j], bottom=bottom, color=C[j], width=0.7, ec="white", lw=0.5, label=p)
        bottom += pct[:, j]
    ax.set_xticks(range(4), [f"mouse {i + 1}" for i in range(4)])
    ax.set_ylabel("% of cells")
    ax.set_ylim(0, 100)
    ax.set_title("Composition (bars sum to 100%)", loc="left")
    S.detach_axes(ax)
    S.categorical_axis(ax, "x")
    h, l = ax.get_legend_handles_labels()
    S.legend_outside(ax, h[::-1], l[::-1])
    save(fig, "frequencies_concept")


def compositional():
    fig, axes = S.figure("double", 58, 1, 2)
    pops = ["B cells", "T cells", "Monocytes", "Neutrophils"]
    before = np.array([400, 300, 100, 200.0])
    after = before.copy()
    after[3] = 600
    for ax, (vals, ylabel, title) in zip(axes, ((np.vstack([before, after]), "cells per µl blood",
                                                 "Absolute numbers: only neutrophils change"),
                                                (100 * np.vstack([before / before.sum(), after / after.sum()]),
                                                 "% of leukocytes", "Percentages: everything seems to change"))):
        bottom = np.zeros(2)
        for j, p in enumerate(pops):
            ax.bar([0, 1], vals[:, j], bottom=bottom, color=C[j], width=0.55, ec="white", lw=0.5, label=p)
            for k in (0, 1):
                ax.text(k, bottom[k] + vals[k, j] / 2, f"{vals[k, j]:.0f}", ha="center", va="center", fontsize=6,
                        color="white")
            bottom += vals[:, j]
        ax.set_xticks([0, 1], ["control", "treated"])
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left")
        S.detach_axes(ax)
        S.categorical_axis(ax, "x")
    h, l = axes[1].get_legend_handles_labels()
    S.legend_outside(axes[1], h[::-1], l[::-1])
    save(fig, "compositional")


def small_n():
    from scipy import stats
    fig, axes = S.figure("double", 58, 1, 2, gridspec_kw={"width_ratios": [1.1, 1]})
    ax = axes[0]
    ns = np.arange(2, 9)
    pmin = [stats.mannwhitneyu(np.arange(n), np.arange(n) + 100, alternative="two-sided").pvalue for n in ns]
    ax.plot(ns, pmin, "-o", color=C[0], ms=3.5)
    ax.axhline(0.05, color=FLAG, lw=0.7, ls="--")
    ax.text(8, 0.06, "p = 0.05", ha="right", fontsize=6, color=FLAG)
    for n, p in zip(ns[:3], pmin[:3]):
        ax.text(n + 0.15, p, f"{p:.2f}", fontsize=6, va="bottom")
    ax.set_yscale("log")
    ax.set_xlabel("animals per condition")
    ax.set_ylabel("smallest possible p (Mann–Whitney)")
    ax.set_title("Even perfect separation needs n ≥ 4", loc="left")
    S.detach_axes(ax)
    ax = axes[1]
    ax.axis("off")
    ax.text(0, 0.93, "With 2 vs 2 mice there are only 6 ways to rank them", fontsize=6.8, fontweight="bold")
    arr = list(combinations(range(4), 2))
    for i, a in enumerate(arr):
        y = 0.78 - i * 0.12
        for k in range(4):
            col = C[0] if k in a else C[1]
            ax.scatter([0.08 + k * 0.08], [y], s=36, color=col, transform=ax.transAxes, clip_on=False)
        tag = "most extreme" if a in ((0, 1), (2, 3)) else ""
        ax.text(0.45, y, tag, fontsize=6, va="center", color=S.INK_SECONDARY)
    ax.text(0, 0.0, "2 of the 6 orderings are 'perfect separation' → p = 2/6 = 0.33.\n"
            "facsverse flags such comparisons as low_n: describe them, do not test them.",
            fontsize=6, color=S.INK_SECONDARY)
    save(fig, "small_n")


def multiple_testing():
    r = rng(23)
    n = 20
    p = r.uniform(0, 1, n)
    p[0] = 0.0008
    p[1] = 0.03
    order = np.argsort(p)
    ps = p[order]
    q = np.minimum.accumulate((ps * n / (np.arange(n) + 1))[::-1])[::-1]
    fig, ax = S.figure("double", 56)
    x = np.arange(1, n + 1)
    ax.plot(x, ps, "o", color=C[0], ms=3.5, label="raw p")
    ax.plot(x, np.clip(q, 0, 1), "s", color=C[1], ms=3, label="BH-adjusted p")
    ax.plot(x, 0.05 * x / n, color=S.INK_SECONDARY, lw=0.6, ls=":", label="BH line: 0.05 × rank / 20")
    ax.axhline(0.05, color=FLAG, lw=0.7, ls="--")
    ax.set_yscale("log")
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.set_xlabel("populations, sorted by p")
    ax.set_ylabel("p value")
    ax.set_title("20 populations tested: by chance ~1 has p < 0.05; after BH only the real effect survives",
                 loc="left")
    ax.legend(loc="lower right")
    S.detach_axes(ax)
    save(fig, "multiple_testing")


def population_profile_concept():
    from scipy.cluster.hierarchy import dendrogram, linkage
    r = rng(24)
    markers = ["CD11b", "Ly6C", "CD115", "MHCII", "CD62L", "CX3CR1"]
    cond = np.array([0, 0, 0, 1, 1, 1])
    M = r.normal(0, 0.2, (6, len(markers))) + np.outer(cond, [0.3, 1.8, 0.2, -1.5, 1.2, 0.0])
    Z = (M - M.mean(0)) / M.std(0)
    L = linkage(Z, "average")
    fig = plt.figure(figsize=(170 * S.MM, 56 * S.MM), layout="constrained")
    gs = fig.add_gridspec(1, 4, width_ratios=[0.35, 0.08, 1, 1.1])
    axd = fig.add_subplot(gs[0])
    dn = dendrogram(L, orientation="left", ax=axd, color_threshold=0, above_threshold_color=S.INK_SECONDARY,
                    no_labels=True)
    blank(axd)
    order = dn["leaves"][::-1]
    axs = fig.add_subplot(gs[1])
    axs.imshow(cond[order][:, None], cmap=S.discrete_cmap([C[0], C[1]]), aspect="auto")
    blank(axs)
    axh = fig.add_subplot(gs[2])
    axh.imshow(Z[order], cmap=S.DIVERGING, vmin=-2, vmax=2, aspect="auto")
    axh.set_xticks(range(len(markers)), markers, rotation=90)
    axh.set_yticks(range(6), [f"mouse {i + 1}" for i in order])
    axh.tick_params(length=0)
    for s in axh.spines.values():
        s.set_visible(False)
    axh.set_title("Monocytes: median per mouse", loc="left")
    axt = fig.add_subplot(gs[3])
    axt.axis("off")
    axt.text(0, 0.9, "Do the mice split by condition?", fontsize=6.8, fontweight="bold")
    axt.text(0, 0.72, "Cut the tree into 2 branches and compare\nwith the conditions (ARI).", fontsize=6.2)
    axt.text(0, 0.47, "ARI = 1: the branches ARE the conditions.", fontsize=6.2, color=C[0])
    axt.text(0, 0.26, "p_perm: how often a random relabelling\nof the mice agrees as well.\n"
             "3 vs 3 perfect split → p = 2/20 = 0.10.", fontsize=6.2, color=S.INK_SECONDARY)
    axt.text(0, 0.02, "blue / orange strip = ConditionA / B", fontsize=5.8, color=S.INK_SECONDARY)
    save(fig, "population_profile_concept")


def decisions():
    fig, ax = plt.subplots(figsize=(170 * S.MM, 66 * S.MM))
    ax.set_xlim(0, 17)
    ax.set_ylim(0, 6.6)
    ax.axis("off")
    steps = [("01 Import", "which groups?\nrename gates?"), ("02 QC", "outlier mice?\nbatch effects?"),
             ("03 DR", "analysis gate,\nmarkers, populations\nto remove"), ("04 Clustering", "k, resolution,\nname clusters"),
             ("05 Statistics", "gates or clusters?\nwhich comparisons?")]
    for i, (t, s) in enumerate(steps):
        x = 0.2 + i * 3.4
        box(ax, x, 3.6, 2.9, 1.5, [C[1], C[2], C[3], C[4], C[6]][i], t, fs=7.5)
        ax.text(x + 1.45, 3.3, s, ha="center", va="top", fontsize=6.2, linespacing=1.35)
        if i < 4:
            arrow(ax, (x + 2.95, 4.35), (x + 3.35, 4.35))
    ax.text(8.5, 5.85, "The computer does the arithmetic; at every step a person decides", ha="center",
            fontsize=7.5, fontweight="bold")
    ax.text(8.5, 0.7, "Decisions that need you to look at the data are written in the notebook (a list or a "
            "dictionary you fill in).\nSettings that describe the experiment live in the YAML config.",
            ha="center", fontsize=6.2, color=S.INK_SECONDARY, linespacing=1.4)
    save(fig, "decisions")


FIGURES = [pipeline, biaxial_explosion, fcs_table, pulse, spectra, compensation, unmixing, transforms,
           transform_histograms, gating_mask, gating_tree_and, leaf_labels, concordance_edge, population_names,
           anndata_diagram, pseudoreplication, time_stability, ridges_batch, sample_pca_concept, subsample_scale,
           pca_concept, knn, embeddings_compare, kmeans_steps, choose_k, flowsom_diagram, leiden_resolution,
           clusters_vs_gates, frequencies_concept, compositional, small_n, multiple_testing,
           population_profile_concept, decisions]


if __name__ == "__main__":
    S.set_style()
    wanted = set(sys.argv[1:])
    for f in FIGURES:
        if not wanted or f.__name__ in wanted:
            f()
    print("diagrams written to", OUT)
