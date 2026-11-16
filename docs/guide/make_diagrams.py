"""Concept figures for the student guide (synthetic data, facsverse style).

    python docs/guide/make_diagrams.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Polygon

from facsverse.plotting import style as S

OUT = Path(__file__).parent / "img"
rng = np.random.default_rng(1)


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=220)
    plt.close(fig)


def compensation():
    n = 1500
    true = np.vstack([
        rng.normal([300, 300], 120, (n, 2)),
        rng.normal([30000, 300], [6000, 120], (n, 2)),
        rng.normal([300, 25000], [120, 5000], (n, 2)),
    ])
    S_ = np.array([[1.0, 0.25], [0.05, 1.0]])           # FITC spills 25% into PE
    meas = true @ S_
    comp = meas @ np.linalg.inv(S_)
    t = lambda x: np.arcsinh(x / 150)                      # noqa: E731
    fig, axes = S.figure("double", 62, 1, 2)
    for ax, d, title in ((axes[0], meas, "Measured (with spillover)"), (axes[1], comp, r"Compensated: $m \cdot S^{-1}$")):
        ax.scatter(t(d[:, 0]), t(d[:, 1]), s=1.2, c=S.CATEGORICAL[0], lw=0, alpha=0.5, rasterized=True)
        ax.set_xlabel("FITC detector")
        ax.set_ylabel("PE detector")
        ticks = [0, 1e3, 1e4, 1e5]
        ax.set_xticks(t(np.array(ticks)), ["0", "10³", "10⁴", "10⁵"])
        ax.set_yticks(t(np.array(ticks)), ["0", "10³", "10⁴", "10⁵"])
        ax.set_title(title, loc="left")
        S.detach_axes(ax)
    axes[0].annotate("FITC$^+$ cells appear\nPE-positive", (t(30000), t(7500)), xytext=(t(1200), t(60000)),
                     arrowprops=dict(arrowstyle="->", lw=0.6), fontsize=6.5)
    axes[0].text(0.98, 0.04, "S = [[1, 0.25],\n       [0.05, 1]]", transform=axes[0].transAxes, ha="right",
                 fontsize=6.5, family="monospace", color=S.INK_SECONDARY)
    save(fig, "compensation")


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
        axes[0].plot(x, v, color=S.CATEGORICAL[i], lw=1.2, label=k)
        axes[1].plot(x, v, color=S.CATEGORICAL[i], lw=1.2)
    axes[0].set_xlabel("Raw intensity")
    axes[0].set_ylabel("Transformed value (scaled)")
    axes[0].legend(loc="lower right")
    axes[0].set_title("Full range", loc="left")
    axes[1].set_xlim(-2000, 5000)
    axes[1].axvline(0, color=S.GRID, lw=0.6)
    axes[1].set_xlabel("Raw intensity (zoom around 0)")
    axes[1].set_title("Near zero: log fails, biex/arcsinh stay linear", loc="left")
    for ax in axes:
        S.detach_axes(ax)
    save(fig, "transforms")


def gating_mask():
    pts = np.vstack([rng.normal([0.3, 0.3], 0.07, (250, 2)), rng.normal([0.7, 0.65], 0.08, (250, 2)),
                     rng.uniform(0, 1, (80, 2))])
    poly = np.array([[0.5, 0.45], [0.92, 0.45], [0.95, 0.9], [0.55, 0.92]])
    from matplotlib.path import Path as MPath
    inside = MPath(poly).contains_points(pts)
    fig = plt.figure(figsize=(170 * S.MM, 58 * S.MM), layout="constrained")
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.15])
    ax = fig.add_subplot(gs[0])
    ax.scatter(pts[~inside, 0], pts[~inside, 1], s=4, c=S.NEUTRAL, lw=0)
    ax.scatter(pts[inside, 0], pts[inside, 1], s=4, c=S.CATEGORICAL[0], lw=0)
    ax.add_patch(Polygon(poly, fill=False, ec=S.INK, lw=0.9))
    ax.text(0.73, 0.94, "gate 'CD11b+'", ha="center", fontsize=6.5)
    ax.set_xlabel("CD11b")
    ax.set_ylabel("SSC-A")
    ax.set_xticks([])
    ax.set_yticks([])
    S.detach_axes(ax, trim=False)
    ax2 = fig.add_subplot(gs[1])
    ax2.axis("off")
    rows = [("event", "Lymphocytes", "Single Cells", "CD11b+")]
    for i in range(8):
        rows.append((str(i), "True", "True" if i != 3 else "False", "True" if inside[i + 250] and i != 3 else "False"))
    for r, row in enumerate(rows):
        for c, val in enumerate(row):
            color = S.INK if r == 0 else (S.CATEGORICAL[0] if val == "True" else (S.NEUTRAL if val == "False" else S.INK))
            ax2.text(0.02 + c * 0.25, 0.95 - r * 0.1, val, fontsize=6.8, color=color,
                     fontweight="bold" if r == 0 else "normal", family="monospace" if r else None)
    ax2.text(0.02, 0.0, "adata.obsm['gates']: one column per gate, one row per event", fontsize=6.5,
             color=S.INK_SECONDARY)
    save(fig, "gating_mask")


def anndata_diagram():
    fig, ax = plt.subplots(figsize=(150 * S.MM, 78 * S.MM))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")

    def box(x, y, w, h, color, title, sub):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc=color, ec="white", lw=1.5))
        ax.text(x + w / 2, y + h / 2 + 0.15, title, ha="center", va="center", fontsize=8, color="white",
                fontweight="bold")
        ax.text(x + w / 2, y + h / 2 - 0.25, sub, ha="center", va="center", fontsize=6, color="white")
    box(2.2, 0.6, 4.2, 3.6, S.CATEGORICAL[0], "X", "events × channels\n(transformed intensities)")
    box(0.2, 0.6, 1.9, 3.6, S.CATEGORICAL[1], "obs", "per event:\nsample, group,\nkeywords,\nFlowJo population")
    box(2.2, 4.3, 4.2, 1.2, S.CATEGORICAL[2], "var", "per channel: marker, fluorochrome, type")
    box(6.5, 0.6, 1.6, 3.6, S.CATEGORICAL[6], "obsm", "gates,\nX_pca,\nX_umap")
    box(8.3, 0.6, 1.6, 4.9, "#52514e", "uns", "gating tree,\ngate counts,\ntransforms,\nprovenance")
    ax.text(4.3, 0.25, "3 032 040 events × 23 channels in the example", ha="center", fontsize=6.5,
            color=S.INK_SECONDARY)
    save(fig, "anndata")


def knn():
    pts = np.vstack([rng.normal([0, 0], 0.35, (12, 2)), rng.normal([2.4, 1.0], 0.35, (12, 2)),
                     rng.normal([1.0, 2.5], 0.3, (10, 2))])
    d = ((pts[:, None] - pts[None]) ** 2).sum(-1)
    nn = np.argsort(d, 1)[:, 1:4]
    fig, ax = S.figure(90, 62)
    for i, js in enumerate(nn):
        for j in js:
            ax.plot(*pts[[i, j]].T, color=S.GRID, lw=0.8, zorder=1)
    cols = [S.CATEGORICAL[0]] * 12 + [S.CATEGORICAL[1]] * 12 + [S.CATEGORICAL[2]] * 10
    ax.scatter(pts[:, 0], pts[:, 1], c=cols, s=22, ec="white", lw=0.6, zorder=2)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("k-nearest-neighbour graph (k = 3)", loc="left")
    save(fig, "knn")


def clustering_diagram():
    from sklearn.cluster import KMeans
    pts = np.vstack([rng.normal(c, 0.4, (300, 2)) for c in ([0, 0], [3, 0.5], [1.5, 2.8], [4, 3])])
    fig, axes = S.figure("double", 60, 1, 2)
    km = KMeans(4, n_init=4, random_state=0).fit(pts)
    cm = S.categorical_colors(4)
    axes[0].scatter(pts[:, 0], pts[:, 1], s=2, c=[cm[l] for l in km.labels_], lw=0)
    axes[0].scatter(*km.cluster_centers_.T, marker="X", s=40, c=S.INK)
    axes[0].set_title("KMeans: k = 4 centroids", loc="left")
    # SOM-like grid: 6x6 prototypes (k-means with 36 centres, ordered) coloured by metacluster
    som = KMeans(36, n_init=2, random_state=0).fit(pts)
    meta = KMeans(4, n_init=4, random_state=0).fit(som.cluster_centers_).labels_
    axes[1].scatter(pts[:, 0], pts[:, 1], s=2, c="#e4e3df", lw=0)
    axes[1].scatter(*som.cluster_centers_.T, s=26, c=[cm[m] for m in meta], ec="white", lw=0.6)
    axes[1].set_title("FlowSOM: 36 nodes → 4 metaclusters", loc="left")
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("marker 1")
        ax.set_ylabel("marker 2")
        S.detach_axes(ax, trim=False)
    save(fig, "clustering")


if __name__ == "__main__":
    S.set_style()
    compensation()
    transforms()
    gating_mask()
    anndata_diagram()
    knn()
    clustering_diagram()
    print("diagrams written to", OUT)
