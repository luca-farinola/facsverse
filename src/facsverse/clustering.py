"""Clustering: KMeans, FlowSOM, Leiden, and comparison with manual gates.

Clusters never overwrite the FlowJo annotation. Each method writes its own
``obs`` column (``kmeans``, ``flowsom``, ``leiden``) next to
``flowjo_population``; the user then picks ``analysis.annotation_key``.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd


def _rep(adata, use_rep: str | None):
    if use_rep is None or use_rep == "X":
        return np.asarray(adata.X)
    return np.asarray(adata.obsm[use_rep])


def kmeans_scan(adata, ks, use_rep: str | None = "X_pca", n_silhouette: int = 10000, seed: int = 0) -> pd.DataFrame:
    """Inertia (elbow) and silhouette score for several ``k``.

    The silhouette (−1..1, higher = better separated) is computed on a random
    subset of ``n_silhouette`` cells to keep it fast.
    """
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    X = _rep(adata, use_rep)
    rng = np.random.default_rng(seed)
    sub = rng.choice(X.shape[0], min(n_silhouette, X.shape[0]), replace=False)
    rows = []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=4, random_state=seed).fit(X)
        rows.append({"k": k, "inertia": km.inertia_, "silhouette": silhouette_score(X[sub], km.labels_[sub])})
    return pd.DataFrame(rows)


def run_kmeans(adata, k: int, use_rep: str | None = "X_pca", key: str = "kmeans", seed: int = 0):
    from sklearn.cluster import KMeans
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(_rep(adata, use_rep))
    adata.obs[key] = pd.Categorical([str(c + 1) for c in km.labels_], categories=[str(i + 1) for i in range(k)])
    return adata


def run_leiden(adata, resolution: float = 1.0, key: str = "leiden", seed: int = 0):
    """Graph clustering on the kNN graph (run ``dr.run_neighbors`` first)."""
    import scanpy as sc
    sc.tl.leiden(adata, resolution=resolution, key_added=key, random_state=seed,
                 flavor="igraph", n_iterations=2, directed=False)
    return adata


def run_flowsom(
    adata,
    markers: list[str],
    xdim: int = 10,
    ydim: int = 10,
    n_clusters: int = 12,
    seed: int = 0,
    key: str = "flowsom",
    layer: str | None = None,
    max_cells: int | None = 500000,
):
    """FlowSOM (Van Gassen et al. 2015) via the ``flowsom`` package (saeyslab).

    1. A self-organising map with ``xdim x ydim`` nodes is trained on the
       markers; every cell is assigned to its closest node (``{key}_som``).
    2. The nodes are grouped into ``n_clusters`` metaclusters by consensus
       hierarchical clustering (``{key}``).

    Runs on all cells you pass (typically the whole analysis gate, not the
    DR subsample). If there are more than ``max_cells``, the SOM is trained
    on a random subset and every cell is then mapped to the trained SOM.
    """
    try:
        import flowsom as fs
    except ImportError as exc:
        raise ImportError("FlowSOM needs the 'flowsom' package: pip install flowsom") from exc
    import anndata as ad

    X = np.asarray(adata[:, markers].layers[layer] if layer else adata[:, markers].X, dtype=np.float32)
    train = np.arange(X.shape[0])
    if max_cells and X.shape[0] > max_cells:
        train = np.sort(np.random.default_rng(seed).choice(X.shape[0], max_cells, replace=False))
    ad_train = ad.AnnData(X[train], var=pd.DataFrame(index=markers))
    try:
        fsom = fs.FlowSOM(ad_train, cols_to_use=list(range(len(markers))), xdim=xdim, ydim=ydim,
                          n_clusters=n_clusters, seed=seed)
        if len(train) == X.shape[0]:
            cell = fsom.get_cell_data()
        else:  # map every cell onto the trained SOM
            cell = fsom.new_data(ad.AnnData(X, var=pd.DataFrame(index=markers))).get_cell_data()
        som = np.asarray(cell.obs["clustering"]).astype(int)
        meta = np.asarray(cell.obs["metaclustering"]).astype(int)
    except ValueError as exc:
        # flowsom <= 0.2.2 with pandas >= 3 fails while summarising a SOM node that got no cells
        # ("assignment destination is read-only"). The labels do not need that summary: run the
        # same estimator FlowSOM wraps, with FlowSOM's defaults, which gives the same labels.
        if "read-only" not in str(exc):
            raise
        from flowsom.models import FlowSOMEstimator

        fsom = FlowSOMEstimator(xdim=xdim, ydim=ydim, rlen=10, mst=1, alpha=(0.05, 0.01), seed=seed,
                                n_clusters=n_clusters)
        meta = np.asarray(fsom.fit_predict(X[train])).astype(int)
        som = np.asarray(fsom.cluster_labels_).astype(int)
        if len(train) < X.shape[0]:
            meta = np.asarray(fsom.predict(X)).astype(int)
            som = np.asarray(fsom.cluster_labels_).astype(int)
    adata.obs[f"{key}_som"] = pd.Categorical((som + 1).astype(str), categories=[str(i + 1) for i in range(xdim * ydim)])
    adata.obs[key] = pd.Categorical((meta + 1).astype(str), categories=[str(i + 1) for i in range(n_clusters)])
    adata.uns[key] = {"xdim": xdim, "ydim": ydim, "n_clusters": n_clusters, "markers": np.asarray(markers, dtype=str),
                      "n_train": int(len(train))}
    return fsom


def transfer_labels(source, target, key: str):
    """Copy ``source.obs[key]`` to ``target`` for the cells (obs_names) they share."""
    common = target.obs_names.intersection(source.obs_names)
    if len(common) < target.n_obs:
        warnings.warn(f"{target.n_obs - len(common)} target cells are not in the source; set to NaN.")
    vals = source.obs[key].reindex(target.obs_names)
    target.obs[key] = pd.Categorical(vals, categories=source.obs[key].cat.categories)
    if f"{key}_colors" in source.uns:
        target.uns[f"{key}_colors"] = source.uns[f"{key}_colors"]
    return target


def compare_to_gates(adata, cluster_key: str, gate_key: str = "flowjo_population", exclude: tuple[str, ...] = ("ungated",)):
    """Agreement between clusters and manual gates.

    Returns ``(scores, table)``: ARI and NMI (0 = random, 1 = identical
    partition) and a clusters x populations table with the fraction of each
    cluster that falls in each gated population.
    """
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
    obs = adata.obs
    keep = ~obs[gate_key].astype(str).isin(exclude) & obs[cluster_key].notna()
    a, b = obs.loc[keep, gate_key].astype(str), obs.loc[keep, cluster_key].astype(str)
    scores = {"ARI": adjusted_rand_score(a, b), "NMI": normalized_mutual_info_score(a, b), "n_cells": int(keep.sum())}
    tab = pd.crosstab(b, a, normalize="index")
    tab.index.name = cluster_key
    return scores, tab


def cluster_medians(adata, key: str, markers: list[str], layer: str | None = None) -> pd.DataFrame:
    X = adata[:, markers].layers[layer] if layer else adata[:, markers].X
    df = pd.DataFrame(np.asarray(X), columns=markers, index=adata.obs_names)
    df[key] = adata.obs[key].to_numpy()
    return df.groupby(key, observed=True)[markers].median()


def otsu_threshold(values: np.ndarray, bins: int = 256) -> float:
    """Otsu's threshold: the cut that best separates a bimodal distribution."""
    v = values[np.isfinite(values)]
    hist, edges = np.histogram(v, bins=bins)
    mids = 0.5 * (edges[:-1] + edges[1:])
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    m0 = np.cumsum(hist * mids) / np.maximum(w0, 1)
    m1 = (np.sum(hist * mids) - np.cumsum(hist * mids)) / np.maximum(w1, 1)
    between = w0 * w1 * (m0 - m1) ** 2
    return float(mids[np.argmax(between)])


def fraction_positive(adata, key: str, markers: list[str], layer: str | None = None, thresholds: dict | None = None) -> pd.DataFrame:
    """Fraction of cells above a per-marker threshold (Otsu unless given), per cluster."""
    X = np.asarray(adata[:, markers].layers[layer] if layer else adata[:, markers].X)
    thr = {m: (thresholds or {}).get(m, otsu_threshold(X[:, j])) for j, m in enumerate(markers)}
    pos = pd.DataFrame(X > np.array([thr[m] for m in markers]), columns=markers)
    pos[key] = adata.obs[key].to_numpy()
    out = pos.groupby(key, observed=True)[markers].mean()
    out.attrs["thresholds"] = thr
    return out
