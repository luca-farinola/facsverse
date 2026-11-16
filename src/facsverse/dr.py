"""Dimensionality reduction: subsampling, PCA, kNN graph, UMAP, t-SNE, PHATE.

Why subsample? UMAP, t-SNE and PHATE scale badly with millions of events,
and an embedding of 20 000 cells per sample already shows every population
above ~0.05 %. Subsampling is **stratified by sample** (same number of cells
per sample) so that large samples do not dominate the picture.
"""
from __future__ import annotations

import warnings

import numpy as np
import scanpy as sc


def subsample(adata, n_per_sample: int, key: str = "sample_id", seed: int = 0, copy: bool = True):
    """Take up to ``n_per_sample`` random events from each level of ``key``."""
    rng = np.random.default_rng(seed)
    codes = adata.obs[key].to_numpy()
    idx = []
    for level in adata.obs[key].unique():
        pos = np.flatnonzero(codes == level)
        if pos.size > n_per_sample:
            pos = rng.choice(pos, n_per_sample, replace=False)
        idx.append(pos)
    idx = np.sort(np.concatenate(idx))
    sub = adata[idx]
    return sub.copy() if copy else sub


def prepare(adata, markers: list[str], scale: bool = True, max_value: float = 10.0):
    """Restrict to ``markers`` and (optionally) z-score them.

    The transformed values are kept in ``layers['transformed']`` for plotting
    expression; ``X`` becomes the (scaled) matrix used by PCA/neighbours.
    """
    ad = adata[:, markers].copy()
    ad.layers["transformed"] = ad.X.copy()
    if np.isnan(ad.X).any():
        raise ValueError("NaNs in the selected markers: some samples lack them. Use qc.shared_markers().")
    if scale:
        sc.pp.scale(ad, max_value=max_value)
    ad.uns["dr_markers"] = np.asarray(markers, dtype=str)
    return ad


def run_pca(adata, n_comps: int | None = None, seed: int = 0):
    n_max = min(adata.n_vars - 1, adata.n_obs - 1)
    n = min(n_comps or n_max, n_max)
    sc.tl.pca(adata, n_comps=n, svd_solver="arpack" if n < n_max else "full", random_state=seed)
    return adata


def run_harmony(adata, key: str, basis: str = "X_pca"):
    """Harmony integration on the PCA (adds ``obsm['X_pca_harmony']``)."""
    import scanpy.external as sce
    sce.pp.harmony_integrate(adata, key, basis=basis, adjusted_basis=f"{basis}_harmony")
    return f"{basis}_harmony"


def run_neighbors(adata, n_neighbors: int = 15, use_rep: str = "X_pca", seed: int = 0):
    sc.pp.neighbors(adata, n_neighbors=n_neighbors, use_rep=use_rep, random_state=seed)
    return adata


def run_umap(adata, min_dist: float = 0.3, seed: int = 0):
    sc.tl.umap(adata, min_dist=min_dist, random_state=seed)
    return adata


def run_tsne(adata, perplexity: float = 30.0, use_rep: str = "X_pca", seed: int = 0, n_jobs: int = -1):
    """t-SNE with openTSNE (fast FFT-accelerated) or scanpy as a fallback."""
    X = adata.obsm[use_rep] if use_rep in adata.obsm else adata.X
    try:
        from openTSNE import TSNE
        emb = TSNE(perplexity=perplexity, n_jobs=n_jobs, random_state=seed, verbose=False).fit(np.asarray(X))
        adata.obsm["X_tsne"] = np.asarray(emb)
        adata.uns["tsne"] = {"params": {"perplexity": perplexity, "method": "openTSNE", "use_rep": use_rep}}
    except ImportError:
        warnings.warn("openTSNE not installed; using scanpy's t-SNE (slower).")
        sc.tl.tsne(adata, perplexity=perplexity, use_rep=use_rep, random_state=seed)
    return adata


def run_phate(adata, knn: int = 5, use_rep: str = "X_pca", seed: int = 0, n_jobs: int = -1, t: str | int = "auto"):
    """PHATE embedding (diffusion-based, preserves continuous trajectories)."""
    try:
        import phate
    except ImportError as exc:
        raise ImportError("PHATE needs the 'phate' package: pip install phate") from exc
    X = adata.obsm[use_rep] if use_rep in adata.obsm else adata.X
    op = phate.PHATE(n_components=2, knn=knn, t=t, n_jobs=n_jobs, random_state=seed, verbose=False)
    adata.obsm["X_phate"] = op.fit_transform(np.asarray(X))
    adata.uns["phate"] = {"params": {"knn": knn, "t": str(t), "use_rep": use_rep}}
    return adata


def run_all(adata, markers: list[str], cfg_dr, slow: bool = True):
    """Convenience pipeline used by notebook 03.

    Returns ``(ad_fast, ad_slow)``: the PCA/UMAP subsample and the smaller
    t-SNE/PHATE subsample (a subset of the first, so cells match).
    """
    ad_fast = prepare(subsample(adata, cfg_dr.n_cells_per_sample, seed=cfg_dr.seed), markers, scale=cfg_dr.scale)
    run_pca(ad_fast, cfg_dr.n_pcs, seed=cfg_dr.seed)
    rep = "X_pca"
    if cfg_dr.harmony_key:
        rep = run_harmony(ad_fast, cfg_dr.harmony_key)
    run_neighbors(ad_fast, cfg_dr.n_neighbors, use_rep=rep, seed=cfg_dr.seed)
    run_umap(ad_fast, cfg_dr.umap_min_dist, seed=cfg_dr.seed)
    ad_slow = None
    if slow:
        ad_slow = subsample(ad_fast, cfg_dr.n_cells_per_sample_slow, seed=cfg_dr.seed)
        run_tsne(ad_slow, cfg_dr.tsne_perplexity, use_rep=rep, seed=cfg_dr.seed)
        try:
            run_phate(ad_slow, cfg_dr.phate_knn, use_rep=rep, seed=cfg_dr.seed)
        except ImportError as exc:
            warnings.warn(str(exc))
    return ad_fast, ad_slow
