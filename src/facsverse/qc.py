"""Quality-control computations (the plots live in ``facsverse.plotting.qc``)."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from . import gating as G


# ----------------------------------------------------------------------
# markers
# ----------------------------------------------------------------------
def dr_markers(adata, markers="auto", exclude: list[str] | None = None) -> list[str]:
    """Markers used for DR/clustering. ``"auto"`` = fluorescent channels with a marker name."""
    if markers == "auto" or markers is None:
        out = list(adata.var_names[adata.var["use_for_dr"].astype(bool)])
    else:
        missing = [m for m in markers if m not in adata.var_names]
        if missing:
            raise KeyError(f"Markers not in var_names: {missing}. Available: {list(adata.var_names)}")
        out = list(markers)
    return [m for m in out if m not in set(exclude or [])]


def shared_markers(adata, groups: list[str], markers: list[str] | None = None, group_key: str = "wsp_group") -> list[str]:
    """Markers measured (non-NaN) in every one of ``groups``."""
    markers = markers or dr_markers(adata)
    out = []
    for m in markers:
        j = adata.var_names.get_loc(m)
        ok = True
        for g in groups:
            mask = (adata.obs[group_key] == g).to_numpy()
            col = adata.X[mask, j]
            if col.size == 0 or np.isnan(col[: min(col.size, 10000)]).all():
                ok = False
                break
        if ok:
            out.append(m)
    return out


# ----------------------------------------------------------------------
# per-sample summaries
# ----------------------------------------------------------------------
def sample_metadata(adata, sample_key: str = "sample_id") -> pd.DataFrame:
    """One row per sample with every obs column that is constant within a sample."""
    obs = adata.obs
    keep = []
    for c in obs.columns:
        if c in (sample_key,) or c.startswith("flowjo_population") or c == "event_index":
            continue
        nun = obs.groupby(sample_key, observed=True)[c].nunique(dropna=False)
        if (nun <= 1).all():
            keep.append(c)
    meta = obs.groupby(sample_key, observed=True)[keep].first()
    meta["n_events"] = obs.groupby(sample_key, observed=True).size()
    return meta


def gate_yields(adata, gates: list[str] | None = None) -> pd.DataFrame:
    """Events per sample in selected gates (by name), with % of all events."""
    counts = adata.uns["gate_counts"]
    if gates is not None:
        counts = counts[counts["name"].isin(gates) | counts["gate_key"].isin(gates)]
    return counts[["sample_id", "wsp_group", "gate_key", "name", "flowkit_count", "pct_parent", "pct_total"]]


def concordance_table(adata) -> pd.DataFrame:
    """FlowJo vs FlowKit count of every (sample, gate).

    ``status`` is ``"concordant"``, ``"differs"`` (beyond
    ``import.concordance_tolerance``) or ``"no FlowJo count"`` (the workspace
    saved no count, so the gate could not be checked).
    """
    c = adata.uns["gate_counts"].copy()
    if "status" not in c:  # objects imported before the status column existed
        c["status"] = np.where(c["flowjo_count"] < 0, "no FlowJo count",
                               np.where(c["concordant"].astype(bool), "concordant", "differs"))
        c["concordant"] = c["status"] == "concordant"
    return c[["sample_id", "wsp_group", "name", "gate_key", "flowjo_count", "flowkit_count", "rel_diff",
              "status", "concordant"]]


def pseudobulk(adata, markers: list[str], by: str = "sample_id", stat: str = "median", layer: str | None = None) -> pd.DataFrame:
    """Per-sample (or per-group) summary of marker expression."""
    X = adata[:, markers].layers[layer] if layer else adata[:, markers].X
    df = pd.DataFrame(np.asarray(X), columns=markers)
    df[by] = adata.obs[by].to_numpy()
    agg = df.groupby(by, observed=True)[markers]
    return agg.median() if stat == "median" else agg.mean()


def population_frequencies(adata, annotation_key: str, by: str = "sample_id", percent: bool = True) -> pd.DataFrame:
    """Samples x populations table of frequencies (rows sum to 100 % if ``percent``)."""
    tab = pd.crosstab(adata.obs[by], adata.obs[annotation_key])
    tab = tab.loc[:, tab.sum() > 0]
    if percent:
        tab = 100 * tab.div(tab.sum(axis=1), axis=0)
    return tab


def clr(freq: pd.DataFrame, pseudocount: float = 0.5) -> pd.DataFrame:
    """Centred log-ratio transform for compositional data (frequencies)."""
    lg = np.log(freq + pseudocount)
    return lg.sub(lg.mean(axis=1), axis=0)


# ----------------------------------------------------------------------
# sample-level (e.g. mouse-level) PCA
# ----------------------------------------------------------------------
def sample_pca(
    adata,
    groups: list[str] | None = None,
    *,
    gate: str | list[str] | None = None,
    markers: list[str] | None = None,
    features: str = "median",
    annotation_key: str = "flowjo_population",
    sample_key: str = "sample_id",
    sample_unit: str | None = None,
    group_key: str = "wsp_group",
    min_shared_markers: int = 10,
    n_comps: int = 5,
    scale: bool = True,
) -> dict | None:
    """PCA where each point is a sample (e.g. one mouse), not a cell.

    Each sample is summarised by the median expression of the DR markers
    inside ``gate`` (``features='median'``), or by its population
    frequencies (``features='frequency'``, CLR-transformed). Features are
    then z-scored across samples so that every marker weighs the same.

    Use it to spot batch effects and outlier animals before looking at cells:
    samples processed together should not cluster by day or plate more than
    by biology.

    When ``groups`` has more than one entry, only markers shared by all
    groups are used, and the analysis is skipped (returns ``None``) if fewer
    than ``min_shared_markers`` are shared.

    Returns a dict with ``scores`` (samples x PCs + metadata), ``loadings``,
    ``explained`` (fraction of variance), ``features`` and ``matrix``.
    """
    from sklearn.decomposition import PCA

    ad = adata
    if groups is not None:
        ad = ad[ad.obs[group_key].isin(groups)]
    if gate is not None:
        ad = ad[G.gate_mask(ad, gate)]
    markers = markers or dr_markers(ad)
    if groups is not None and len(groups) > 1:
        markers = shared_markers(ad, groups, markers, group_key)
        if len(markers) < min_shared_markers:
            warnings.warn(f"Only {len(markers)} markers shared by {groups} (< {min_shared_markers}); "
                          "combined sample PCA skipped.")
            return None
    if features == "median":
        mat = pseudobulk(ad, markers, by=sample_key)
    elif features == "frequency":
        mat = clr(population_frequencies(ad, annotation_key, by=sample_key))
    else:
        raise ValueError("features must be 'median' or 'frequency'")
    mat = mat.dropna(axis=1)
    if mat.shape[0] < 3:
        warnings.warn("Fewer than 3 samples: sample PCA skipped.")
        return None
    Z = mat.to_numpy(dtype=float)
    if scale:
        sd = Z.std(axis=0, ddof=1)
        sd[sd == 0] = 1
        Z = (Z - Z.mean(axis=0)) / sd
    n = min(n_comps, Z.shape[0] - 1, Z.shape[1])
    pca = PCA(n_components=n)
    S = pca.fit_transform(Z)
    pcs = [f"PC{i + 1}" for i in range(n)]
    scores = pd.DataFrame(S, index=mat.index, columns=pcs)
    meta = sample_metadata(ad, sample_key)
    scores = scores.join(meta)
    if sample_unit and sample_unit in scores:
        scores["label"] = scores[sample_unit].astype(str)
    else:
        scores["label"] = scores.index.astype(str)
    loadings = pd.DataFrame(pca.components_.T, index=mat.columns, columns=pcs)
    return {
        "scores": scores,
        "loadings": loadings,
        "explained": pca.explained_variance_ratio_,
        "features": list(mat.columns),
        "matrix": mat,
        "groups": groups,
        "feature_type": features,
    }


# ----------------------------------------------------------------------
# one population, compared across samples (e.g. mice)
# ----------------------------------------------------------------------
def population_profile(
    adata,
    population: str | list[str],
    key: str = "flowjo_population",
    markers: list[str] | None = None,
    *,
    sample_key: str = "sample_id",
    sample_unit: str | None = None,
    compare_by: str | None = None,
    layer: str | None = "transformed",
    min_cells: int = 20,
    scale: str = "zscore",
    method: str = "average",
    metric: str = "euclidean",
) -> dict:
    """Median marker expression of ONE population in every sample, and a
    hierarchical clustering of the samples on that profile.

    ``population`` is a value of ``obs[key]`` (a FlowJo leaf population, a
    FlowSOM/KMeans/Leiden cluster, or a list of them, pooled). Each sample
    (one mouse in one tissue) is summarised by the median of every marker
    over its cells in that population; samples with fewer than
    ``min_cells`` such cells are left out (their medians are noise).

    The samples are clustered (``method``/``metric`` on the matrix scaled
    per marker: ``'zscore'`` across samples, ``'minmax'`` or ``'none'``).
    With ``compare_by``, the tree is cut into as many branches as there are
    conditions and compared with them: ``ari`` = 1 means the samples split
    exactly by condition. ``p_perm`` is the fraction of all relabellings of
    the samples that agree at least as well, i.e. how often that happens
    by chance (with 2 vs 2 mice a perfect split has p = 0.33).

    Returns a dict with ``matrix`` (samples x markers, medians), ``scaled``,
    ``n_cells``, ``meta`` (per-sample metadata), ``labels``, ``linkage``,
    ``order`` (leaf order), ``dropped``, ``ari``, ``p_perm`` and the inputs.
    """
    from scipy.cluster.hierarchy import fcluster, leaves_list, linkage
    from sklearn.metrics import adjusted_rand_score

    pops = [population] if isinstance(population, str) else list(population)
    lab = adata.obs[key].astype(str)
    missing = [p for p in pops if p not in set(lab)]
    if missing:
        known = list(adata.obs[key].cat.categories) if hasattr(adata.obs[key], "cat") else sorted(set(lab))
        raise KeyError(f"{missing} not found in obs['{key}']. Known: {known}")
    if markers is None:
        markers = list(adata.uns["dr_markers"]) if "dr_markers" in adata.uns else dr_markers(adata)
    layer = layer if (layer and layer in adata.layers) else None
    ad = adata[lab.isin(pops).to_numpy()]

    n_cells = ad.obs[sample_key].value_counts()
    n_cells = n_cells[n_cells > 0]
    keep = n_cells.index[n_cells >= min_cells]
    dropped = sorted(n_cells.index[n_cells < min_cells].astype(str))
    if dropped:
        warnings.warn(f"{len(dropped)} sample(s) with < {min_cells} cells in {pops} left out: {dropped}")
    mat = pseudobulk(ad[ad.obs[sample_key].isin(keep).to_numpy()], markers, by=sample_key, layer=layer)
    mat = mat.loc[[s for s in mat.index if s in set(keep)]]
    meta = sample_metadata(adata, sample_key).reindex(mat.index)

    # row labels: sample_unit (e.g. MouseID), made unique with the tissue if needed
    labels = pd.Series(mat.index.astype(str), index=mat.index)
    if sample_unit and sample_unit in meta:
        labels = meta[sample_unit].astype(str)
        if labels.duplicated().any() and "wsp_group" in meta:
            labels = labels + " " + meta["wsp_group"].astype(str)
        if labels.duplicated().any():
            labels = labels + " (" + pd.Series(mat.index.astype(str), index=mat.index) + ")"

    if scale == "zscore":
        Z = (mat - mat.mean()) / mat.std(ddof=0).replace(0, 1)
    elif scale == "minmax":
        Z = (mat - mat.min()) / (mat.max() - mat.min()).replace(0, 1)
    elif scale == "none":
        Z = mat.copy()
    else:
        raise ValueError("scale must be 'zscore', 'minmax' or 'none'")

    link, order, ari, p_perm = None, list(range(len(mat))), None, None
    if len(mat) >= 3:
        link = linkage(Z.to_numpy(dtype=float), method=method, metric=metric)
        order = list(leaves_list(link))
        if compare_by and compare_by in meta and meta[compare_by].nunique() >= 2:
            truth = meta[compare_by].astype(str).to_numpy()
            branches = fcluster(link, t=len(set(truth)), criterion="maxclust")
            ari = float(adjusted_rand_score(truth, branches))
            p_perm = _perm_p(truth, branches, ari)
    return {
        "matrix": mat, "scaled": Z, "n_cells": n_cells.reindex(mat.index), "meta": meta, "labels": labels,
        "linkage": link, "order": order, "dropped": dropped, "ari": ari, "p_perm": p_perm,
        "population": pops, "key": key, "markers": list(markers), "compare_by": compare_by,
        "sample_unit": sample_unit, "scale": scale,
    }


def _perm_p(truth: np.ndarray, branches: np.ndarray, observed: float, n_random: int = 9999, seed: int = 0) -> float:
    """Fraction of relabellings of ``truth`` whose ARI with ``branches`` is >= ``observed``
    (exact over all distinct relabellings for up to 8 samples, random otherwise)."""
    import itertools

    from sklearn.metrics import adjusted_rand_score

    if len(truth) <= 8:
        perms = set(itertools.permutations(truth))
    else:
        rng = np.random.default_rng(seed)
        perms = [rng.permutation(truth) for _ in range(n_random)] + [truth]
    scores = np.array([adjusted_rand_score(p, branches) for p in perms])
    return float(np.mean(scores >= observed - 1e-12))


# ----------------------------------------------------------------------
# acquisition stability
# ----------------------------------------------------------------------
def time_binned(adata, sample_id: str, markers: list[str], n_bins: int = 40, time_var: str = "Time") -> pd.DataFrame:
    """Median marker value and event rate in ``n_bins`` equal time bins of one sample.

    Steps or drifts here point to clogs, bubbles or fluidics problems
    during acquisition (FlowAI/PeacoQC-style check).
    """
    ad = adata[adata.obs["sample_id"] == sample_id]
    t = ad[:, time_var].X.ravel()
    edges = np.linspace(np.nanmin(t), np.nanmax(t), n_bins + 1)
    b = np.clip(np.digitize(t, edges) - 1, 0, n_bins - 1)
    df = pd.DataFrame(np.asarray(ad[:, markers].X), columns=markers)
    df["bin"] = b
    med = df.groupby("bin")[markers].median()
    med["events"] = df.groupby("bin").size()
    med["time"] = 0.5 * (edges[:-1] + edges[1:])[med.index]
    return med


def flag_time_bins(binned: pd.DataFrame, markers: list[str], n_mad: float = 4.0) -> pd.Series:
    """True for bins whose median deviates > ``n_mad`` MADs from the sample median in any marker."""
    flags = np.zeros(len(binned), dtype=bool)
    for m in markers + ["events"]:
        v = binned[m].to_numpy(dtype=float)
        med = np.median(v)
        mad = np.median(np.abs(v - med)) * 1.4826 or 1e-9
        flags |= np.abs(v - med) > n_mad * mad
    return pd.Series(flags, index=binned.index)
