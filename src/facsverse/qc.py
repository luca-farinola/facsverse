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
    c = adata.uns["gate_counts"].copy()
    return c[["sample_id", "wsp_group", "name", "gate_key", "flowjo_count", "flowkit_count", "rel_diff", "concordant"]]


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
