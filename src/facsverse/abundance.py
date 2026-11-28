"""Population frequencies per sample and simple condition comparisons.

The biological unit is the **sample** (one mouse, one tissue), never the
cell: two mice with a million cells each are still n = 2. All statistics
here are therefore computed on per-sample frequencies.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .qc import sample_metadata


def frequencies(adata, annotation_key: str, sample_key: str = "sample_id", drop: tuple[str, ...] = (),
                merge_overlaps: str | None = "overlapping gates", unit_key: str | None = None,
                group_key: str = "wsp_group") -> pd.DataFrame:
    """Long table: one row per (sample, population) with count, % of the cells passed and sample metadata.

    FlowJo labels of events that fall in two overlapping gates (``"A & B"``)
    are pooled into one ``merge_overlaps`` category (set ``None`` to keep them).

    * **Per group.** Populations are listed separately for every ``group_key``
      level (tissue): a population that exists only in one tissue gets 0 %
      rows there, but no rows (and so no test) in the other tissues.
    * **Replicates.** With ``unit_key`` (``analysis.sample_unit``, e.g.
      ``MouseID``), the FCS files of one unit inside one group (several tubes
      of one mouse) are pooled: their counts are added before the
      percentages are computed, so the mouse, not the tube, is the replicate.
      The ``sample_key`` column then names the pooled files (``"A1.fcs + A2.fcs"``)
      and ``n_files`` says how many there are.
    """
    obs = adata.obs
    lab = obs[annotation_key].astype(str)
    if merge_overlaps:
        lab = lab.where(~lab.str.contains(" & ", regex=False), merge_overlaps)
    keep = (~lab.isin(drop)).to_numpy()
    meta = sample_metadata(adata, sample_key)
    samples = obs[sample_key].astype(str).to_numpy()
    groups = obs[group_key].astype(str).to_numpy() if group_key in obs else np.full(len(obs), "")

    # replicate id of every file: the file itself, or (group, unit) when pooling
    rep_of = pd.Series(meta.index.astype(str), index=meta.index.astype(str))
    pooled = unit_key and unit_key != sample_key and unit_key in meta
    if pooled:
        m = meta.copy()
        m.index = m.index.astype(str)
        g = m[group_key].astype(str) if group_key in m else ""
        unit = m[unit_key].astype(object).where(m[unit_key].notna(), m.index.to_series())  # no unit -> own file
        key = g + "\x1f" + unit.astype(str)
        names = {k: " + ".join(v) for k, v in m.groupby(key).groups.items() if len(v) > 1}
        rep_of = key.map(lambda k: names.get(k)).fillna(m.index.to_series())
        if names:
            warnings.warn(f"{len(names)} '{unit_key}' value(s) have several FCS files in one group; their counts "
                          f"are pooled into one replicate: {sorted(names.values())}")

    parts = []
    for g in pd.unique(groups):
        sel = keep & (groups == g)
        if not sel.any():
            continue
        reps = pd.Series(samples[sel]).map(rep_of).to_numpy()
        tab = pd.crosstab(pd.Series(reps, name=sample_key), pd.Series(lab.to_numpy()[sel], name=annotation_key))
        tab = tab.loc[tab.sum(axis=1) > 0, tab.sum() > 0]   # populations present in this group only
        pct = 100 * tab.div(tab.sum(axis=1), axis=0)
        parts.append(pct.stack().rename("percent").to_frame().join(tab.stack().rename("count")).reset_index())
    if not parts:
        return pd.DataFrame(columns=[sample_key, "population", "percent", "count"])
    long = pd.concat(parts, ignore_index=True)
    long.columns = [sample_key, "population", "percent", "count"]

    # metadata per replicate: columns constant over its files
    m = meta.copy()
    m.index = m.index.astype(str)
    m["_rep"] = rep_of.reindex(m.index).to_numpy()
    agg = {}
    for c in m.columns.drop("_rep"):
        if c == "n_events":
            agg[c] = m.groupby("_rep")[c].sum()
        elif (m.groupby("_rep")[c].nunique(dropna=False) <= 1).all():
            agg[c] = m.groupby("_rep")[c].first()
    rep_meta = pd.DataFrame(agg)
    rep_meta["n_files"] = m.groupby("_rep").size()
    for c in rep_meta.columns:   # keep the categories (and so the order of conditions) of obs
        if c in obs and isinstance(obs[c].dtype, pd.CategoricalDtype):
            rep_meta[c] = pd.Categorical(rep_meta[c], categories=obs[c].cat.categories)
    out = long.merge(rep_meta, left_on=sample_key, right_index=True, how="left")
    out["population"] = out["population"].astype(str)
    return out


def condition_levels(values: pd.Series) -> list:
    """Levels of a condition column: category order if categorical, else sorted."""
    if hasattr(values, "cat"):
        return [c for c in values.cat.categories if (values == c).any()]
    return sorted(pd.unique(values.dropna()), key=str)


def compare_groups(
    freq: pd.DataFrame,
    compare_by: str,
    within: str | None = "wsp_group",
    test: str = "mannwhitney",
    min_n: int = 3,
    pairs: list[tuple] | None = None,
) -> pd.DataFrame:
    """Test every population for a difference between levels of ``compare_by``.

    ``pairs`` lists the comparisons, e.g. ``[("WT_ZT2", "WT_ZT13"),
    ("WT_ZT2", "KO_ZT2")]``. Default: the single comparison when there are two
    levels, every pair when there are more. Each row of the result is one
    (population, pair); ``group1``/``group2`` name the pair.

    ``test``: ``"mannwhitney"`` (rank-based, no distribution assumption) or
    ``"ttest"`` (Welch's t-test on logit-transformed frequencies). P values
    are adjusted with Benjamini–Hochberg over all populations and pairs within
    each ``within`` level.

    With fewer than ``min_n`` samples per level the table is still returned
    but flagged ``low_n`` – such results are descriptive only (with 2 vs 2
    mice the smallest possible Mann–Whitney p value is 0.33).
    """
    from itertools import combinations

    from scipy import stats

    rows = []
    groups = [None] if within is None else list(freq[within].dropna().unique())
    for g in groups:
        f = freq if g is None else freq[freq[within] == g]
        levels = condition_levels(f[compare_by])
        if len(levels) < 2:
            warnings.warn(f"{compare_by} has {len(levels)} level(s) in {g}: nothing to compare.")
            continue
        todo = list(pairs) if pairs is not None else list(combinations(levels, 2))
        todo = [(a, b) for a, b in todo if a in levels and b in levels]
        for pop, sub in f.groupby("population", observed=True):
            for la, lb in todo:
                a = sub.loc[sub[compare_by] == la, "percent"].to_numpy(float)
                b = sub.loc[sub[compare_by] == lb, "percent"].to_numpy(float)
                if len(a) == 0 or len(b) == 0:
                    continue
                if test == "mannwhitney":
                    p = stats.mannwhitneyu(a, b, alternative="two-sided").pvalue
                elif test == "ttest":
                    lg = lambda x: np.log((x / 100 + 1e-4) / (1 - x / 100 + 1e-4))  # noqa: E731
                    p = stats.ttest_ind(lg(a), lg(b), equal_var=False).pvalue if min(len(a), len(b)) > 1 else np.nan
                else:
                    raise ValueError("test must be 'mannwhitney' or 'ttest'")
                rows.append({within or "all": g, "population": pop, "group1": la, "group2": lb,
                             f"mean_{la}": a.mean(), f"mean_{lb}": b.mean(),
                             "log2_fold_change": np.log2((b.mean() + 1e-3) / (a.mean() + 1e-3)),
                             "n_" + str(la): len(a), "n_" + str(lb): len(b), "p_value": p,
                             "low_n": min(len(a), len(b)) < min_n})
    res = pd.DataFrame(rows)
    if res.empty:
        return res
    res["p_adj"] = np.nan
    for g, idx in res.groupby(within or "all").groups.items():
        res.loc[idx, "p_adj"] = _bh(res.loc[idx, "p_value"].to_numpy())
    if res["low_n"].any():
        warnings.warn(f"Fewer than {min_n} samples per condition: p values are descriptive only.")
    return res


def _bh(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if ok.sum() == 0:
        return out
    q = p[ok]
    order = np.argsort(q)
    ranked = q[order] * len(q) / (np.arange(len(q)) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    res = np.empty_like(q)
    res[order] = np.clip(ranked, 0, 1)
    out[ok] = res
    return out
