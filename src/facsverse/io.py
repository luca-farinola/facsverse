"""FlowJo workspace (.wsp + FCS)  ->  AnnData.

The heavy lifting (compensation, FlowJo transforms, gate evaluation) is
done by FlowKit, which re-implements FlowJo's gating engine. This module
organises FlowKit's output into one AnnData object that follows the data
model described in ``ANALYSIS_SPEC.md``.
"""
from __future__ import annotations

import json
import logging
import warnings
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

from . import gating as G
from .metadata import keyword_table, select_keywords
from .wsp_xml import file_sha256, parse_wsp

log = logging.getLogger("facsverse")

ALL_SAMPLES = "All Samples"
RESERVED_OBS = {"sample_id", "wsp_group", "event_index", "file", "flowjo_population",
                "flowjo_population_detailed", "flowjo_population_path"}


# ----------------------------------------------------------------------
# channels
# ----------------------------------------------------------------------
def channel_type(pnn: str) -> str:
    """Classify an FCS channel: time, scatter, autofluorescence or fluorescence."""
    u = pnn.upper()
    if u == "TIME":
        return "time"
    if u.startswith(("FSC", "SSC")):
        return "scatter"
    if u.startswith("AF-") or u == "AF":
        return "autofluorescence"
    return "fluorescence"


def channel_table(pnn: list[str], pns: list[str]) -> pd.DataFrame:
    """One row per channel. ``var_name`` is the marker ($PnS) when present."""
    rows = []
    used: set[str] = set()
    for n, s in zip(pnn, pns):
        s = (s or "").strip()
        name = s if s else n
        if name in used:  # same marker on two channels -> disambiguate
            name = f"{name} ({n})"
        used.add(name)
        typ = channel_type(n)
        fluor = n.rsplit("-", 1)[0] if typ == "fluorescence" and n[-2:] in ("-A", "-H", "-W") else n
        rows.append({"var_name": name, "channel": n, "marker": s, "fluorochrome": fluor, "type": typ})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# workspace loading
# ----------------------------------------------------------------------
def find_fcs_files(fcs_dir: str | Path, pattern: str = "**/*.fcs") -> list[Path]:
    """All FCS files under ``fcs_dir`` (case-insensitive extension)."""
    fcs_dir = Path(fcs_dir)
    if not fcs_dir.exists():
        raise FileNotFoundError(f"FCS folder not found: {fcs_dir}")
    files = {p for p in fcs_dir.glob(pattern) if p.is_file()}
    files |= {p for p in fcs_dir.glob(pattern.replace(".fcs", ".FCS")) if p.is_file()}
    files = sorted(files)
    names = [p.name for p in files]
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        raise ValueError(
            f"Duplicate FCS file names under {fcs_dir}: {dupes}. "
            "Samples are matched to the workspace by file name, so names must be unique."
        )
    return files


def load_workspace(wsp: str | Path, fcs_dir: str | Path, pattern: str = "**/*.fcs"):
    """Open a FlowJo workspace with FlowKit, locating FCS files by file name.

    The FCS paths stored inside a .wsp are absolute paths from the computer
    where it was saved, which rarely exist on a colleague's machine. facsverse
    ignores them and searches ``fcs_dir`` for files with the same name.

    Returns ``(workspace, wsp_info, missing)``. ``missing`` lists WSP samples
    without a matching FCS file.
    """
    import flowkit as fk

    info = parse_wsp(wsp)
    files = find_fcs_files(fcs_dir, pattern)
    by_name = {p.name: p for p in files}
    wanted = [by_name[s] for s in info["samples"] if s in by_name]
    missing = [s for s in info["samples"] if s not in by_name]
    if missing:
        warnings.warn(f"{len(missing)} WSP sample(s) have no FCS file under {fcs_dir}: {missing}")
    if not wanted:
        raise FileNotFoundError(f"None of the WSP samples were found under {fcs_dir}")
    ws = fk.Workspace(str(wsp), fcs_samples=[str(p) for p in wanted])
    return ws, info, missing


def _pkg_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "not installed"


def _transform_record(t) -> tuple[str, str]:
    params = {}
    for k, v in vars(t).items():
        if k.startswith("_") or k == "dimensions":
            continue
        params[k] = float(v) if isinstance(v, (int, float, np.integer, np.floating)) else str(v)
    return type(t).__name__, json.dumps(params)


def _assign_groups(info: dict, groups: list[str] | None, loaded: set[str]) -> tuple[dict[str, str], list[str]]:
    all_groups = [g for g in info["groups"] if g != ALL_SAMPLES and info["groups"][g]]
    if groups is None:
        groups = all_groups or [ALL_SAMPLES]
    unknown = [g for g in groups if g not in info["groups"]]
    if unknown:
        raise ValueError(f"WSP group(s) {unknown} not in workspace. Available: {all_groups}")
    sample_group: dict[str, str] = {}
    for g in groups:
        for s in info["groups"][g]:
            if s not in loaded:
                continue
            if s in sample_group:
                warnings.warn(f"Sample '{s}' is in groups '{sample_group[s]}' and '{g}'; using '{sample_group[s]}'.")
                continue
            sample_group[s] = g
    if not sample_group:
        raise ValueError("No samples to import (check import.groups and paths.fcs_dir).")
    return sample_group, groups


# ----------------------------------------------------------------------
# main entry point
# ----------------------------------------------------------------------
def wsp_to_anndata(
    wsp: str | Path,
    fcs_dir: str | Path,
    *,
    fcs_glob: str = "**/*.fcs",
    groups: list[str] | None = None,
    transform: str = "flowjo",
    arcsinh_cofactor: float | dict = 5000.0,
    layers: tuple[str, ...] = ("raw", "compensated"),
    max_events_per_sample: int | None = None,
    population_names: dict[str, str] | None = None,
    keywords_include: list[str] | None = None,
    keywords_exclude: list[str] | None = None,
    keywords_as_category: list[str] | None = None,
    concordance_tolerance: float = 0.01,
    strict_concordance: bool = False,
    pool_overlaps: str | None = "overlapping gates",
    use_mp: bool = False,
    seed: int = 0,
    verbose: bool = True,
) -> ad.AnnData:
    """Convert a FlowJo workspace and its FCS files into one AnnData.

    One row (``obs``) per event, one column (``var``) per FCS channel.
    See ``ANALYSIS_SPEC.md`` section 3 for the full data model.

    Parameters mirror the ``import`` section of the YAML config; see
    :func:`wsp_to_anndata_from_config`.
    """
    if transform not in ("flowjo", "arcsinh"):
        raise ValueError("transform must be 'flowjo' or 'arcsinh'")
    ws, info, _ = load_workspace(wsp, fcs_dir, fcs_glob)
    sample_group, _ = _assign_groups(info, groups, set(ws.get_sample_ids()))
    samples = list(sample_group)

    # ---- channels (union over samples) and kept events -----------------
    rng = np.random.default_rng(seed)
    chan_tabs, keep_idx = {}, {}
    for s in samples:
        smp = ws.get_sample(s)
        chan_tabs[s] = channel_table(list(smp.pnn_labels), list(smp.pns_labels))
        n_ev = smp.event_count
        idx = np.arange(n_ev)
        if max_events_per_sample and n_ev > max_events_per_sample:
            idx = np.sort(rng.choice(n_ev, max_events_per_sample, replace=False))
        keep_idx[s] = idx
    var = pd.concat(chan_tabs.values()).drop_duplicates("var_name").set_index("var_name")
    var_names = list(var.index)
    var_pos = {v: i for i, v in enumerate(var_names)}

    N = sum(len(i) for i in keep_idx.values())
    V = len(var_names)
    X = np.full((N, V), np.nan, dtype=np.float32)
    lay = {name: np.full((N, V), np.nan, dtype=np.float32) for name in layers}

    blocks: list[dict] = []
    count_rows, geo_rows, xform_rows = [], [], []
    kw_per_sample: dict[str, dict] = {}
    spill: dict[str, dict] = {}
    node_info: dict[str, dict] = {}
    obs_parts = []
    start = 0

    for si, s in enumerate(samples):
        if verbose:
            print(f"[{si + 1}/{len(samples)}] {s}  ({sample_group[s]})", flush=True)
        ws.analyze_samples(sample_id=s, use_mp=use_mp)
        report = ws.get_analysis_report()
        report = report[report["sample_id"] == s]
        smp = ws.get_sample(s)
        n_ev = smp.event_count
        idx = keep_idx[s]
        sl = slice(start, start + len(idx))
        cols = chan_tabs[s]["var_name"].tolist()
        vi = [var_pos[c] for c in cols]

        # events: raw, compensated, transformed ------------------------
        ev = {}
        for src in ("raw", "comp", "xform"):
            if src == "raw" and "raw" not in lay:
                continue
            df = ws.get_gate_events(s, source=src)
            arr = df.drop(columns=["sample_id"]).to_numpy(dtype=np.float32)
            if arr.shape != (n_ev, len(cols)):
                raise RuntimeError(f"Unexpected event matrix shape for {s}: {arr.shape}")
            ev[src] = arr[idx]
            del df, arr
        xt = ev["xform"]
        if transform == "arcsinh":  # keeps FlowJo's linear scaling of scatter/time
            for j, c in enumerate(cols):
                if var.loc[c, "type"] in ("fluorescence", "autofluorescence"):
                    ch = var.loc[c, "channel"]
                    cof = arcsinh_cofactor.get(ch, 5000.0) if isinstance(arcsinh_cofactor, dict) else arcsinh_cofactor
                    xt[:, j] = np.arcsinh(ev["comp"][:, j] / float(cof))
        X[sl, vi] = xt
        if "raw" in lay:
            lay["raw"][sl, vi] = ev["raw"]
        if "compensated" in lay:
            lay["compensated"][sl, vi] = ev["comp"]
        del ev, xt

        # gates ----------------------------------------------------------
        full: dict[str, np.ndarray] = {}   # membership on all events (for counts)
        fj_counts = info["samples"][s]["counts"]
        for _, row in report.iterrows():
            gpath = tuple(row["gate_path"])
            orig = gpath + (row["gate_name"],)
            key = G.gate_key(G.display_path(orig, population_names))
            m = np.asarray(ws.get_gate_membership(s, row["gate_name"], gate_path=gpath), dtype=bool)
            full[key] = (full[key] | m) if key in full else m   # renamed-to-same-name -> union
            nd = node_info.setdefault(key, {
                "gate_key": key, "name": G.key_name(key), "original_name": row["gate_name"],
                "original_path": "/".join(orig[1:]), "parent_key": G.parent_key(key) or "",
                "depth": G.key_depth(key), "gate_type": str(row.get("gate_type", "")),
                "x_dim": "", "y_dim": "", "groups": set(),
            })
            nd["groups"].add(sample_group[s])
            try:
                geo = G.gate_geometry(ws.get_gate(s, row["gate_name"], gate_path=gpath))
                if not nd["x_dim"] and geo["dims"]:
                    nd["x_dim"] = geo["dims"][0]["id"] or ""
                    nd["y_dim"] = (geo["dims"][1]["id"] or "") if len(geo["dims"]) > 1 else ""
            except Exception as exc:  # pragma: no cover - unusual gate types
                geo = {"type": "unknown", "dims": [], "error": str(exc)}
            geo_rows.append({"sample_id": s, "gate_key": key, "geometry_json": json.dumps(geo)})
            count_rows.append({"sample_id": s, "wsp_group": sample_group[s], "gate_key": key,
                               "flowjo_count": fj_counts.get(orig, -1)})

        # transforms / compensation -----------------------------------
        try:
            for ch, t in ws.get_transforms(s).items():
                tname, params = _transform_record(t)
                xform_rows.append({"sample_id": s, "channel": ch, "transform": tname, "params_json": params})
        except Exception as exc:  # pragma: no cover
            warnings.warn(f"Could not read transforms for {s}: {exc}")
        try:
            cm = ws.get_comp_matrix(s)
            if cm is not None:
                spill[s] = {"detectors": np.asarray(cm.detectors, dtype=str),
                            "matrix": np.asarray(cm.matrix, dtype=float)}
        except Exception:  # pragma: no cover
            pass

        # keywords ----------------------------------------------------
        try:
            fcs_kw = smp.get_metadata()
        except Exception:  # pragma: no cover
            fcs_kw = None
        kw_per_sample[s] = select_keywords(info["samples"][s]["keywords"], fcs_kw,
                                           keywords_include, keywords_exclude)

        obs_parts.append(pd.DataFrame(
            {"sample_id": s, "wsp_group": sample_group[s], "event_index": idx.astype(np.int32)},
            index=[f"S{si}_{i}" for i in idx],
        ))
        blocks.append({
            "sample": s, "slice": sl, "n_total": n_ev, "n_kept": len(idx),
            "memb": {k: v[idx] for k, v in full.items()},
            "fk_counts": {k: int(v.sum()) for k, v in full.items()},
        })
        del full
        start += len(idx)

    # ---- gate matrix (tree order: parents before children) -------------
    order: list[str] = []

    def _add(k: str) -> None:
        if k not in order:
            p = G.parent_key(k)
            if p and p in node_info:
                _add(p)
            order.append(k)

    for b in blocks:
        for k in b["memb"]:
            _add(k)
    gpos = {k: i for i, k in enumerate(order)}
    gates = np.zeros((N, len(order)), dtype=bool)
    for b in blocks:
        for k, m in b["memb"].items():
            gates[b["slice"], gpos[k]] = m
        b["memb"] = None

    obs = pd.concat(obs_parts)
    gates_df = pd.DataFrame(gates, index=obs.index, columns=order)

    # ---- keywords -> obs ------------------------------------------------
    kw_tab, kw_sources = keyword_table(kw_per_sample, keywords_as_category)
    rename = {c: f"kw_{c}" for c in kw_tab.columns if c in RESERVED_OBS}
    if rename:
        warnings.warn(f"Keywords {list(rename)} clash with reserved obs columns; stored as {list(rename.values())}.")
        kw_tab = kw_tab.rename(columns=rename)
    file_map = {s: str(info["samples"][s]["uri"]).replace("\\", "/").rsplit("/", 1)[-1] or s for s in samples}
    obs["file"] = obs["sample_id"].map(file_map)
    for col in kw_tab.columns:
        vals = obs["sample_id"].map(kw_tab[col].astype(object).to_dict())
        if isinstance(kw_tab[col].dtype, pd.CategoricalDtype):
            obs[col] = pd.Categorical(vals.astype(str), categories=list(kw_tab[col].cat.categories))
        else:
            obs[col] = pd.array(vals.to_numpy(), dtype=kw_tab[col].dtype)
    for col in ("sample_id", "wsp_group", "file"):
        obs[col] = pd.Categorical(obs[col], categories=list(dict.fromkeys(obs[col])))

    # ---- leaf labels -------------------------------------------------------
    labels, paths = G.assign_leaf_labels(gates_df)
    obs["flowjo_population_detailed"] = pd.Categorical(labels)
    if pool_overlaps:
        labels = np.where(pd.Series(labels).str.contains(" & ", regex=False).to_numpy(), pool_overlaps, labels)
    obs["flowjo_population"] = pd.Categorical(labels)
    obs["flowjo_population_path"] = pd.Categorical(paths)

    # ---- gate counts + FlowJo concordance ----------------------------------
    counts = pd.DataFrame(count_rows)
    counts = counts.groupby(["sample_id", "wsp_group", "gate_key"], as_index=False, sort=False).agg(
        flowjo_count=("flowjo_count", lambda x: int(x.sum()) if (x >= 0).all() else -1))
    fk = pd.DataFrame([{"sample_id": b["sample"], "gate_key": k, "flowkit_count": c, "total_events": b["n_total"]}
                       for b in blocks for k, c in b["fk_counts"].items()])
    counts = counts.merge(fk, on=["sample_id", "gate_key"])
    counts["parent_key"] = counts["gate_key"].map(lambda k: G.parent_key(k) or "")
    par = fk.rename(columns={"gate_key": "parent_key", "flowkit_count": "parent_count"})[["sample_id", "parent_key", "parent_count"]]
    counts = counts.merge(par, on=["sample_id", "parent_key"], how="left")
    counts["parent_count"] = counts["parent_count"].fillna(counts["total_events"]).astype(int)
    counts["name"] = counts["gate_key"].map(G.key_name)
    counts["depth"] = counts["gate_key"].map(G.key_depth).astype(int)
    counts["pct_parent"] = 100 * counts["flowkit_count"] / counts["parent_count"].clip(lower=1)
    counts["pct_total"] = 100 * counts["flowkit_count"] / counts["total_events"].clip(lower=1)
    has_fj = counts["flowjo_count"] >= 0
    counts["rel_diff"] = np.where(
        has_fj, (counts["flowkit_count"] - counts["flowjo_count"]).abs() / counts["flowjo_count"].clip(lower=1), np.nan)
    counts["concordant"] = ~(counts["rel_diff"] > concordance_tolerance)
    bad = counts[~counts["concordant"]]
    if len(bad):
        msg = (f"{len(bad)} gate count(s) differ from FlowJo by more than {concordance_tolerance:.1%}:\n"
               + bad[["sample_id", "gate_key", "flowjo_count", "flowkit_count", "rel_diff"]].to_string(index=False))
        if strict_concordance:
            raise ValueError(msg)
        warnings.warn(msg)

    nodes = pd.DataFrame([node_info[k] for k in order])
    nodes["groups"] = nodes["groups"].map(lambda g: ";".join(sorted(g)))
    nodes["depth"] = nodes["depth"].astype(int)

    # ---- var / sample table ----------------------------------------------
    var = var.loc[var_names].copy()
    var["use_for_dr"] = (var["type"] == "fluorescence") & (var["marker"] != "")
    sample_tab = kw_tab.copy()
    sample_tab.insert(0, "wsp_group", [sample_group[s] for s in sample_tab.index])
    sample_tab.insert(1, "file", [file_map[s] for s in sample_tab.index])
    sample_tab.insert(2, "n_events", [b["n_total"] for b in blocks])
    sample_tab.insert(3, "n_events_kept", [b["n_kept"] for b in blocks])
    sample_tab.index.name = "sample_id"

    adata = ad.AnnData(X=X, obs=obs, var=var)
    for name, arr in lay.items():
        adata.layers[name] = arr
    adata.obsm["gates"] = gates_df
    adata.uns["gating_nodes"] = nodes.reset_index(drop=True)
    adata.uns["gate_counts"] = counts.reset_index(drop=True)
    adata.uns["gate_geometry"] = pd.DataFrame(geo_rows).drop_duplicates(["sample_id", "gate_key"]).reset_index(drop=True)
    adata.uns["transforms"] = pd.DataFrame(xform_rows)
    adata.uns["spillover"] = spill
    adata.uns["samples"] = uns_safe(sample_tab.reset_index())
    adata.uns["keyword_columns"] = np.asarray(list(kw_tab.columns), dtype=str)
    adata.uns["keyword_sources"] = {rename.get(k, k): v for k, v in kw_sources.items()}
    adata.uns["facsverse"] = {
        "transform": transform,
        "arcsinh_cofactor": json.dumps(arcsinh_cofactor),
        "population_names": json.dumps(population_names or {}),
        "x_scale": ("FlowJo display scale (biex: 0-4096, linear: 0-1)" if transform == "flowjo"
                    else "arcsinh(compensated / cofactor); scatter/time linear 0-1"),
    }
    adata.uns["provenance"] = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "wsp_file": Path(wsp).name,
        "wsp_sha256": file_sha256(wsp),
        "flowjo_version": info["flowjo_version"],
        **{pkg: _pkg_version(pkg) for pkg in ("facsverse", "flowkit", "anndata", "scanpy", "numpy")},
    }
    return adata


def uns_safe(df: pd.DataFrame) -> pd.DataFrame:
    """Make a DataFrame storable in ``uns`` (h5ad cannot hold pandas NA in object columns)."""
    out = df.copy()
    for c in out.columns:
        if isinstance(out[c].dtype, pd.CategoricalDtype) or out[c].dtype == object:
            out[c] = out[c].astype(str)
        elif str(out[c].dtype) in ("Int64", "Int32", "boolean"):
            out[c] = out[c].astype(float)
    return out


def wsp_to_anndata_from_config(cfg, population_names: dict[str, str] | None = None,
                               verbose: bool = True) -> ad.AnnData:
    """Run :func:`wsp_to_anndata` with the ``paths`` and ``import`` sections of a config.

    ``population_names`` renames gates (``{WSP gate name or "A/B/C" path: new name}``).
    It is meant to be written in notebook 01 after looking at the gate names;
    ``None`` falls back to ``import.population_names`` of the config (empty by default).
    """
    c = cfg.import_
    if population_names is None:
        population_names = c.population_names
    return wsp_to_anndata(
        cfg.paths.wsp, cfg.paths.fcs_dir, fcs_glob=cfg.paths.fcs_glob,
        groups=c.groups, transform=c.transform, arcsinh_cofactor=c.arcsinh_cofactor,
        layers=tuple(c.layers), max_events_per_sample=c.max_events_per_sample,
        population_names=population_names, keywords_include=c.keywords_include,
        keywords_exclude=c.keywords_exclude, keywords_as_category=c.keywords_as_category,
        concordance_tolerance=c.concordance_tolerance, strict_concordance=c.strict_concordance,
        pool_overlaps=c.pool_overlaps, use_mp=c.use_mp, seed=c.seed, verbose=verbose,
    )


# ----------------------------------------------------------------------
# saving / loading
# ----------------------------------------------------------------------
def write_h5ad(adata: ad.AnnData, path: str | Path, compression: str | None = "lzf") -> Path:
    """Write ``adata`` to ``path`` (folders are created)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(path, compression=compression)
    return path


def read_h5ad(path: str | Path, backed: str | None = None) -> ad.AnnData:
    return ad.read_h5ad(path, backed=backed)
