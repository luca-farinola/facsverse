"""Gating hierarchy helpers.

Vocabulary
----------
* **full path**: tuple of gate names from the root, e.g.
  ``('root', 'Lymphocytes', 'Single Cells', 'CD45+')``.
* **gate key**: string used as column name in ``adata.obsm['gates']``:
  the display path without ``root`` joined by ``' > '``, e.g.
  ``'Lymphocytes > Single Cells > CD45+'``. ``/`` is replaced by ``_``
  because HDF5 does not allow it in names. Everything else (commas, ``?``,
  spaces) is kept, so keys stay readable.
* **display name**: the gate name after the optional user renaming
  (``import.population_names``). Without renaming, it is the WSP name.
"""
from __future__ import annotations

import json
from collections import defaultdict

import numpy as np
import pandas as pd

SEP = " > "
UNGATED = "ungated"


# ----------------------------------------------------------------------
# names and keys
# ----------------------------------------------------------------------
def display_path(full_path: tuple[str, ...], population_names: dict[str, str] | None) -> tuple[str, ...]:
    """Apply the user's renaming to every element of a full path.

    A rename can be keyed by the gate name (``"CD45, SSC-A subset"``) or by
    the gate path without root (``"Lymphocytes/Single Cells/CD45, SSC-A subset"``).
    Path keys win over name keys.
    """
    if not population_names:
        return tuple(full_path)
    out = [full_path[0]]
    for i in range(1, len(full_path)):
        orig_path = "/".join(full_path[1 : i + 1])
        name = full_path[i]
        out.append(population_names.get(orig_path, population_names.get(name, name)))
    return tuple(out)


def gate_key(display_full_path: tuple[str, ...]) -> str:
    parts = [p for p in display_full_path if p != "root"]
    return SEP.join(p.replace("/", "_") for p in parts)


def parent_key(key: str) -> str | None:
    if SEP not in key:
        return None
    return key.rsplit(SEP, 1)[0]


def key_name(key: str) -> str:
    return key.rsplit(SEP, 1)[-1]


def key_depth(key: str) -> int:
    return key.count(SEP) + 1


# ----------------------------------------------------------------------
# leaf labels
# ----------------------------------------------------------------------
def assign_leaf_labels(
    membership: pd.DataFrame,
    combine_sep: str = " & ",
    ungated: str = UNGATED,
) -> tuple[np.ndarray, np.ndarray]:
    """Give every event the name of the deepest gate that contains it.

    ``membership`` is a boolean DataFrame (events x gate keys). An event is
    *terminal* in a gate if it is inside the gate but in none of its child
    gates. Usually every event is terminal in exactly one gate. When sibling
    gates overlap (e.g. CD4+ and CD8+ rectangles that share a corner), an
    event can be terminal in several gates. It then gets a combined label
    such as ``"CD4+ & CD8+"`` instead of being silently assigned to one of
    them. Events outside every gate are labelled ``ungated``.

    Returns ``(labels, paths)`` as object arrays.
    """
    keys = list(membership.columns)
    n = len(membership)
    children: dict[str, list[str]] = defaultdict(list)
    keyset = set(keys)
    for k in keys:
        p = parent_key(k)
        if p is not None and p in keyset:
            children[p].append(k)

    M = {k: membership[k].to_numpy(dtype=bool) for k in keys}
    terminal = {}
    for k in keys:
        t = M[k].copy()
        for c in children.get(k, []):
            t &= ~M[c]
        terminal[k] = t
    n_term = np.zeros(n, dtype=np.int32)
    for t in terminal.values():
        n_term += t

    labels = np.full(n, ungated, dtype=object)
    paths = np.full(n, ungated, dtype=object)
    single = n_term == 1
    for k in keys:
        m = terminal[k] & single
        labels[m] = key_name(k)
        paths[m] = k

    multi = np.flatnonzero(n_term > 1)
    if multi.size:
        lab_parts = [[] for _ in multi]
        path_parts = [[] for _ in multi]
        for k in keys:
            hit = terminal[k][multi]
            for j in np.flatnonzero(hit):
                lab_parts[j].append(key_name(k))
                path_parts[j].append(k)
        labels[multi] = [combine_sep.join(p) for p in lab_parts]
        paths[multi] = [" | ".join(p) for p in path_parts]
    return labels, paths


# ----------------------------------------------------------------------
# gate geometry
# ----------------------------------------------------------------------
def _num(v):
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def gate_geometry(gate) -> dict:
    """Serialise a FlowKit gate into a JSON-friendly dict."""
    geo: dict = {"type": type(gate).__name__, "dims": []}
    for d in getattr(gate, "dimensions", []) or []:
        geo["dims"].append(
            {
                "id": getattr(d, "id", None) or getattr(d, "dimension_ref", None),
                "compensation_ref": getattr(d, "compensation_ref", None),
                "transformation_ref": getattr(d, "transformation_ref", None),
                "min": _num(getattr(d, "min", None)),
                "max": _num(getattr(d, "max", None)),
                "values": [
                    _num(v) for v in (getattr(d, "values", None) or [])
                ] if hasattr(d, "values") else None,
            }
        )
    if hasattr(gate, "vertices") and gate.vertices is not None:
        geo["vertices"] = [[float(x) for x in v] for v in gate.vertices]
    if hasattr(gate, "coordinates") and getattr(gate, "coordinates", None) is not None:
        geo["coordinates"] = [float(x) for x in gate.coordinates]
    if hasattr(gate, "covariance_matrix") and getattr(gate, "covariance_matrix", None) is not None:
        geo["covariance_matrix"] = np.asarray(gate.covariance_matrix, dtype=float).tolist()
    if hasattr(gate, "distance_square"):
        geo["distance_square"] = _num(gate.distance_square)
    if hasattr(gate, "gate_refs"):
        try:
            geo["gate_refs"] = [dict(r) for r in gate.gate_refs]
        except Exception:  # pragma: no cover - defensive
            geo["gate_refs"] = str(gate.gate_refs)
    return geo


def geometry_for(adata, sample_id: str, key: str) -> dict | None:
    tab = adata.uns.get("gate_geometry")
    if tab is None:
        return None
    hit = tab[(tab["sample_id"] == sample_id) & (tab["gate_key"] == key)]
    if hit.empty:
        return None
    return json.loads(hit["geometry_json"].iloc[0])


# ----------------------------------------------------------------------
# lookups on an AnnData object
# ----------------------------------------------------------------------
def gate_nodes(adata, group: str | None = None) -> pd.DataFrame:
    """Gate table (one row per gate key), optionally restricted to one WSP group."""
    nodes = adata.uns["gating_nodes"].copy()
    if group is not None:
        counts = adata.uns["gate_counts"]
        keys = set(counts.loc[counts["wsp_group"] == group, "gate_key"])
        nodes = nodes[nodes["gate_key"].isin(keys)]
    return nodes.reset_index(drop=True)


def resolve_gates(adata, gate: str | list[str]) -> list[str]:
    """Turn gate names / paths into gate keys present in ``adata.obsm['gates']``.

    A string can be a full key (``'Lymphocytes > Single Cells > CD45+'``), a
    path with ``/`` separators, or just a gate name. A name matches every gate
    with that name (in any group). A list returns the union of all matches.
    """
    gates = [gate] if isinstance(gate, str) else list(gate)
    cols = list(adata.obsm["gates"].columns)
    out: list[str] = []
    for g in gates:
        candidates = [g, g.replace("/", SEP)]
        hits = [c for c in cols if c in candidates]
        if not hits:
            hits = [c for c in cols if key_name(c) == g]
        if not hits:
            raise KeyError(
                f"Gate '{g}' not found. Known gate names: "
                f"{sorted({key_name(c) for c in cols})}"
            )
        for h in hits:
            if h not in out:
                out.append(h)
    return out


def gate_mask(adata, gate: str | list[str]) -> np.ndarray:
    keys = resolve_gates(adata, gate)
    G = adata.obsm["gates"]
    mask = np.zeros(adata.n_obs, dtype=bool)
    for k in keys:
        mask |= G[k].to_numpy(dtype=bool)
    return mask


def subset_to_gate(adata, gate: str | list[str], copy: bool = True):
    """Return the events inside ``gate`` (union if several gates)."""
    sub = adata[gate_mask(adata, gate)]
    return sub.copy() if copy else sub


def subset_to_groups(adata, groups: str | list[str] | None):
    """Keep only the samples of the given WSP groups (``None`` = keep all).

    Also filters ``uns["gate_counts"]``, which the gating and QC plots read
    per sample, so that every figure shows the same samples.
    """
    if not groups:
        return adata
    from .plotting.style import colors_for

    groups = [groups] if isinstance(groups, str) else list(groups)
    colors_for(adata, "wsp_group")  # fix group colours first, so a group keeps its colour after subsetting
    sub = adata[adata.obs["wsp_group"].isin(groups)].copy()
    keep = set(sub.obs["sample_id"])
    if "gate_counts" in sub.uns:
        c = sub.uns["gate_counts"]
        sub.uns["gate_counts"] = c[c["sample_id"].isin(keep)].reset_index(drop=True)
    for col in ("wsp_group", "sample_id"):
        _prune_categories(sub, col)
    return sub


def _prune_categories(adata, col: str) -> None:
    """Drop unused categories of ``obs[col]`` in place, keeping each remaining
    category's stored colour (``uns[f'{col}_colors']``)."""
    if col not in adata.obs or not hasattr(adata.obs[col], "cat"):
        return
    old = list(adata.obs[col].cat.categories)
    adata.obs[col] = adata.obs[col].cat.remove_unused_categories()
    ukey = f"{col}_colors"
    if ukey in adata.uns and len(adata.uns[ukey]) == len(old):
        cmap = dict(zip(old, adata.uns[ukey]))
        adata.uns[ukey] = np.array([cmap[c] for c in adata.obs[col].cat.categories])


def drop_populations(adata, populations: str | list[str] | None, key: str = "flowjo_population"):
    """Remove the events whose ``obs[key]`` label is one of ``populations``.

    With ``key="flowjo_population"`` the labels are *leaf* labels, so dropping
    ``"CD3+"`` removes only the CD3+ events that fall in none of its child
    gates (e.g. CD4-CD8- T cells), not the CD4+ and CD8+ cells below it.
    Colours of the remaining populations are kept. ``None``/``[]`` = no-op.
    """
    if not populations:
        return adata
    from .plotting.style import colors_for

    pops = [populations] if isinstance(populations, str) else list(populations)
    labels = adata.obs[key]
    known = set(labels.cat.categories if hasattr(labels, "cat") else labels.unique())
    missing = [p for p in pops if p not in known]
    if missing:
        raise KeyError(f"Population(s) {missing} not found in obs['{key}']. Known: {sorted(known)}")
    if hasattr(labels, "cat"):
        colors_for(adata, key)  # fix colours first, so populations keep their colour after dropping
    sub = adata[~labels.isin(pops).to_numpy()].copy()
    _prune_categories(sub, key)
    return sub
