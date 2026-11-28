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


def lineage(key: str) -> list[str]:
    """The key of every gate from the top of the tree down to ``key`` (included)."""
    parts = key.split(SEP)
    return [SEP.join(parts[: i + 1]) for i in range(len(parts))]


def unique_labels(keys: list[str], key_groups: dict[str, set[str]] | None = None) -> dict[str, str]:
    """A label for every gate key: its name, or more of its path where the name is ambiguous.

    Two gates with the same name in different branches of one tree (``T >
    CD4+`` and ``NKT > CD4+``) would otherwise get the same leaf label and be
    pooled. For such names the label is the shortest path suffix that tells
    the gates apart within every WSP group (``"T > CD4+"``, ``"NKT > CD4+"``).
    Gates that only share a name across groups (the same population in two
    tissues) keep the plain name. ``key_groups`` maps each key to the WSP
    groups that use it; without it all keys are treated as one tree.
    """
    by_name: dict[str, list[str]] = defaultdict(list)
    for k in keys:
        by_name[key_name(k)].append(k)
    groups_of = key_groups or {k: {""} for k in keys}
    labels = {k: key_name(k) for k in keys}
    for name, ks in by_name.items():
        if len(ks) < 2:
            continue
        per_group: dict[str, list[str]] = defaultdict(list)
        for k in ks:
            for g in groups_of.get(k) or {""}:
                per_group[g].append(k)
        if all(len(v) < 2 for v in per_group.values()):
            continue
        for n in range(2, max(key_depth(k) for k in ks) + 1):
            suffix = {k: SEP.join(k.split(SEP)[-n:]) for k in ks}
            if all(len({suffix[k] for k in v}) == len(v) for v in per_group.values()):
                break
        labels.update(suffix)
    return labels


def name_collisions(labels: dict[str, str]) -> dict[str, list[str]]:
    """``{gate name: [labels]}`` for the names that :func:`unique_labels` had to lengthen."""
    out: dict[str, list[str]] = defaultdict(list)
    for k, lab in labels.items():
        if lab != key_name(k):
            out[key_name(k)].append(lab)
    return {k: sorted(set(v)) for k, v in out.items()}


# ----------------------------------------------------------------------
# leaf labels
# ----------------------------------------------------------------------
def assign_leaf_labels(
    membership: pd.DataFrame,
    combine_sep: str = " & ",
    ungated: str = UNGATED,
    labels_for: dict[str, str] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Give every event the name of the deepest gate that contains it.

    ``membership`` is a boolean DataFrame (events x gate keys). An event is
    *terminal* in a gate if it is inside the gate but in none of its child
    gates. Usually every event is terminal in exactly one gate. When sibling
    gates overlap (e.g. CD4+ and CD8+ rectangles that share a corner), an
    event can be terminal in several gates. It then gets a combined label
    such as ``"CD4+ & CD8+"`` instead of being silently assigned to one of
    them. Events outside every gate are labelled ``ungated``.

    ``labels_for`` maps gate keys to labels (default: the gate name); see
    :func:`unique_labels` for gates whose names are not unique.

    Returns ``(labels, paths)`` as object arrays.
    """
    keys = list(membership.columns)
    name_of = {k: (labels_for or {}).get(k, key_name(k)) for k in keys}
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
        labels[m] = name_of[k]
        paths[m] = k

    multi = np.flatnonzero(n_term > 1)
    if multi.size:
        lab_parts = [[] for _ in multi]
        path_parts = [[] for _ in multi]
        for k in keys:
            hit = terminal[k][multi]
            for j in np.flatnonzero(hit):
                lab_parts[j].append(name_of[k])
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
    path with ``/`` separators, the end of a path (``'T/CD4+'`` or
    ``'T > CD4+'``), or just a gate name. A name matches every gate with that
    name (in any group); if one tree has two gates of that name, a warning
    says so, because their union is returned. A list returns the union of
    all matches.
    """
    gates = [gate] if isinstance(gate, str) else list(gate)
    cols = list(adata.obsm["gates"].columns)
    out: list[str] = []
    for g in gates:
        hits = match_gate_keys(cols, g)
        if len(hits) > 1 and all(key_name(h) == g for h in hits):
            _warn_same_name(adata, g, hits)
        if not hits:
            raise KeyError(
                f"Gate '{g}' not found. Known gate names: "
                f"{sorted({key_name(c) for c in cols})}"
            )
        for h in hits:
            if h not in out:
                out.append(h)
    return out


def match_gate_keys(keys: list[str], gate: str) -> list[str]:
    """The keys that ``gate`` refers to: an exact key or ``/`` path, else the end of a
    path (``'T/CD4+'``), else every key whose gate name is ``gate``."""
    as_key = gate.replace("/", SEP)
    hits = [k for k in keys if k in (gate, as_key)]
    if not hits and SEP in as_key:
        hits = [k for k in keys if k.endswith(SEP + as_key)]
    if not hits:
        hits = [k for k in keys if key_name(k) == gate]
    return hits


def _warn_same_name(adata, name: str, keys: list[str]) -> None:
    """Warn when ``keys`` (all named ``name``) include two gates of the same WSP group."""
    import warnings

    nodes = adata.uns.get("gating_nodes")
    if nodes is None or "groups" not in nodes:
        groups_of = {k: {""} for k in keys}
    else:
        g = nodes.set_index("gate_key")["groups"].astype(str)
        groups_of = {k: set(g.get(k, "").split(";")) for k in keys}
    per_group: dict[str, list[str]] = defaultdict(list)
    for k in keys:
        for grp in groups_of[k]:
            per_group[grp].append(k)
    clash = {grp: ks for grp, ks in per_group.items() if len(ks) > 1}
    if clash:
        warnings.warn(
            f"Gate name '{name}' matches several gates of the same tree: {clash}. Their union is used; "
            f"give the end of a path (e.g. '{SEP.join(keys[0].split(SEP)[-2:])}') to pick one.", stacklevel=3)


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


def terminal_mask(adata, path_key: str = "flowjo_population_path") -> np.ndarray:
    """True for the events whose leaf gate is a terminal gate (one without child gates).

    An event that stops at a gate with children (a ``CD3+`` cell in neither
    ``CD4+`` nor ``CD8+``, a doublet left in ``Lymphocytes``) and an
    ``ungated`` event are False. Terminal gates are found per WSP group, so a
    gate that ends the tree in one group but has children in another is
    handled in each group correctly. Events in several overlapping gates are
    True when at least one of them is terminal.
    """
    nodes = adata.uns["gating_nodes"]
    parents: dict[str, set[str]] = defaultdict(set)
    for p, groups in zip(nodes["parent_key"].astype(str), nodes["groups"].astype(str)):
        if p:
            for g in groups.split(";"):
                parents[g].add(p)
    all_parents = set().union(*parents.values()) if parents else set()
    obs = pd.DataFrame({
        "g": adata.obs["wsp_group"].astype(str).to_numpy() if "wsp_group" in adata.obs else "",
        "p": adata.obs[path_key].astype(str).to_numpy(),
    })
    combos = obs.drop_duplicates().copy()
    combos["ok"] = [
        p != UNGATED and any(k not in parents.get(g, all_parents) for k in p.split(" | "))
        for g, p in zip(combos["g"], combos["p"])
    ]
    return np.array(obs.merge(combos, on=["g", "p"], how="left")["ok"], dtype=bool)   # writable copy


def drop_non_terminal(adata, ungated: bool = True, path_key: str = "flowjo_population_path"):
    """Keep only the events that reach a terminal gate of the gating tree.

    Removes events that stop at a gate with child gates (see
    :func:`terminal_mask`) and, with ``ungated=True``, events outside every
    gate. Use it when only the final populations of the gating strategy
    should be analysed. Colours of the remaining populations are kept.
    """
    from .plotting.style import colors_for

    keep = terminal_mask(adata, path_key)
    if not ungated:
        keep |= adata.obs[path_key].astype(str).to_numpy() == UNGATED
    if keep.all():
        return adata
    if hasattr(adata.obs.get("flowjo_population"), "cat"):
        colors_for(adata, "flowjo_population")
    sub = adata[keep].copy()
    for col in ("flowjo_population", "flowjo_population_detailed", "flowjo_population_path"):
        _prune_categories(sub, col)
    return sub


FILTERS_KEY = "population_filters"


def population_filters(adata) -> dict:
    """The population filters applied so far (recorded by :func:`filter_populations`)."""
    raw = adata.uns.get(FILTERS_KEY)
    f = json.loads(raw) if isinstance(raw, str) and raw else {}
    return {"exclude_populations": list(f.get("exclude_populations", [])),
            "terminal_only": bool(f.get("terminal_only", False))}


def filter_populations(adata, exclude_populations: list[str] | None = None, terminal_only: bool = False,
                       like=None, key: str = "flowjo_population"):
    """Leave out populations and record it in ``uns['population_filters']``.

    * ``exclude_populations``: labels of ``obs[key]`` to drop (:func:`drop_populations`);
    * ``terminal_only``: keep only the events of terminal gates (:func:`drop_non_terminal`).

    With ``like`` (an object filtered before, e.g. the DR subsample of
    notebook 03) its recorded filters are applied instead, so that two
    objects contain the same populations. The record accumulates, so it
    travels with the data from notebook to notebook.
    """
    if like is not None:
        rec = population_filters(like)
        exclude_populations, terminal_only = rec["exclude_populations"], rec["terminal_only"]
    exclude = [p for p in (exclude_populations or []) if p in set(adata.obs[key].astype(str))] if like is not None \
        else list(exclude_populations or [])
    out = drop_populations(adata, exclude, key=key)
    if terminal_only:
        out = drop_non_terminal(out)
    if out is adata and not (exclude or terminal_only):
        return adata
    if out is adata:
        out = adata.copy()
    prev = population_filters(adata)
    out.uns[FILTERS_KEY] = json.dumps({
        "exclude_populations": sorted(set(prev["exclude_populations"]) | set(exclude)),
        "terminal_only": prev["terminal_only"] or bool(terminal_only),
    })
    return out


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
