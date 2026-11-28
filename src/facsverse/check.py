"""Check a config and its workspace before the (long) import.

    facsverse check --config config/my_experiment.yaml

reads only the workspace XML, the list of FCS files and the optional sample
sheet, so it takes seconds. It reports **problems** (the import or a later
notebook would fail or give a wrong analysis) and **notes** (worth a look).
The same checks are available in Python as :func:`check_config`.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from . import gating as G
from .config import Config, analysis_gates
from .io import ALL_SAMPLES, _assign_groups, find_fcs_files, match_fcs_files, read_sample_sheet
from .metadata import select_keywords
from .wsp_xml import parse_wsp


@dataclass
class CheckReport:
    problems: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    info: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems

    def __str__(self) -> str:
        lines = [f"  {s}" for s in self.info]
        lines += [f"  NOTE     {s}" for s in self.notes]
        lines += [f"  PROBLEM  {s}" for s in self.problems]
        verdict = "OK: no problems found" if self.ok else f"{len(self.problems)} problem(s) found"
        return "\n".join(lines + [verdict + (f", {len(self.notes)} note(s)" if self.notes else "")])


def _stain_names(keywords: dict[str, str]) -> dict[str, str]:
    """``{channel ($PnN): marker ($PnS)}`` from the keywords FlowJo saved for a sample."""
    pnn = {m.group(1): v for k, v in keywords.items() if (m := re.fullmatch(r"\$P(\d+)N", k))}
    return {name: keywords.get(f"$P{i}S", "").strip() for i, name in pnn.items()}


def _is_fluorescence(channel: str) -> bool:
    from .io import channel_type
    return channel_type(channel) == "fluorescence"


def check_config(cfg: Config) -> CheckReport:
    """Run every check that needs no FCS data (see the module docstring)."""
    r = CheckReport()
    p = cfg.paths

    # ---- files -------------------------------------------------------------
    wsp, fcs_dir = Path(p.wsp), Path(p.fcs_dir)
    if not wsp.is_file():
        r.problems.append(f"paths.wsp: workspace not found: {wsp}")
    if not fcs_dir.is_dir():
        r.problems.append(f"paths.fcs_dir: folder not found: {fcs_dir}")
    if p.sample_sheet and not Path(p.sample_sheet).is_file():
        r.problems.append(f"paths.sample_sheet: file not found: {p.sample_sheet}")
    if r.problems:
        return r
    info = parse_wsp(wsp)
    if not str(info["flowjo_version"]).startswith("10"):
        r.problems.append(f"The workspace was saved by FlowJo {info['flowjo_version'] or '(unknown version)'}; "
                          "facsverse reads FlowJo v10 workspaces only.")
    r.info.append(f"workspace: {wsp.name} (FlowJo {info['flowjo_version']}), {len(info['samples'])} samples, "
                  f"groups {[g for g in info['groups'] if g != ALL_SAMPLES]}")

    # ---- groups and files --------------------------------------------------
    try:
        sample_group, groups = _assign_groups(info, cfg.import_.groups, set(info["samples"]),
                                              cfg.import_.exclude_groups)
    except ValueError as exc:
        r.problems.append(f"import.groups: {exc}")
        return r
    skipped = [g for g in info["groups"] if g in set(cfg.import_.exclude_groups) and info["groups"][g]]
    if cfg.import_.groups is None and skipped:
        r.info.append(f"import.groups is null: importing {groups}, skipping {skipped} (import.exclude_groups)")
    for g in (cfg.analysis.groups or []):
        if g not in groups:
            r.problems.append(f"analysis.groups: '{g}' is not imported (import.groups -> {groups})")
    try:
        matched, missing = match_fcs_files(info, find_fcs_files(fcs_dir, p.fcs_glob), list(sample_group))
    except ValueError as exc:
        r.problems.append(str(exc))
        matched, missing = {}, []
    if missing:
        msg = f"{len(missing)} sample(s) of the imported groups have no FCS file under {fcs_dir}: {missing}"
        (r.problems if cfg.import_.require_all_samples else r.notes).append(msg)
    r.info.append(f"FCS files: {len(matched)} of {len(sample_group)} samples found")
    analysed = [s for s, g in sample_group.items() if not cfg.analysis.groups or g in cfg.analysis.groups]

    # ---- metadata ------------------------------------------------------------
    kws = {s: {k: v for k, (v, _) in select_keywords(info["samples"][s]["keywords"], None,
                                                     cfg.import_.keywords_include,
                                                     cfg.import_.keywords_exclude).items()}
           for s in sample_group}
    if p.sample_sheet:
        try:
            sheet = read_sample_sheet(p.sample_sheet)
        except ValueError as exc:
            r.problems.append(f"paths.sample_sheet: {exc}")
            sheet = None
        if sheet is not None:
            for s in sample_group:
                fname = Path(str(info["samples"][s].get("uri", "")).replace("\\", "/")).name
                row = s if s in sheet.index else (fname if fname in sheet.index else None)
                if row is not None:
                    kws[s].update({c: str(v) for c, v in sheet.loc[row].items()})
            r.info.append(f"sample sheet: columns {list(sheet.columns)}")
    for label, col in (("analysis.sample_unit", cfg.analysis.sample_unit), ("analysis.compare_by", cfg.analysis.compare_by)):
        if not col or col == "sample_id":
            continue
        no_value = [s for s in analysed if not str(kws[s].get(col, "")).strip()]
        if len(no_value) == len(analysed):
            known = sorted({k for d in kws.values() for k in d})
            r.problems.append(f"{label}: no sample has a keyword (or sample-sheet column) '{col}'. Available: {known}")
        elif no_value:
            r.problems.append(f"{label}: {len(no_value)} sample(s) have no value for '{col}': {no_value}")
    unit = cfg.analysis.sample_unit
    if unit and unit != "sample_id":
        seen: dict[tuple[str, str], list[str]] = {}
        for s in analysed:
            if str(kws[s].get(unit, "")).strip():
                seen.setdefault((sample_group[s], kws[s][unit]), []).append(s)
        multi = {f"{g}/{u}": v for (g, u), v in seen.items() if len(v) > 1}
        if multi:
            r.notes.append(f"several FCS files per '{unit}' in one group (pooled in notebook 05): {multi}")
    id_like = sorted({k for d in kws.values() for k, v in d.items()
                      if re.fullmatch(r"0\d+", str(v).strip()) and k not in cfg.import_.keywords_as_category})
    if id_like:
        r.notes.append(f"keyword(s) {id_like} have values with leading zeros: list them in "
                       "import.keywords_as_category, or '07' and '7' both become the number 7")

    # ---- gates ---------------------------------------------------------------
    keys_by_group: dict[str, set[str]] = {}
    no_count = 0
    for s in sample_group:
        for path, count in info["samples"][s]["counts"].items():
            keys_by_group.setdefault(sample_group[s], set()).add(
                G.gate_key(G.display_path(path, cfg.import_.population_names)))
            no_count += count < 0
    if no_count:
        r.notes.append(f"{no_count} gate count(s) are not saved in the workspace and cannot be compared with "
                       "FlowKit (recalculate and save the workspace in FlowJo)")
    a_groups = [g for g in groups if not cfg.analysis.groups or g in cfg.analysis.groups]
    a_keys = sorted(set().union(*(keys_by_group.get(g, set()) for g in a_groups)))
    gates = analysis_gates(cfg)
    if not gates:
        r.problems.append("analysis.analysis_gate is not set: give the gate (name or path) with the cells to analyse")
    for gate in gates:
        hits = G.match_gate_keys(a_keys, gate)
        if not hits:
            r.problems.append(f"analysis.analysis_gate: gate '{gate}' not found. Gate names: "
                              f"{sorted({G.key_name(k) for k in a_keys})}")
            continue
        per_group = {g: [h for h in hits if h in keys_by_group.get(g, set())] for g in a_groups}
        for g, hs in per_group.items():
            if not hs and len(gates) == 1:
                r.notes.append(f"analysis.analysis_gate '{gate}' does not exist in group '{g}': no cells of "
                               "that group would be analysed (list one gate per group if they differ)")
            if len(hs) > 1:
                r.notes.append(f"analysis.analysis_gate '{gate}' matches {len(hs)} gates in group '{g}': {hs} "
                               "(their union is used)")
    labels = G.unique_labels(a_keys, {k: {g for g in a_groups if k in keys_by_group.get(g, set())} for k in a_keys})
    clashes = G.name_collisions(labels)
    if clashes:
        r.notes.append(f"gate names used twice in one tree get longer leaf labels: {clashes}")
    unknown = [x for x in cfg.analysis.exclude_populations if x not in set(labels.values())]
    if unknown:
        r.problems.append(f"analysis.exclude_populations: {unknown} are not gate names. Names: "
                          f"{sorted(set(labels.values()))}")

    # ---- markers -------------------------------------------------------------
    for g in a_groups:
        names: dict[str, set[str]] = {}
        for s in [s for s in sample_group if sample_group[s] == g]:
            for ch, mk in _stain_names(info["samples"][s]["keywords"]).items():
                names.setdefault(ch, set()).add(mk)
        fluor = {ch: v for ch, v in names.items() if _is_fluorescence(ch) and not ch.startswith("Comp-")}
        named = sorted({mk for v in fluor.values() for mk in v if mk})
        if not named:
            r.problems.append(f"group '{g}': no fluorescence channel has a marker name ($PnS); "
                              "dr_markers: auto would select nothing. Name the markers in FlowJo or list analysis.dr_markers")
        differ = {ch: sorted(v) for ch, v in fluor.items() if len(v) > 1}
        if differ:
            r.notes.append(f"group '{g}': channels with different marker names between samples: {differ}")
        wanted = cfg.analysis.exclude_markers + ([] if cfg.analysis.dr_markers == "auto" else list(cfg.analysis.dr_markers))
        absent = [m for m in wanted if m not in named]
        if absent:
            r.notes.append(f"group '{g}': marker(s) {absent} from dr_markers/exclude_markers are not marker names "
                           f"of this group ({named})")
        else:
            r.info.append(f"group '{g}': {len(named)} named markers")

    # ---- results folder ------------------------------------------------------
    old = cfg.h5ad_all
    if old.exists():
        stored = _stored_wsp_hash(old)
        from .wsp_xml import file_sha256
        if stored and stored != file_sha256(wsp):
            r.notes.append(f"{old} was made from another workspace, or from an older version of this one "
                           "(the file changed since). Rerun notebooks 01-05 to update the results; if it belongs "
                           "to another experiment, give this config its own paths.results_dir, e.g. "
                           "../results/{experiment}, or notebook 01 will overwrite it")
    r.info.append(f"results go to {cfg.results_dir}")
    return r


def _stored_wsp_hash(h5ad: Path) -> str:
    """``uns['provenance']['wsp_sha256']`` of an .h5ad file, read without loading the data."""
    try:
        import h5py
        with h5py.File(h5ad, "r") as f:
            v = f["uns/provenance/wsp_sha256"][()]
        return v.decode() if isinstance(v, bytes) else str(v)
    except Exception:  # pragma: no cover - unreadable or old file
        return ""
