"""Synthetic FlowJo workspace + FCS files for the tests (built on the fly, never shipped).

The data are **simulated**: mouse blood and spleen, 6 mice each (3
``Control``, 3 ``Treated``), an 8-colour panel, a FlowJo v10 workspace with
compensation, biex transforms, a gating tree and two keywords per sample
(``Group``, ``MouseID``, with leading zeros). The tests build them in a
temporary folder (``conftest.py``: ``synthetic``), so the test suite and CI
need neither the private study data nor a download. Deterministic (fixed seed).

How the workspace is made: FCS files are written with FlowIO, the gating
strategy is built in FlowKit and exported as a FlowJo 10 ``.wsp``. The
export is then completed like a workspace saved by FlowJo: the groups
``All Samples``/``Blood``/``Spleen``/``Compensation`` (empty), the user
keywords, the FCS paths of an (imaginary) acquisition computer, per-sample
compensation and the event count of every gate (FlowKit's own counts, so
the FlowKit-vs-FlowJo concordance is exact by construction).

The data include debris (``ungated``), doublets (left in ``Cells``), CD45-
cells (left in ``Single Cells``) and CD4-CD8- T cells (left in ``T cells``).
"""
from __future__ import annotations

import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

SEED = 2026

SCATTER = ["FSC-A", "FSC-H", "SSC-A"]
PANEL = {  # detector ($PnN): marker ($PnS)
    "FITC-A": "CD3", "PE-A": "CD19", "PerCP-Cy5.5-A": "CD4", "PE-Cy7-A": "CD8",
    "APC-A": "CD11b", "APC-Cy7-A": "Ly6C", "BV421-A": "CD45", "BV510-A": "NK1.1",
}
FLUOR = list(PANEL)
MARKERS = list(PANEL.values())
CHANNELS = SCATTER + FLUOR + ["Time"]
TISSUES = ["Blood", "Spleen"]
MICE = [("01", "Control"), ("02", "Control"), ("03", "Control"),
        ("04", "Treated"), ("05", "Treated"), ("06", "Treated")]
ACQ_DIR = "file:/D:/Cytometry/2026-11-20_example"   # FCS location saved in the workspace (ignored by facsverse)

# cell types: marker phenotype (+ = bright, ~ = dim, - = negative) and scatter
CELL_TYPES = {
    #               CD3 CD19 CD4 CD8 CD11b Ly6C CD45 NK1.1   FSC     SSC
    "CD4 T":      ("+", "-", "+", "-", "-",  "-", "+", "-", 60e3, 18e3),
    "CD8 T":      ("+", "-", "-", "+", "-",  "~", "+", "-", 60e3, 18e3),
    "DN T":       ("+", "-", "-", "-", "-",  "-", "+", "-", 58e3, 18e3),
    "B":          ("-", "+", "-", "-", "-",  "-", "+", "-", 62e3, 17e3),
    "NK":         ("-", "-", "-", "-", "~",  "-", "+", "+", 66e3, 22e3),
    "Ly6C hi mono": ("-", "-", "-", "-", "+", "+", "+", "-", 90e3, 55e3),
    "Ly6C lo mono": ("-", "-", "-", "-", "+", "-", "+", "-", 85e3, 45e3),
    "CD45- cells": ("-", "-", "-", "-", "-",  "-", "-", "-", 55e3, 25e3),
}
# composition (% of singlets) per tissue and condition
COMPOSITION = {
    ("Blood", "Control"):  {"CD4 T": 18, "CD8 T": 10, "DN T": 2, "B": 40, "NK": 6, "Ly6C hi mono": 6,
                            "Ly6C lo mono": 6, "CD45- cells": 12},
    ("Blood", "Treated"):  {"CD4 T": 15, "CD8 T": 9, "DN T": 2, "B": 32, "NK": 6, "Ly6C hi mono": 16,
                            "Ly6C lo mono": 8, "CD45- cells": 12},
    ("Spleen", "Control"): {"CD4 T": 16, "CD8 T": 11, "DN T": 2, "B": 52, "NK": 4, "Ly6C hi mono": 3,
                            "Ly6C lo mono": 4, "CD45- cells": 8},
    ("Spleen", "Treated"): {"CD4 T": 14, "CD8 T": 10, "DN T": 2, "B": 46, "NK": 4, "Ly6C hi mono": 9,
                            "Ly6C lo mono": 7, "CD45- cells": 8},
}
DEBRIS, DOUBLETS = 0.10, 0.05   # fractions of all events
LEVEL = {"+": 4.0, "~": 3.0, "-": None}   # log10 of the median intensity
SPILL = np.eye(len(FLUOR))
for (a, b), v in {("FITC-A", "PE-A"): 0.12, ("PE-A", "PerCP-Cy5.5-A"): 0.08, ("PE-A", "PE-Cy7-A"): 0.04,
                  ("PerCP-Cy5.5-A", "PE-Cy7-A"): 0.10, ("APC-A", "APC-Cy7-A"): 0.09, ("BV421-A", "BV510-A"): 0.07}.items():
    SPILL[FLUOR.index(a), FLUOR.index(b)] = v


def simulate(n: int, tissue: str, condition: str, rng: np.random.Generator) -> np.ndarray:
    """Raw (uncompensated, linear) events x channels for one sample."""
    comp = COMPOSITION[(tissue, condition)]
    p = np.array(list(comp.values()), float)
    p = p * rng.lognormal(0, 0.12, len(p))          # mouse-to-mouse variation
    p /= p.sum()
    n_debris, n_doublet = int(n * DEBRIS), int(n * DOUBLETS)
    n_cells = n - n_debris - n_doublet
    types = rng.choice(list(comp), size=n_cells, p=p)
    true = np.zeros((n, len(FLUOR)))
    fsc = np.zeros(n)
    ssc = np.zeros(n)
    for t in comp:
        idx = np.flatnonzero(types == t)
        pheno = CELL_TYPES[t]
        for j, sign in enumerate(pheno[:8]):
            if LEVEL[sign] is not None:
                true[idx, j] = 10 ** rng.normal(LEVEL[sign], 0.18, idx.size)
        fsc[idx] = rng.normal(pheno[8], pheno[8] * 0.12, idx.size)
        ssc[idx] = rng.lognormal(np.log(pheno[9]), 0.25, idx.size)
    # doublets: two cells' signals, twice the area but not twice the height
    d = slice(n_cells, n_cells + n_doublet)
    pairs = rng.integers(0, n_cells, (n_doublet, 2))
    true[d] = true[pairs[:, 0]] + true[pairs[:, 1]]
    fsc[d] = fsc[pairs[:, 0]] + fsc[pairs[:, 1]]
    ssc[d] = ssc[pairs[:, 0]] + ssc[pairs[:, 1]]
    # debris: small, low scatter, dim autofluorescence
    b = slice(n_cells + n_doublet, n)
    fsc[b] = rng.uniform(3e3, 28e3, n_debris)
    ssc[b] = rng.lognormal(np.log(6e3), 0.6, n_debris)
    true[b] = 10 ** rng.normal(2.0, 0.4, (n_debris, len(FLUOR)))
    fsc_h = np.where(np.arange(n) < n_cells, 0.85, 0.55) * fsc * rng.normal(1, 0.04, n)
    fluor = true @ SPILL + rng.normal(0, 120, true.shape)     # spillover, then detector noise
    order = rng.permutation(n)                               # acquisition order
    time = np.sort(rng.uniform(0, 600, n)) * 100              # 0.01 s units
    data = np.column_stack([fsc, fsc_h, ssc, fluor])[order]
    data[:, :3] = np.clip(data[:, :3], 1, 262143)
    data[:, 3:] = np.clip(data[:, 3:], -1000, 262143)
    return np.column_stack([data, time]).astype(np.float32)


def write_fcs(path: Path, data: np.ndarray) -> None:
    import flowio

    path.parent.mkdir(parents=True, exist_ok=True)
    pns = [""] * len(SCATTER) + MARKERS + [""]
    with open(path, "wb") as fh:
        flowio.create_fcs(fh, data.ravel(), CHANNELS, opt_channel_names=pns,
                          metadata_dict={"FIL": path.name, "CYT": "Simulated 3-laser cytometer",
                                         "TUBENAME": path.stem})


def gating_session(samples: list):
    """FlowKit session with compensation, transforms and the gating tree (FlowJo-like coordinates)."""
    import flowkit as fk
    from flowkit import gates as fg
    from flowkit import transforms as ft

    s = fk.Session(fcs_samples=samples)
    s.add_comp_matrix("Acquisition-defined", fk.Matrix(SPILL, FLUOR, fluorochromes=MARKERS))
    s.add_transform("lin", ft.LinearTransform(param_t=262144, param_a=0))
    s.add_transform("biex", ft.WSPBiexTransform(negative=0, width=-100, positive=4.41854, max_value=262144))

    def sc(ch, lo=None, hi=None):
        return fk.Dimension(ch, transformation_ref="lin", range_min=lo, range_max=hi)

    def fl(marker, lo=None, hi=None):
        ch = FLUOR[MARKERS.index(marker)]
        return fk.Dimension(ch, compensation_ref="Acquisition-defined", transformation_ref="biex",
                            range_min=lo, range_max=hi)

    # thresholds on the transformed scales (scatter 0-1; biex 0-4096, see positive() below)
    pos, neg = positive(), positive(2.6)
    root = ("root",)
    cells = ("root", "Cells")
    single = cells + ("Single Cells",)
    leuk = single + ("CD45+",)
    s.add_gate(fg.PolygonGate("Cells", [sc("FSC-A"), sc("SSC-A")],
                              [[0.13, 0.02], [0.6, 0.02], [0.6, 0.6], [0.13, 0.6]]), root)
    s.add_gate(fg.PolygonGate("Single Cells", [sc("FSC-A"), sc("FSC-H")],
                              [[0.1, 0.06], [0.7, 0.5], [0.7, 0.68], [0.1, 0.12]]), cells)
    s.add_gate(fg.RectangleGate("CD45+", [fl("CD45", pos)]), single)
    s.add_gate(fg.RectangleGate("T cells", [fl("CD3", pos), fl("CD19", None, neg)]), leuk)
    s.add_gate(fg.RectangleGate("CD4+", [fl("CD4", pos), fl("CD8", None, neg)]), leuk + ("T cells",))
    s.add_gate(fg.RectangleGate("CD8+", [fl("CD8", pos), fl("CD4", None, neg)]), leuk + ("T cells",))
    s.add_gate(fg.RectangleGate("B cells", [fl("CD19", pos), fl("CD3", None, neg)]), leuk)
    s.add_gate(fg.RectangleGate("NK cells", [fl("NK1.1", pos), fl("CD3", None, neg)]), leuk)
    s.add_gate(fg.RectangleGate("Myeloid", [fl("CD11b", positive(3.5)), fl("NK1.1", None, neg)]), leuk)
    s.add_gate(fg.RectangleGate("Ly6C hi", [fl("Ly6C", pos)]), leuk + ("Myeloid",))
    s.add_gate(fg.RectangleGate("Ly6C lo", [fl("Ly6C", None, neg)]), leuk + ("Myeloid",))
    return s


def positive(log10_level: float = 3.0) -> float:
    """A linear intensity of 10^level on the biex display scale used by the gates."""
    from flowkit import transforms as ft
    t = ft.WSPBiexTransform(negative=0, width=-100, positive=4.41854, max_value=262144)
    return float(t.apply(np.array([[10 ** log10_level]]))[0, 0])


NS = {"gating": "http://www.isac-net.org/std/Gating-ML/v2.0/gating",
      "transforms": "http://www.isac-net.org/std/Gating-ML/v2.0/transformations",
      "data-type": "http://www.isac-net.org/std/Gating-ML/v2.0/datatypes"}


def complete_workspace(wsp: Path, sample_meta: dict[str, dict], fcs_paths: dict[str, Path]) -> None:
    """Groups, keywords, FCS URIs, per-sample matrices and FlowJo counts, as in a workspace saved by FlowJo."""
    import copy

    import flowkit as fk

    for prefix, uri in NS.items():
        ET.register_namespace(prefix, uri)
    tree = ET.parse(wsp)
    root = tree.getroot()
    matrices = root.find("Matrices")
    ids = {}
    for smp in root.iter("Sample"):
        node = smp.find("SampleNode")
        name = node.get("name")
        ids[name] = node.get("sampleID")
        meta = sample_meta[name]
        ds = smp.find("DataSet")
        ds.set("uri", f"{ACQ_DIR}/{meta['tissue']}/{name}")
        for i, m in enumerate(matrices):   # FlowJo keeps the sample's matrix inside the sample
            smp.insert(list(smp).index(ds) + 1 + i, copy.deepcopy(m))
        kws = smp.find("Keywords")
        for k in ("Group", "MouseID"):
            ET.SubElement(kws, "Keyword", name=k, value=meta[k])
        node.set("count", str(meta["n"]))
    groups = root.find("Groups")
    for g in list(groups):
        groups.remove(g)
    members = {"All Samples": list(sample_meta), "Compensation": []}
    members |= {t: [s for s, m in sample_meta.items() if m["tissue"] == t] for t in TISSUES}
    for gname in ["All Samples", *TISSUES, "Compensation"]:
        gn = ET.SubElement(groups, "GroupNode", name=gname, annotation="", owningGroup=gname)
        grp = ET.SubElement(gn, "Group", name=gname)
        refs = ET.SubElement(grp, "SampleRefs")
        for s in members[gname]:
            ET.SubElement(refs, "SampleRef", sampleID=ids[s])
    root.set("flowJoVersion", "10.10.1")
    ET.indent(tree, space="  ")
    tree.write(wsp, encoding="utf-8", xml_declaration=True)

    # FlowJo saves the event count of every gate: use FlowKit's
    ws = fk.Workspace(str(wsp), fcs_samples=[fk.Sample(str(p), sample_id=n) for n, p in fcs_paths.items()])
    counts = {}
    for s in fcs_paths:
        ws.analyze_samples(sample_id=s)
        rep = ws.get_analysis_report()
        rep = rep[rep["sample"] == s] if "sample" in rep else rep[rep["sample_id"] == s]
        counts[s] = {tuple(gp) + (gn,): int(c) for gp, gn, c in zip(rep["gate_path"], rep["gate_name"], rep["count"])}
    for smp in root.iter("Sample"):
        node = smp.find("SampleNode")
        name = node.get("name")

        def walk(el, path):
            for pop in el.findall("Subpopulations/Population"):
                p = path + (pop.get("name"),)
                pop.set("count", str(counts[name][p]))
                walk(pop, p)
        walk(node, ("root",))
    tree.write(wsp, encoding="utf-8", xml_declaration=True)


def make_dataset(out: Path, events: int = 2000) -> tuple[Path, Path]:
    """Write the workspace and FCS files under ``out``; returns ``(wsp, fcs_dir)``."""
    import flowkit as fk

    out = Path(out)
    fcs_root = out / "FCS_Files"
    if fcs_root.exists():
        shutil.rmtree(fcs_root)
    rng = np.random.default_rng(SEED)
    fcs_paths, sample_meta = {}, {}
    for tissue in TISSUES:
        for mouse, condition in MICE:
            name = f"{tissue}_M{mouse}.fcs"
            path = fcs_root / tissue / name
            write_fcs(path, simulate(events, tissue, condition, rng))
            fcs_paths[name] = path
            sample_meta[name] = {"tissue": tissue, "Group": condition, "MouseID": mouse, "n": events}
    samples = [fk.Sample(str(p), sample_id=n) for n, p in fcs_paths.items()]
    session = gating_session(samples)
    wsp = out / "example.wsp"
    with open(wsp, "wb") as fh:
        session.export_wsp(fh, "All Samples")
    complete_workspace(wsp, sample_meta, fcs_paths)
    return wsp, fcs_root


CONFIG = """\
paths:
  wsp: {wsp}
  fcs_dir: {fcs_dir}
  results_dir: {results_dir}
import:
  groups: null
  layers: [compensated]
  keywords_as_category: [MouseID]
analysis:
  analysis_gate: CD45+
  sample_unit: MouseID
  compare_by: Group
  exclude_markers: [CD45]
  min_shared_markers: 5
  test: mannwhitney
  p_column: p_adj
"""


def write_config(path: Path, wsp: Path, fcs_dir: Path, results_dir: Path, **sections) -> Path:
    """A YAML config for the synthetic data (``sections`` = extra YAML text appended)."""
    text = CONFIG.format(wsp=Path(wsp).as_posix(), fcs_dir=Path(fcs_dir).as_posix(),
                         results_dir=Path(results_dir).as_posix())
    path = Path(path)
    path.write_text(text + "".join(sections.values()), encoding="utf-8")
    return path
