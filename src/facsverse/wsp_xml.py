"""Light-weight, dependency-free reader for the parts of a FlowJo .wsp that
FlowKit does not expose directly: group membership, user keywords, the FCS
URIs and FlowJo's own event counts for every gate.
"""
from __future__ import annotations

import hashlib
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import unquote


def _population_counts(node, prefix: tuple[str, ...]) -> dict[tuple[str, ...], int]:
    """Recursively collect ``{('root', 'A', 'B'): count}`` below a SampleNode."""
    out: dict[tuple[str, ...], int] = {}
    for sub in node.findall("Subpopulations/*"):
        name = sub.get("name")
        if name is None:
            continue
        path = prefix + (name,)
        count = sub.get("count")
        out[path] = int(count) if count not in (None, "") else -1
        out.update(_population_counts(sub, path))
    return out


def parse_wsp(path: str | Path) -> dict:
    """Parse a FlowJo 10 workspace.

    Returns
    -------
    dict with keys
        ``flowjo_version``: str
        ``groups``: ``{group_name: [sample_name, ...]}``
        ``samples``: ``{sample_name: {"sample_id_xml", "uri", "keywords", "counts", "event_count"}}``
    """
    path = Path(path)
    root = ET.parse(path).getroot()

    samples: dict[str, dict] = {}
    id_to_name: dict[str, str] = {}
    for s in root.iter("Sample"):
        node = s.find("SampleNode")
        if node is None:
            continue
        name = node.get("name")
        sid = node.get("sampleID")
        ds = s.find("DataSet")
        uri = unquote(ds.get("uri", "")) if ds is not None else ""
        keywords = {
            k.get("name"): (k.get("value") or "")
            for k in s.findall("Keywords/Keyword")
            if k.get("name") is not None
        }
        count = node.get("count")
        samples[name] = {
            "sample_id_xml": sid,
            "uri": uri,
            "keywords": keywords,
            "counts": _population_counts(node, ("root",)),
            "event_count": int(count) if count else -1,
        }
        id_to_name[sid] = name

    groups: dict[str, list[str]] = {}
    for g in root.iter("GroupNode"):
        refs = g.find("Group/SampleRefs")
        if refs is None:
            refs = g.find(".//SampleRefs")
        ids = [r.get("sampleID") for r in refs] if refs is not None else []
        groups[g.get("name")] = [id_to_name[i] for i in ids if i in id_to_name]

    return {
        "flowjo_version": root.get("flowJoVersion", ""),
        "groups": groups,
        "samples": samples,
    }


def file_sha256(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()
