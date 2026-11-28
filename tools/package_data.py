"""Pack the example data set (``Data/``) into one zip for a Zenodo upload.

    python tools/package_data.py [--data Data] [--out dist] [--anonymize-paths]

Writes ``dist/facsverse_example_data.zip`` with the workspace and every FCS
file, paths relative to ``Data/`` (so unzipping into ``Data/`` recreates the
layout the config expects), and prints its size and MD5 checksum.

Before publishing, it lists what in the files could identify a person or a
site: the operator and user-setting keywords, the project name, and the
absolute paths FlowJo saved (FCS locations, table and layout folders).
``--anonymize-paths`` rewrites those paths **in the zipped copy of the
workspace only** (``Data/`` is never modified): FCS locations become
``file:./FCS_Files/<group>/<file>`` (facsverse finds files by name and folder,
not by the saved path) and FlowJo's output folders become empty. Keywords
such as ``$OP`` are also stored inside the FCS files and are only reported.

Then upload the zip to https://zenodo.org (New upload), publish, and put the
record number in ``ZENODO_RECORD`` of ``tools/download_data.py``.
"""
from __future__ import annotations

import argparse
import hashlib
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ZIP_NAME = "facsverse_example_data.zip"
PERSONAL_KEYWORDS = ("$OP", "USERSETTINGNAME", "$PROJ", "EXPORT USER NAME", "$SRC", "$COM", "$EXP", "$SMNO")


def anonymize_workspace(text: str) -> str:
    """Saved absolute paths -> relative (FCS files) or empty (FlowJo output folders)."""
    text = re.sub(r'uri="file:[^"]*?/(FCS_Files/[^"]*)"', r'uri="file:./\1"', text)
    text = re.sub(r'(outputFile|exportFolder|workingDirectory)="file:/[^"]*"', r'\1=""', text)
    text = re.sub(r'"file:/[^"]*/([^/"]*)"', r'"file:./\1"', text)   # anything else: keep the file name only
    return text


def privacy_report(wsp: Path) -> list[str]:
    """What in the workspace could identify a person or a site."""
    text = wsp.read_text(encoding="utf-8", errors="replace")
    found = []
    for kw in PERSONAL_KEYWORDS:
        vals = sorted(set(re.findall(rf'<Keyword name="{re.escape(kw)}"\s+value="([^"]*)"', text)))
        vals = [v for v in vals if v.strip()]
        if vals:
            found.append(f"keyword {kw}: {vals}  (also stored in the FCS files)")
    paths = sorted(set(re.findall(r'"file:(/[^"]*?)/(?:FCS_Files/|[^/"]*")', text)))
    if paths:
        found.append(f"absolute paths saved by FlowJo: {paths[:6]}{' ...' if len(paths) > 6 else ''}")
    users = sorted(set(re.findall(r"[A-Za-z]:[\\/]Users[\\/]([^\\/\"]+)", text)))
    if users:
        found.append(f"user folder names in paths: {users}")
    return found


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(ROOT / "Data"))
    ap.add_argument("--out", default=str(ROOT / "dist"))
    ap.add_argument("--anonymize-paths", action="store_true",
                    help="rewrite the absolute paths in the zipped copy of the workspace")
    args = ap.parse_args(argv)
    data, out = Path(args.data), Path(args.out)
    wsps = sorted(data.glob("*.wsp"))
    fcs = sorted(p for p in data.rglob("*") if p.is_file() and p.suffix.lower() == ".fcs")
    if len(wsps) != 1 or not fcs:
        print(f"Expected one .wsp and FCS files under {data}; found {len(wsps)} workspace(s), {len(fcs)} FCS file(s).")
        return 1
    print(f"Workspace: {wsps[0].name}; {len(fcs)} FCS files")
    report = privacy_report(wsps[0])
    if report:
        print("\nCheck before publishing (a Zenodo record cannot be deleted):")
        for line in report:
            print(f"  - {line}")
        if not args.anonymize_paths:
            print("  Rerun with --anonymize-paths to remove the saved paths from the zipped workspace.")
    out.mkdir(parents=True, exist_ok=True)
    zpath = out / ZIP_NAME
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as z:
        text = wsps[0].read_text(encoding="utf-8")
        z.writestr(wsps[0].name, anonymize_workspace(text) if args.anonymize_paths else text)
        for p in fcs:
            z.write(p, p.relative_to(data).as_posix())
    print(f"\nwrote {zpath} ({zpath.stat().st_size / 1e6:.0f} MB), md5 {md5(zpath)}")
    print("Upload it to Zenodo, publish, and set ZENODO_RECORD in tools/download_data.py.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
