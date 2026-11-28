"""Download the example data set from Zenodo into ``Data/``.

    python tools/download_data.py                 # the record below
    python tools/download_data.py --record 1234567 [--out Data] [--force]

The example data (a FlowJo v10 workspace and the FCS files of mouse bone
marrow and blood, 4 mice, 2 conditions) are published on Zenodo; the
notebooks use them through ``config/Configuration.yaml``. The zip is checked
against the MD5 checksum Zenodo publishes and unpacked into ``Data/``.
Files already present are kept unless ``--force``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ZENODO_RECORD = ""                    # set after publishing, e.g. "1234567" (DOI 10.5281/zenodo.1234567)
ZENODO_API = "https://zenodo.org/api/records/{record}"
USER_AGENT = "facsverse-download/0.1"


def _get(url: str):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": USER_AGENT}), timeout=60)


def record_files(record: str, api: str = ZENODO_API) -> list[dict]:
    """``[{"key", "size", "md5", "url"}]`` of a published Zenodo record."""
    with _get(api.format(record=record)) as r:
        meta = json.load(r)
    out = []
    for f in meta.get("files", []):
        checksum = str(f.get("checksum", ""))
        out.append({"key": f["key"], "size": f.get("size"), "url": f["links"]["self"],
                    "md5": checksum.split(":", 1)[1] if checksum.startswith("md5:") else ""})
    return out


def download(url: str, dest: Path, md5: str = "") -> Path:
    """Stream ``url`` to ``dest`` and check its MD5 (when given)."""
    h = hashlib.md5()
    with _get(url) as r, open(dest, "wb") as fh:
        for block in iter(lambda: r.read(1 << 20), b""):
            fh.write(block)
            h.update(block)
    if md5 and h.hexdigest() != md5:
        dest.unlink()
        raise ValueError(f"Checksum mismatch for {dest.name}: expected {md5}, got {h.hexdigest()}")
    return dest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--record", default=ZENODO_RECORD, help="Zenodo record number")
    ap.add_argument("--out", default=str(ROOT / "Data"), help="folder to unpack into")
    ap.add_argument("--force", action="store_true", help="overwrite files that are already there")
    args = ap.parse_args(argv)
    if not args.record:
        print("No Zenodo record set: pass --record <number>, or set ZENODO_RECORD in tools/download_data.py.")
        return 1
    out = Path(args.out)
    if any(out.glob("*.wsp")) and not args.force:
        print(f"{out} already has a workspace; use --force to download again.")
        return 0
    files = record_files(args.record)
    if not files:
        print(f"Zenodo record {args.record} has no files.")
        return 1
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for f in files:
            print(f"downloading {f['key']} ({(f['size'] or 0) / 1e6:.0f} MB) ...", flush=True)
            path = download(f["url"], Path(tmp) / f["key"], f["md5"])
            if path.suffix.lower() == ".zip":
                with zipfile.ZipFile(path) as z:
                    bad = [n for n in z.namelist() if n.startswith(("/", "\\")) or ".." in Path(n).parts]
                    if bad:
                        raise ValueError(f"Unsafe paths in {f['key']}: {bad[:3]}")
                    z.extractall(out)
            else:
                shutil.copy2(path, out / f["key"])
    print(f"done: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
