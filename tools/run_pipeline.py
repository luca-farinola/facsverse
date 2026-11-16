"""Execute notebooks 01-05 in order with papermill.

    python tools/run_pipeline.py --config config/example_bm_blood.yaml [--from 3] [--to 5]

Executed copies (with outputs) are written to ``notebooks/executed/``.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = [
    "01_wsp_to_anndata.ipynb",
    "02_quality_control.ipynb",
    "03_dimensionality_reduction.ipynb",
    "04_clustering.ipynb",
    "05_differential_abundance.ipynb",
]


def main() -> int:
    import papermill as pm

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config/example_bm_blood.yaml")
    ap.add_argument("--from", dest="start", type=int, default=1)
    ap.add_argument("--to", dest="end", type=int, default=len(NOTEBOOKS))
    ap.add_argument("--kernel", default="python3")
    args = ap.parse_args()

    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    config = str(Path(args.config).resolve())
    out_dir = ROOT / "notebooks" / "executed"
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, nb in enumerate(NOTEBOOKS, start=1):
        if not args.start <= i <= args.end:
            continue
        t = time.time()
        print(f"> {nb}", flush=True)
        pm.execute_notebook(ROOT / "notebooks" / nb, out_dir / nb, parameters={"config_path": config},
                            cwd=str(ROOT / "notebooks"), kernel_name=args.kernel, progress_bar=False)
        print(f"  done in {time.time() - t:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
