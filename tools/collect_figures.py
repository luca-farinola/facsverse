"""Copy the figures used by README.md and the student guide from
``results/figures`` to ``docs/figures`` (downsized PNGs, small enough for git).

    python tools/collect_figures.py [--results results/figures] [--max-width 1800]
"""
from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]

# docs name -> glob inside results/figures
FIGURES = {
    "flowkit_vs_flowjo_counts": "01_import/flowkit_vs_flowjo_counts.png",
    "gating_tree_BM": "02_qc/gating_tree_BM.png",
    "gating_tree_Blood": "02_qc/gating_tree_Blood.png",
    "gating_strategy_BM": "02_qc/gating_strategy_BM_*.png",
    "gating_strategy_Blood": "02_qc/gating_strategy_Blood_*.png",
    "time_stability_BM": "02_qc/time_stability_BM.png",
    "marker_ridges": "02_qc/marker_ridges.png",
    "sample_pca_BM": "02_qc/sample_pca_BM.png",
    "sample_pca_all_groups": "02_qc/sample_pca_all_groups.png",
    "umap_metadata": "03_dr/umap_metadata.png",
    "umap_markers": "03_dr/umap_markers.png",
    "phate_metadata": "03_dr/phate_metadata.png",
    "heatmap_flowsom": "04_clustering/heatmap_flowsom.png",
    "confusion_flowsom_vs_flowjo": "04_clustering/confusion_flowsom_vs_flowjo.png",
    "composition_flowjo_population": "05_abundance/composition_flowjo_population.png",
    "abundance_flowjo_population": "05_abundance/abundance_flowjo_population.png",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ROOT / "results" / "figures"))
    ap.add_argument("--out", default=str(ROOT / "docs" / "figures"))
    ap.add_argument("--max-width", type=int, default=1800)
    args = ap.parse_args()
    src, out = Path(args.results), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, pattern in FIGURES.items():
        hits = sorted(src.glob(pattern))
        if not hits:
            print(f"missing: {pattern}")
            continue
        im = Image.open(hits[0]).convert("RGB")
        if im.width > args.max_width:
            im = im.resize((args.max_width, round(im.height * args.max_width / im.width)), Image.LANCZOS)
        im.save(out / f"{name}.png", optimize=True)
        print(f"{name}.png  <- {hits[0].relative_to(src)}")


if __name__ == "__main__":
    main()
