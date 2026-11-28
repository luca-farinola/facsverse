"""Copy the figures shown in README.md from the example results to ``docs/figures``.

    python tools/collect_figures.py [--config config/Configuration.yaml] [--results <figures dir>]

Run notebooks 01 → 05 on the example data first. The figures are read from the
config's figures folder (``results/Configuration/figures`` for the example) and
copied unchanged: matplotlib's PNGs are already small, and resizing them makes
the files larger. Images that README.md shows but this script does not know are
reported, so the list below stays in sync with the README.
"""
from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# docs/figures name -> glob inside the figures folder (the first match is used)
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
    "umap_flowjo_population_Blood": "03_dr/umap_flowjo_population_Blood.png",
    "umap_flowjo_population_BM": "03_dr/umap_flowjo_population_BM.png",
    "umap_density_Group_BM": "03_dr/umap_density_Group_BM.png",
    "heatmap_flowsom": "04_clustering/heatmap_flowsom.png",
    "confusion_flowsom_vs_flowjo": "04_clustering/confusion_flowsom_vs_flowjo.png",
    "composition_flowjo_population": "05_abundance/composition_flowjo_population.png",
    "abundance_flowjo_population": "05_abundance/abundance_flowjo_population.png",
    "population_heatmap_CD115-": "05_abundance/population_heatmap_flowjo_population_CD115-.png",
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=str(ROOT / "config" / "Configuration.yaml"),
                    help="config whose figures folder is read (default: the example config)")
    ap.add_argument("--results", default=None, help="figures folder to read instead of the config's")
    ap.add_argument("--out", default=str(ROOT / "docs" / "figures"))
    args = ap.parse_args()
    if args.results:
        src = Path(args.results)
    else:
        from facsverse import load_config
        src = load_config(args.config).figures_dir
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    missing = []
    for name, pattern in FIGURES.items():
        hits = sorted(src.glob(pattern))
        if not hits:
            missing.append(pattern)
            continue
        shutil.copy2(hits[0], out / f"{name}.png")
        print(f"{name}.png  <- {hits[0].relative_to(src)}")
    for pattern in missing:
        print(f"missing in {src}: {pattern}")

    shown = set(re.findall(r"docs/figures/([^\"')\s]+)\.png", (ROOT / "README.md").read_text(encoding="utf-8")))
    unknown = sorted(shown - set(FIGURES))
    if unknown:
        print(f"README.md shows figures this script does not collect: {unknown}")
    return 1 if missing or unknown else 0


if __name__ == "__main__":
    raise SystemExit(main())
