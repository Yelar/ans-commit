#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.io import ensure_dir, ensure_parent_dir, load_yaml, resolve_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render causal intervention delta-margin bar plot.")
    parser.add_argument("--config", required=True, help="Path to milestone YAML config.")
    parser.add_argument(
        "--summary-csv",
        default=None,
        help="Path to causal_intervention_summary.csv. Defaults to causal.output_dir.",
    )
    parser.add_argument("--alpha-std", type=float, default=2.0, help="Intervention strength to plot.")
    parser.add_argument(
        "--output-prefix",
        default="figures/causal_delta_margin_milestone3",
        help="Output path prefix without extension.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml(resolve_path(args.config))
    causal_dir = resolve_path(config.get("causal", {}).get("output_dir", Path(config["generation"]["output_dir"]) / "causal"))
    summary_csv = resolve_path(args.summary_csv) if args.summary_csv else causal_dir / "causal_intervention_summary.csv"

    rows = []
    with summary_csv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if abs(float(row["alpha_std"]) - float(args.alpha_std)) < 1e-9:
                rows.append(
                    {
                        "site": row["site"],
                        "mode": row["mode"],
                        "mean": float(row["mean_delta_margin"]),
                        "sem": float(row["sem_delta_margin"]),
                    }
                )
    if not rows:
        raise RuntimeError(f"No causal rows for alpha_std={args.alpha_std} in {summary_csv}")

    os.environ.setdefault("MPLCONFIGDIR", str(ensure_dir(ROOT / ".cache" / "matplotlib")))
    import matplotlib.pyplot as plt
    import numpy as np

    sites = []
    for row in rows:
        if row["site"] not in sites:
            sites.append(row["site"])
    modes = ["probe_toward", "probe_away", "random_toward", "shuffled_toward"]
    mode_labels = {
        "probe_toward": "probe +",
        "probe_away": "probe -",
        "random_toward": "random",
        "shuffled_toward": "shuffled",
    }
    colors = {
        "probe_toward": "#2a9d8f",
        "probe_away": "#e76f51",
        "random_toward": "#8d99ae",
        "shuffled_toward": "#6d597a",
    }
    row_map = {(row["site"], row["mode"]): row for row in rows}

    x = np.arange(len(sites))
    width = 0.18
    fig, ax = plt.subplots(figsize=(max(8, 1.8 * len(sites)), 4.8))
    for idx, mode in enumerate(modes):
        offsets = x + (idx - 1.5) * width
        means = [row_map.get((site, mode), {"mean": np.nan})["mean"] for site in sites]
        errs = [1.96 * row_map.get((site, mode), {"sem": 0.0})["sem"] for site in sites]
        ax.bar(offsets, means, width=width, label=mode_labels[mode], color=colors[mode], yerr=errs, capsize=3)

    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xticks(x, labels=sites, rotation=20, ha="right")
    ax.set_ylabel("Delta answer margin")
    ax.set_title(f"Causal probe-direction intervention, alpha={args.alpha_std:g} projection std")
    ax.legend(ncols=4, frameon=False)
    fig.tight_layout()

    output_prefix = resolve_path(args.output_prefix)
    png_path = output_prefix.with_suffix(".png")
    pdf_path = output_prefix.with_suffix(".pdf")
    ensure_parent_dir(png_path)
    ensure_parent_dir(pdf_path)
    fig.savefig(png_path, dpi=180)
    fig.savefig(pdf_path)
    print(f"Wrote causal figure PNG: {png_path}")
    print(f"Wrote causal figure PDF: {pdf_path}")


if __name__ == "__main__":
    main()
