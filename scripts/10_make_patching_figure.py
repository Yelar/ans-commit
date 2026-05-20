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
    parser = argparse.ArgumentParser(description="Render activation patching source-margin effects.")
    parser.add_argument("--config", required=True, help="Path to milestone YAML config.")
    parser.add_argument("--summary-csv", default=None, help="Path to activation_patching_summary.csv.")
    parser.add_argument(
        "--output-prefix",
        default="figures/activation_patching_delta_source_margin_milestone3",
        help="Output path prefix without extension.",
    )
    parser.add_argument("--pair-type", default="different_label", help="Pair type to plot.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml(resolve_path(args.config))
    patching_dir = resolve_path(
        config.get("patching", {}).get("output_dir", Path(config["generation"]["output_dir"]) / "activation_patching")
    )
    summary_csv = resolve_path(args.summary_csv) if args.summary_csv else patching_dir / "activation_patching_summary.csv"
    rows = []
    with summary_csv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["pair_type"] == args.pair_type:
                rows.append(
                    {
                        "site": row["site"],
                        "patch_mode": row["patch_mode"],
                        "mean": float(row["mean_delta_source_margin"]),
                        "sem": float(row["sem_delta_source_margin"]),
                        "flip": float(row["frac_flipped_to_source"]),
                    }
                )
    if not rows:
        raise RuntimeError(f"No patching rows for pair_type={args.pair_type!r} in {summary_csv}")

    os.environ.setdefault("MPLCONFIGDIR", str(ensure_dir(ROOT / ".cache" / "matplotlib")))
    import matplotlib.pyplot as plt
    import numpy as np

    sites = []
    for row in rows:
        if row["site"] not in sites:
            sites.append(row["site"])
    modes = ["full_vector", "probe_subspace"]
    labels = {"full_vector": "full vector", "probe_subspace": "probe subspace"}
    colors = {"full_vector": "#457b9d", "probe_subspace": "#e9c46a"}
    row_map = {(row["site"], row["patch_mode"]): row for row in rows}

    x = np.arange(len(sites))
    width = 0.28
    fig, ax = plt.subplots(figsize=(max(7, 1.8 * len(sites)), 4.6))
    for idx, mode in enumerate(modes):
        offsets = x + (idx - 0.5) * width
        means = [row_map.get((site, mode), {"mean": np.nan})["mean"] for site in sites]
        errs = [1.96 * row_map.get((site, mode), {"sem": 0.0})["sem"] for site in sites]
        ax.bar(offsets, means, width=width, label=labels[mode], color=colors[mode], yerr=errs, capsize=3)
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xticks(x, labels=sites, rotation=20, ha="right")
    ax.set_ylabel("Delta source-answer margin")
    ax.set_title(f"Activation patching effects ({args.pair_type.replace('_', ' ')})")
    ax.legend(frameon=False)
    fig.tight_layout()

    output_prefix = resolve_path(args.output_prefix)
    png_path = output_prefix.with_suffix(".png")
    pdf_path = output_prefix.with_suffix(".pdf")
    ensure_parent_dir(png_path)
    ensure_parent_dir(pdf_path)
    fig.savefig(png_path, dpi=180)
    fig.savefig(pdf_path)
    print(f"Wrote patching figure PNG: {png_path}")
    print(f"Wrote patching figure PDF: {pdf_path}")


if __name__ == "__main__":
    main()
