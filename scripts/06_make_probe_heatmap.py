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
    parser = argparse.ArgumentParser(description="Render a layer x position probe accuracy heatmap.")
    parser.add_argument("--config", required=True, help="Path to milestone YAML config.")
    parser.add_argument("--target", default="model_final_answer", help="Probe target to plot.")
    return parser.parse_args()


def _to_float(value: str | None) -> float | None:
    if value in {None, "", "None"}:
        return None
    return float(value)


def main() -> None:
    args = parse_args()
    config = load_yaml(resolve_path(args.config))
    grid_cfg = config.get("probe_grid", {})
    csv_path = resolve_path(grid_cfg.get("output_csv", Path(config["generation"]["output_dir"]) / "probe_grid_results.csv"))

    os.environ.setdefault("MPLCONFIGDIR", str(ensure_dir(ROOT / ".cache" / "matplotlib")))
    import matplotlib.pyplot as plt
    import numpy as np

    rows = []
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["target"] == args.target and row["status"] == "ok":
                accuracy = _to_float(row["accuracy"])
                if accuracy is not None:
                    rows.append({**row, "layer": int(row["layer"]), "accuracy": accuracy})

    if not rows:
        raise RuntimeError(f"No completed probe-grid rows for target={args.target!r} in {csv_path}")

    layers = sorted({row["layer"] for row in rows})
    positions = list(config["activations"]["positions"])
    matrix = np.full((len(layers), len(positions)), np.nan)
    for row in rows:
        if row["position"] in positions:
            matrix[layers.index(row["layer"]), positions.index(row["position"])] = row["accuracy"]

    fig, ax = plt.subplots(figsize=(1.6 * len(positions) + 2, 0.6 * len(layers) + 2))
    im = ax.imshow(matrix, vmin=0.0, vmax=1.0, cmap="viridis")
    ax.set_xticks(np.arange(len(positions)), labels=positions, rotation=30, ha="right")
    ax.set_yticks(np.arange(len(layers)), labels=[str(layer) for layer in layers])
    ax.set_xlabel("Position")
    ax.set_ylabel("Returned hidden-state index")
    ax.set_title(f"Probe accuracy: {args.target}")
    for i in range(len(layers)):
        for j in range(len(positions)):
            value = matrix[i, j]
            if not np.isnan(value):
                ax.text(j, i, f"{value:.2f}", ha="center", va="center", color="white" if value < 0.55 else "black")
    fig.colorbar(im, ax=ax, label="Accuracy")
    fig.tight_layout()

    figures_cfg = config.get("figures", {})
    default_png = f"figures/probe_heatmap_{args.target}.png"
    default_pdf = f"figures/probe_heatmap_{args.target}.pdf"
    target_png_key = f"probe_heatmap_{args.target}_png"
    target_pdf_key = f"probe_heatmap_{args.target}_pdf"
    if target_png_key in figures_cfg or target_pdf_key in figures_cfg:
        png_value = figures_cfg.get(target_png_key, default_png)
        pdf_value = figures_cfg.get(target_pdf_key, default_pdf)
    elif args.target == "model_final_answer":
        png_value = figures_cfg.get("probe_heatmap_png", default_png)
        pdf_value = figures_cfg.get("probe_heatmap_pdf", default_pdf)
    else:
        png_value = default_png
        pdf_value = default_pdf
    png_path = resolve_path(png_value)
    pdf_path = resolve_path(pdf_value)
    ensure_parent_dir(png_path)
    ensure_parent_dir(pdf_path)
    fig.savefig(png_path, dpi=180)
    fig.savefig(pdf_path)
    print(f"Wrote heatmap PNG: {png_path}")
    print(f"Wrote heatmap PDF: {pdf_path}")


if __name__ == "__main__":
    main()
