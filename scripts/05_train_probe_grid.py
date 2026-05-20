#!/usr/bin/env python
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.analysis.probes import train_probe_grid
from src.utils.io import load_yaml, resolve_path
from src.utils.seed import set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train probes across selected layers and positions.")
    parser.add_argument("--config", required=True, help="Path to milestone YAML config.")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    config = load_yaml(resolve_path(args.config))
    seed = int(config["probe"].get("seed", 0))
    set_seed(seed)

    output_dir = resolve_path(config["generation"]["output_dir"])
    grid_cfg = config.get("probe_grid", {})
    rows = train_probe_grid(
        activation_dir=output_dir / "activations",
        targets=list(grid_cfg.get("targets", ["model_final_answer", "correct_label"])),
        positions=list(config["activations"]["positions"]),
        test_size=float(config["probe"].get("test_size", 0.25)),
        seed=seed,
        min_examples=int(grid_cfg.get("min_examples", 20)),
        output_csv=resolve_path(grid_cfg.get("output_csv", output_dir / "probe_grid_results.csv")),
        output_json=resolve_path(grid_cfg.get("output_json", output_dir / "probe_grid_results.json")),
        n_repeats=int(grid_cfg.get("n_repeats", 1)),
        layers=grid_cfg.get("layers"),
    )

    ok_rows = [row for row in rows if row["status"] == "ok"]
    print(f"Probe grid rows: {len(rows)}")
    print(f"Completed rows: {len(ok_rows)}")
    for row in ok_rows[:10]:
        print(
            f"target={row['target']} layer={row['layer']} position={row['position']} "
            f"acc={row['accuracy']:.3f} majority={row['majority_baseline']:.3f} "
            f"shuffled={row['shuffled_baseline']:.3f}"
        )


if __name__ == "__main__":
    main()
