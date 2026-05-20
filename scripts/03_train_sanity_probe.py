#!/usr/bin/env python
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.analysis.probes import train_sanity_probe
from src.utils.io import load_yaml, resolve_path
from src.utils.seed import set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a Milestone 1 sanity-check linear probe.")
    parser.add_argument("--config", required=True, help="Path to milestone YAML config.")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    config = load_yaml(resolve_path(args.config))
    seed = int(config["probe"].get("seed", 0))
    set_seed(seed)

    output_dir = resolve_path(config["generation"]["output_dir"])
    activation_dir = output_dir / "activations"
    metrics_path = output_dir / "probe_sanity_metrics.json"
    metrics = train_sanity_probe(
        activation_dir=activation_dir,
        target=config["probe"].get("target", "model_final_answer"),
        fallback_target=config["probe"].get("fallback_target", "correct_label"),
        test_size=float(config["probe"].get("test_size", 0.25)),
        seed=seed,
        output_path=metrics_path,
        position="prompt_last",
    )

    print(f"Probe target: {metrics.get('used_target')}")
    print(f"Fallback used: {metrics.get('fallback_used')}")
    print(f"Examples: {metrics.get('num_examples')}")
    print(f"Label distribution: {metrics.get('label_distribution')}")
    if "error" in metrics:
        print(f"Probe skipped: {metrics['error']}")
    else:
        print(f"Train/test: {metrics.get('train_size')}/{metrics.get('test_size')}")
        print(f"Probe accuracy: {metrics.get('accuracy'):.3f}")
        print(f"Majority baseline: {metrics.get('majority_baseline'):.3f}")
    print(f"Wrote probe metrics: {metrics_path}")


if __name__ == "__main__":
    main()
