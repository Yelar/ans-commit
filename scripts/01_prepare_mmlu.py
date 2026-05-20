#!/usr/bin/env python
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.load_mmlu import build_mmlu_examples
from src.utils.io import load_yaml, resolve_path, write_jsonl
from src.utils.seed import set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare selected cais/mmlu subjects for Milestone 1.")
    parser.add_argument("--config", required=True, help="Path to milestone YAML config.")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    config_path = resolve_path(args.config)
    config = load_yaml(config_path)
    set_seed(int(config["data"].get("seed", 0)))

    examples, meta = build_mmlu_examples(config)
    output_path = resolve_path(config["data"]["output_path"])
    write_jsonl(output_path, examples)

    print(f"Wrote formatted MMLU examples: {output_path}")
    print(f"Dataset: {meta['dataset_name']}")
    print(f"Total examples: {meta['total_examples']}")
    print("Subjects loaded:")
    for subject in meta["subjects"]:
        split = meta["chosen_splits"][subject]
        count = meta["counts"].get(subject, 0)
        print(f"  {subject}: split={split}, examples={count}")


if __name__ == "__main__":
    main()
