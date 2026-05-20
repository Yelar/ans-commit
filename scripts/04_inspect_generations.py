#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.io import ensure_parent_dir, load_yaml, resolve_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect the first N generation records.")
    parser.add_argument("--config", required=True, help="Path to milestone YAML config.")
    parser.add_argument("--n", type=int, default=20, help="Number of generations to inspect.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml(resolve_path(args.config))
    output_dir = resolve_path(config["generation"]["output_dir"])
    generations_path = output_dir / "generations.jsonl"
    inspection_path = output_dir / f"manual_inspection_{args.n}.md"

    rows = [json.loads(line) for line in generations_path.open("r", encoding="utf-8")]
    subset = rows[: args.n]
    parse_rate = sum(bool(row["parse_success"]) for row in subset) / len(subset) if subset else 0.0
    accuracy = sum(bool(row["is_correct"]) for row in subset) / len(subset) if subset else 0.0

    lines = [
        f"# Manual Inspection: First {len(subset)} Generations",
        "",
        f"- Parse success: {sum(bool(row['parse_success']) for row in subset)}/{len(subset)} ({parse_rate:.3f})",
        f"- Accuracy: {sum(bool(row['is_correct']) for row in subset)}/{len(subset)} ({accuracy:.3f})",
        "",
    ]
    for idx, row in enumerate(subset, start=1):
        text = row["generated_text"].strip()
        excerpt = text[:1200] + ("..." if len(text) > 1200 else "")
        lines.extend(
            [
                f"## {idx}. {row['id']}",
                "",
                f"- Subject: `{row['subject']}`",
                f"- Parsed answer: `{row['model_final_answer']}`",
                f"- Correct label: `{row['correct_label']}`",
                f"- Parse success: `{row['parse_success']}`",
                f"- Correct: `{row['is_correct']}`",
                f"- Generated chars: `{len(row['generated_text'])}`",
                "",
                "```text",
                excerpt,
                "```",
                "",
            ]
        )

    ensure_parent_dir(inspection_path)
    inspection_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote inspection file: {inspection_path}")
    print(f"First {len(subset)} parse success: {parse_rate:.3f}")
    print(f"First {len(subset)} accuracy: {accuracy:.3f}")


if __name__ == "__main__":
    main()
