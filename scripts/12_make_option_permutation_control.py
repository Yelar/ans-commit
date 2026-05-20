#!/usr/bin/env python
from __future__ import annotations

import argparse
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.format_prompts import LABELS, format_mmlu_prompt
from src.utils.io import read_jsonl, resolve_path, write_json, write_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a deterministic answer-option permutation control from prepared MMLU JSONL."
    )
    parser.add_argument("--input", required=True, help="Prepared MMLU JSONL to permute.")
    parser.add_argument("--output", required=True, help="Output JSONL path.")
    parser.add_argument("--summary", default=None, help="Optional JSON summary path.")
    parser.add_argument("--seed", type=int, default=1, help="Permutation seed.")
    parser.add_argument(
        "--max-examples",
        type=int,
        default=None,
        help="Optional cap after deterministic sampling from the input rows.",
    )
    return parser.parse_args()


def _sample_rows(rows: list[dict[str, Any]], max_examples: int | None, seed: int) -> list[dict[str, Any]]:
    if max_examples is None or max_examples <= 0 or max_examples >= len(rows):
        return rows
    rng = random.Random(seed)
    indices = sorted(rng.sample(range(len(rows)), max_examples))
    return [rows[idx] for idx in indices]


def _non_identity_permutation(rng: random.Random) -> list[str]:
    labels = list(LABELS)
    while True:
        permuted = labels[:]
        rng.shuffle(permuted)
        if any(src != dst for src, dst in zip(labels, permuted)):
            return permuted


def permute_example(example: dict[str, Any], rng: random.Random, seed: int) -> dict[str, Any]:
    """Shuffle answer-option text across A/B/C/D and update the correct label.

    The resulting row keeps the same question and answer texts but changes which
    letter names each option. This tests whether prompt-boundary decodability is
    tied to a specific option letter or to shallow subject/question priors.
    """
    old_to_new = _non_identity_permutation(rng)
    old_to_new_map = {old: new for old, new in zip(LABELS, old_to_new)}
    new_choices = {label: "" for label in LABELS}
    for old_label in LABELS:
        new_choices[old_to_new_map[old_label]] = str(example["choices"][old_label])

    old_correct = example["correct_label"]
    new_correct = old_to_new_map[old_correct]
    row = dict(example)
    row["id"] = f"{example['id']}_perm_s{seed}"
    row["choices"] = new_choices
    row["correct_label"] = new_correct
    row["correct_index"] = LABELS.index(new_correct)
    row["original_id"] = example["id"]
    row["original_correct_label"] = old_correct
    row["option_permutation"] = old_to_new_map
    row["control"] = "option_permutation"
    row["prompt"] = format_mmlu_prompt(row)
    return row


def main() -> None:
    args = parse_args()
    input_path = resolve_path(args.input)
    output_path = resolve_path(args.output)
    rows = _sample_rows(read_jsonl(input_path), args.max_examples, args.seed)
    rng = random.Random(args.seed)
    permuted = [permute_example(row, rng, args.seed) for row in rows]
    write_jsonl(output_path, permuted)

    label_counts = Counter(row["correct_label"] for row in permuted)
    subject_counts = Counter(row["subject"] for row in permuted)
    summary = {
        "input_path": str(input_path),
        "output_path": str(output_path),
        "seed": args.seed,
        "num_examples": len(permuted),
        "correct_label_distribution": dict(label_counts),
        "subject_distribution": dict(subject_counts),
        "note": "Choices are permuted deterministically per example; correct_label follows the moved correct choice text.",
    }
    if args.summary:
        write_json(resolve_path(args.summary), summary)

    print(f"Wrote option-permutation control: {output_path}")
    print(f"Examples: {len(permuted)}")
    print(f"Correct label distribution: {dict(label_counts)}")
    print(f"Subject distribution: {dict(subject_counts)}")


if __name__ == "__main__":
    main()
