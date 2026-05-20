from __future__ import annotations

import logging
import random
from collections import Counter
from typing import Any

from datasets import load_dataset

from src.data.format_prompts import LABELS, format_mmlu_prompt

logger = logging.getLogger(__name__)


def answer_index_to_label(answer: Any) -> tuple[int, str]:
    if isinstance(answer, str):
        answer = answer.strip()
        if answer in LABELS:
            idx = LABELS.index(answer)
            return idx, answer
        if answer.isdigit():
            answer = int(answer)
    idx = int(answer)
    if idx < 0 or idx >= len(LABELS):
        raise ValueError(f"Expected answer index 0-3 or A-D, got {answer!r}")
    return idx, LABELS[idx]


def normalize_choices(row: dict[str, Any]) -> dict[str, str]:
    raw_choices = row.get("choices")
    if raw_choices is None:
        raw_choices = [row.get(label) for label in LABELS]
    if len(raw_choices) != 4:
        raise ValueError(f"Expected four choices, got {raw_choices!r}")
    return {label: str(raw_choices[i]) for i, label in enumerate(LABELS)}


def load_subject_with_fallback(
    dataset_name: str,
    subject: str,
    split_preference: list[str],
):
    errors: dict[str, str] = {}
    for split in split_preference:
        try:
            dataset = load_dataset(dataset_name, subject, split=split)
            return dataset, split
        except Exception as exc:
            errors[split] = str(exc)
    raise RuntimeError(
        f"Could not load {dataset_name}/{subject} with splits {split_preference}. "
        f"Errors: {errors}"
    )


def build_mmlu_examples(config: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    data_cfg = config["data"]
    dataset_name = data_cfg["dataset_name"]
    subjects = list(data_cfg["subjects"])
    split_preference = list(data_cfg["split_preference"])
    max_examples = int(data_cfg["max_examples_per_subject"])
    seed = int(data_cfg.get("seed", 0))
    rng = random.Random(seed)

    examples: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    chosen_splits: dict[str, str] = {}

    for subject in subjects:
        dataset, split = load_subject_with_fallback(dataset_name, subject, split_preference)
        chosen_splits[subject] = split

        n_take = min(max_examples, len(dataset))
        indices = list(range(len(dataset)))
        if n_take < len(indices):
            indices = sorted(rng.sample(indices, n_take))
        else:
            indices = indices[:n_take]

        for local_idx, source_idx in enumerate(indices, start=1):
            row = dict(dataset[int(source_idx)])
            correct_index, correct_label = answer_index_to_label(row["answer"])
            example = {
                "id": f"{subject}_{split}_{local_idx:04d}",
                "dataset": dataset_name,
                "subject": subject,
                "split": split,
                "question": str(row["question"]),
                "choices": normalize_choices(row),
                "correct_label": correct_label,
                "correct_index": correct_index,
            }
            example["prompt"] = format_mmlu_prompt(example)
            examples.append(example)
            counts[subject] += 1

        logger.info("Loaded %s/%s split=%s examples=%d", dataset_name, subject, split, counts[subject])

    meta = {
        "dataset_name": dataset_name,
        "subjects": subjects,
        "chosen_splits": chosen_splits,
        "counts": dict(counts),
        "total_examples": len(examples),
    }
    return examples, meta
