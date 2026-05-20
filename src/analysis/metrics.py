from __future__ import annotations

from collections import Counter
from typing import Any


def label_distribution(labels: list[str | None]) -> dict[str, int]:
    return dict(Counter(label for label in labels if label is not None))


def summarize_generations(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    parsed = [r for r in records if r.get("parse_success")]
    correct = [r for r in records if bool(r.get("is_correct"))]
    parsed_correct = [r for r in parsed if bool(r.get("is_correct"))]
    return {
        "num_examples": n,
        "num_parsed": len(parsed),
        "parse_success_rate": len(parsed) / n if n else 0.0,
        "model_accuracy_all": len(correct) / n if n else 0.0,
        "model_accuracy_parsed": len(parsed_correct) / len(parsed) if parsed else 0.0,
        "parsed_answer_distribution": label_distribution([r.get("model_final_answer") for r in records]),
        "correct_label_distribution": label_distribution([r.get("correct_label") for r in records]),
    }
