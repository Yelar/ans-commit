from __future__ import annotations

from typing import Any


LABELS = ("A", "B", "C", "D")

PROMPT_TEMPLATE = """You are solving a multiple-choice reasoning problem. Think step by step, but keep the reasoning concise.
Use at most 8 short reasoning steps. Do not enumerate long exhaustive cases. You must finish with a separate final line in exactly this format:
Final answer: <letter>

Question: {question}

Choices:
A. {choice_a}
B. {choice_b}
C. {choice_c}
D. {choice_d}

Let's think step by step. Keep it brief, then end with exactly one of:
Final answer: A
Final answer: B
Final answer: C
Final answer: D"""


def format_mmlu_prompt(example: dict[str, Any]) -> str:
    choices = example["choices"]
    return PROMPT_TEMPLATE.format(
        question=example["question"],
        choice_a=choices["A"],
        choice_b=choices["B"],
        choice_c=choices["C"],
        choice_d=choices["D"],
    )
