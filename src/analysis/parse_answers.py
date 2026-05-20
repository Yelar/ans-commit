from __future__ import annotations

import re


ANSWER_LETTERS = ("A", "B", "C", "D")

_ANSWER_PATTERNS = [
    re.compile(r"\bfinal\s+answer\s*[:\-]?\s*(?:is\s*)?(?:\*\*)?\(?\s*([ABCD])\s*\)?", re.IGNORECASE),
    re.compile(r"\banswer\s*[:\-]\s*(?:is\s*)?(?:\*\*)?\(?\s*([ABCD])\s*\)?", re.IGNORECASE),
    re.compile(r"\bthe\s+answer\s+is\s+(?:option\s*)?\(?\s*([ABCD])\s*\)?", re.IGNORECASE),
    re.compile(r"\boption\s+([ABCD])\b", re.IGNORECASE),
]


def find_answer_letter_span(text: str) -> tuple[str | None, tuple[int, int] | None, str | None]:
    """Return the parsed answer letter, its character span, and the parser rule name."""
    letter, letter_span, _, rule = find_answer_spans(text)
    return letter, letter_span, rule


def find_answer_spans(
    text: str,
) -> tuple[str | None, tuple[int, int] | None, tuple[int, int] | None, str | None]:
    """Return parsed answer letter, letter span, full answer span, and parser rule name."""
    for pattern in _ANSWER_PATTERNS:
        matches = list(pattern.finditer(text))
        if matches:
            match = matches[-1]
            return match.group(1).upper(), match.span(1), match.span(0), pattern.pattern

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    running_offset = 0
    line_offsets: list[tuple[str, int]] = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped:
            leading = len(line) - len(line.lstrip())
            line_offsets.append((stripped, running_offset + leading))
        running_offset += len(line) + 1

    for line, offset in reversed(line_offsets):
        clean = line.strip().strip("*_`")
        match = re.fullmatch(r"\(?\s*([ABCD])\s*\)?[.)]?", clean)
        if match:
            start = offset + match.start(1)
            end = offset + match.end(1)
            return match.group(1), (start, end), (offset, offset + len(line)), "standalone_line"

    tail_start = max(0, len(text) - 240)
    tail = text[tail_start:]
    matches = list(re.finditer(r"\b([ABCD])\b(?=[\s.)]*$)", tail))
    if matches:
        match = matches[-1]
        start = tail_start + match.start(1)
        end = tail_start + match.end(1)
        return match.group(1), (start, end), (start, end), "final_standalone"

    return None, None, None, None


def parse_final_answer(text: str) -> tuple[str | None, bool]:
    letter, _, _ = find_answer_letter_span(text)
    return letter, letter is not None


def run_parse_answer_smoke_tests() -> None:
    cases = [
        ("Reasoning...\nFinal answer: A", "A"),
        ("Therefore, Final Answer: B.", "B"),
        ("After checking, the answer is C.", "C"),
        ("Answer: D", "D"),
        ("Some text\nA", "A"),
        ("No parseable final response", None),
    ]
    for text, expected in cases:
        got, _ = parse_final_answer(text)
        if got != expected:
            raise AssertionError(f"Parser expected {expected!r}, got {got!r} for {text!r}")
