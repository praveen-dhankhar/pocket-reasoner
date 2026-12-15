"""Gold extraction and answer parsing. The only parser in the project (docs/03)."""

import re

# Optional "$", optional minus, thousands separators, optional decimal part.
ANSWER_RE = re.compile(r"ANSWER:\s*\$?\s*(-?[\d,]*\.?\d+)")


def _to_float(s: str) -> float:
    return float(s.replace(",", ""))


def extract_gold(gsm8k_answer_field: str) -> float:
    """GSM8K answers end with '#### <number>'; take the text after the last '####'."""
    return _to_float(gsm8k_answer_field.split("####")[-1].strip())


def parse_answer(completion: str) -> float | None:
    """Value of the LAST 'ANSWER:' line, or None if there is none."""
    matches = ANSWER_RE.findall(completion)
    return _to_float(matches[-1]) if matches else None


def count_answer_lines(completion: str) -> int:
    return len(ANSWER_RE.findall(completion))


def is_correct(completion: str, gold: float) -> bool:
    pred = parse_answer(completion)
    return pred is not None and abs(pred - gold) < 1e-6
