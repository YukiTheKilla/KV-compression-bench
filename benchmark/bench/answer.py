"""Extraction of the final answer from a raw model response (reasoning included)."""

import re

THINK_END = "</think>"
ANSWER_RE = re.compile(r"(?i)answer\s*:\s*\$?\(?([A-D])\b")
BOXED = "\\boxed{"


def final_answer(response: str) -> str:
    """Text after the reasoning; "" if the reasoning was never finished.

    The chat template puts the opening <think> into the prompt, so a response
    contains only the closing tag.
    """
    _, end, answer = response.rpartition(THINK_END)
    return answer.strip() if end else ""


def extract_letter(response: str) -> str | None:
    matches = ANSWER_RE.findall(response.replace("*", ""))
    return matches[-1].upper() if matches else None


def extract_integer(response: str) -> int | None:
    """Целое число из последнего \\boxed{...}; None, если его нет или внутри не одно число."""
    start = response.rfind(BOXED)
    if start == -1:
        return None
    # скобки могут быть вложенными (\boxed{\textbf{42}}), поэтому ищем парную вручную
    depth, begin = 1, start + len(BOXED)
    for end in range(begin, len(response)):
        depth += {"{": 1, "}": -1}.get(response[end], 0)
        if depth == 0:
            numbers = re.findall(r"\d+", response[begin:end].replace(",", ""))
            return int(numbers[0]) if len(numbers) == 1 else None
    return None
