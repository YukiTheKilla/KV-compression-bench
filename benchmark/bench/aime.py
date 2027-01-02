"""Прогон модели на AIME 2026 (MathArena/aime_2026): ответ на каждую задачу — целое число 0..999."""

import json
import sys
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

from .answer import extract_integer, final_answer

PROMPT = (
    "Please reason step by step, and put your final answer within \\boxed{{}}.\n"
    "The answer is an integer between 0 and 999 inclusive.\n\n"
    "{problem}"
)


def _generate(generate_fn: Callable[..., str], prompt: str, retries: int = 3) -> str:
    for attempt in range(retries):
        try:
            answer = generate_fn(prompt=prompt) or ""
            return answer.strip()
        except Exception as e:  # noqa: BLE001
            print(
                f"[WARN] | attempt {attempt + 1}/{retries} failed: {e}", file=sys.stderr
            )
            time.sleep(2**attempt)
    return ""


def _load_rows(dataset: str) -> list[dict]:
    from datasets import load_dataset

    return list(load_dataset(dataset, split="train"))


def run_aime(
    generate_fn: Callable[..., str],
    dataset: str = "MathArena/aime_2026",
    responses_path: str | Path = "src/bench/log/aime_2026_responses.jsonl",
    batch: int | None = None,
    repeats: int = 1,
    limit: int | None = None,
) -> tuple[float, float]:
    """Возвращает (accuracy в %, время в секундах). generate_fn вызывается как generate_fn(prompt=...).

    limit — общее число попыток: если он больше числа задач, задачи повторяются по кругу.
    """
    responses_path = Path(responses_path)

    rows = _load_rows(dataset)
    total = len(rows) * repeats if limit is None else limit
    tasks = [(rows[i % len(rows)], i // len(rows)) for i in range(total)]

    if batch is None:
        batch = len(tasks) if limit is None else limit

    start = time.perf_counter()

    correct = 0
    responses_path.parent.mkdir(parents=True, exist_ok=True)
    with (
        responses_path.open("w", encoding="utf-8") as f,
        ThreadPoolExecutor(batch) as pool,
        tqdm(total=len(tasks), desc="[INFO] | AIME", unit="req", ncols=80, leave=False) as bar,
    ):
        futures = {
            pool.submit(
                _generate, generate_fn, PROMPT.format(problem=row["problem"])
            ): (row, attempt)
            for row, attempt in tasks
        }
        for future in as_completed(futures):
            (row, attempt), response = futures[future], future.result()
            target, predicted = int(row["answer"]), extract_integer(final_answer(response))
            correct += predicted == target
            record = {
                "problem_idx": row["problem_idx"],
                "attempt": attempt,
                "target": target,
                "predicted": predicted,
                "response": response,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            bar.update()

    score = 100 * correct / len(tasks)
    elapsed = time.perf_counter() - start

    return score, elapsed
