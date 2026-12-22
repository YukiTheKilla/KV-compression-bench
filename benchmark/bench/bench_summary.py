import json
import sys
from dataclasses import replace
from functools import cache
from pathlib import Path
from typing import Literal, TypedDict


class BarStyle(TypedDict):
    facecolor: str
    edgecolor: str
    hatch: str


IFBenchMode = Literal["loose", "strict"]
SCORE_KEYS = ("score", "correct", "passed", "follow_all_instructions")


@cache
def ifbench_judge(repo: Path, mode: IFBenchMode):
    sys.path.insert(0, str(repo.resolve()))
    import evaluation_lib

    items = evaluation_lib.read_prompt_list(repo / "data" / "IFBench_test.jsonl")
    prompts = {item.prompt.strip(): item for item in items}
    test = getattr(evaluation_lib, f"test_instruction_following_{mode}")

    def judge(prompt: str, response: str) -> bool | None:
        item = prompts.get(prompt.strip())
        if item is None:
            return None
        kwargs = [{k: v for k, v in kw.items() if v is not None} for kw in item.kwargs]
        return test(
            replace(item, kwargs=kwargs), {item.prompt: response}
        ).follow_all_instructions

    return judge


def is_correct(
    rec: dict, bench: str, ifbench_repo: Path, ifbench_mode: IFBenchMode
) -> bool | None:
    for key in SCORE_KEYS:
        if key in rec:
            return bool(rec[key])
    if "target" in rec and "predicted" in rec:
        predicted = rec["predicted"]
        return (
            predicted is not None
            and str(predicted).strip() == str(rec["target"]).strip()
        )
    if bench == "ifbench" and {"prompt", "response"} <= rec.keys():
        return ifbench_judge(ifbench_repo, ifbench_mode)(rec["prompt"], rec["response"])
    return None


def parse(
    path: str | Path,
    ifbench_repo: str | Path = "IFBench",
    ifbench_mode: IFBenchMode = "loose",
) -> dict:
    path, ifbench_repo = Path(path), Path(ifbench_repo)
    bench = path.parent.name
    hits = total = 0
    elapsed = None

    with path.open(encoding="utf-8") as file:
        for line in file:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(rec, dict):
                continue
            if rec.keys() == {"time_spend"}:
                elapsed = rec["time_spend"]
                continue
            correct = is_correct(rec, bench, ifbench_repo, ifbench_mode)
            if correct is not None:
                hits += correct
                total += 1

    return {
        "bench": bench,
        "model": path.stem,
        "score": 100 * hits / total if total else None,
        "n": total,
        "time": elapsed,
    }


def print_table(rows: list[dict]) -> None:
    table = [("Бенчмарк", "Модель", "Результат", "Время (сек)")]
    for row in rows:
        score = f"{row['score']:.1f}" if row["score"] is not None else "n/a"
        elapsed = str(row["time"]) if row["time"] is not None else "n/a"
        table.append((row["bench"], row["model"], score, elapsed))

    widths = [max(map(len, column)) for column in zip(*table)]
    for cells in table:
        print(" | ".join(cell.ljust(width) for cell, width in zip(cells, widths)))


def plot(
    rows: list[dict],
    *,
    show_plot: bool = True,
    save_plot: str | Path | None = None,
    base_colors: Literal[3, 4] = 3,
) -> None:
    import os

    os.environ.setdefault("QT_LOGGING_RULES", "qt.qpa.wayland.textinput=false")

    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    benches = {
        "aime": "AIME",
        "gpqa_diamond": "GPQA Diamond",
        "ifbench": "IFBench",
    }
    if base_colors not in (3, 4):
        raise ValueError("base_colors must be 3 or 4")
    palette = ("tab:blue", "tab:orange", "tab:green", "tab:purple")[:base_colors]
    results = {
        (row["bench"], row["model"].removeprefix(f"{row['bench']}_")): row
        for row in rows
        if row["bench"] in benches
    }
    if not results:
        return

    models = sorted({model for _, model in results}, key=str.casefold)
    positions = range(len(benches))
    width = 0.72 / len(models)

    styles: list[BarStyle] = []
    for i in range(len(models)):
        cycle, color = divmod(i, len(palette))
        styles.append(
            {
                "facecolor": palette[color],
                "edgecolor": "#333333" if cycle else "none",
                "hatch": "/" * cycle,
            }
        )

    handles = [Patch(label=model, **style) for model, style in zip(models, styles)]
    legend_height = 0.65 + 0.24 * len(models)
    height = 4.7 + legend_height

    output_dir = Path(save_plot) if save_plot is not None else None
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)

    for key, ylabel, filename in (
        ("score", "Результат из 100", "Figure_1.png"),
        ("time", "Время выполнения, сек", "Figure_2.png"),
    ):
        fig, ax = plt.subplots(figsize=(11, height), facecolor="#fcfcfb")
        fig.subplots_adjust(
            left=0.10, right=0.97, top=0.95, bottom=legend_height / height
        )
        ax.set_facecolor("#fcfcfb")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e6e5e0")

        for i, (model, style) in enumerate(zip(models, styles)):
            offset = (i - (len(models) - 1) / 2) * width
            xs, values = [], []
            for x, bench in enumerate(benches):
                value = results.get((bench, model), {}).get(key)
                if value is not None:
                    xs.append(x + offset)
                    values.append(value)

            bars = ax.bar(xs, values, width=width * 0.88, **style)
            ax.bar_label(bars, fmt="%.1f", padding=4, fontsize=10)

        peak = max(
            (row[key] for row in results.values() if row[key] is not None), default=0
        )
        ax.set_ylim(0, 110 if key == "score" else max(1, peak * 1.15))
        ax.set_xlim(-0.5, len(benches) - 0.5)
        ax.set_xticks(positions, list(benches.values()))
        ax.tick_params(axis="x", length=0, pad=8)
        ax.set_ylabel(ylabel)
        fig.legend(
            handles=handles,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.02),
            frameon=False,
            fontsize=10,
        )

        if output_dir is not None:
            fig.savefig(output_dir / filename)
        if not show_plot:
            plt.close(fig)

    if show_plot:
        plt.show()


def bench_summary(
    log_dir: str | Path = "log/model_answers",
    ifbench_repo: str | Path = "IFBench",
    ifbench_mode: IFBenchMode = "loose",
    show_table: bool = True,
    show_plot: bool = False,
    save_plot: str | Path | None = None,
    base_colors: Literal[3, 4] = 3,
) -> list[dict]:
    log_dir = Path(log_dir)
    files = [
        path
        for path in sorted(log_dir.glob("*/*.jsonl"))
        if path.parent.name != "squad"
    ]
    if not files:
        raise FileNotFoundError(f"Нет JSONL-файлов по пути {log_dir}/*/*.jsonl")

    rows = [parse(path, ifbench_repo, ifbench_mode) for path in files]
    rows.sort(
        key=lambda row: (
            row["bench"],
            -(row["score"] if row["score"] is not None else -1),
        )
    )
    if show_table:
        print_table(rows)
    if show_plot or save_plot is not None:
        plot(rows, show_plot=show_plot, save_plot=save_plot, base_colors=base_colors)
    return rows


def _is_time_spend(line: str) -> bool:
    try:
        rec = json.loads(line)
    except json.JSONDecodeError:
        return False
    return isinstance(rec, dict) and rec.keys() == {"time_spend"}


def append_time_spend(path: str | Path, elapsed: float) -> None:
    """Дописывает {"time_spend": N} в конец JSONL, заменяя прежнюю строку time_spend."""
    path = Path(path)
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    lines = [line for line in lines if line.strip() and not _is_time_spend(line)]
    lines.append(json.dumps({"time_spend": round(elapsed)}))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    bench_summary()
