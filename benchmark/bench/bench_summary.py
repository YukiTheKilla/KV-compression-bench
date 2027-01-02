import json
import sys
from collections.abc import Sequence
from dataclasses import replace
from functools import cache
from pathlib import Path
from statistics import StatisticsError, correlation, median
from typing import Literal, TypedDict

if __package__:
    from .answer import extract_integer, extract_letter, final_answer
else:  # Direct execution of this module.
    from answer import extract_integer, extract_letter, final_answer


class BarStyle(TypedDict):
    facecolor: str
    edgecolor: str
    hatch: str

CONFIG_STYLES: dict[str, BarStyle] = {
    "TA": {"facecolor": "#7f7f7f", "edgecolor": "none", "hatch": ""},
    "TA_fp8": {"facecolor": "#3a73e6", "edgecolor": "none", "hatch": ""},
    "TA_fp8_pth": {"facecolor": "#3162c5", "edgecolor": "white", "hatch": "/"},
    "TA_int8_pth": {"facecolor": "#2952a3", "edgecolor": "white", "hatch": "//"},
    "TA_int4_pth": {"facecolor": "#204182", "edgecolor": "white", "hatch": "///"},
    "TQ_K8V4": {"facecolor": "#e67317", "edgecolor": "none", "hatch": ""},
    "TQ_K3V4": {"facecolor": "#c56214", "edgecolor": "white", "hatch": "/"},
    "TQ_4bit": {"facecolor": "#a35210", "edgecolor": "white", "hatch": "//"},
    "TQ_3bit": {"facecolor": "#82410d", "edgecolor": "white", "hatch": "///"},
}

def config_of(model: str) -> str | None:
    return next((name for name in CONFIG_STYLES if model.endswith(f"_{name}")), None)

def model_order(model: str) -> tuple[int, str]:
    config = config_of(model)
    order = list(CONFIG_STYLES)
    return (order.index(config) if config else len(order), model.casefold())


IFBenchMode = Literal["loose", "strict"]
EXTRACTORS = {"aime": extract_integer, "gpqa_diamond": extract_letter}
BENCH_TITLES = {
    "aime": "AIME",
    "gpqa_diamond": "GPQA Diamond",
    "ifbench": "IFBench",
    "hle": "HLE",
}
DEFAULT_BENCHES = ("gpqa_diamond", "ifbench")
SCORE_KEYS = ("score", "correct", "passed", "follow_all_instructions")


@cache
def load_tokenizer(name: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(name)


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
    response = rec.get("response")
    answer = final_answer(response) if isinstance(response, str) else None
    if answer == "":  # Empty response or unfinished reasoning.
        return False
    for key in SCORE_KEYS:
        if key in rec:
            return bool(rec[key])
    if "target" in rec and "predicted" in rec:
        # Recomputed, because old logs took "predicted" from the reasoning as well.
        predicted = (
            EXTRACTORS[bench](answer)
            if bench in EXTRACTORS and answer is not None
            else rec["predicted"]
        )
        return (
            predicted is not None
            and str(predicted).strip() == str(rec["target"]).strip()
        )
    if bench == "ifbench" and {"prompt", "response"} <= rec.keys():
        return ifbench_judge(ifbench_repo, ifbench_mode)(rec["prompt"], answer)
    return None

def parse(
    path: str | Path,
    ifbench_repo: str | Path = "IFBench",
    ifbench_mode: IFBenchMode = "loose",
    tokenizer: str = "Qwen/Qwen3.5-4B",
) -> dict:
    path, ifbench_repo = Path(path), Path(ifbench_repo)
    bench = path.parent.name
    hits = total = 0
    performance = None
    elapsed = None
    lengths = []

    with path.open(encoding="utf-8") as file:
        for line in file:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(rec, dict):
                continue
            if "time_spend" in rec:
                performance = rec.get("performance")
                elapsed = rec["time_spend"]
                continue
            response = rec.get("response")
            if isinstance(response, str):
                lengths.append(
                    len(load_tokenizer(tokenizer).encode(response, add_special_tokens=False))
                )
            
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
        "performance": performance,
        "answer_length_mean": sum(lengths) / len(lengths) if lengths else None,
        "answer_length_median": median(lengths) if lengths else None,
        "answer_length_max": max(lengths, default=None),
    }
    


STATS = ("mean", "median", "max")
REQUEST_METRICS = {
    "output_tokens_per_s": "Throughput (tokens/s)",
    "requests_per_s": "Requests/s",
    "ttft_mean_ms": "Mean TTFT, queue included (ms)",
    "queue_mean_ms": "Mean queue time (ms)",
    "prefill_mean_ms": "Mean prefill time (ms)",
    "prefill_tokens_per_s": "Prefill speed per request (tokens/s)",
    "tpot_mean_ms": "Mean TPOT, pauses included (ms/token)",
    "itl_median_ms": "Median inter-token latency, pure decode (ms)",
    "itl_max_ms": "Longest pause between tokens (ms)",
    "preemptions": "Preemptions",
    "latency_p95_ms": "Latency p95 (ms)",
}
GPU_METRICS = {
    "utilization_pct": "Utilization (%)",
    "vram_used_mib": "VRAM (MiB)",
    "temperature_c": "Temperature (°C)",
}


def metric_values(row: dict) -> dict:
    performance = row.get("performance") or {}
    values = {"answer_quality": row["score"], "elapsed_time_s": row["time"]}
    values.update({key: performance.get(key) for key in REQUEST_METRICS})
    kv_cache = performance.get("kv_cache_mb") or {}
    running = performance.get("running_requests") or {}
    for stat in STATS:
        values[f"kv_cache_mb_{stat}"] = kv_cache.get(stat)
        values[f"running_requests_{stat}"] = running.get(stat)
        values[f"answer_length_{stat}"] = row[f"answer_length_{stat}"]
    for device, sensors in performance.get("gpu", {}).items():
        for key in GPU_METRICS:
            for stat in STATS:
                values[f"gpu_{device}_{key}_{stat}"] = (sensors.get(key) or {}).get(
                    stat
                )
    return values

def metric_labels(rows: list[dict]) -> dict:
    labels = {
        "answer_quality": "Score (out of 100)",
        "elapsed_time_s": "Time (s)",
        **REQUEST_METRICS,
    }
    for stat in STATS:
        labels[f"kv_cache_mb_{stat}"] = f"KV cache {stat} (MB)"
        labels[f"running_requests_{stat}"] = f"Running requests {stat}"
        labels[f"answer_length_{stat}"] = f"Answer length {stat} (tokens)"
    devices = {
        device
        for row in rows
        for device in (row.get("performance") or {}).get("gpu", {})
    }
    for device in sorted(devices):
        for key, label in GPU_METRICS.items():
            for stat in STATS:
                labels[f"gpu_{device}_{key}_{stat}"] = f"GPU {device} {label} {stat}"
    return labels

def kv_quality_correlation(results: dict, bench: str) -> float | None:
    pairs = [
        (values["kv_cache_mb_mean"], values["answer_quality"])
        for (name, _), values in results.items()
        if name == bench
        and values["kv_cache_mb_mean"] is not None
        and values["answer_quality"] is not None
    ]
    if len(pairs) < 2:
        return None
    kv_cache, quality = zip(*pairs)
    try:
        return correlation(kv_cache, quality)
    except StatisticsError:
        return None
    
def print_table(rows: list[dict]) -> None:
    table = [("Benchmark", "Model", "Score", "Time (s)")]
    for row in rows:
        score = f"{row['score']:.1f}" if row["score"] is not None else "n/a"
        elapsed = str(row["time"]) if row["time"] is not None else "n/a"
        table.append((row["bench"], row["model"], score, elapsed))

    widths = [max(map(len, column)) for column in zip(*table)]
    for cells in table:
        print(" | ".join(cell.ljust(width) for cell, width in zip(cells, widths)))


def print_correlation_table(rows: list[dict]) -> None:
    results = {(row["bench"], row["model"]): metric_values(row) for row in rows}
    table = [("Benchmark", "Pearson r (KV cache mean / answer quality)")]
    for bench in dict.fromkeys(row["bench"] for row in rows):
        value = kv_quality_correlation(results, bench)
        table.append((bench, "n/a" if value is None else f"{value:+.2f}"))

    widths = [max(map(len, column)) for column in zip(*table)]
    print()
    for cells in table:
        print(" | ".join(cell.ljust(width) for cell, width in zip(cells, widths)))

def plot(
    rows: list[dict],
    *,
    show_plot: bool = True,
    save_plot: str | Path | None = None,
    base_colors: Literal[3, 4] = 3,
    benches: Sequence[str] = DEFAULT_BENCHES,
) -> None:
    import os

    os.environ.setdefault("QT_LOGGING_RULES", "qt.qpa.wayland.textinput=false")

    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    titles = {bench: BENCH_TITLES[bench] for bench in benches}
    if base_colors not in (3, 4):
        raise ValueError("base_colors must be 3 or 4")
    palette = ("tab:blue", "tab:orange", "tab:green", "tab:purple")[:base_colors]
    results = {
        (row["bench"], row["model"].removeprefix(f"{row['bench']}_")): metric_values(
            row
        )
        for row in rows
        if row["bench"] in titles
    }
    if not results:
        return

    models = sorted({model for _, model in results}, key=model_order)

    styles: list[BarStyle] = []
    for i, model in enumerate(models):
        config = config_of(model)
        if config is not None:
            styles.append(CONFIG_STYLES[config])
            continue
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
    height = max(4.7, 0.25 * len(models) * len(titles)) + legend_height

    output_dir = Path(save_plot) if save_plot is not None else None
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)

    for key, ylabel in metric_labels(rows).items():
        measured = [
            values[key] for values in results.values() if values.get(key) is not None
        ]
        if not measured:
            continue
        fig, axes = plt.subplots(
            len(titles), 1, figsize=(11, height), facecolor="#fcfcfb", squeeze=False
        )
        fig.subplots_adjust(
            left=0.13,
            right=0.97,
            top=0.97,
            bottom=legend_height / height,
            hspace=0.35,
        )

        for ax, (bench, title) in zip(axes.flat, titles.items()):
            ax.set_facecolor("#fcfcfb")
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_axisbelow(True)
            ax.grid(axis="x", color="#e6e5e0")

            bench_values = []
            for i, (model, style) in enumerate(zip(models, styles)):
                value = results.get((bench, model), {}).get(key)
                if value is None:
                    continue
                bench_values.append(value)
                bars = ax.barh(i, value, height=0.85, **style)
                ax.bar_label(
                    bars,
                    fmt=lambda value: f"{value:,.0f}",
                    padding=4,
                    fontsize=10,
                )
            if key == "answer_quality":
                ax.set_xlim(0, 100)
            else:
                ax.set_xlim(0, max(bench_values, default=0) * 1.15 or 1)
            ax.set_ylim(len(models) - 0.5, -0.5)
            ax.set_yticks([(len(models) - 1) / 2], [title])
            ax.tick_params(axis="y", length=0, pad=8)

        axes[-1, 0].set_xlabel(ylabel)
        fig.legend(
            handles=handles,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.02),
            frameon=False,
            fontsize=10,
        )

        if output_dir is not None:
            fig.savefig(output_dir / f"{key}.png")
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
    model_name: str | None = None,
    tokenizer: str = "Qwen/Qwen3.5-4B",
    benches: Sequence[str] = DEFAULT_BENCHES,
) -> list[dict]:
    """benches: which benchmarks to summarize, any of BENCH_TITLES."""
    if unknown := set(benches) - BENCH_TITLES.keys():
        raise ValueError(f"Unknown benches {unknown}, choose from {list(BENCH_TITLES)}")
    log_dir = Path(log_dir)
    files = [
        path
        for path in sorted(log_dir.glob("*/*.jsonl"))
        if path.parent.name in benches
        and (
            model_name is None
            or path.stem == model_name
            or path.stem.startswith(model_name + "_")
        )
    ]
    if not files:
        raise FileNotFoundError(f"No JSONL files for {benches} in {log_dir}")

    rows = [parse(path, ifbench_repo, ifbench_mode, tokenizer) for path in files]
    rows.sort(
        key=lambda row: (
            row["bench"],
            -(row["score"] if row["score"] is not None else -1),
        )
    )
    if show_table:
        print_table(rows)
        print_correlation_table(rows)
    if show_plot or save_plot is not None:
        plot(rows, show_plot=show_plot, save_plot=save_plot, base_colors=base_colors, benches=benches)
    return rows


def _is_time_spend(line: str) -> bool:
    try:
        rec = json.loads(line)
    except json.JSONDecodeError:
        return False
    return isinstance(rec, dict) and "time_spend" in rec


def append_time_spend(
    path: str | Path, elapsed: float, *, performance: dict | None = None
) -> None:
    """Appends {"time_spend": N} to the end of the JSONL, replacing the previous time_spend line."""
    path = Path(path)
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    lines = [line for line in lines if line.strip() and not _is_time_spend(line)]
    footer = {"time_spend": round(elapsed)}
    if performance is not None:
        footer["performance"] = performance
    lines.append(json.dumps(footer))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    bench_summary()
