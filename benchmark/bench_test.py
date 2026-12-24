"""Запуск моделей на бенчмарках: HLE, GPQA Diamond, Aime, IFBench."""

from functools import partial

import bench

# NOTE: Тут важно поменять модель и число worker-ов для правильного названия логов
model_name = "Qwen/Qwen3.5-4B"
configuration_name = "FlashInfer"

log_name = model_name.rsplit("/", 1)[-1]
generate = partial(
    bench.opeanai_model_generate_single_answer,
    base_url="http://127.0.0.1:8000/v1",
    model_name=model_name,
    max_new_tokens=32768,
    reasoning_budget_tokens=31744,
    do_sample=True,
    temperature=1,
    top_p=0.95,
)

if __name__ == "__main__":
    runs = (
        (bench.run_ifbench, f"log/benchmark/ifbench/{log_name}_{configuration_name}.jsonl",),
        (bench.run_gpqa_diamond, f"log/benchmark/gpqa_diamond/{log_name}_{configuration_name}.jsonl"),
        (bench.run_aime, f"log/benchmark/aime/{log_name}_{configuration_name}.jsonl"),
        (bench.run_hle, f"log/benchmark/hle/{log_name}.jsonl"),
    )
    for run, path in runs:
        metrics = bench.RunMetrics(kv_cache_total_mb=4 * 1024)
        try:
            score, elapsed = run(
                partial(generate, metrics=metrics), responses_path=path, limit=16, batch=16
            )
        finally:
            metrics.close()
        bench.append_time_spend(path, elapsed, performance=metrics.summary())
        print(f"[INFO] | {log_name} | {score:.1f} | {elapsed:.0f} sec")

    bench.bench_summary(
        log_dir="log/benchmark", save_plot=f"figures/benchmark/{log_name}", model_name=log_name, base_colors=3
    )  # Для создания графиков GPQA Diamond, Aime, IFBench.
