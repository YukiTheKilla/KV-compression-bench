"""Запуск моделей на бенчмарках: HLE, GPQA Diamond, Aime, IFBench. (Squad запускается тут jupyter/stage3_squad_bench.ipynb)"""

from functools import partial

import bench

# NOTE: Функции запуска моделей без контейнеров
# $strata launch --family qwen --model IQ2_XS --port 8081 --parallel 8 --context 5k
# $vllm serve ./models/Qwen/Qwen3.5-2B --host 127.0.0.1 --port 8081 --max-model-len 5120 --served-model-name Qwen/Qwen3.5-2B --language-model-only

# Пример вычисления параметров
# reasoning_budget_tokens = 3072 (in llama.cpp or include the function opeanai_model_generate_single_answer)
# max_new_tokens = reasoning_budget_tokens + 1024 = 4096
# prompt_tokens = 1024
# max_context_window = max_new_tokens + prompt_tokens = 4096 + 1024 = 5120
# -c for llama.cpp = workers * max_context_window = 1 * 5120 = 5120
# strata context is for each worker only => 5120 = 5k

# NOTE: Тут важно поменять модель и число worker-ов для правильного названия логов
model_name = "Qwen/Qwen3.5-2B"
workers_num = 4

log_name = model_name.rsplit("/", 1)[-1]
generate = partial(
    bench.opeanai_model_generate_single_answer,
    base_url="http://127.0.0.1:8000/v1",
    model_name=model_name,
    max_new_tokens=4096,
    reasoning_budget_tokens=3072,
    do_sample=True,
    temperature=1,
    top_p=0.95,
)

if __name__ == "__main__":
    runs = (
        (
            bench.run_ifbench,
            f"log/benchmark/ifbench/{workers_num}-workers_{log_name}.jsonl",
        ),
        (
            bench.run_gpqa_diamond,
            f"log/benchmark/gpqa_diamond/{workers_num}-workers_{log_name}.jsonl",
        ),
        (   
            bench.run_aime, 
            f"log/benchmark/aime/{workers_num}-workers_{log_name}.jsonl"
        ),
    )
    for run, path in runs:
        score, elapsed = run(
            generate, responses_path=path, batch=4, limit=50
        )  # for data-parallel 16 (other 4)
        bench.append_time_spend(path, elapsed)
        print(f"[INFO] | {log_name} | {score:.1f} | {elapsed:.0f} sec")

    bench.bench_summary(
        log_dir="log/benchmark", save_plot="figures/benchmark", base_colors=3
    )  # Для создания графиков GPQA Diamond, Aime, IFBench.
