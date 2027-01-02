"""Запуск моделей на бенчмарках: HLE, GPQA Diamond, Aime, IFBench."""

from functools import partial

import bench
import subprocess
import time
import yaml
from tqdm import tqdm
from urllib.request import urlopen

def run_benchmarks(model_log_name: str, configuration_name: str, summary: bool=False, test_launch: bool=False) -> None:
    generate = partial(
        bench.opeanai_model_generate_single_answer,
        base_url="http://127.0.0.1:8000/v1",
        model_name=model_name,
        max_new_tokens=24576,
        reasoning_budget_tokens=22528,
        do_sample=True,
        temperature=1,
        top_p=0.95,
    )
        
    runs = (
        (bench.run_ifbench, f"log/benchmark/ifbench/{model_log_name}_{configuration_name}.jsonl"),
        (bench.run_gpqa_diamond, f"log/benchmark/gpqa_diamond/{model_log_name}_{configuration_name}.jsonl"),
        #(bench.run_aime, f"log/benchmark/aime/{model_log_name}_{configuration_name}.jsonl"),
        #(bench.run_hle, f"log/benchmark/hle/{model_log_name}_{configuration_name}.jsonl"),
    )
    if test_launch:
        runs = ((bench.run_ifbench, f"log/benchmark/ifbench/{model_log_name}_{configuration_name}.jsonl"),)

    for run, path in runs:
        metrics = bench.RunMetrics(kv_cache_total_mb=4 * 1024)
        try:
            score, elapsed = run(
                partial(generate, metrics=metrics), responses_path=path, limit=60, batch=60
            )
        finally:
            metrics.close()
        bench.append_time_spend(path, elapsed, performance=metrics.summary())
        print(f"[INFO] | {model_log_name} | {score:.1f} | {elapsed:.0f} sec")
    if summary:
        bench.bench_summary(
            log_dir="log/benchmark", save_plot=f"figures/benchmark/{model_log_name}", model_name=model_log_name
        )
        
    return 0

def compose_up():
    subprocess.run("sudo docker compose -f docker/compose.yaml --progress quiet up -d --remove-orphans".split(), check=True)

def compose_stop():
    subprocess.run("sudo docker compose -f docker/compose.yaml --progress quiet stop".split(), check=True)

def set_flags(backend, dtype, path="docker/compose.yaml"):
    with open(path) as f:
        config = yaml.safe_load(f)
    new = {"--attention-backend": backend, "--kv-cache-dtype": dtype}
    command = config["services"]["api"]["command"]
    config["services"]["api"]["command"] = [
        f"{k}={new[k]}" if (k := c.split("=")[0]) in new else c for c in command
    ]
    with open(path, "w") as f:
        yaml.safe_dump(config, f, sort_keys=False)
        
def wait_vllm(url="http://127.0.0.1:8000/health", timeout=600):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        try:
            with urlopen(url, timeout=5):
                return
        except OSError:
            time.sleep(5)
    raise TimeoutError("vLLM is not ready")

if __name__ == "__main__":
    model_name = "Qwen/Qwen3.5-4B"
    model_log_name = model_name.rsplit("/", 1)[-1]
    
    config_table = (
        ("TA", "TRITON_ATTN", "bfloat16"),
        
        ("TA_fp8", "TRITON_ATTN", "fp8"),
        ("TA_fp8_pth", "TRITON_ATTN", "fp8_per_token_head"),
        ("TA_int8_pth", "TRITON_ATTN", "int8_per_token_head"),
        ("TA_int4_pth", "TRITON_ATTN", "int4_per_token_head"),
        
        ("TQ_K8V4", "TURBOQUANT", "turboquant_k8v4"),
        ("TQ_K3V4", "TURBOQUANT", "turboquant_k3v4_nc"),
        ("TQ_4bit", "TURBOQUANT", "turboquant_4bit_nc"),
        ("TQ_3bit", "TURBOQUANT", "turboquant_3bit_nc"),
    )
    
    bar = tqdm(config_table, unit="cfg", ncols=80)
    for configuration_name, attn_backend, kv_cache_type in bar:
        bar.set_description(f"[INFO] | {configuration_name}")
        set_flags(attn_backend, kv_cache_type)
        compose_up()
        wait_vllm()        
        bar.refresh()
        run_benchmarks(model_log_name, configuration_name, test_launch=False)
        compose_stop()
    
    bench.bench_summary(
       log_dir="log/benchmark", save_plot=f"figures/benchmark/{model_log_name}", model_name=model_log_name, tokenizer=model_name
    )