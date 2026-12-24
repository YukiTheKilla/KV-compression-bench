"""Функция для отправки запросов на модели"""

from time import perf_counter

from openai import OpenAI, omit

if __package__:
    from .metrics import RequestTiming, RunMetrics
else:  # Direct execution of this module.
    from metrics import RequestTiming, RunMetrics

# $strata launch --family swift --model IQ2_XS --port 8081 --parallel 8 --context 5k
# $strata launch --family qwen --model IQ2_XS --port 8081 --parallel 8 --context 5k

# $llama.cpp/build/bin/llama-server -m models/Qwen3.8-27B-UD-Q3_K_XL.gguf --port 8081 -np 1 -c 5120 -ngl all -fa on --reasoning-budget 3072

# reasoning_budget_tokens = 3072 (in llama.cpp or incide the function opeanai_model_generate_single_answer)
# max_new_tokens = reasoning_budget_tokens + 1024 = 4096
# prompt_tokens = 1024
# max_context_window = max_new_tokens + prompt_tokens = 4096 + 1024 = 5120
# -c for llama.cpp = workers * max_context_window = 1 * 5120 = 5120
# strata context is for each worker only => 5120 = 5k


def opeanai_model_generate_single_answer(
    model_name: str = "Qwen/Qwen3.5-0.8B",
    base_url: str = "http://127.0.0.1:8000/v1",
    prompt: str = "London is the capital of ",
    max_new_tokens: int = 4096,
    reasoning_budget_tokens: int | None = 3072,
    do_sample: bool = True,
    temperature: float = 1,
    top_p: float = 0.95,
    top_k: int = 20,
    metrics: RunMetrics | None = None,
):
    with OpenAI(base_url=base_url, api_key="none") as client:
        params = {
            "model": model_name,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_new_tokens,
            "temperature": temperature if do_sample else 0.0,
            "top_p": top_p if do_sample else omit,
        }
        if metrics is None:
            response = client.chat.completions.create(**params)
            return response.choices[0].message.content

        metrics.begin()
        timing = RequestTiming(start=perf_counter(), end=0)
        content = []
        success = False
        try:
            with client.chat.completions.create(
                **params, stream=True, stream_options={"include_usage": True}
            ) as stream:
                for chunk in stream:
                    if chunk.usage is not None:
                        timing.tokens = chunk.usage.completion_tokens
                    if chunk.choices:
                        delta = chunk.choices[0].delta
                        if (
                            delta.content
                            or getattr(delta, "reasoning_content", None)
                            or getattr(delta, "reasoning", None)
                        ):
                            timing.last = perf_counter()
                            if timing.first is None:
                                timing.first = timing.last
                        if delta.content:
                            content.append(delta.content)
            success = True
            return "".join(content)
        finally:
            timing.end = perf_counter()
            metrics.record(timing, success)


if __name__ == "__main__":
    prompt = "London is the capital of "
    answer = opeanai_model_generate_single_answer()
    print(prompt, answer)
