# KV-compression-bench

Этот проект разработан для тестирования форматов KV-кэша и бэкендов внимания для `Qwen/Qwen3.5-4B` на vLLM 0.34, с последующим анализом полученных результатов. 

## Что предстоит сделать:
Описательная статистика. Гипотезы о возможности сокращения объема видеопамяти без ущерба для качества. Корреляция между размером кэша, объемом видеопамяти и качеством. Регрессия объема видеопамяти ~ длина/степень сжатия. Классификация деградации. Динамика соотношения объема видеопамяти и задержки.

## Используемые конфигурации

| Конфигурация | Флаги сервера vLLM |
| --- | --- |
| TA | `--attention-backend=TRITON_ATTN` `--kv-cache-dtype=bfloat16` |
| --- | --- |
| TA_fp8 | `--attention-backend=TRITON_ATTN` `--kv-cache-dtype=fp8` |
| TA_fp8_pth | `--attention-backend=TRITON_ATTN` `--kv-cache-dtype=fp8_per_token_head` |
| TA_int8_pth | `--attention-backend=TRITON_ATTN` `--kv-cache-dtype=int8_per_token_head` |
| TA_int4_pth | `--attention-backend=TRITON_ATTN` `--kv-cache-dtype=int4_per_token_head` |
| --- | --- |
| TQ_K8V4 | `--attention-backend=TURBOQUANT` `--kv-cache-dtype=turboquant_k8v4` |
| TQ_K3V4 | `--attention-backend=TURBOQUANT` `--kv-cache-dtype=turboquant_k3v4_nc` |
| TQ_4bit | `--attention-backend=TURBOQUANT` `--kv-cache-dtype=turboquant_4bit_nc` |
| TQ_3bit | `--attention-backend=TURBOQUANT` `--kv-cache-dtype=turboquant_3bit_nc` |

## Анализ результатов
![Answer max length](<archive/16requests/figures/benchmark/Qwen3.5-4B/answer_length_max.png>)

Как мы видим для всех конфигураций AIME и HLE необходима большая длина модели, из этого следует что модели не хватило токенов чтобы закончить reasoning, а значит и ответы будут хуже. Что касается GPQA конфигурации TQ_K8V4, считаю столь высокое значения выбросом, так как было проведено всего по 16 запросов на каждый тест. Интересно что при использовании TA_fp8 (с общий скейлером) максимальная длина ответа растет. Гипотетически при более грубой квантизации модели нужно больше токенов чтобы прийти к хорошему ответу. 

![Answer quality](<archive/16requests/figures/benchmark/Qwen3.5-4B/answer_quality.png>)

Более подробно все графики и логи можно посмотреть тут [Графики](archive/16requests/figures/benchmark/Qwen3.5-4B) и [Логи бенчмарков](archive/16requests/log/benchmark)

Меня не устроили ответы Qwen3.5-4B, слишком маленькая выборка, когда один ответ дает разницу в 6.25 сложно убрать погрешность. Было решено увеличить число запросов, уменьшить длину модели до 25600 токенов. Также было решено отказаться от HLE и AIME, слишком долго считать. Также у модели в docker/compose.yaml поменял параметр с 16 на 60.
#NOTE Я запускал Qwen3.5-4B с 16 запросами при лимите частоты видеокарты в 1800 MHz. Для следующих результатов лимит я убрал, максимум 3090 MHz.