# Dockerfile to build benchmark/bench_test.py
FROM python:3.14-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.13 /uv /usr/local/bin/uv

WORKDIR /app

ENV MPLBACKEND=Agg \
    HOME=/tmp \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    NLTK_DATA=/usr/local/share/nltk_data

COPY requirements.txt .
RUN uv pip install --system --no-cache -r requirements.txt \
    && python -m nltk.downloader -q -e -d "$NLTK_DATA" \
        punkt punkt_tab stopwords averaged_perceptron_tagger_eng

COPY IFBench/ IFBench/
RUN mkdir -p IFBench/ifbench/.nltk_data

COPY benchmark/ benchmark/
CMD ["python", "benchmark/bench_test.py"]